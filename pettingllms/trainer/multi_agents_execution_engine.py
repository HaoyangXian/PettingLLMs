import asyncio
import logging
import time
import json
import traceback
import uuid
from tqdm.asyncio import tqdm
import random
try:
    from verl.protocol import DataProto
except Exception:  # fallback when verl is a src tree: verl/verl/protocol.py
    from verl import DataProto
import torch
import numpy as np
from pettingllms.trainer.multiagentssys_register import     ENV_CLASS_MAPPING,ENV_BATCH_CLASS_MAPPING,ENV_WORKER_CLASS_MAPPING,AGENT_CLASS_MAPPING
AGENT_CLASSES = AGENT_CLASS_MAPPING  # Backward compatibility
from pettingllms.multi_agent_env.agent_registry import AgentRegistry
from functools import partial
import multiprocessing
from pettingllms.utils.performance import create_timer
import copy
from pettingllms.trainer.async_generate import convert_prompt_to_dpr, llm_async_generate
from pettingllms.utils.logger_config import get_multi_logger
from pettingllms.multi_agent_env.code.code_worker import get_ray_docker_worker_cls


logger = logging.getLogger(__name__)

_DEBUG_ENGINE = False


def set_debug_engine(enabled: bool):
    """Enable or disable debug output for execution engine"""
    global _DEBUG_ENGINE
    _DEBUG_ENGINE = enabled


class MultiAgentsExecutionEngine:
    """
    多智能体执行引擎。

    负责在训练和验证阶段驱动多个LLM智能体与环境交互，
    收集轨迹（trajectory）数据供PPO训练器使用。
    支持两种执行模式：
      - sequential（顺序）：智能体按 turn_order 依次行动
      - parallel（并行）：所有智能体在同一回合同时发出LLM请求
    支持两种 rollout 策略：
      - generate_single_rollout：每个 rollout 独立完成
      - generate_env_idx_rollout：同一环境的多条 rollout 共享"树形贪心"选择，
        每轮选出奖励最高的分支继续展开
    """

    def _load_config_parameters(self):
        """从 config 中读取常用训练/交互参数，缺失时使用默认值。"""
        self.max_prompt_length = getattr(self.config.training, 'max_prompt_length', 1024)
        self.max_response_length = getattr(self.config.training, 'max_response_length', 1024)
        self.turn_order = list(self.config.multi_agent_interaction.turn_order)

        # Auto-fill turn_order from agent_roles if empty
        if not self.turn_order:
            agent_roles = getattr(self.config.multi_agent_interaction, 'agent_roles', None)
            if agent_roles:
                self.turn_order = list(agent_roles)
                print(f"Auto-filled turn_order from agent_roles: {self.turn_order}")

        self.num_interacting_agents = len(self.turn_order)  # Computed from turn_order
        self.parallel = getattr(self.config.multi_agent_interaction, 'parallel', False)
        self.generate_timeout = getattr(self.config.training, 'generate_timeout', 300.0)
        # Multi-modal support configuration
        self.enable_multimodal = getattr(self.config.training, 'enable_multimodal', False)

    def _resolve_agent_class(self, agent_name: str):
        """
        Resolve an agent class by name.

        Priority order:
          1. AGENT_CLASS_MAPPING (hardcoded mapping, backward compat)
          2. AgentRegistry (pluggable agents registered via decorator)

        Raises ValueError if not found in either.
        """
        # Priority 1: Hardcoded mapping
        agent_cls = AGENT_CLASS_MAPPING.get(agent_name)

        # Priority 2: AgentRegistry (pluggable agents)
        if agent_cls is None:
            agent_cls = AgentRegistry.get(agent_name)

        if agent_cls is None:
            raise ValueError(
                f"Agent '{agent_name}' not found in AGENT_CLASS_MAPPING or AgentRegistry. "
                f"Available in mapping: {list(AGENT_CLASS_MAPPING.keys())}. "
                f"Available in registry: {AgentRegistry.keys()}. "
                f"If using custom agents, import their module before training."
            )
        return agent_cls

    def _import_agent_modules(self):
        """
        Import agent modules specified in config.

        Config can specify:
          agent_module_paths: ["/path/to/custom_agents.py", "my_package.agents"]
          agent_module_imports: ["pettingllms.multi_agent_env.math.agents.pluggable_math_agents"]

        These are imported BEFORE agent class resolution, so custom agents
        get registered and become available for use in turn_order.
        """
        # Check for agent_module_paths in multi_agent_interaction config
        module_specs = []
        if hasattr(self.config, 'multi_agent_interaction'):
            mia = self.config.multi_agent_interaction
            module_specs.extend(getattr(mia, 'agent_module_paths', []) or [])
            module_specs.extend(getattr(mia, 'agent_module_imports', []) or [])

        # Auto-import pluggable math agents when math_env is used
        if self.env_name == "math_env" and not module_specs:
            try:
                AgentRegistry.register_module(
                    "pettingllms.multi_agent_env.math.agents.pluggable_math_agents"
                )
            except Exception:
                pass  # Module may not exist yet

        for spec in module_specs:
            try:
                new_agents = AgentRegistry.register_module(spec)
                if new_agents:
                    print(f"Imported agent module '{spec}': newly registered {new_agents}")
            except Exception as e:
                print(f"Warning: Failed to import agent module '{spec}': {e}")
          
        
    def __init__(
        self,
        config,
        ppo_trainer_config_dict=None,  # 各 policy 对应的 PPO Trainer 配置
        tokenizer_dict=None,           # 各 policy 对应的 tokenizer
        processor_dict=None,           # 多模态 processor（可选）
        server_address_dict=None,      # vLLM 推理服务地址，支持单地址或列表（随机负载均衡）
        agent_policy_mapping=None,     # agent_name -> policy_name 的映射
        env_args=None,                 # 传给环境的额外参数
        max_workers=1000,
        lora_differ_mode=False,        # 是否为不同 agent 使用不同 LoRA adapter
        agent_lora_mapping=None,       # agent_name -> lora_id 的映射
        use_lora_for_generation=False, # LoRA 训练完成后才置 True，推理时才挂载 LoRA
    ):

        # Initialize timer for this engine
        self.timer = create_timer("MultiAgentsExecutionEngine")
        self.timer.start("Initializing MultiAgentsExecutionEngine")

        self.config = config
        self.ppo_trainer_config_dict = ppo_trainer_config_dict or {}
        self.tokenizer_dict = tokenizer_dict
        self.processor_dict = processor_dict or {}
        self.agent_policy_mapping = agent_policy_mapping or {}
        self.env_args = env_args or {}
        self.max_workers = max_workers
        self.lora_differ_mode = lora_differ_mode
        self.agent_lora_mapping = agent_lora_mapping or {}
        # Control whether to use LoRA adapters for generation
        self.use_lora_for_generation = use_lora_for_generation
        # Read parameters from config with fallback to defaults
        self.timer.checkpoint("Loading config parameters")
        self._load_config_parameters()
        self.n_cpu = multiprocessing.cpu_count()
        # Environment configuration - direct access
        if hasattr(self.config, 'env') and self.config.env is not None:
            self.max_turns = getattr(self.config.env, 'max_turns', 8)
            env_name = getattr(self.config.env, 'name', None)
            if env_name is None:
                raise ValueError("env.name is not set in the config.env")
        else:
            raise ValueError("env is not set in the config")
            
        print(f"env_name: {env_name}")
        self.experiment_name = self.config.training.experiment_name
        self.env_name = env_name
        self.env_class = ENV_CLASS_MAPPING[env_name]

        # Import agent modules specified in config (before resolving agent classes)
        self._import_agent_modules()

        # Resolve agent classes using both hardcoded mapping and pluggable registry
        self.agent_class_list = [self._resolve_agent_class(agent_name) for agent_name in self.turn_order]
        #self.agent_class_list = [AGENT_WORKER_CLASS_MAPPING[agent_name] for agent_name in self.turn_order]
        self.agent_configs_raw = self.config.agent_policy_configs.agent_configs
        self.agent_config_dict = {}

        # Support simplified config format: agent_roles list
        # If agent_roles is provided, auto-generate agent_configs from it
        agent_roles = getattr(self.config.multi_agent_interaction, 'agent_roles', None)
        if agent_roles is None and hasattr(self.config, 'agent_roles'):
            agent_roles = self.config.agent_roles

        if agent_roles and not hasattr(self.config.agent_policy_configs, 'agent_configs'):
            from omegaconf import OmegaConf
            OmegaConf.set_struct(self.config, False)
            self.config.agent_policy_configs.agent_configs = {}
            for idx, role_spec in enumerate(agent_roles):
                if isinstance(role_spec, str):
                    role_name = role_spec
                    agent_name = role_name
                else:
                    role_name = role_spec.get("role", role_spec.get("name", f"agent_{idx}"))
                    agent_name = role_spec.get("name", role_spec.get("role", f"agent_{idx}"))
                self.config.agent_policy_configs.agent_configs[f"agent_{idx}"] = {
                    "name": agent_name,
                    "policy_name": "shared_model",
                    "train_llm_config": {"enable_thinking": False, "temperature": 1.0, "top_p": 0.9, "top_k": 20, "min_p": 0.0},
                    "val_llm_config": {"enable_thinking": False, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
                }
            OmegaConf.set_struct(self.config, True)
            self.agent_configs_raw = self.config.agent_policy_configs.agent_configs

        for agent_key, agent_config in self.agent_configs_raw.items():
            agent_name = agent_config.name
            self.agent_config_dict[agent_name] = agent_config
        self.step_timeout = getattr(self.config.training, 'step_timeout', 150.0)
        print(f"agent_config_dict keys: {list(self.agent_config_dict.keys())}")
        self.server_address_dict = server_address_dict or {}
        self.chat_parser_dict={}
        self.rollout_latency_dict = {}
        self.timer.checkpoint("MultiAgentsExecutionEngine initialization completed")
        
        num_workers = self.config.training.get("num_workers", 180)
        if self.env_name in ENV_WORKER_CLASS_MAPPING:
                _worker_factory_or_cls = ENV_WORKER_CLASS_MAPPING[self.env_name]
                try:
                    if callable(_worker_factory_or_cls):
                        try:
                            RayDockerWorker = _worker_factory_or_cls(num_workers=num_workers)
                        except TypeError:
                            RayDockerWorker = _worker_factory_or_cls()
                    else:
                        RayDockerWorker = _worker_factory_or_cls
                except Exception as e:
                    print(f"Failed to create RayDockerWorker from mapping for env '{self.env_name}': {e}")
                    RayDockerWorker = None
        else:
            RayDockerWorker = get_ray_docker_worker_cls(num_workers=num_workers)
        print("begin to create Ray docker workers")
        if RayDockerWorker is not None and hasattr(RayDockerWorker, "remote"):
            num_workers = self.config.training.get("num_workers", 32)
            self.num_workers = num_workers

            # Get GPU group ID for worker pool isolation
            import os
            cuda_visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
            if cuda_visible:
                gpu_ids = sorted([g.strip() for g in cuda_visible.split(",") if g.strip()])
                self.gpu_group_id = f"gpu_{'_'.join(gpu_ids)}"
            else:
                self.gpu_group_id = "gpu_default"

            print(f"GPU group ID: {self.gpu_group_id}")
            self.timer.checkpoint(f"Creating {num_workers} Ray docker workers for GPU group {self.gpu_group_id}")
            self.env_workers = [RayDockerWorker.remote(idx) for idx in range(num_workers)]
        else:
            self.gpu_group_id = "gpu_default"
            print(f"RayDockerWorker is not available or invalid for env '{self.env_name}'. Skipping env workers initialization.")
        

    def init_agents_and_envs(self, mode="train", step_idx=0):
        """
        在每个训练/验证 step 开始前调用，完成以下初始化：
          1. 根据 mode（train/validate）确定 sample_num 和 gen_batch_size
          2. 按 step_idx 确定当前 batch 使用哪些环境索引，实例化 env_batch
          3. 为每条 rollout 创建对应的 agent 组（agent_groups_list）
          4. 读取各 agent 的 enable_thinking / enable_multimodal 配置
        """
        self.multi_logger = get_multi_logger(experiment_name=self.experiment_name)
        self.timer.checkpoint("Starting init_agents_and_envs")
        self.mode = mode
        self.success_rollout_idx_list_dict = {}
        self.success_ave_turn_dict = {}
        
        # Initialize enable_thinking mapping for each agent
        self.agent_enable_thinking = {}
        # Initialize enable_multimodal mapping for each agent
        self.agent_enable_multimodal = {}
        for agent_name in self.turn_order:
            agent_config = self.agent_config_dict.get(agent_name, None)
            # Read enable_thinking from agent config, default to False
            enable_thinking = False
            if agent_config:
                # Read from train_llm_config (enable_thinking is same for train and val)
                train_llm_config = getattr(agent_config, 'train_llm_config', None)
                if train_llm_config:
                    enable_thinking = train_llm_config.get('enable_thinking', False)
                else:
                    # Fallback to old format
                    enable_thinking = getattr(agent_config, 'enable_thinking', False)
                    self.agent_enable_thinking[agent_name] = enable_thinking
                    # Read enable_multimodal from agent config, fallback to global setting
                    enable_multimodal = getattr(agent_config, 'enable_multimodal', self.enable_multimodal) if agent_config else self.enable_multimodal
                    self.agent_enable_multimodal[agent_name] = enable_multimodal
                    print(f"Agent '{agent_name}' enable_thinking: {enable_thinking}, enable_multimodal: {enable_multimodal}")
        
        if mode=="validate":
            self.sample_num=self.config.training.validate_sample_num
            self.gen_batch_size=1
            for agent_name in self.turn_order:
                self.success_rollout_idx_list_dict[agent_name]=[]
                self.success_ave_turn_dict[agent_name]=0
        else:
            self.sample_num=self.config.training.train_sample_num
            self.gen_batch_size=self.config.training.train_batch_size

        self.env_batch_class=ENV_BATCH_CLASS_MAPPING[self.env_name]
        env_indices=range(step_idx*self.gen_batch_size, (step_idx+1)*self.gen_batch_size)
        # Convert to list for safety
        env_indices_list = list(env_indices)
        self.envs_batch=self.env_batch_class(
            env_idx_list=range(self.gen_batch_size),
            rollout_idx_list=range(self.gen_batch_size*self.sample_num),
            env_indices=env_indices_list,
            samples=self.sample_num,
            max_turns=self.max_turns,
            config=self.config,
            mode=self.mode
        )
        self.envs=self.envs_batch.env_list
        self.gen_batch_size=len(self.envs)//self.sample_num
        self.env_idx_list=range(len(self.envs)//self.sample_num)
        self.rollout_idx_list=range(len(self.envs))
        self.env_rollout_mapping={}
        for env_idx in range(len(self.env_idx_list)):
            self.env_rollout_mapping[env_idx] = [_ for _ in range(env_idx*self.sample_num, (env_idx+1)*self.sample_num)]
        self.timer.checkpoint("Starting batched env initialization")
            
        self.agent_groups_list = []
        for rollout_idx in range(len(self.envs)):
            self.agent_groups_list_per_rollout = []
            for agent_idx, agent_name in enumerate(self.turn_order):
                agent_class = self.agent_class_list[agent_idx]

                agent_init_params = {'env_idx': rollout_idx, 'agent_sample_idx': rollout_idx, 'rollout_idx': rollout_idx}
                agent_init_params['benchmark'] = getattr(self.config.env, 'benchmark', 'AIME24') if hasattr(self.config, 'env') else 'AIME24'

                self.agent_groups_list_per_rollout.append(agent_class(**agent_init_params))
            self.agent_groups_list.append(self.agent_groups_list_per_rollout)
        
    
                   
            
    async def generate_single_rollout(self, rollout_idx):
        """
        生成单条 rollout 的完整轨迹（适用于独立 rollout 模式）。

        按 turn_order 依次（或并行）让各智能体与环境交互，直到 env.done 或达到 max_turns。
        每一轮流程：
          1. convert_prompt_to_dpr 将对话历史格式化为模型输入
          2. llm_async_generate 向 vLLM 服务发出异步请求，得到 response
          3. agent.step() 将 response 写入环境并执行动作
          4. agent.calculate_reward() 计算奖励，写回 output_dpr
          5. 将 DataProto 追加到 trajectory_per_task_dict

        Args:
            rollout_idx: 当前 rollout 的全局索引（用于定位 env 和 agent_group）

        Returns:
            dict[policy_name -> DataProto]: 按 policy 分组的完整轨迹，供 PPO 训练器使用
        """
        trajectory_per_task_dict = {}
        env_idx = rollout_idx// self.sample_num
        start_time = time.perf_counter()
        for policy_name in self.tokenizer_dict.keys():
            trajectory_per_task_dict[policy_name] = DataProto()

        reward=0.0
        env = self.envs[rollout_idx]
        agent_group = self.agent_groups_list[rollout_idx]
        
        for turn_idx in range(self.max_turns):
            self.multi_logger.log_async_event(
                self.mode, env_idx, rollout_idx, "turn_start",
                f"Starting turn {turn_idx + 1}",
                {"turn_idx": turn_idx + 1}
            )
            
            # Define common generation function
            async def generate_agent_response(agent_idx, agent_name):
                current_agent = agent_group[agent_idx]
                current_agent.update_from_env(turn_idx, env)

                # Check if agent should skip this turn
                if hasattr(current_agent, 'skip_current_turn') and current_agent.skip_current_turn:
                    print(f"[Engine] Skipping turn for agent {agent_name} at turn {turn_idx} (skip_current_turn=True)")
                    return None

                prompt = current_agent.current_prompt
                policy_name = self.agent_policy_mapping.get(agent_name)
                agent_enable_thinking = self.agent_enable_thinking.get(agent_name, False)
                agent_enable_multimodal = self.agent_enable_multimodal.get(agent_name, False)

                format_prompt = convert_prompt_to_dpr(
                    self.tokenizer_dict[policy_name],
                    self.processor_dict.get(policy_name),
                    prompt,
                    self.max_prompt_length,
                    multi_modal=agent_enable_multimodal,
                    enable_thinking=agent_enable_thinking
                )
                
                if format_prompt is None:
                    return None
                
                ppo_trainer_config = self.ppo_trainer_config_dict.get(policy_name, None)
                model_path = ppo_trainer_config.actor_rollout_ref.model.path
                # Match vLLM's model registration logic
                if "checkpoint" in str(model_path):
                    model_name = str(model_path)
                else:
                    model_name = "/".join(str(model_path).split("/")[-2:])
                
                output_dpr = None
                response = None
                
                try:
                    _addresses = self.server_address_dict.get(policy_name)
                    if isinstance(_addresses, (list, tuple)):
                        _address = random.choice(_addresses) if len(_addresses) > 0 else _addresses[0]
                    else:
                        _address = _addresses
                    
                    lora_id = None
                    # Only use LoRA if use_lora_for_generation is True (LoRA has been trained)
                    if self.lora_differ_mode and self.use_lora_for_generation and agent_name in self.agent_lora_mapping:
                        lora_id = self.agent_lora_mapping[agent_name]
                    
                    agent_config = self.agent_config_dict.get(agent_name, None)
                    agent_sample_num = getattr(agent_config, 'sample_num', 1) if agent_config else 1
                    
                    if _DEBUG_ENGINE:
                        mode_str = "PARALLEL" if self.parallel else "SEQUENTIAL"
                        lora_status = f"LoRA={lora_id}" if lora_id is not None else "base_model"
                        print(f"[Engine][{mode_str}_GEN] rollout_idx={rollout_idx} agent={agent_name} calling LLM ({lora_status}, multimodal={agent_enable_multimodal}, sample_num={agent_sample_num})")
                    
                    output_dpr, response = await llm_async_generate(
                        rollout_idx=rollout_idx,
                        turn_idx=turn_idx,
                        agent_idx=agent_idx,
                        prompt_dpr=format_prompt,
                        ppo_trainer_config=ppo_trainer_config,
                        address=_address,
                        model_name=model_name,
                        tokenizer=self.tokenizer_dict[policy_name],
                        enable_thinking=agent_enable_thinking,
                        application_id=str(uuid.uuid4()),
                        env_idx=rollout_idx // self.sample_num,
                        policy_name=policy_name,
                        timeout=self.generate_timeout,
                        mode=self.mode,
                        lora_id=lora_id,
                        agent_config=agent_config,
                        sample_num=agent_sample_num,
                    )
                except Exception as e:
                    self.multi_logger.log_env_agent_info(
                        self.mode, env_idx, rollout_idx, turn_idx + 1, agent_name,
                        f"Failed to generate response: {e}",
                        {"error": str(e), "traceback": traceback.format_exc()}
                    )
                    output_dpr = None
                    response = ""
                
                if response is None:
                    response = ""
                
                return {
                    'agent_idx': agent_idx,
                    'agent_name': agent_name,
                    'current_agent': current_agent,
                    'output_dpr': output_dpr,
                    'response': response,
                    'prompt': prompt,
                    'policy_name': policy_name
                }
            
            agent_outputs = []
            if self.parallel:
                if _DEBUG_ENGINE:
                    print(f"[Engine][PARALLEL_MODE] rollout_idx={rollout_idx} turn={turn_idx} - Parallel LLM requests for all agents")
                generation_tasks = [
                    generate_agent_response(agent_idx, agent_name)
                    for agent_idx, agent_name in enumerate(self.turn_order)
                ]
                agent_outputs = await asyncio.gather(*generation_tasks)
                agent_outputs = [out for out in agent_outputs if out is not None]
            else:
                if _DEBUG_ENGINE:
                    print(f"[Engine][SEQUENTIAL_MODE] rollout_idx={rollout_idx} turn={turn_idx} - Sequential agent execution")
                for agent_idx, agent_name in enumerate(self.turn_order):
                    output = await generate_agent_response(agent_idx, agent_name)
                    if output is not None:
                        agent_outputs.append(output)
            
            # Agent steps (same for both modes)
            for agent_output in agent_outputs:
                agent_idx = agent_output['agent_idx']
                agent_name = agent_output['agent_name']
                current_agent = agent_output['current_agent']
                response = agent_output['response']
                
                current_agent.update_from_model(response)

                # if self.mode == "validate":
                #     agent_prompt = agent_output['prompt']
                #     print(f"\n{'='*60}")
                #     print(f"[Rollout {rollout_idx}] Turn {turn_idx+1} | Agent: {agent_name}")
                #     print(f"[Prompt] {agent_prompt[-1] if isinstance(agent_prompt, list) else agent_prompt}")
                #     print(f"[Response] {response}")
                #     print(f"{'='*60}\n")

                try:
                    # Deterministic worker assignment based on rollout_idx
                    env_worker_id = rollout_idx % self.num_workers
                    env_worker = self.env_workers[env_worker_id]

                    # Store worker_id and GPU group in env_data for task folder path generation
                    if hasattr(self.envs[rollout_idx], 'state'):
                        self.envs[rollout_idx].state.assigned_worker_id = env_worker_id
                        self.envs[rollout_idx].state.gpu_group_id = self.gpu_group_id

                    await asyncio.wait_for(
                        current_agent.step(self.envs[rollout_idx], env_worker=env_worker),
                        timeout=self.step_timeout
                    )
                except asyncio.TimeoutError:
                    self.multi_logger.log_env_agent_info(
                        self.mode, env_idx, rollout_idx, turn_idx + 1, agent_name,
                        f"Environment step timed out after {self.step_timeout}s",
                        {"error": "timeout", "timeout_seconds": self.step_timeout}
                    )
                
                # Capture env state immediately after this agent's step
                env_state_snapshot = env.state.to_dict_compact(agent_name=agent_name) if hasattr(env.state, 'to_dict_compact') else None
                agent_output['env_state_snapshot'] = env_state_snapshot
            
            # After all agents have completed their step in this turn, calculate rewards
            for agent_output in agent_outputs:
                agent_idx = agent_output['agent_idx']
                agent_name = agent_output['agent_name']
                current_agent = agent_output['current_agent']
                output_dpr = agent_output['output_dpr']
                response = agent_output['response']
                prompt = agent_output['prompt']
                policy_name = agent_output['policy_name']
                
                # Calculate reward using agent's calculate_reward method
                if hasattr(current_agent, 'calculate_reward'):
                    current_agent.calculate_reward(env)
                
                # Now assign reward to output_dpr and add to trajectory
                if output_dpr is not None:
                    output_dpr.non_tensor_batch["reward"] = np.array([current_agent.agent_reward])
                    output_dpr.non_tensor_batch["agent_name"] = np.array([agent_name], dtype=object)
                    
                    # Record lora_ids only when LoRA is actually used for generation
                    if self.lora_differ_mode:
                        batch_size = output_dpr.batch.batch_size[0] if hasattr(output_dpr.batch, 'batch_size') else len(output_dpr.batch)
                        lora_ids = [self.agent_lora_mapping[agent_name]] * batch_size
                        output_dpr.non_tensor_batch["lora_ids"] = np.array(lora_ids, dtype=object)
                
                    if trajectory_per_task_dict[policy_name].batch is None:
                        # If empty, assign directly
                        trajectory_per_task_dict[policy_name] = output_dpr
                    else:
                        try:
                            trajectory_per_task_dict[policy_name] = DataProto.concat([
                                trajectory_per_task_dict[policy_name],
                                output_dpr
                            ])
                        except Exception as e:
                            if _DEBUG_ENGINE:
                                print(f"The length of concatenated trajectory_per_task_dict[policy_name]: {len(trajectory_per_task_dict[policy_name])}")
                
                # Use captured state snapshot for this specific agent
                env_state_compact = agent_output.get('env_state_snapshot') or (env.state.to_dict_compact(agent_name=agent_name) if hasattr(env.state, 'to_dict_compact') else env.state)

                # Include image data in logging if multimodal is enabled
                agent_enable_multimodal = self.agent_enable_multimodal.get(agent_name, False)
                current_agent = agent_group[agent_idx]
                image_info = None
                self.multi_logger.log_env_agent_info(
                        self.mode, env_idx, rollout_idx, turn_idx + 1, agent_name,
                        "Trajectory information updated",
                        {
                            "agent_prompt": {"text": prompt, "image": image_info},
                            "agent_response": response,
                            "env_state": env_state_compact,
                        }
                    )
        
            finish=False
            if env.done:
                finish=True
            if finish:
                agent_rewards={agent_name: agent.agent_reward for agent_name, agent in zip(self.turn_order, agent_group)}

                self.multi_logger.log_rollout_summary(
                    self.mode, env_idx, rollout_idx, agent_rewards,
                    "success",
                    extra_data={
                        "turn_idx": turn_idx,
                        "message": f"Rollout {rollout_idx} completed successfully"
                    }
                )
                break
        agent_rewards={agent_name: agent.agent_reward for agent_name, agent in zip(self.turn_order, agent_group)}
        self.multi_logger.log_rollout_summary(
                self.mode, env_idx, rollout_idx, agent_rewards,
                "rollout_complete",
                extra_data={
                    "turn_idx": turn_idx if 'turn_idx' in locals() else self.config.env.max_turns,
                    "message": f"Rollout {rollout_idx} completed"
                }
            )

        if self.mode=="validate":
            for i,agent_name in enumerate(self.turn_order):
                current_agent=self.agent_groups_list[rollout_idx][i]
                if env.success:
                    self.success_rollout_idx_list_dict[agent_name].append(rollout_idx)
                    self.success_ave_turn_dict[agent_name] += turn_idx + 1
        
       
        #trajectory_per_task_dict = self._assign_consistent_uids(trajectory_per_task_dict)
        
        # record latency for this rollout
        try:
            
            latency_s = time.perf_counter() - start_time
            self.rollout_latency_dict[rollout_idx] = {"latency_s": latency_s, "reward": reward}
            self.multi_logger.log_async_event(
                self.mode, env_idx, rollout_idx, "rollout_latency",
                f"Rollout {rollout_idx} latency: {latency_s:.3f}s",
                {"latency_s": float(latency_s)}
            )
        except Exception:
            pass

        return trajectory_per_task_dict
            

        
    async def generate_env_idx_rollout(self, env_idx, if_greedy=True):
        """
        对同一个环境的多条 rollout 执行"树形展开"策略。

        同一 env 对应 sample_num 条并行 rollout，每轮结束后通过贪心选择
        （if_greedy=True 时取奖励最高的分支）将所有 rollout 的状态同步为最优分支的深拷贝，
        再继续下一轮。这相当于在搜索树中沿最优路径剪枝（Best-of-N tree search）。

        与 generate_single_rollout 的区别：
          - 本方法每轮做 Best-of-N 选择并深拷贝同步状态（树形搜索）
          - generate_single_rollout 各 rollout 完全独立，互不影响

        Args:
            env_idx:    当前环境的索引（对应 env_rollout_mapping 中的 key）
            if_greedy:  True 选奖励最高的分支，False 直接取第一条

        Returns:
            dict[policy_name -> DataProto]: 按 policy 分组的完整轨迹，供 PPO 训练器使用
        """
        trajectory_per_task_dict = {}
        rollout_idx_list=self.env_rollout_mapping[env_idx]
        for policy_name in self.tokenizer_dict.keys():
            trajectory_per_task_dict[policy_name] = DataProto()

        envs_list = [self.envs[rollout_idx] for rollout_idx in rollout_idx_list]
        agent_groups = [self.agent_groups_list[rollout_idx] for rollout_idx in rollout_idx_list]
        
        for turn_idx in range(self.max_turns):
            async def async_generate_response(idx, agent_idx, agent_name):
                rollout_idx = rollout_idx_list[idx]
                env = envs_list[idx]
                current_agent = agent_groups[idx][agent_idx]
                current_agent.update_from_env(turn_idx, env)

                # Check if agent should skip this turn
                if hasattr(current_agent, 'skip_current_turn') and current_agent.skip_current_turn:
                    print(f"[Engine] Skipping turn for agent {agent_name} at turn {turn_idx} in rollout {rollout_idx} (skip_current_turn=True)")
                    return None

                prompt = current_agent.current_prompt
                policy_name = self.agent_policy_mapping.get(agent_name)
                # Get enable_thinking for this specific agent
                agent_enable_thinking = self.agent_enable_thinking.get(agent_name, False)
                agent_enable_multimodal = self.agent_enable_multimodal.get(agent_name, False)

                format_prompt = convert_prompt_to_dpr(
                    self.tokenizer_dict[policy_name],
                    self.processor_dict.get(policy_name),
                    prompt,
                    self.max_prompt_length,
                    multi_modal=agent_enable_multimodal,
                    enable_thinking=agent_enable_thinking
                )
                ppo_trainer_config = self.ppo_trainer_config_dict.get(policy_name, None)
                model_path = ppo_trainer_config.actor_rollout_ref.model.path
                # Match vLLM's model registration logic:
                # If path contains "checkpoint", use full path; otherwise use last 2 segments
                if "checkpoint" in str(model_path):
                    server_name = str(model_path)
                else:
                    server_name = "/".join(str(model_path).split("/")[-2:])
                if _DEBUG_ENGINE:
                    print(f"[Engine][MODEL_NAME] env_idx={env_idx} rollout_idx={rollout_idx} turn={turn_idx} agent={agent_name} model_path={model_path} server_name={server_name}")
                
                output_dpr = None
                response = None
                try:
                    _addresses = self.server_address_dict.get(policy_name)
                    if isinstance(_addresses, (list, tuple)):
                        _address = random.choice(_addresses) if len(_addresses) > 0 else None
                    else:
                        _address = _addresses
                    if _address is None:
                        raise ValueError(f"No server address configured for policy '{policy_name}'")
                    
                    lora_id = None
                    # Only use LoRA if use_lora_for_generation is True (LoRA has been trained)
                    if self.lora_differ_mode and self.use_lora_for_generation and agent_name in self.agent_lora_mapping:
                        lora_id = self.agent_lora_mapping[agent_name]
                   
                    # Get agent config for temperature settings
                    agent_config = self.agent_config_dict.get(agent_name, None)
                    
                    # Check if this agent supports sampling (has sample_num attribute)
                    agent_sample_num = getattr(agent_config, 'sample_num', 1) if agent_config else 1
                   
                    if _DEBUG_ENGINE:
                        lora_status = f"LoRA={lora_id}" if lora_id is not None else "base_model"
                        print(f"[Engine][DEBUG] About to call llm_async_generate in async_generate_response for rollout_idx={rollout_idx}, agent={agent_name}, turn_idx={turn_idx} ({lora_status}, multimodal={agent_enable_multimodal}, sample_num={agent_sample_num})")
                        print(f"[Engine][AWAIT_START] Calling llm_async_generate at {time.time()}")
                    output_dpr, response = await llm_async_generate(
                        rollout_idx=rollout_idx,
                        turn_idx=turn_idx,
                        agent_idx=agent_idx,
                        prompt_dpr=format_prompt,
                        ppo_trainer_config=ppo_trainer_config,
                        address=_address,
                        model_name=server_name,
                        tokenizer=self.tokenizer_dict[policy_name],
                        enable_thinking=agent_enable_thinking,
                        application_id=str(uuid.uuid4()),
                        env_idx=env_idx,
                        policy_name=policy_name,
                        timeout=self.generate_timeout,
                        mode=self.mode,
                        lora_id=lora_id,
                        agent_config=agent_config,
                        sample_num=agent_sample_num,
                    )
                    # logger.warning(f"llm_async_generate returned for rollout_idx={rollout_idx}, agent={agent_name} at turn_idx={turn_idx} with response: {response}")
                 
                except Exception as e:
                    if _DEBUG_ENGINE:
                        print(f"[Engine][ERROR] Exception in llm_async_generate for rollout_idx={rollout_idx}, agent={agent_name}: {e}")
                    output_dpr = None
                    response = None
                    # log error to help diagnose empty responses
                    try:
                        self.multi_logger.log_env_agent_info(
                            self.mode, env_idx, rollout_idx, turn_idx + 1, agent_name,
                            f"Failed to generate response: {e}",
                            {"error": str(e), "traceback": traceback.format_exc()}
                        )
                    except Exception:
                        pass
                
                return {
                    'idx': idx,
                    'agent_idx': agent_idx,
                    'agent_name': agent_name,
                    'rollout_idx': rollout_idx,
                    'output_dpr': output_dpr,
                    'response': response,
                    'prompt': prompt,
                    'policy_name': policy_name,
                    'env_state_snapshot': None,
                }
            
              
          
            async def generate_with_timeout(idx, agent_idx, agent_name):
                try:
                    result = await asyncio.wait_for(
                        async_generate_response(idx, agent_idx, agent_name),
                        timeout=self.generate_timeout
                    )
                    return result
                except asyncio.TimeoutError:
                    rollout_idx = rollout_idx_list[idx]
                    policy_name = self.agent_policy_mapping.get(agent_name)
                    try:
                        current_agent = agent_groups[idx][agent_idx]
                        current_agent.update_from_env(turn_idx, envs_list[idx])
                        prompt = current_agent.current_prompt
                    except Exception:
                        prompt = None
                    
                    if _DEBUG_ENGINE:
                        print(f"[TIMEOUT] Generate response timeout for rollout {rollout_idx} agent {agent_name}")
                    return {
                        'idx': idx,
                        'agent_idx': agent_idx,
                        'agent_name': agent_name,
                        'rollout_idx': rollout_idx,
                        'output_dpr': None,
                        'response': None,
                        'prompt': prompt,
                        'policy_name': policy_name,
                        'env_state_snapshot': None,
                    }
                except Exception as e:
                    rollout_idx = rollout_idx_list[idx]
                    policy_name = self.agent_policy_mapping.get(agent_name)
                    try:
                        current_agent = agent_groups[idx][agent_idx]
                        current_agent.update_from_env(turn_idx, envs_list[idx])
                        prompt = current_agent.current_prompt
                    except Exception:
                        prompt = None
                    
                    if _DEBUG_ENGINE:
                        print(f"[ERROR] Generate response failed for rollout {rollout_idx} agent {agent_name}: {e}")
                    return {
                        'idx': idx,
                        'agent_idx': agent_idx,
                        'agent_name': agent_name,
                        'rollout_idx': rollout_idx,
                        'output_dpr': None,
                        'response': None,
                        'prompt': prompt,
                        'policy_name': policy_name,
                        'env_state_snapshot': None,
                    }
            
            if self.parallel:
               
           
                all_tasks = []
                for agent_idx, agent_name in enumerate(self.turn_order):
                    for idx in range(len(rollout_idx_list)):
                        all_tasks.append(generate_with_timeout(idx, agent_idx, agent_name))
                
                # Execute all tasks concurrently and gather results
                all_results_flat = await asyncio.gather(*all_tasks, return_exceptions=False)
                all_agents_results = []  # (agent_idx, agent_name, 所有平行sample的结果)
                result_idx = 0
                for agent_idx, agent_name in enumerate(self.turn_order):
                    response_results = all_results_flat[result_idx:result_idx + len(rollout_idx_list)]
                    result_idx += len(rollout_idx_list)
                    all_agents_results.append((agent_idx, agent_name, response_results))
            else:
                # Sequential mode: agents run sequentially, but each agent's rollouts run in parallel

                
                all_agents_results = []
                for agent_idx, agent_name in enumerate(self.turn_order):
                    tasks = [generate_with_timeout(idx, agent_idx, agent_name) for idx in range(len(rollout_idx_list))]
                    response_results = await asyncio.gather(*tasks, return_exceptions=False)
                    all_agents_results.append((agent_idx, agent_name, response_results))
            
            # Process results for all agents (same logic for both parallel and sequential modes)
            for agent_idx, agent_name, response_results in all_agents_results:
                for idx in range(len(rollout_idx_list)):  # 遍历当前 agent 的所有平行 sample 结果
                    result = response_results[idx]

                    # Skip if agent skipped this turn (result is None)
                    if result is None:
                        continue

                    rollout_idx = result['rollout_idx']
                    response = result['response']

                    current_agent = agent_groups[idx][agent_idx]
                    if response is None:
                        response = ""
                    current_agent.update_from_model(response)
                    env_worker_id = rollout_idx % self.num_workers
                    env_worker = self.env_workers[env_worker_id]
                    if hasattr(self.envs[rollout_idx_list[idx]], 'state'):
                        self.envs[rollout_idx_list[idx]].state.assigned_worker_id = env_worker_id
                        self.envs[rollout_idx_list[idx]].state.gpu_group_id = self.gpu_group_id

                    try:
                        await asyncio.wait_for(
                            current_agent.step(self.envs[rollout_idx_list[idx]], env_worker=env_worker),
                            timeout=self.step_timeout
                        )
                    except asyncio.TimeoutError:
                        pass

                    # Capture env state immediately after this agent's step
                    env_state_snapshot = envs_list[idx].state.to_dict_compact(agent_name=agent_name) if hasattr(envs_list[idx].state, 'to_dict_compact') else None
                    response_results[idx]['env_state_snapshot'] = env_state_snapshot
            
            # After all agents have completed their step in this turn, calculate rewards
            for agent_idx, agent_name, response_results in all_agents_results:
                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    # Skip if agent skipped this turn
                    if result is None:
                        continue
                    current_agent = agent_groups[idx][agent_idx]
                    env = envs_list[idx]
                    current_agent.calculate_reward(env)
                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    # Skip if agent skipped this turn
                    if result is None:
                        continue
                    rollout_idx = result['rollout_idx']
                    output_dpr = result['output_dpr']
                    response = result['response']
                    prompt = result['prompt']
                    policy_name = result['policy_name']

                    current_agent = agent_groups[idx][agent_idx]
                    env = envs_list[idx]
                    if output_dpr is not None:
                        output_dpr.non_tensor_batch["reward"] = np.array([current_agent.agent_reward])
                        output_dpr.non_tensor_batch["agent_name"] = np.array([agent_name], dtype=object)
                        
                        # Record lora_ids only when LoRA is actually used for generation
                        if self.lora_differ_mode:
                            batch_size = output_dpr.batch.batch_size[0] if hasattr(output_dpr.batch, 'batch_size') else len(output_dpr.batch)
                            lora_ids = [self.agent_lora_mapping[agent_name]] * batch_size
                            output_dpr.non_tensor_batch["lora_ids"] = np.array(lora_ids, dtype=object)
                        
                        if trajectory_per_task_dict[policy_name].batch is None:
                            trajectory_per_task_dict[policy_name] = output_dpr
                        else:
                            trajectory_per_task_dict[policy_name] = DataProto.concat([
                                trajectory_per_task_dict[policy_name], 
                                output_dpr
                            ])
                
                # BUG: 树形剪枝在 for agent_idx... 循环内部逐 agent 执行，导致多 agent 场景下
                # 只有 turn_order 中第一个 agent 的奖励真正决定分支选择，后续 agent 的奖励完全失效。
                #
                # 原因链：
                #   1. agent 0 执行下方 argmax，选出最优分支 best_i
                #   2. envs_list / agent_groups 被覆盖为 best_i 对应对象的 N 份深拷贝（全部相同）
                #   3. agent 1 执行同样的逻辑时，agent_groups[idx][agent_idx] 对所有 idx 均是同一
                #      agent_reward 值（来自 agent 0 所选分支），rollout_score_idx 全为常数
                #   4. argmax([X, X, X, ...]) 恒返回 0，selected_env = envs_list[0]，
                #      与 agent 0 剪枝后的状态完全相同，agent 1 的 argmax 形同虚设
                #
                # 正确做法应在所有 agent 完成当轮 step 后，基于联合奖励（如求和/加权）
                # 在循环外部一次性选出最优分支。
                rollout_score_idx = []
                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    # Skip if agent skipped this turn
                    if result is None:
                        rollout_score_idx.append(0)
                        continue
                    current_agent = agent_groups[idx][agent_idx]
                    agent_reward = current_agent.agent_reward if current_agent.agent_reward is not None else 0
                    rollout_score_idx.append(agent_reward)

                try:
                    if if_greedy:
                        best_i = int(np.argmax(np.asarray(rollout_score_idx)))
                    else:
                        best_i = 0
                except Exception:
                    best_i = 0

                selected_env = envs_list[best_i]
                selected_agent_group = agent_groups[best_i]

                task_done = selected_env.done

                # 将所有 rollout 的环境和 agent 状态同步为最优分支的深拷贝，
                # 保证下一轮所有 rollout 从同一最佳起点继续展开（树形剪枝）
                envs_list = [copy.deepcopy(selected_env) for _ in envs_list]
                agent_groups = [copy.deepcopy(selected_agent_group) for _ in agent_groups]
                
                if task_done:
                    break
            
            if task_done:
                break
        
        return trajectory_per_task_dict


    async def generate_multiple_rollouts_concurrent(self, env_idx_list, rollout_mode="tree"):
        """
        并发执行一个 batch 内所有环境的 rollout，是训练/验证的顶层调度入口。

        根据 rollout_mode 选择底层策略：
          - "tree"（训练默认）：每个 env_idx 调用 generate_env_idx_rollout，
            在同一环境的多条 rollout 间做树形 Best-of-N 搜索
          - 其他（验证或显式指定）：每条 rollout 独立调用 generate_single_rollout

        所有任务以 asyncio.Task 形式并发提交，通过 asyncio.as_completed 流式聚合结果，
        失败的 task 会记录错误日志并跳过（不中断其余 rollout）。

        Args:
            env_idx_list:  本次 batch 涉及的环境索引列表
            rollout_mode:  "tree" 使用树形搜索，其他值退化为独立 rollout

        Returns:
            dict[policy_name -> DataProto]: 聚合后的全 batch 轨迹，供 PPO 训练器消费
        """
        rollout_indices = []
        for env_idx in env_idx_list:
            rollout_indices.extend(self.env_rollout_mapping[env_idx])
        concurrent_timer = create_timer("ConcurrentRollouts")
        concurrent_timer.start(f"Starting concurrent rollouts for {len(rollout_indices)} rollouts")
        
        concurrent_timer.checkpoint("Creating async tasks")
        
        if rollout_mode == "tree" and self.mode != "validate":
            tasks = [
                asyncio.create_task(
                    self.generate_env_idx_rollout(env_idx, if_greedy=getattr(self.config, 'if_greedy', True)), 
                    name=f"env_{env_idx}_rollouts"
                )
                for env_idx in env_idx_list
            ]
        else:
            tasks = [
            asyncio.create_task(
            self.generate_single_rollout(rollout_idx), 
                name=f"env_{rollout_idx}_rollouts"
            )
            for rollout_idx in range(self.gen_batch_size*self.sample_num)
        ]
        
        
        concurrent_timer.checkpoint(f"Created {len(tasks)} async tasks")
        
        aggregated_results = {}
        for policy_name in self.tokenizer_dict.keys():
            aggregated_results[policy_name] = DataProto()
        
        completed_count = 0
        failed_count = 0
  
        task_pbar = tqdm(total=len(tasks), desc="Rollouts", position=1, leave=False)
        
        try:
            concurrent_timer.checkpoint("Starting task execution")
            for completed_task in asyncio.as_completed(tasks):
                try:
                    
                    rollout_result = await completed_task
        
                    for policy_name, policy_data in rollout_result.items():
                        # print(policy_data)
                        if policy_data.batch is not None:  
                            if aggregated_results[policy_name].batch is None:
                                aggregated_results[policy_name] = policy_data
                            else:
                                aggregated_results[policy_name] = DataProto.concat([
                                    aggregated_results[policy_name], 
                                    policy_data
                                ])
                            #print(f"The length of concatenated aggregated_results[policy_name]: {len(aggregated_results[policy_name])}")
                    
                    completed_count += 1
                    
                    task_pbar.update(1)
                    task_pbar.set_description(f"Rollouts ({completed_count}/{len(tasks)})")
                except Exception as e:
                    print(f"[ERROR] A rollout task failed with error: {e}")
                    failed_count += 1
                    task_pbar.update(1)
                    task_pbar.set_description(f"Rollouts ({completed_count}/{len(tasks)}, {failed_count} failed)")
                    
                    self.multi_logger.log_async_event(
                        self.mode, -1, -1, "task_error",
                        f"Task failed with error: {e}",
                        {
                            "failed_count": failed_count,
                            "error": str(e),
                            "error_type": type(e).__name__,
                            "traceback": traceback.format_exc()
                        }
                    )
                    
                    continue
                    
        except Exception as e:
            # Log Ray status when encountering errors
            self.multi_logger.log_ray_status(mode=self.mode, context="during_error")
            
            self.multi_logger.log_async_event(
                self.mode, -1, -1, "concurrent_batch_error",
                f"Concurrent execution encountered error: {e}",
                {"error": str(e), "traceback": traceback.format_exc()}
            )
            for task in tasks:
                if not task.done():
                    task_name = task.get_name()
                    self.multi_logger.log_async_event(
                        self.mode, -1, -1, "task_cancel",
                        f"Cancelling task {task_name}"
                    )
                    task.cancel()
            raise

        task_pbar.close()
        
        concurrent_timer.checkpoint("All tasks completed")
        if self.mode=="validate":
            for agent_name in self.turn_order:
                success_rate = len(self.success_rollout_idx_list_dict.get(agent_name, [])) / len(tasks)
                self.multi_logger.log_rollout_summary(
                    self.mode, -1, -1, 
                    {agent_name: success_rate}, 
                    "validate_finished",
                    extra_data={"success_rate": success_rate}
                )
            
        self.multi_logger.log_async_event(
            self.mode, -1, -1, "concurrent_batch_complete",
            "Concurrent execution completed",
            {
                "successfully_processed": completed_count,
                "total_env_groups": len(tasks),
                "total_rollouts": len(rollout_indices),
                "failed": failed_count,
                "success_rate": f"{completed_count}/{len(tasks)}",
                "aggregated_policies": list(aggregated_results.keys()),
            }
        )
        
        # Log Ray status after concurrent execution
        self.multi_logger.log_ray_status(mode=self.mode, context="after_concurrent_batch")
        
        import sys
        sys.stdout.flush()
        concurrent_timer.end("Concurrent rollouts completed successfully")

        sys.stdout.flush()
        return aggregated_results



