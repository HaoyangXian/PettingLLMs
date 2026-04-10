"""
Filtered execution engine: only collects trajectories from specified agents for training.

Usage: set workflow_type=filtered in config or command line, and specify
multi_agent_interaction.train_agents=[agent_name_1, agent_name_2] to control
which agents' trajectories are included in the training batch.
"""

from pettingllms.trainer.multi_agents_execution_engine import MultiAgentsExecutionEngine
from verl import DataProto


class MultiAgentsExecutionEngineFiltered(MultiAgentsExecutionEngine):
    """
    Subclass of MultiAgentsExecutionEngine that filters which agents' trajectories
    are collected for PPO training. Agents not in train_agents still run normally
    (their actions affect the environment and other agents' rewards), but their
    output_dpr is not added to the training batch.

    Config:
        multi_agent_interaction.train_agents: list of agent names to train.
            If not set or null, all agents are trained (same as base class).
    """

    def _load_config_parameters(self):
        super()._load_config_parameters()
        _train_agents = getattr(self.config.multi_agent_interaction, 'train_agents', None)
        self.train_agents = set(_train_agents) if _train_agents is not None else None

    def _should_collect(self, agent_name: str) -> bool:
        """Return True if this agent's trajectory should be added to the training batch."""
        if self.train_agents is None:
            return True
        return agent_name in self.train_agents

    def _append_to_trajectory(self, trajectory_per_task_dict, policy_name, agent_name, output_dpr):
        """Append output_dpr to trajectory dict, skipping filtered-out agents."""
        if not self._should_collect(agent_name):
            print(f"Skipping trajectory collection for agent '{agent_name}' as it's not in train_agents.")
            return
        if trajectory_per_task_dict[policy_name].batch is None:
            trajectory_per_task_dict[policy_name] = output_dpr
        else:
            trajectory_per_task_dict[policy_name] = DataProto.concat([
                trajectory_per_task_dict[policy_name],
                output_dpr
            ])

    # ------------------------------------------------------------------ #
    # Override generate_single_rollout                                     #
    # ------------------------------------------------------------------ #
    async def generate_single_rollout(self, rollout_idx):
        import copy, time, traceback, numpy as np
        from pettingllms.trainer.multi_agents_execution_engine import (
            convert_prompt_to_dpr, llm_async_generate, _DEBUG_ENGINE,
        )
        import asyncio, uuid, random

        trajectory_per_task_dict = {}
        env_idx = rollout_idx // self.sample_num
        start_time = time.perf_counter()
        for policy_name in self.tokenizer_dict.keys():
            trajectory_per_task_dict[policy_name] = DataProto()

        env = self.envs[rollout_idx]
        agent_group = self.agent_groups_list[rollout_idx]

        for turn_idx in range(self.max_turns):
            agent_outputs = []
            for agent_idx, agent_name in enumerate(self.turn_order):
                current_agent = agent_group[agent_idx]
                current_agent.update_from_env(turn_idx, env)
                if hasattr(current_agent, 'skip_current_turn') and current_agent.skip_current_turn:
                    continue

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
                    enable_thinking=agent_enable_thinking,
                )
                ppo_trainer_config = self.ppo_trainer_config_dict.get(policy_name, None)
                model_path = ppo_trainer_config.actor_rollout_ref.model.path
                if "checkpoint" in str(model_path):
                    model_name = str(model_path)
                else:
                    model_name = "/".join(str(model_path).split("/")[-2:])

                lora_id = None
                if self.lora_differ_mode and self.use_lora_for_generation and agent_name in self.agent_lora_mapping:
                    lora_id = self.agent_lora_mapping[agent_name]

                agent_config = self.agent_config_dict.get(agent_name, None)
                agent_sample_num = getattr(agent_config, 'sample_num', 1) if agent_config else 1

                _addresses = self.server_address_dict.get(policy_name)
                _address = random.choice(_addresses) if isinstance(_addresses, (list, tuple)) and _addresses else _addresses

                try:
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
                        env_idx=env_idx,
                        policy_name=policy_name,
                        timeout=self.generate_timeout,
                        mode=self.mode,
                        lora_id=lora_id,
                        agent_config=agent_config,
                        sample_num=agent_sample_num,
                    )
                except Exception:
                    output_dpr, response = None, None

                if response is None:
                    response = ""
                current_agent.update_from_model(response)

                env_worker_id = rollout_idx % self.num_workers
                env_worker = self.env_workers[env_worker_id] if self.env_workers else None
                try:
                    await asyncio.wait_for(
                        current_agent.step(env, env_worker=env_worker),
                        timeout=self.step_timeout,
                    )
                except asyncio.TimeoutError:
                    pass

                agent_outputs.append({
                    'agent_idx': agent_idx,
                    'agent_name': agent_name,
                    'current_agent': current_agent,
                    'output_dpr': output_dpr,
                    'response': response,
                    'prompt': prompt,
                    'policy_name': policy_name,
                })

            for agent_output in agent_outputs:
                current_agent = agent_output['current_agent']
                agent_name = agent_output['agent_name']
                output_dpr = agent_output['output_dpr']
                policy_name = agent_output['policy_name']

                if hasattr(current_agent, 'calculate_reward'):
                    current_agent.calculate_reward(env)

                if output_dpr is not None:
                    output_dpr.non_tensor_batch["reward"] = np.array([current_agent.agent_reward])
                    output_dpr.non_tensor_batch["agent_name"] = np.array([agent_name], dtype=object)
                    if self.lora_differ_mode:
                        batch_size = output_dpr.batch.batch_size[0]
                        lora_ids = [self.agent_lora_mapping[agent_name]] * batch_size
                        output_dpr.non_tensor_batch["lora_ids"] = np.array(lora_ids, dtype=object)

                    # ← 过滤点
                    self._append_to_trajectory(trajectory_per_task_dict, policy_name, agent_name, output_dpr)

            if env.done:
                break

        if self.mode == "validate":
            for i, agent_name in enumerate(self.turn_order):
                current_agent = self.agent_groups_list[rollout_idx][i]
                if env.success:
                    self.success_rollout_idx_list_dict[agent_name].append(rollout_idx)
                    self.success_ave_turn_dict[agent_name] += 1

        return trajectory_per_task_dict

    # ------------------------------------------------------------------ #
    # Override generate_env_idx_rollout                                    #
    # ------------------------------------------------------------------ #
    async def generate_env_idx_rollout(self, env_idx, if_greedy=True):
        import copy, numpy as np, asyncio, uuid, random
        from pettingllms.trainer.multi_agents_execution_engine import (
            convert_prompt_to_dpr, llm_async_generate,
        )

        trajectory_per_task_dict = {}
        rollout_idx_list = self.env_rollout_mapping[env_idx]
        for policy_name in self.tokenizer_dict.keys():
            trajectory_per_task_dict[policy_name] = DataProto()

        envs_list = [self.envs[r] for r in rollout_idx_list]
        agent_groups = [self.agent_groups_list[r] for r in rollout_idx_list]

        for turn_idx in range(self.max_turns):
            async def async_generate_response(idx, agent_idx, agent_name):
                rollout_idx = rollout_idx_list[idx]
                env = envs_list[idx]
                current_agent = agent_groups[idx][agent_idx]
                current_agent.update_from_env(turn_idx, env)
                if hasattr(current_agent, 'skip_current_turn') and current_agent.skip_current_turn:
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
                    enable_thinking=agent_enable_thinking,
                )
                ppo_trainer_config = self.ppo_trainer_config_dict.get(policy_name, None)
                model_path = ppo_trainer_config.actor_rollout_ref.model.path
                server_name = str(model_path) if "checkpoint" in str(model_path) else "/".join(str(model_path).split("/")[-2:])

                lora_id = None
                if self.lora_differ_mode and self.use_lora_for_generation and agent_name in self.agent_lora_mapping:
                    lora_id = self.agent_lora_mapping[agent_name]

                agent_config = self.agent_config_dict.get(agent_name, None)
                agent_sample_num = getattr(agent_config, 'sample_num', 1) if agent_config else 1
                _addresses = self.server_address_dict.get(policy_name)
                _address = random.choice(_addresses) if isinstance(_addresses, (list, tuple)) and _addresses else _addresses

                try:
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
                except Exception:
                    output_dpr, response = None, None

                return {
                    'idx': idx,
                    'agent_idx': agent_idx,
                    'agent_name': agent_name,
                    'rollout_idx': rollout_idx,
                    'output_dpr': output_dpr,
                    'response': response,
                    'prompt': prompt,
                    'policy_name': policy_name,
                }

            # Parallel or sequential generation
            if self.parallel:
                all_tasks = [
                    async_generate_response(idx, agent_idx, agent_name)
                    for agent_idx, agent_name in enumerate(self.turn_order)
                    for idx in range(len(rollout_idx_list))
                ]
                flat = await asyncio.gather(*all_tasks, return_exceptions=False)
                all_agents_results = []
                i = 0
                for agent_idx, agent_name in enumerate(self.turn_order):
                    all_agents_results.append((agent_idx, agent_name, flat[i:i + len(rollout_idx_list)]))
                    i += len(rollout_idx_list)
            else:
                all_agents_results = []
                for agent_idx, agent_name in enumerate(self.turn_order):
                    tasks = [async_generate_response(idx, agent_idx, agent_name) for idx in range(len(rollout_idx_list))]
                    results = await asyncio.gather(*tasks, return_exceptions=False)
                    all_agents_results.append((agent_idx, agent_name, results))

            # step() for all agents
            for agent_idx, agent_name, response_results in all_agents_results:
                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    if result is None:
                        continue
                    current_agent = agent_groups[idx][agent_idx]
                    response = result['response'] or ""
                    current_agent.update_from_model(response)
                    env_worker_id = rollout_idx_list[idx] % self.num_workers
                    env_worker = self.env_workers[env_worker_id] if self.env_workers else None
                    try:
                        await asyncio.wait_for(
                            current_agent.step(envs_list[idx], env_worker=env_worker),
                            timeout=self.step_timeout,
                        )
                    except asyncio.TimeoutError:
                        pass

            # calculate_reward + collect trajectory + tree pruning
            for agent_idx, agent_name, response_results in all_agents_results:
                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    if result is None:
                        continue
                    current_agent = agent_groups[idx][agent_idx]
                    current_agent.calculate_reward(envs_list[idx])

                for idx in range(len(rollout_idx_list)):
                    result = response_results[idx]
                    if result is None:
                        continue
                    output_dpr = result['output_dpr']
                    policy_name = result['policy_name']
                    current_agent = agent_groups[idx][agent_idx]

                    if output_dpr is not None:
                        output_dpr.non_tensor_batch["reward"] = np.array([current_agent.agent_reward])
                        output_dpr.non_tensor_batch["agent_name"] = np.array([agent_name], dtype=object)
                        if self.lora_differ_mode:
                            batch_size = output_dpr.batch.batch_size[0]
                            lora_ids = [self.agent_lora_mapping[agent_name]] * batch_size
                            output_dpr.non_tensor_batch["lora_ids"] = np.array(lora_ids, dtype=object)

                        # ← 过滤点
                        self._append_to_trajectory(trajectory_per_task_dict, policy_name, agent_name, output_dpr)

                # tree pruning (Best-of-N)
                rollout_score_idx = [
                    (agent_groups[idx][agent_idx].agent_reward or 0) if response_results[idx] is not None else 0
                    for idx in range(len(rollout_idx_list))
                ]
                best_i = int(np.argmax(np.asarray(rollout_score_idx))) if if_greedy else 0
                selected_env = envs_list[best_i]
                selected_agent_group = agent_groups[best_i]
                task_done = selected_env.done
                envs_list = [copy.deepcopy(selected_env) for _ in envs_list]
                agent_groups = [copy.deepcopy(selected_agent_group) for _ in agent_groups]
                if task_done:
                    break

        return trajectory_per_task_dict
