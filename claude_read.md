# PettingLLMs 代码库分析

## 项目概述

**PettingLLMs** 是一个基于强化学习的多智能体 LLM 协作训练框架，核心算法为 **AT-GRPO**（Agent- and Turn-wise Group Relative Policy Optimization），实现了精细化的 credit assignment，用于训练多智能体协作系统。

**核心特性：**
- AT-GRPO 算法，支持逐回合和逐智能体奖励分配
- 四级智能体专业化模式（L0/L1/L2/L3）
- 多任务环境支持（数学、代码、规划、搜索等）
- 多模态支持（Qwen2.5VL 视觉+语言）
- 与主流 Agent 框架集成（AutoGen、LangGraph、LlamaIndex）
- 基于 Ray + vLLM 的分布式训练

---

## 文件结构

```
PettingLLMs/
├── pettingllms/                     # 主源代码
│   ├── trainer/                     # 训练核心
│   │   ├── train.py                 # 入口点 (Hydra配置)
│   │   ├── multi_agents_ppo_trainer.py   # 主训练器 (1210行)
│   │   ├── core_algo.py             # AT-GRPO奖励算法
│   │   ├── multi_agents_execution_engine.py  # 执行引擎 (970行)
│   │   ├── multi_agents_execution_engine_graph.py  # 图执行引擎 (562行)
│   │   ├── multi_agents_execution_engine_autoevol.py  # 进化执行引擎
│   │   ├── multiagentssys_register.py   # 环境/智能体注册表
│   │   ├── multiagentsys_graph_register.py  # 图系统注册表
│   │   ├── mas_turn_order_register.py   # 回合顺序管理
│   │   └── async_generate.py        # 异步LLM生成
│   │
│   ├── multi_agent_env/             # 环境实现
│   │   ├── base/
│   │   │   ├── agent.py             # 智能体基类接口
│   │   │   └── env.py               # 环境基类接口
│   │   ├── math/                    # 数学推理环境
│   │   │   ├── math_env.py
│   │   │   ├── math_utils.py
│   │   │   ├── math_worker.py
│   │   │   └── agents/
│   │   │       ├── reasoning_agent.py
│   │   │       ├── tool_agent.py
│   │   │       └── selfverify_single_agent.py
│   │   ├── code/                    # 代码生成环境
│   │   │   ├── code_env.py
│   │   │   ├── code_utils.py
│   │   │   ├── code_worker.py
│   │   │   └── agents/
│   │   │       ├── code_agent.py
│   │   │       ├── unit_test_agent.py
│   │   │       └── selfverify_single_agent.py
│   │   ├── stateful/                # 有状态规划环境
│   │   │   ├── stateful_env.py
│   │   │   ├── env_state.py
│   │   │   ├── prompt.py
│   │   │   ├── utils.py
│   │   │   └── agents/
│   │   │       ├── plan_agent.py
│   │   │       └── tool_agent.py
│   │   ├── stateful_vision/         # 多模态环境
│   │   │   ├── stateful_env.py
│   │   │   ├── env_state.py
│   │   │   ├── prompt.py
│   │   │   └── agents/
│   │   ├── math_aggretion/          # 聚合策略环境
│   │   │   ├── math_env.py
│   │   │   └── agents/
│   │   ├── search/                  # 网络搜索环境
│   │   │   ├── search_env.py
│   │   │   ├── search_utils.py
│   │   │   └── agents/
│   │   │       ├── reasoning_agent.py
│   │   │       └── web_search_agent.py
│   │   ├── pychecker_rl/            # Python代码检查
│   │   │   ├── pychecker_env.py
│   │   │   ├── pychecker_utils.py
│   │   │   ├── pychecker_worker.py
│   │   │   ├── agents/
│   │   │   ├── ag2_patterns/        # AutoGen模式
│   │   │   ├── ag2_tools/           # AutoGen工具
│   │   │   └── ag2_tracer/          # 轨迹追踪
│   │   └── autoevol/                # 进化式多智能体
│   │       ├── gen_agent.py
│   │       ├── ag2_patterns/        # debate/ensemble/reflection
│   │       ├── ag2_tools/
│   │       ├── ag2_tracer/
│   │       └── reward_function.py
│   │
│   ├── verl/                        # VERL集成层
│   │   ├── ray_trainer.py           # Ray分布式PPO (939行)
│   │   ├── async_server.py          # 异步vLLM服务 (473行)
│   │   └── base_config.py
│   │
│   ├── config/                      # Hydra YAML配置
│   │   ├── math/                    # 数学任务配置 (L0/L1/L2/L3)
│   │   ├── code/                    # 代码任务配置
│   │   ├── game/                    # 游戏/规划任务 (Sokoban, Sudoku)
│   │   ├── search/                  # 搜索任务配置
│   │   ├── stateful/                # 有状态任务配置
│   │   ├── stateful_vision/         # 视觉+语言配置
│   │   ├── pychecker_rl/            # PyChecker配置
│   │   ├── autoevol/                # 进化式配置
│   │   ├── mas_graph/               # 图多智能体配置
│   │   └── ppo_trainer/
│   │       ├── base.yaml            # 训练基础配置
│   │       └── eval.yaml            # 评估配置
│   │
│   ├── utils/                       # 工具模块
│   │   ├── openai.py                # LLM API调用 (852行, OpenAI/Gemini)
│   │   ├── logger_config.py         # 日志/WandB (554行)
│   │   ├── api_client.py            # API客户端抽象 (333行)
│   │   ├── performance.py           # 性能监控 (199行)
│   │   ├── clean_up.py              # 资源清理 (166行)
│   │   ├── ray_utils.py             # Ray工具
│   │   └── logging_utils.py
│   │
│   ├── utils.py                     # 顶层工具函数 (RAG/奖励/轨迹)
│   ├── sft_train/                   # 监督微调 (SFT)
│   │   ├── train_sft.py
│   │   ├── train.py
│   │   └── data_collector.py
│   └── evaluate/                    # 评估流程
│       ├── evaluate.py
│       └── vllm_id_token_proxy.py
│
├── scripts/                         # Shell训练/评估脚本
│   ├── train/
│   │   ├── math/math_L1_prompt.sh
│   │   ├── code/code_L0_single_agent.sh
│   │   ├── code/code_L1_prompt.sh
│   │   ├── code/code_L2_lora.sh
│   │   ├── code/code_L3_model.sh
│   │   ├── game/, stateful/, pychecker/, autoeval/
│   ├── evaluate/evaluate.sh
│   └── dataprocess/
│       ├── load_code.py
│       ├── load_math.py
│       └── load_sokoban.py
│
├── verl/                            # VERL框架Git子模块
├── docs/                            # MkDocs文档
├── setup.py
├── setup.bash                       # 自动化环境安装脚本
├── requirements_venv.txt            # Python依赖列表
└── mkdocs.yml
```

---

## 核心组件说明

| 组件 | 文件 | 行数 | 作用 |
|------|------|------|------|
| **入口点** | `pettingllms/trainer/train.py` | 188 | Hydra配置解析，初始化Ray集群 |
| **主训练器** | `pettingllms/trainer/multi_agents_ppo_trainer.py` | 1210 | 管理L0-L3专业化模式，协调PPO更新 |
| **执行引擎** | `pettingllms/trainer/multi_agents_execution_engine.py` | 970 | 按回合编排智能体交互，收集轨迹 |
| **核心算法** | `pettingllms/trainer/core_algo.py` | ~150 | AT-GRPO奖励计算（7种策略） |
| **Ray PPO** | `pettingllms/verl/ray_trainer.py` | 939 | 分布式PPO训练，Actor/Critic/Ref workers |
| **异步服务** | `pettingllms/verl/async_server.py` | 473 | 异步vLLM推理服务管理 |
| **注册表** | `pettingllms/trainer/multiagentssys_register.py` | - | 环境与智能体类的注册映射 |
| **LLM工具** | `pettingllms/utils/openai.py` | 852 | OpenAI/Gemini API调用，含重试逻辑 |
| **日志** | `pettingllms/utils/logger_config.py` | 554 | 多路日志（控制台/WandB/文件） |

---

## 智能体专业化等级 (L0-L3)

| 等级 | 名称 | 策略配置 | 适用场景 |
|------|------|---------|---------|
| **L0** | Single Agent | 1个模型，1个智能体 | 单智能体基线 |
| **L1** | Shared Policy (Prompt) | 1个模型 + 不同系统提示 | 快速多智能体实验 |
| **L2** | LoRA Adapters | 1个基础模型 + 每智能体独立LoRA | 高效角色专业化 |
| **L3** | Full Models | 每个智能体独立完整模型 | 最大专业化 |

**L1 配置示例：**
```yaml
specialization: prompt
base_models:
  policy_0:
    path: model_path
agent_policy_configs:
  agent_configs:
    agent_0:
      name: reasoning_generator
      policy_name: shared_model
    agent_1:
      name: tool_generator
      policy_name: shared_model
```

---

## 奖励计算算法 (core_algo.py)

AT-GRPO 支持 7 种奖励分配策略：

| 策略 | 说明 |
|------|------|
| **default** | 直接使用环境最终奖励 |
| **hop_weighted** | 按 hop 索引线性加权（图系统）|
| **hop_discount** | 按 hop 指数衰减 |
| **turn_weighted** | 按回合索引线性加权（回合系统）|
| **discount** | 按回合指数衰减 |
| **binary** | 基于阈值的二值奖励 |
| **normalized** | 归一化到 [-1, 1] 范围 |

---

## 环境实现

### 数学推理环境 (Math)
- **MathEnv**: 管理问题状态（problem/solutions/answers/correctness）
- **ReasoningAgent**: 生成分步推理解答
- **ToolAgent**: 执行代码验证/计算答案

### 代码生成环境 (Code)
- **CodeEnv**: 代码生成与测试环境
- **CodeGenerationAgent**: 生成代码解决方案
- **UnitTestGenerationAgent**: 生成单元测试用例

### 有状态规划环境 (Stateful)
- **StatefulEnv**: 工具调用/机器人规划场景
- **PlanAgent**: 规划动作序列
- **ToolAgent**: 执行工具调用

### 搜索环境 (Search)
- **SearchEnv**: 网络搜索场景
- **ReasoningAgent**: 推理搜索需求
- **WebSearchAgent**: 执行网络搜索

---

## 调用关系图

```
scripts/train/*.sh
        │  命令行参数
        ▼
trainer/train.py  ──加载──►  config/*.yaml
(Hydra @main)
        │  初始化Ray集群
        ▼
MultiAgentsPPOTrainer
(multi_agents_ppo_trainer.py)
        │                        │                    │
        │ 注册                   │ 初始化              │ 创建
        ▼                        ▼                    ▼
multiagentssys_register.py  MultiAgentsExecutionEngine  verl/ray_trainer.py
(环境/智能体映射)            (multi_agents_execution_engine.py)  (RayPPOTrainer)
                                  │                         │
                   ┌──────────────┼──────────────┐          │
                   │              │              │          │
                   ▼              ▼              ▼          │
            multi_agent_env/  async_generate.py  core_algo.py
            (Env + Agents)    (异步批量推理)    (AT-GRPO奖励)
                   │              │              │
                   │         ┌────┴────┐         │
                   │         ▼         ▼         │
                   │  verl/async_server.py  utils/openai.py
                   │  (vLLM服务管理)      (外部API调用)
                   │                             │
                   └──────────── 奖励信号 ───────►│
                                                 ▼
                                    Ray Actor/Critic/Ref Workers
                                    (分布式PPO参数更新)
                                                 │
                                                 ▼
                                    utils/logger_config.py
                                    (WandB / 文件 / 控制台)
```

---

## 训练工作流程

```
1. 配置加载 (Hydra YAML)
        │
        ▼
2. Ray 集群初始化
        │
        ▼
3. 模型加载 (vLLM + PPO Actor/Critic/Ref)
        │
        ▼
4. 训练循环 (每步):
   ┌─────────────────────────────────────────────────────┐
   │  4a. 从数据集采样 batch                              │
   │       ↓                                             │
   │  4b. ExecutionEngine 编排多智能体交互                 │
   │      - Agent 按 turn_order 依次执行                  │
   │      - 调用 vLLM 异步批量生成 token                  │
   │      - 环境返回观察/状态更新                          │
   │       ↓                                             │
   │  4c. core_algo 计算 AT-GRPO 奖励                    │
   │      - 逐回合权重分配 (turn_weighted/discount/...)   │
   │      - 逐智能体奖励归因                              │
   │       ↓                                             │
   │  4d. RayPPOTrainer 更新模型参数                      │
   │      - Actor: PPO clip loss                         │
   │      - Critic: Value loss                           │
   │      - L2 模式: 独立更新各智能体 LoRA adapters       │
   └─────────────────────────────────────────────────────┘
        │
        ▼
5. WandB 记录指标，保存 checkpoint
```

---

## 主要依赖

| 依赖 | 版本 | 用途 |
|------|------|------|
| PyTorch | 2.7.1 + CUDA 12.8 | 深度学习框架 |
| Transformers | 4.55.2 | 模型加载/分词 |
| PEFT | 0.17.0 | LoRA 适配器 |
| vLLM | 0.10.0 | 高效LLM推理 |
| Ray | 2.48.0 | 分布式训练调度 |
| Hydra | 1.3.2 | 配置管理 |
| AutoGen | 0.7.5 | Agent 框架集成 |
| LangGraph | 0.6.11 | Graph Agent 集成 |
| LlamaIndex | 0.12.31 | 检索增强集成 |
| WandB | 0.21.1 | 实验追踪 |
| VERL | (子模块) | 底层PPO算法实现 |

---

## 快速启动

```bash
# 环境安装
bash setup.bash
source pettingllms_venv/bin/activate

# 数据准备
python scripts/dataprocess/load_math.py

# 训练示例 (数学任务 L1 模式)
python3 -m pettingllms.trainer.train \
  --config-path ../config/math \
  --config-name math_L1_prompt \
  base_models.policy_0.path="Qwen/Qwen2.5-1.5B-Instruct" \
  training.experiment_name=math_1.7B_prompt \
  training.total_training_steps=200 \
  training.train_batch_size=32

# 评估
bash scripts/evaluate/evaluate.sh
```

---

## multi_agents_execution_engine.py 详细分析

> 文件路径: `pettingllms/trainer/multi_agents_execution_engine.py`（970行）

### 一、职责概述

`MultiAgentsExecutionEngine` 是整个训练框架的**轨迹采集引擎**，负责：
1. 初始化多智能体环境与 Ray 工作节点
2. 在每个训练步中，驱动多智能体按回合与环境交互，生成完整对话轨迹
3. 将每步的 token 序列（prompt + response）打包成 `DataProto`，供 PPO 训练器计算梯度

它**不**负责模型参数更新，只负责轨迹采集（rollout）。

---

### 二、核心数据结构

| 变量 | 类型 | 说明 |
|------|------|------|
| `envs` | `List[Env]` | 所有环境实例（`gen_batch_size × sample_num`） |
| `agent_groups_list` | `List[List[Agent]]` | 每个 rollout 对应的一组智能体 |
| `env_rollout_mapping` | `Dict[int, List[int]]` | env_idx → 对应的所有 rollout_idx |
| `trajectory_per_task_dict` | `Dict[str, DataProto]` | 按 policy_name 汇总的轨迹数据（含 token、reward 等）|
| `server_address_dict` | `Dict[str, str/list]` | policy_name → vLLM 服务地址 |
| `agent_policy_mapping` | `Dict[str, str]` | agent_name → policy_name（L1 模式下可多个 agent 共享一个 policy）|

---

### 三、初始化流程

```
__init__()
├── _load_config_parameters()        # 从 Hydra 配置读取参数
│   ├── max_prompt_length / max_response_length
│   ├── turn_order                   # 智能体执行顺序列表
│   └── parallel                    # 是否并行执行智能体
├── ENV_CLASS_MAPPING[env_name]      # 按名称查找环境类
├── AGENT_CLASSES[agent_name]        # 按 turn_order 查找智能体类列表
└── RayDockerWorker.remote(idx) × N  # 创建 N 个 Ray 远程代码执行 worker

init_agents_and_envs(mode, step_idx)
├── 根据 mode 设置 sample_num / gen_batch_size
├── env_batch_class(...)             # 批量初始化所有环境（含数据加载）
└── for rollout_idx:                 # 为每个 rollout 创建一组 Agent 实例
    └── agent_class(**params)
```

**关键设计：**
- `gen_batch_size × sample_num` 个环境同时运行。例如 batch=32, sample=4，则 128 个 rollout 并发
- 同一道题（同一 env_idx）对应多个 rollout（sample_num 个），用于后续 GRPO 奖励对比

---

### 四、三条执行路径

引擎提供三个异步方法，分别对应不同的执行策略：

```
generate_multiple_rollouts_concurrent()   ← 外部入口
        │
        ├─ rollout_mode == "tree" → generate_env_idx_rollout()   [树形搜索]
        └─ rollout_mode == "flat" → generate_single_rollout()    [独立展开]
```

#### 路径 A：`generate_single_rollout(rollout_idx)` — 独立展开

每个 rollout 完全独立，无跨 rollout 交互：

```
for turn_idx in range(max_turns):
    │
    ├─ [并行模式] asyncio.gather(
    │      generate_agent_response(agent_0),
    │      generate_agent_response(agent_1), ...
    │  )
    │
    ├─ [顺序模式] for agent in turn_order:
    │      await generate_agent_response(agent)
    │
    ├─ for agent_output in agent_outputs:
    │      agent.update_from_model(response)      # 将生成文本注入 agent
    │      await agent.step(env, env_worker)       # 执行环境动作（含超时保护）
    │
    ├─ for agent_output:
    │      agent.calculate_reward(env)             # 计算当前 agent 的奖励
    │      output_dpr.non_tensor_batch["reward"] = agent_reward
    │      trajectory_per_task_dict[policy].concat(output_dpr)
    │
    └─ if env.done: break
```

#### 路径 B：`generate_env_idx_rollout(env_idx)` — 树形展开（训练主路径）

同一道题的 `sample_num` 个 rollout **共享状态演化**，每回合从中选最优延续：

```
for turn_idx in range(max_turns):
    │
    ├─ [并行模式] 同时生成所有 agent × 所有 sample 的回复
    ├─ [顺序模式] 逐 agent，但每个 agent 的所有 sample 并行生成
    │
    ├─ for each agent:
    │      for each sample_rollout:
    │          update_from_model(response)
    │          agent.step(env, env_worker)
    │          calculate_reward(env)
    │
    │   # ★ 关键：贪心选择最优状态
    │   best_i = argmax(rollout_scores)    # if_greedy=True
    │   selected_env = envs_list[best_i]
    │   envs_list = [deepcopy(selected_env)] × sample_num  # 所有 sample 对齐到最优状态
    │
    └─ if task_done: break
```

这实现了**树形搜索（Best-of-N + Beam Search 混合）**：每步选最优路径，下一步从最优状态展开。

#### 路径 C：`generate_multiple_rollouts_concurrent()` — 并发调度器

```
tasks = [asyncio.create_task(generate_env_idx_rollout(env_idx)) for env_idx in env_idx_list]
                    ↓ 或
tasks = [asyncio.create_task(generate_single_rollout(rollout_idx)) for rollout_idx in ...]

for completed_task in asyncio.as_completed(tasks):
    rollout_result = await completed_task
    for policy_name:
        aggregated_results[policy_name].concat(rollout_result[policy_name])

return aggregated_results   # 所有 rollout 轨迹汇总
```

---

### 五、单步生成细节（generate_agent_response）

```python
# 1. 从 env 读取观察，更新 agent 内部状态
agent.update_from_env(turn_idx, env)

# 2. 检查是否跳过本回合
if agent.skip_current_turn: return None

# 3. 获取当前提示词，tokenize + 截断
prompt = agent.current_prompt
format_prompt = convert_prompt_to_dpr(tokenizer, processor, prompt, max_prompt_length)

# 4. 确定 vLLM 服务地址（多地址随机负载均衡）
_address = random.choice(server_address_dict[policy_name])

# 5. 确定 LoRA ID（L2 专业化模式）
lora_id = agent_lora_mapping[agent_name] if lora_differ_mode else None

# 6. 发起异步 HTTP 请求到 vLLM
output_dpr, response = await llm_async_generate(
    prompt_dpr=format_prompt,
    address=_address,
    model_name=model_name,
    lora_id=lora_id,
    timeout=generate_timeout,
    ...
)
```

`llm_async_generate`（位于 `async_generate.py`）内部使用 `aiohttp` 发送 OpenAI-compatible API 请求，返回：
- `output_dpr`：`DataProto`，包含 `input_ids / attention_mask / position_ids / responses` 等 tensor
- `response`：解码后的文本字符串

---

### 六、轨迹数据结构（DataProto）

每个 `(agent, turn)` 步生成一个 `DataProto`，包含：

```
DataProto.batch (TensorDict):
    ├── input_ids:         [1, seq_len]   prompt+response 的 token ids
    ├── attention_mask:    [1, seq_len]
    ├── position_ids:      [1, seq_len]
    └── responses:         [1, resp_len]  仅 response 部分

DataProto.non_tensor_batch (dict):
    ├── reward:            [1]            float，AT-GRPO 奖励
    ├── agent_name:        [1]            str，当前 agent 名称
    └── lora_ids:          [1]            str（L2 模式下）
```

所有步的 DataProto 按 policy 分组后，通过 `DataProto.concat` 拼接成完整轨迹，返回给 PPO 训练器。

---

### 七、完整调用关系图

```
MultiAgentsPPOTrainer.generate_sequences()
        │
        ▼
MultiAgentsExecutionEngine.generate_multiple_rollouts_concurrent()
        │
        ├──── [tree模式] asyncio.create_task × env数量
        │              ▼
        │     generate_env_idx_rollout(env_idx)
        │              │
        │     for turn_idx in max_turns:
        │       for agent in turn_order:         ← 顺序/并行由 config.parallel 决定
        │         for sample in sample_num:
        │           ▼
        │         generate_with_timeout()
        │           └─ async_generate_response()
        │                ├── agent.update_from_env()    ← 读取环境观察
        │                ├── convert_prompt_to_dpr()    ← tokenize
        │                └── llm_async_generate()       ← HTTP → vLLM
        │                         │ aiohttp POST
        │                         ▼
        │                    async_server.py (vLLM)
        │           ▼
        │         agent.update_from_model(response)     ← 注入回复
        │         agent.step(env, env_worker)           ← 执行动作
        │                         │ Ray remote call
        │                         ▼
        │                    RayDockerWorker (代码执行/验证)
        │         agent.calculate_reward(env)           ← 计算奖励
        │         output_dpr["reward"] = agent_reward
        │
        │       # 贪心选择最优 sample 状态（树形搜索核心）
        │       best = argmax(rewards)
        │       envs_list = [deepcopy(envs[best])] × N
        │
        └──── [flat模式] asyncio.create_task × rollout数量
                       ▼
              generate_single_rollout(rollout_idx)
                       │ （逻辑同上，但 sample 间独立）
        │
        ▼
aggregated_results: Dict[policy_name → DataProto]
        │
        ▼
RayPPOTrainer.update_actor() / update_critic()
```

---

### 八、并行度设计

| 维度 | 并行机制 | 控制参数 |
|------|---------|---------|
| rollout 间 | `asyncio.create_task` + `asyncio.as_completed` | `gen_batch_size` |
| sample 间 | `asyncio.gather` (同一 env 的多个样本) | `sample_num` |
| agent 间 | `asyncio.gather`（并行）或顺序循环 | `config.parallel` |
| 环境执行 | Ray remote worker（CPU隔离） | `num_workers` |
| LLM 推理 | aiohttp 并发 + vLLM 连续批处理 | `generate_timeout` |
| 超时保护 | `asyncio.wait_for` 双层（generate + step）| `generate_timeout` / `step_timeout` |

---

### 九、关键设计决策

1. **树形 vs 平铺**：`tree` 模式下同一问题的多个样本共享最优历史，适合多回合复杂任务；`flat` 模式样本独立，适合单回合或验证。

2. **两阶段奖励**：先统一执行所有 agent 的 `step()`，再统一计算 `calculate_reward()`，避免奖励计算时环境状态不一致。

3. **LoRA 延迟生效**：`use_lora_for_generation` 标志控制是否注入 LoRA ID，只有 LoRA 已训练至少一步后才生效，避免初始化阶段的错误。

4. **GPU 亲和性**：通过 `CUDA_VISIBLE_DEVICES` 生成 `gpu_group_id`，将 Ray worker 与特定 GPU 绑定，避免多机训练时的调度冲突。

---

## 深度问答：执行引擎与多智能体协作机制

### Q1：agent.step() 的作用是什么？

**结论：step() = 执行动作 + 写回环境状态，是 LLM 文本输出与真实环境之间的桥接层。**

一个 turn 内三个方法的分工：
```
update_from_env()  ← 读 env.state → 构造 prompt
LLM 生成 response
update_from_model() ← 解析文本，存为 current_action（只存文本，不修改 env）
step()             ← 执行 current_action，把结果写回 env.state（真正的副作用）
calculate_reward() ← 读 env.state 中的结果，计算奖励
```

不同 agent 的 step 行为：
- **ReasoningAgent.step()**：解析 `\boxed{}` 答案，与标准答案比对，结果写入 `env.state.reasoning_is_correct`
- **ToolAgent.step()**：提取 Python 代码 → 通过 Ray worker 在隔离环境中实际执行 → 执行结果写入 `env.state.code_extracted_answer`

**为什么要"依次 step"而不是并行：** step 是顺序 for 循环，后一个 agent 的 step 依赖前一个 agent 写入 env.state 的结果（如 ToolAgent 比对 code 和 reasoning 的答案是否对齐）。生成阶段不修改 env，因此可以并行或独立；step 阶段有序执行保证状态一致性。

---

### Q2：generate_single_rollout 和 generate_env_idx_rollout 的异同

**核心差异：谁拥有状态、状态如何演化。**

| | `generate_single_rollout` | `generate_env_idx_rollout` |
|--|--|--|
| 输入 | 1个 rollout_idx | 1个 env_idx（含 N 个 sample）|
| 外部任务数 | gen_batch_size × sample_num 个并发任务 | gen_batch_size 个并发任务 |
| 每 turn 每 agent 生成次数 | 1次 | sample_num 次 |
| sample 间关系 | 完全独立，各跑各的轨迹 | 每 turn 结束后对齐到最优状态 |
| 贪心选择 | 无 | 每 turn 后 `argmax(rewards)` |
| deepcopy | 无 | 每 turn 后 deepcopy × N |
| 适合场景 | validate / flat 模式 | train 模式（tree rollout）|

**树形搜索机制（generate_env_idx_rollout）：**
```
turn0: sample_0→reward_0, sample_1→reward_1, ..., sample_N→reward_N
                                    ↓ 选最优 best_i
       envs_list = [deepcopy(envs[best_i])] × N  （所有 sample 对齐到最优状态）
turn1: 从同一起点再展开 N 个独立采样
       ...
```
每步只保留最优路径，再从该路径展开下一步的 N 次采样，实现逐步贪心的树形搜索。

**总 token 消耗相同**，但 tree 模式把计算预算集中在更有希望的路径上。

---

### Q3：树形采样中 Agent B 是否在 Agent A 每个回复基础上各采样 N 次（共 N² 次）？

**不是。Agent B 只采样 N 次，不是 N²。**

每个 sample 是一个完整的 `(env, agent_A, agent_B)` 三元组，4 个 sample 是 4 条平行路径：

```
sample_0: [env_0,  agent_A_0,  agent_B_0]
sample_1: [env_1,  agent_A_1,  agent_B_1]
sample_2: [env_2,  agent_A_2,  agent_B_2]
sample_3: [env_3,  agent_A_3,  agent_B_3]
```

每个 turn 的任务是 `N × num_agents` 个，而不是 `N^num_agents` 个笛卡尔积。Agent B 在 `sample_i` 里读的是同属 `sample_i` 的 env，不会跨 sample 组合。

---

### Q4：turn 内各智能体之间是否独立，B 的运行不依赖 A 的输出？

**生成阶段独立，step 阶段有序依赖。**

一个 turn 内的精确执行顺序：
```
══════ 生成阶段（先做完所有生成）══════
  agent_A.update_from_env(env)   ← 读 turn 开始时的 env 状态
  await LLM → response_A

  agent_B.update_from_env(env)   ← 读同一个 env 状态（A 还没 step）
  await LLM → response_B

══════ step 阶段（顺序 for 循环）══════
  agent_A.step(env)              ← A 把结果写入 env.state
  agent_B.step(env)              ← B 的 step 能读到 A 刚写入的 env.state
```

| 阶段 | B 是否依赖 A | 原因 |
|------|------------|------|
| 生成（构造 prompt → LLM 推理）| **否** | update_from_env 读的是 turn 开始时的快照 |
| step（执行动作、写 env）| **是** | step 是顺序循环，B.step 时 A 已写完 env.state |

---

### Q5：代码库中各环境的多智能体协作模式

数学环境的"交叉验证"只是特例，其他环境几乎都是**有序流水线**：

| 环境 | 协作模式 | 依赖方向 |
|------|---------|---------|
| `math_env` | 并行交叉验证 | 无依赖，只比对结果一致性 |
| `math_aggretion_env` | 并行采样→聚合裁决 | 单向：采样 agent → 聚合 agent |
| `code_env` | 双向迭代流水线 | CodeAgent ↔ TestAgent 循环迭代 |
| `stateful_env` | 单向流水线 | ToolAgent → PlanAgent |
| `search_env` | 三段流水线 | ReasoningAgent → WebSearchAgent → ReasoningAgent |
| `pychecker_rl` | 单向流水线 | GenTBAgent → PyCheckerAgent |

**所有依赖通过 `env.state` 共享，没有 agent 间直接通信。**

各环境流水线示例：
- **stateful**：ToolAgent 执行代码写入 `tool_code/tool_execution_output` → PlanAgent 读取并做规划
- **search**：ReasoningAgent 分解问题写入 `sub_questions[]` → WebSearchAgent 逐一搜索写入 `sub_answers[]` → ReasoningAgent 综合答案
- **code**：CodeAgent 生成代码 → TestAgent 生成测试用例并执行 → CodeAgent 读失败案例改进代码

---

### Q6：既然流水线存在上下游依赖，为何树形采样中 Agent B 仍可独立于 Agent A 采样 N 次？

**关键：流水线依赖是跨 turn 的，不是 turn 内的。**

`update_from_env` 读取的是**上一个 turn 写入**的 env.state，不是当前 turn 刚生成的值：

```
                turn T-1                      turn T
        ┌──────────────────────┐     ┌──────────────────────┐
        │ 【生成阶段】           │     │ 【生成阶段】           │
        │ ToolAgent 读初始state  │     │ ToolAgent 读 plan_action ← T-1 PlanAgent写
        │ PlanAgent 读 tool_code│     │ PlanAgent 读 tool_code   ← T-1 ToolAgent写
        │   (T-1遗留的旧值)      │     │   (T-1遗留的值)         │
        ├──────────────────────┤     ├──────────────────────┤
        │ 【step阶段】           │     │ 【step阶段】           │
        │ ToolAgent.step        │     │ ToolAgent.step        │
        │   写: tool_code ──────┼──►  │   (供turn T+1读取)    │
        │ PlanAgent.step        │     │ PlanAgent.step        │
        │   写: plan_action ────┼──►  │   (供turn T+1读取)    │
        └──────────────────────┘     └──────────────────────┘
```

**生成阶段读上一 turn 的 state，step 阶段写本 turn 的 state，两件事错开了一个 turn。**

因此在树形采样的同一 turn 内：
- 4 个 sample 经过 deepcopy 后 env.state 完全相同（都是上一 turn 最优状态的副本）
- Agent B 的 4 次生成各自读到相同的 `env.state`，独立采样完全合理
- step 阶段 A 先写、B 后读，保证了 turn 内的执行顺序依赖

这个"跨 turn 依赖"的设计使得树形采样在逻辑上天然正确。

---

*分析日期: 2026-03-20*
