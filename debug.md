# 同一台机器并发运行多个 Ray+vLLM 训练的系统配置

## 问题

在同一台机器上用不同 GPU 同时启动两个训练任务时，第二个训练报错 `pthread_create failed: Resource temporarily unavailable`，Ray worker 无法创建线程导致崩溃。

## 根因排查与修复

### 1. Ray GCS 端口冲突

**现象**：第二个训练的 `ray.init()` 因 GCS 默认端口 6379 被第一个训练占用而失败。

**修复**：在 `pettingllms/utils/ray_utils.py` 中添加 `_find_free_port()` 自动探测空闲端口，通过 `os.environ["RAY_PORT"]` 传递给 Ray。

### 2. `kernel.pid_max` 过低

**原始值**：65535

**修复**：
```bash
sudo sysctl -w kernel.pid_max=4194304
# 永久生效
echo "kernel.pid_max=4194304" | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

### 3. `vm.max_map_count` 过低

**原始值**：262144（单个训练的 memory maps 就占用 ~141000）

**修复**：
```bash
sudo sysctl -w vm.max_map_count=1048576
# 永久生效
echo "vm.max_map_count=1048576" | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

### 4. cgroup `pids.max` 限制（真正的瓶颈）

**原始值**：21626（单个训练就占用 ~14000 线程，第二个训练一启动就超限）

**修复**：
```bash
sudo systemctl set-property user-$(id -u).slice TasksMax=infinity
# 验证
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/pids.max
# 应输出 max
```

## 快速检查命令

```bash
# 查看当前用户线程数
ps -u $(whoami) -L --no-headers | wc -l

# 查看各项限制
cat /proc/sys/kernel/pid_max
cat /proc/sys/vm/max_map_count
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/pids.max
ulimit -u
```

  新文件

  1. pettingllms/multi_agent_env/agent_registry.py

  可插拔 Agent 注册中心，灵感来源于 AgentDropout 的模式：
  - @AgentRegistry.register("MathSolver", role="Math Solver") 装饰器模式进行注册
  - AgentRegistry.get(name) 按名称查找
  - AgentRegistry.register_module(path) - 从.py文件或Python模块路径导入自定义 agent
  - AgentRegistry.resolve_agent_list(specs) - 将配置规范解析为 agent 类，支持从AGENT_CLASS_MAPPING回退

  2. pettingllms/multi_agent_env/math/agents/pluggable_math_agents.py

  四个新的数学 agent 类，使用 AgentDropout 的预设角色描述：

  ┌──────────────────────────┬────────────┬───────────────────────────────────┐
  │          Agent           │    角色    │               功能                │
  ├──────────────────────────┼────────────┼───────────────────────────────────┤
  │ MathSolverAgent          │ 数学求解器 │ 逐步推理，输出 \boxed{} 答案      │
  ├──────────────────────────┼────────────┼───────────────────────────────────┤
  │ MathematicalAnalystAgent │ 数学分析师 │ 分析解决方案，代入数值，验证      │
  ├──────────────────────────┼────────────┼───────────────────────────────────┤
  │ ProgrammingExpertAgent   │ 编程专家   │ 编写/执行 Python 代码以求解       │
  ├──────────────────────────┼────────────┼───────────────────────────────────┤
  │ InspectorAgent           │ 检查员     │ 验证逻辑/计算正确性，给出最终答案 │
  └──────────────────────────┴────────────┴───────────────────────────────────┘

  每个都实现了完整的 PettingLLMs Agent 接口：update_from_env、update_from_model、step、calculate_reward、reset。

  3. pettingllms/config/math/math_L1_prompt_pluggable.yaml

  新的灵活配置，使用 agent_roles 列表替代硬编码的 agent 名称：
  multi_agent_interaction:
    agent_roles:
      - MathSolver
      - ProgrammingExpert
      - Inspector
    turn_order: []  # 运行时从 agent_roles 自动填充

  4. scripts/train/math/math_L1_prompt_pluggable.sh

  新的可配置训练脚本，在顶部有 agent 选择变量：
  AGENT_ROLES=("MathSolver" "ProgrammingExpert" "Inspector")
  只需编辑此列表即可切换 agent，通过 Hydra 命令行覆盖传递给配置。

  ---
  修改的文件

  5. pettingllms/trainer/train.py

  - 新增 _resolve_agent_roles(config) — 从 multi_agent_interaction.agent_roles 读取
  - 新增 _auto_generate_agent_configs(config, agent_roles) — 从角色名称列表自动生成 agent_policy_configs.agent_configs
  - 在 train_multi_agents 中提前调用，以便 pipeline 的其余部分能无缝工作

  6. pettingllms/trainer/multi_agents_execution_engine.py

  - 新增 _resolve_agent_class(agent_name) — 先查找 AGENT_CLASS_MAPPING，然后回退到 AgentRegistry
  - 新增 _import_agent_modules() — 从 multi_agent_interaction.agent_module_paths 导入自定义 agent 模块；对 math_env 自动导入可插拔数学 agent
  - 修改后的 _load_config_parameters — 如果 turn_order 为空，则从 agent_roles 自动填充
  - 修改后的 __init__ — 在解析 agent 类之前调用 _import_agent_modules()，并使用 _resolve_agent_class
  - 支持通过 agent_roles 自动生成 agent 配置

  7. pettingllms/trainer/multiagentssys_register.py

  - 新增四个可插拔数学 agent 到 AGENT_CLASSES 字典：MathSolver、MathematicalAnalyst、ProgrammingExpert、Inspector

  8. pettingllms/trainer/mas_turn_order_register.py

  - 相同的四个 agent 新增到该注册表文件的 AGENT_CLASSES

  ---
  使用方式

  默认 3-agent 训练：
  bash scripts/train/math/math_L1_prompt_pluggable.sh

  4-agent 设置：
  AGENT_ROLES=("MathSolver" "ProgrammingExpert" "MathematicalAnalyst" "Inspector") \
    bash scripts/train/math/math_L1_prompt_pluggable.sh

  通过命令行参数使用遗留 agent：
  python3 -m pettingllms.trainer.train --config-path ../config/math --config-name math_L1_prompt_pluggable \
      ... \
      "multi_agent_interaction.agent_roles=[reasoning_generator,tool_generator]" \
      "multi_agent_interaction.turn_order=[reasoning_generator,tool_generator]"

  添加自定义 agent： 创建一个带有 @AgentRegistry.register("MyAgent") 装饰器的 Python 文件，实现 Agent 接口，并通过以下方式导入：
  multi_agent_interaction:
    agent_module_paths:
      - "/path/to/my_custom_agents.py"
    agent_roles:
      - MyAgent