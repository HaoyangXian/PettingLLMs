# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

PettingLLMs is an RL framework for training collaborative LLM agents using **AT-GRPO** (Agent- and Turn-wise Group Relative Policy Optimization). It supports multi-agent environments with fine-grained credit assignment across agents and turns.

## Build & setup

```bash
bash setup.bash                    # Full env setup: venv, verl submodule, PyTorch, flash-attn, deps
source pettingllms_venv/bin/activate
```

The verl framework is a git submodule at `verl/`. After setup it is installed in editable mode.

## Training

Training uses Hydra configs under `pettingllms/config/` with shell wrappers under `scripts/train/`.

```bash
# Direct Python invocation
python -m pettingllms.trainer.train --config-path ../config/math --config-name math_L1_prompt \
  base_models.policy_0.path="Qwen/Qwen2.5-1.5B-Instruct" \
  training.experiment_name=my_run \
  training.total_training_steps=200 \
  training.train_batch_size=32

# Via shell script
bash scripts/train/math/math_L1_prompt.sh
```

## Data preparation

```bash
python scripts/dataprocess/load_math.py      # AIME, OlympiadBench
python scripts/dataprocess/load_code.py      # APPS, CodeContests, LiveCodeBench
python scripts/dataprocess/load_sokoban.py   # Sokoban, Sudoku
python scripts/dataprocess/load_search.py    # Web search tasks
```

## Evaluation

```bash
bash scripts/evaluate/evaluate.sh            # Single-task eval
bash scripts/evaluate/evaluate_base.sh       # Base evaluation
```

## Architecture

### Entry flow

1. `pettingllms/trainer/train.py` — `@hydra.main` entry point, initializes Ray cluster, delegates to `MultiAgentsPPOTrainer`
2. `pettingllms/verl/ray_trainer.py` (939 lines) — Distributed PPO training with Actor/Critic/Ref Ray workers, manages GPU resource pools per model
3. `pettingllms/verl/async_server.py` (473 lines) — Async vLLM inference server management, handles batch generation requests via aiohttp

### Training loop

`MultiAgentsPPOTrainer` (in `multi_agents_ppo_trainer.py`, ~1210 lines) orchestrates:
- **Agent specialization**: L0 (single agent), L1 (shared model + distinct prompts), L2 (shared base + per-agent LoRA adapters), L3 (fully independent models)
- **Rollout**: Delegates to `MultiAgentsExecutionEngine` to collect trajectories
- **Reward**: `core_algo.py` applies AT-GRPO formula (7 strategies: default, hop_weighted, hop_discount, turn_weighted, discount, binary, normalized, shaped)
- **Update**: RayPPOTrainer computes PPO clip loss and value loss, updates weights

### Execution engine

`pettingllms/trainer/multi_agents_execution_engine.py` (~970 lines) — the trajectory collection engine:

- **Two rollout modes**: `tree` (samples share state, greedy best-of-N per turn) and `flat` (independent rollouts)
- **Turn orchestration**: Agents are invoked in configured `turn_order`, either sequentially or in parallel (`config.parallel`)
- **Generation**: `update_from_env()` reads env state → tokenize → async HTTP to vLLM (`async_generate.py`) → `update_from_model()` parses response → `agent.step()` executes action → `calculate_reward()`
- **Key invariant**: Within a turn, all agent *generation* happens first (independent, reading turn-start state snapshot), then all *step* calls happen sequentially (each writing to `env.state` for the next agent to read)

Graph-based variants: `multi_agents_execution_engine_graph.py` (flexible topology via AutoGen/Ag2) and `multi_agents_execution_engine_autoevol.py` (automated MAS design).

### Environments & agents

All environments live under `pettingllms/multi_agent_env/`:

| Env | Key agents | Pattern |
|-----|-----------|---------|
| `math/` | ReasoningAgent + ToolAgent | Parallel cross-validation of answers |
| `code/` | CodeGenerationAgent + UnitTestGenerationAgent | Bidirectional iterative refinement |
| `stateful/` | ToolAgent → PlanAgent | Sequential pipeline via `env.state` |
| `stateful_vision/` | ToolAgent → PlanAgent | Multimodal (Qwen2.5VL) pipeline |
| `search/` | ReasoningAgent → WebSearchAgent | Three-stage pipeline |
| `math_aggretion/` | Sample agents → AggregationAgent | Majority voting |
| `pychecker_rl/` | GenTBAgent → PyCheckerAgent | Verilog design checking |

Base interfaces (`base/agent.py`, `base/env.py`): `Agent` is a dataclass with `update_from_env()`, `update_from_model()`, `step()`, `calculate_reward()`; `Env` has `state`, `done`, `step()`. All inter-agent communication goes through `env.state` — agents never communicate directly.

### Registration

`pettingllms/trainer/multiagentssys_register.py` maps string names to env/agent/worker classes via `safe_import()`. New environments must be registered here. Graph-based systems use `multiagentsys_graph_register.py`.

### Config system

`pettingllms/config/` — Hydra YAML configs organized by domain (math, code, stateful, stateful_vision, search, pychecker_rl, autoevol, mas_graph) and specialization level (L0-L3). Base PPO trainer configs in `ppo_trainer/base.yaml` and `ppo_trainer/eval.yaml`.

### Utilities

- `pettingllms/utils/openai.py` — OpenAI/Gemini-compatible API client with retry logic
- `pettingllms/utils/logger_config.py` — Multi-sink logging (console, WandB, file)
- `pettingllms/utils/ray_utils.py` — Ray cluster initialization helpers
- `pettingllms/utils/clean_up.py` — Ray runtime cleanup and signal hooks
- `pettingllms/utils/performance.py` — Timing/profiling utilities

## Key dependencies

PyTorch 2.7.1 (CUDA 12.8), Transformers 4.55.2, vLLM 0.10.0, Ray 2.48.0, Hydra 1.3.2, PEFT 0.17.0 (LoRA), AutoGen 0.7.5, LangGraph 0.6.11, WandB 0.21.1
