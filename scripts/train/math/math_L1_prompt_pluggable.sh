#!/bin/bash
# =============================================================================
# Flexible Math L1 Training with Pluggable Agents
#
# Uses the pluggable agent system where agent roles are specified as a
# configurable list instead of hardcoded agent class names.
#
# HOW TO CUSTOMIZE:
#   1. Edit AGENT_ROLES below to choose which agents to use
#   2. Edit TURN_ORDER if you want different execution order
#   3. To add custom agents, set AGENT_MODULE_PATH to your custom module path
#
# AVAILABLE ROLES (registered in AgentRegistry):
#   MathSolver           - Step-by-step reasoning with \boxed{} answer
#   MathematicalAnalyst  - Analyzes solutions, substitutes values, calculates
#   ProgrammingExpert    - Writes and executes Python code to solve
#   Inspector            - Verifies logic/calculation, gives own solution
#
# LEGACY AGENTS (backward compatible):
#   reasoning_generator  - Original reasoning agent
#   tool_generator       - Original code/tool agent
#
# EXAMPLES:
#   # Two agents (MathSolver + ProgrammingExpert):
#   AGENT_ROLES=("MathSolver" "ProgrammingExpert") bash scripts/train/math/math_L1_prompt_pluggable.sh
#
#   # Four agents all parallel:
#   AGENT_ROLES=("MathSolver" "ProgrammingExpert" "MathematicalAnalyst" "Inspector") bash scripts/train/math/math_L1_prompt_pluggable.sh
#
#   # With a custom agent module:
#   AGENT_MODULE_PATHS=("/home/user/my_agent.py") bash scripts/train/math/math_L1_prompt_pluggable.sh
# =============================================================================

set -x

export CUDA_VISIBLE_DEVICES=4,5,6,7
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000
export HYDRA_FULL_ERROR=1
export NCCL_IB_DISABLE=1
export NCCL_NET_GDR_LEVEL=0

export RAY_num_heartbeat_threads=2

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH}

# =============================================================================
# !! CONFIGURABLE SECTION: Edit these to customize agents !!
# =============================================================================

# Agent roles (registered names from AgentRegistry)
#AGENT_ROLES=("MathSolver" "ProgrammingExpert" "Inspector")
AGENT_ROLES=("MathSolver" "ProgrammingExpert" "MathematicalAnalyst" "Inspector") \

# Execution order (default: same as AGENT_ROLES)
TURN_ORDER=("${AGENT_ROLES[@]}")

# Optional: custom agent module paths (Python files)
# AGENT_MODULE_PATHS=("/path/to/my_custom_agents.py")

# =============================================================================

GPU_num=4

model_0_config_path="models.model_0.ppo_trainer_config"
model_0_resource="resource.n_gpus_per_node=$GPU_num $model_0_config_path.trainer.n_gpus_per_node=$GPU_num $model_0_config_path.trainer.nnodes=1 $model_0_config_path.actor_rollout_ref.rollout.tensor_model_parallel_size=$GPU_num"

# Build Hydra list strings for command-line override
TURN_ORDER_STR="[$(IFS=,; echo "${TURN_ORDER[*]}")]"
AGENT_ROLES_STR="[$(IFS=,; echo "${AGENT_ROLES[*]}")]"

echo "=============================================="
echo "Training with pluggable agents"
echo "  AGENT_ROLES: ${AGENT_ROLES[@]}"
echo "  TURN_ORDER:  ${TURN_ORDER[@]}"
echo "=============================================="

python3 -m pettingllms.trainer.train --config-path ../config/math --config-name math_L1_prompt_pluggable \
    $model_0_resource \
    base_models.policy_0.path="/data/xhy/codes/models/Qwen3-4B" \
    training.experiment_name=math_4B_pluggable \
    $model_0_config_path.trainer.experiment_name=math_4B_pluggable \
    training.total_training_steps=200 \
    training.train_batch_size=32 \
    training.train_sample_num=8 \
    training.validate_sample_num=5 \
    training.max_prompt_length=2048 \
    training.max_response_length=4096 \
    training.val_freq=10 \
    +training.save_freq=5 \
    training.resample_freq=3 \
    env.dataset=polaris \
    env.benchmark=AIME24 \
    "multi_agent_interaction.agent_roles=${AGENT_ROLES_STR}" \
    "multi_agent_interaction.turn_order=${TURN_ORDER_STR}"
