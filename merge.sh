python verl/scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir /data/wyt/codes/marl/PettingLLMs/checkpoints/20260407/math_eval_single_policy/global_step_10/actor \
    --target_dir /path/to/save/merged_model
