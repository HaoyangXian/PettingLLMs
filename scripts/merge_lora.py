"""
Merge LoRA adapter weights into base model.

Usage:
    python scripts/merge_lora.py \
        --checkpoint_dir checkpoints/20260407/math_eval_single_policy/global_step_10/actor \
        --output_dir checkpoints/20260407/math_eval_single_policy/global_step_10/merged

If --base_model is not specified, it will be read from adapter_config.json automatically.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="Path to the actor checkpoint directory (containing lora_adapter/)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to save the merged model")
    parser.add_argument("--base_model", type=str, default=None,
                        help="Base model path (default: read from adapter_config.json)")
    args = parser.parse_args()

    lora_path = Path(args.checkpoint_dir) / "lora_adapter"
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found at {lora_path}")

    # Resolve base model path
    if args.base_model:
        base_model_path = args.base_model
    else:
        adapter_config = json.loads((lora_path / "adapter_config.json").read_text())
        base_model_path = adapter_config["base_model_name_or_path"]
    print(f"Base model: {base_model_path}")
    print(f"LoRA adapter: {lora_path}")

    # Load and merge
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16)
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, str(lora_path))
    print("Merging weights...")
    model = model.merge_and_unload()

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {output_dir}")
    model.save_pretrained(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(output_dir)

    print("Done!")


if __name__ == "__main__":
    main()
