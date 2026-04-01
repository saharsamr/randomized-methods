#!/usr/bin/env python3
"""
Evaluate pretrained LLM checkpoints on standard benchmarks using lm-evaluation-harness.

Benchmarks:
  - MMLU (Massive Multitask Language Understanding)
  - GSM8K (Grade School Math 8K)
  - HellaSwag (Common Sense NLI)
  - ARC-Easy / ARC-Challenge (AI2 Reasoning Challenge)
  - WinoGrande (Common Sense Reasoning)
  - PIQA (Physical Intuition QA)

Usage:
  # Evaluate a single checkpoint:
  python evaluate_benchmarks.py \
      --checkpoint_dir checkpoints/model_10000 \
      --output_dir eval_results/

  # Evaluate all checkpoints in a save directory:
  python evaluate_benchmarks.py \
      --save_dir checkpoints/ \
      --output_dir eval_results/

  # Evaluate specific tasks with a debug limit:
  python evaluate_benchmarks.py \
      --checkpoint_dir checkpoints/model_10000 \
      --tasks mmlu,hellaswag \
      --limit 100

  # Use the custom LlamaForCausalLM from peft_pretraining:
  python evaluate_benchmarks.py \
      --checkpoint_dir checkpoints/model_10000 \
      --use_custom_model

Requirements:
  pip install lm-eval
"""

import argparse
import glob
import json
import os
import time

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

try:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
except ImportError:
    print(
        "Error: lm-evaluation-harness is not installed.\n"
        "Install with: pip install lm-eval"
    )
    exit(1)


DEFAULT_TASKS = [
    "mmlu",
    "gsm8k",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "piqa",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate LLM checkpoints on standard benchmarks"
    )

    # --- Model loading ---
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint_dir", type=str,
        help="Path to a single checkpoint directory (saved by save_pretrained)",
    )
    group.add_argument(
        "--save_dir", type=str,
        help="Path to save directory containing multiple model_* checkpoints",
    )

    parser.add_argument(
        "--use_custom_model", action="store_true",
        help="Use the custom LlamaForCausalLM from peft_pretraining instead of HF's",
    )
    parser.add_argument(
        "--tokenizer", type=str, default="yahma/llama-7b-hf",
        help="Tokenizer name or path (default: yahma/llama-7b-hf)",
    )

    # --- Evaluation settings ---
    parser.add_argument(
        "--tasks", type=str, default=None,
        help="Comma-separated task list "
             "(default: mmlu,gsm8k,hellaswag,arc_easy,arc_challenge,winogrande,piqa)",
    )
    parser.add_argument(
        "--num_fewshot", type=int, default=None,
        help="Override the default number of few-shot examples for all tasks",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype", type=str, default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit examples per task (useful for quick debugging runs)",
    )

    # --- Output ---
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to save evaluation results as JSON",
    )
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)

    return parser.parse_args()


def get_dtype(dtype_str):
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_str]


def load_model(checkpoint_dir, use_custom, device, dtype):
    """Load a model from a checkpoint saved by HuggingFace save_pretrained."""
    print(f"Loading model from {checkpoint_dir}")

    if use_custom:
        from peft_pretraining.modeling_llama import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(
            checkpoint_dir, torch_dtype=dtype,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir, torch_dtype=dtype,
        )

    model = model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model loaded: {n_params:.1f}M parameters")
    return model


def find_checkpoints(save_dir):
    """Find all model_* checkpoint directories, sorted by training step."""
    pattern = os.path.join(save_dir, "model_*")
    dirs = glob.glob(pattern)

    # Keep only dirs with config.json (valid checkpoints)
    valid = []
    for d in dirs:
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json")):
            valid.append(d)

    # Sort by step number
    def step_from_dir(d):
        try:
            return int(os.path.basename(d).split("_")[1])
        except (IndexError, ValueError):
            return 0

    valid.sort(key=step_from_dir)
    return valid


def evaluate_checkpoint(model, tokenizer, tasks, args):
    """Run lm-evaluation-harness on a loaded model."""
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
    )
    return results


def print_results(results, checkpoint_dir):
    """Pretty-print evaluation results as a table."""
    print(f"\n{'=' * 70}")
    print(f"Results: {checkpoint_dir}")
    print(f"{'=' * 70}")

    if "results" not in results:
        print("No results found!")
        return

    print(f"{'Task':<25} {'Metric':<30} {'Value':>10}")
    print("-" * 65)

    for task_name in sorted(results["results"]):
        task_results = results["results"][task_name]
        for metric in sorted(task_results):
            if metric.startswith("alias"):
                continue
            value = task_results[metric]
            if isinstance(value, float):
                print(f"{task_name:<25} {metric:<30} {value:>10.4f}")

    print(f"{'=' * 70}\n")


def extract_accuracy_summary(results):
    """Pull out the key accuracy numbers for a compact summary."""
    summary = {}
    if "results" not in results:
        return summary
    for task_name, task_results in results["results"].items():
        for metric, value in task_results.items():
            if isinstance(value, (int, float)) and "acc" in metric:
                summary[f"{task_name}/{metric}"] = value
    return summary


def save_results(results, output_dir, checkpoint_dir):
    """Persist results to a JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    ckpt_name = os.path.basename(os.path.normpath(checkpoint_dir))
    output_path = os.path.join(output_dir, f"eval_{ckpt_name}.json")

    to_save = {
        "checkpoint": os.path.abspath(checkpoint_dir),
        "results": results.get("results", {}),
    }

    with open(output_path, "w") as f:
        json.dump(to_save, f, indent=2, default=str)

    print(f"Saved to {output_path}")
    return output_path


def main():
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else DEFAULT_TASKS
    dtype = get_dtype(args.dtype)

    # Determine which checkpoints to evaluate
    if args.checkpoint_dir:
        checkpoint_dirs = [args.checkpoint_dir]
    else:
        checkpoint_dirs = find_checkpoints(args.save_dir)
        if not checkpoint_dirs:
            print(f"No valid checkpoints found in {args.save_dir}")
            return
        print(
            f"Found {len(checkpoint_dirs)} checkpoint(s): "
            f"{[os.path.basename(d) for d in checkpoint_dirs]}"
        )

    # Load tokenizer once (shared across all checkpoints)
    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer.pad_token = tokenizer.eos_token

    # Optional wandb
    if args.wandb_project:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or "eval-benchmarks",
            config=vars(args),
        )

    all_summaries = {}

    for ckpt_dir in checkpoint_dirs:
        print(f"\n{'#' * 70}")
        print(f"Evaluating: {ckpt_dir}")
        print(f"{'#' * 70}")

        t0 = time.time()

        # Load model
        model = load_model(ckpt_dir, args.use_custom_model, args.device, dtype)
        model.config.pad_token_id = tokenizer.pad_token_id

        # Evaluate
        results = evaluate_checkpoint(model, tokenizer, tasks, args)
        print_results(results, ckpt_dir)

        # Collect summary
        summary = extract_accuracy_summary(results)
        ckpt_name = os.path.basename(ckpt_dir)
        all_summaries[ckpt_name] = summary

        # Save
        if args.output_dir:
            save_results(results, args.output_dir, ckpt_dir)

        # Log to wandb
        if args.wandb_project:
            import wandb
            step = int(ckpt_name.split("_")[1]) if "_" in ckpt_name else 0
            wandb.log({f"eval/{k}": v for k, v in summary.items()}, step=step)

        # Free GPU memory before next checkpoint
        del model
        torch.cuda.empty_cache()

        print(f"Done in {time.time() - t0:.1f}s")

    # Cross-checkpoint summary table (if >1 checkpoint)
    if len(all_summaries) > 1:
        print(f"\n{'=' * 70}")
        print("SUMMARY ACROSS CHECKPOINTS")
        print(f"{'=' * 70}")

        all_metrics = sorted(set(m for s in all_summaries.values() for m in s))
        # Shorten metric names for display
        short = [m.split("/")[-1] for m in all_metrics]

        header = f"{'Checkpoint':<20}" + "".join(f"{s:<15}" for s in short[:8])
        print(header)
        print("-" * len(header))
        for ckpt, summary in all_summaries.items():
            row = f"{ckpt:<20}"
            for m in all_metrics[:8]:
                val = summary.get(m, float("nan"))
                row += f"{val:<15.4f}"
            print(row)
        print()

    if args.wandb_project:
        import wandb
        wandb.finish()

    print("Evaluation complete!")


if __name__ == "__main__":
    main()
