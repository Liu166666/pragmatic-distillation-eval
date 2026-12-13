"""Run the final thesis GSM8K Zero-shot Step-by-Step evaluation.

Final protocol:
- 500 fixed test examples from data/gsm8k/gsm8k_500.jsonl
- zero-shot step-by-step prompting
- greedy generation
- final numerical answer extraction
- numerical exact-match accuracy
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import read_jsonl, write_jsonl
from src.model_loader import get_model_name_from_config, load_model_and_tokenizer


PROMPT_TEMPLATE = """Question:
{question}

Please solve the problem step by step and give the final answer in the following format:
#### final_answer"""

NUMBER_RE = re.compile(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the final GSM8K evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a thesis model on GSM8K.")
    parser.add_argument("--model", required=True, help="Model key in config.yaml.")
    parser.add_argument("--data_file", default="data/gsm8k/gsm8k_500.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--output_dir", default="results/gsm8k/predictions")
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def normalize_answer(answer: Any) -> str:
    """Normalize numerical answers by removing separators and surrounding whitespace."""
    return str(answer).replace(",", "").replace(" ", "").strip()


def extract_final_answer(text: str) -> str | None:
    """Extract the last numerical answer from the model's final-answer region."""
    # Prefer the requested final-answer region; fall back to the full generation if absent.
    extraction = text.rsplit("####", maxsplit=1)[-1] if "####" in text else text
    matches = NUMBER_RE.findall(extraction)
    return normalize_answer(matches[-1]) if matches else None


def get_input_device(model) -> torch.device:
    """Infer the device used for model inputs during generation."""
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def load_config(path: Path) -> dict[str, Any]:
    """Load the YAML project configuration."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_in_4bit(config: dict[str, Any]) -> bool:
    """Read the 4-bit model-loading flag from the evaluation configuration."""
    return bool(config.get("evaluation", {}).get("load_in_4bit", False))


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    """Generate one greedy Zero-shot Step-by-Step GSM8K response."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    device = get_input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def update_summary(path: Path, model_key: str, n: int, correct: int) -> None:
    """Update the final GSM8K score table for one model while preserving model order."""
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row.get("model") != model_key]

    rows.append(
        {
            "model": model_key,
            "num_samples": str(n),
            "correct": str(correct),
            "accuracy": f"{correct / n:.6f}" if n else "0.000000",
        }
    )
    order = {
        "qwen_math_7b": 0,
        "distill_qwen_7b": 1,
        "llama_8b": 2,
        "distill_llama_8b": 3,
    }
    rows.sort(key=lambda r: order.get(r["model"], 99))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "num_samples", "correct", "accuracy"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Evaluate one thesis model on the fixed 500-example GSM8K subset."""
    args = parse_args()
    config_path = resolve(args.config)
    data_path = resolve(args.data_file)
    output_dir = resolve(args.output_dir)

    config = load_config(config_path)
    model_name = get_model_name_from_config(config_path, args.model)
    samples = read_jsonl(data_path)
    if len(samples) != 500:
        raise ValueError(f"Final GSM8K protocol requires exactly 500 samples; found {len(samples)}.")

    model, tokenizer = load_model_and_tokenizer(
        model_name,
        load_in_4bit=load_in_4bit(config),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()

    predictions: list[dict[str, Any]] = []
    correct_count = 0

    for sample in tqdm(samples, desc=f"GSM8K {args.model}", unit="sample"):
        prompt = PROMPT_TEMPLATE.format(question=sample["question"])
        # Generation is evaluated only by the extracted final number, not by rationale quality.
        output = generate(model, tokenizer, prompt, args.max_new_tokens)
        prediction = extract_final_answer(output)
        gold = normalize_answer(sample["final_answer"])
        correct = prediction == gold
        correct_count += int(correct)
        predictions.append(
            {
                "id": sample["id"],
                "model": args.model,
                "question": sample["question"],
                "gold_answer_raw": sample["answer"],
                "gold_final_answer": sample["final_answer"],
                "prompt": prompt,
                "model_output": output,
                "predicted_final_answer": prediction,
                "correct": correct,
            }
        )

    output_path = output_dir / f"{args.model}_gsm8k_500.jsonl"
    write_jsonl(predictions, output_path)
    summary_path = PROJECT_ROOT / "results" / "gsm8k" / "gsm8k_scores_zero_shot_final.csv"
    update_summary(summary_path, args.model, len(predictions), correct_count)

    print(f"Model: {args.model}")
    print("Protocol: Zero-shot Step-by-Step")
    print(f"Evaluated samples: {len(predictions)}")
    print(f"Correct: {correct_count}")
    print(f"Accuracy: {correct_count / len(predictions):.4f}")
    print(f"Predictions: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
