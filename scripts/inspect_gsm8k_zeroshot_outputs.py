"""Inspect saved GSM8K predictions for completeness and basic output quality.

This diagnostic script reports sample count, accuracy, empty generations, and
missing extracted answers for each of the four thesis models. It does not
modify predictions or contribute additional evaluation metrics.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "qwen_math_7b",
    "distill_qwen_7b",
    "llama_8b",
    "distill_llama_8b",
]
PREDICTIONS_DIR = ROOT / "results" / "gsm8k" / "predictions"

for model in MODELS:
    path = PREDICTIONS_DIR / f"{model}_gsm8k_500.jsonl"
    if not path.exists():
        print("=" * 80)
        print(f"Model: {model}")
        print(f"File not found: {path}")
        continue

    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    empty = sum(1 for r in rows if not r.get("model_output", "").strip())
    none_pred = sum(
        1 for r in rows if r.get("predicted_final_answer") in [None, "", "None"]
    )

    print("=" * 80)
    print(f"Model: {model}")
    print(f"File: {path}")
    print(f"Samples: {n}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct / n:.3f}" if n else "Accuracy: n/a")
    print(f"Empty outputs: {empty}")
    print(f"None predictions: {none_pred}")
