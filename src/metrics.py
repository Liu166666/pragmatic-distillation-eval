"""Final-scope PUB result aggregation utilities.

Active thesis scope:
- Task 4  -> Implicature
- Task 12 -> Presupposition
- Task 13 -> Deixis
- Task 14 -> Reference

Only the four thesis models are included in final summaries.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


CORE_TASKS = [
    ("task_4", "Implicature"),
    ("task_12", "Presupposition"),
    ("task_13", "Deixis"),
    ("task_14", "Reference"),
]

ACTIVE_MODELS = [
    "qwen_math_7b",
    "distill_qwen_7b",
    "llama_8b",
    "distill_llama_8b",
]

COMPARISON_PAIRS = [
    ("Qwen", "distill_qwen_7b", "qwen_math_7b"),
    ("Llama", "distill_llama_8b", "llama_8b"),
]

TASK_PATTERN = re.compile(r"(task_\d+)$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL prediction file and validate that every row is a JSON object."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(row)
    return rows


def _accuracy(correct: int, total: int) -> float:
    """Return accuracy as correct / total, using 0.0 for an empty input."""
    return correct / total if total else 0.0


def summarize_prediction_files(
    predictions_dir: str | Path = "results/raw_predictions",
) -> list[dict[str, Any]]:
    """Return one deterministic row per active model x Core PUB task."""
    predictions_dir = Path(predictions_dir)
    rows: list[dict[str, Any]] = []

    for model_key in ACTIVE_MODELS:
        for task_key, phenomenon in CORE_TASKS:
            path = predictions_dir / f"{model_key}_{task_key}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Missing final PUB prediction file: {path}")

            records = _read_jsonl(path)
            if not records:
                raise ValueError(f"Empty prediction file: {path}")

            for line_number, record in enumerate(records, start=1):
                if record.get("task") != task_key:
                    raise ValueError(
                        f"{path}:{line_number} task={record.get('task')!r}; "
                        f"expected {task_key!r}."
                    )
                if record.get("phenomenon") != phenomenon:
                    raise ValueError(
                        f"{path}:{line_number} phenomenon={record.get('phenomenon')!r}; "
                        f"expected {phenomenon!r}."
                    )
                if "correct" not in record:
                    raise ValueError(f"{path}:{line_number} missing 'correct'.")

            correct = sum(int(bool(record["correct"])) for record in records)
            rows.append(
                {
                    "model_key": model_key,
                    "task_key": task_key,
                    "phenomenon": phenomenon,
                    "num_samples": len(records),
                    "accuracy": _accuracy(correct, len(records)),
                }
            )

    return rows


def compute_core_phenomenon_scores(
    task_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Core has exactly one selected task per pragmatic phenomenon."""
    return [
        {
            "model_key": row["model_key"],
            "phenomenon": row["phenomenon"],
            "task_keys": row["task_key"],
            "num_tasks": 1,
            "accuracy": row["accuracy"],
        }
        for row in task_rows
    ]


def compute_core_pragmatics_scores(
    task_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute the final Core PUB score as an equal-weight macro-average across T4, T12, T13, and T14."""
    by_model: dict[str, dict[str, float]] = {model: {} for model in ACTIVE_MODELS}
    for row in task_rows:
        by_model[str(row["model_key"])][str(row["task_key"])] = float(row["accuracy"])

    out: list[dict[str, Any]] = []
    required = [task for task, _ in CORE_TASKS]
    for model in ACTIVE_MODELS:
        scores = by_model[model]
        missing = [task for task in required if task not in scores]
        if missing:
            raise ValueError(f"Missing Core PUB tasks for {model}: {missing}")
        out.append(
            {
                "model_key": model,
                "num_core_tasks": len(required),
                "missing_core_tasks": "",
                "core_pragmatics_score": sum(scores[t] for t in required) / len(required),
            }
        )
    return out


def compute_core_model_comparisons(
    core_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare each distilled model with its same-family baseline on the Core PUB macro-average."""
    score_by_model = {
        str(row["model_key"]): float(row["core_pragmatics_score"]) for row in core_rows
    }
    rows: list[dict[str, Any]] = []
    for family, distill_key, baseline_key in COMPARISON_PAIRS:
        distill = score_by_model[distill_key]
        baseline = score_by_model[baseline_key]
        rows.append(
            {
                "family": family,
                "distilled_model": distill_key,
                "baseline_model": baseline_key,
                "distilled_score": distill,
                "baseline_score": baseline,
                "delta_core": distill - baseline,
            }
        )
    return rows


def _write_csv(
    rows: list[dict[str, Any]],
    path: Path,
    fieldnames: list[str],
) -> None:
    """Write rows to a CSV file using an explicit and deterministic column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_core_outputs(
    task_rows: list[dict[str, Any]],
    phenomenon_rows: list[dict[str, Any]],
    core_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    results_dir: str | Path = "results",
) -> None:
    """Write the final task-, phenomenon-, Core-, and model-comparison PUB summary tables."""
    results_dir = Path(results_dir)
    _write_csv(
        task_rows,
        results_dir / "core_task_scores.csv",
        ["model_key", "task_key", "phenomenon", "num_samples", "accuracy"],
    )
    _write_csv(
        phenomenon_rows,
        results_dir / "core_phenomenon_scores.csv",
        ["model_key", "phenomenon", "task_keys", "num_tasks", "accuracy"],
    )
    _write_csv(
        core_rows,
        results_dir / "core_pragmatics_scores.csv",
        ["model_key", "num_core_tasks", "missing_core_tasks", "core_pragmatics_score"],
    )
    _write_csv(
        comparison_rows,
        results_dir / "core_model_comparison.csv",
        [
            "family",
            "distilled_model",
            "baseline_model",
            "distilled_score",
            "baseline_score",
            "delta_core",
        ],
    )
