"""Paired bootstrap significance testing for the final four-task Core PUB evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PAIRS = [
    {"family": "Qwen", "baseline_model": "qwen_math_7b", "distill_model": "distill_qwen_7b"},
    {"family": "Llama", "baseline_model": "llama_8b", "distill_model": "distill_llama_8b"},
]

CORE_TASKS = [
    ("task_4", "Implicature"),
    ("task_12", "Presupposition"),
    ("task_13", "Deixis"),
    ("task_14", "Reference"),
]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the final Core PUB paired-bootstrap analysis."""
    parser = argparse.ArgumentParser(description="Run final Core PUB paired bootstrap.")
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predictions_dir", default="results/raw_predictions")
    parser.add_argument("--output_dir", default="results/significance")
    parser.add_argument("--results_dir", default="results")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL prediction file with basic row validation."""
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


def by_id(path: Path, task: str, phenomenon: str) -> dict[str, dict[str, Any]]:
    """Index one prediction file by sample ID while validating task, phenomenon, and correctness fields."""
    rows: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(read_jsonl(path), start=1):
        if row.get("task") != task:
            raise ValueError(f"{path}:{line_number} task mismatch.")
        if row.get("phenomenon") != phenomenon:
            raise ValueError(f"{path}:{line_number} phenomenon mismatch.")
        record_id = str(row.get("id"))
        if record_id in rows:
            raise ValueError(f"Duplicate ID {record_id!r} in {path}.")
        if "correct" not in row:
            raise ValueError(f"{path}:{line_number} missing correct.")
        rows[record_id] = row
    return rows


def sort_ids(ids: set[str]) -> list[str]:
    """Sort numeric IDs numerically and all other IDs lexicographically for deterministic alignment."""
    return sorted(ids, key=lambda v: (0, int(v)) if v.isdigit() else (1, v))


def aligned_arrays(
    predictions_dir: Path,
    baseline_model: str,
    distill_model: str,
    task: str,
    phenomenon: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build aligned baseline and distilled correctness arrays for the same PUB examples."""
    bp = predictions_dir / f"{baseline_model}_{task}.jsonl"
    dp = predictions_dir / f"{distill_model}_{task}.jsonl"
    b = by_id(bp, task, phenomenon)
    d = by_id(dp, task, phenomenon)
    if set(b) != set(d):
        raise ValueError(f"Prediction IDs do not align for {baseline_model}/{distill_model} {task}.")
    ids = sort_ids(set(b))
    ba = np.array([int(bool(b[i]["correct"])) for i in ids], dtype=np.float64)
    da = np.array([int(bool(d[i]["correct"])) for i in ids], dtype=np.float64)
    return ba, da


def bootstrap_deltas(
    baseline: np.ndarray,
    distill: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate paired-bootstrap samples of the accuracy difference Distill - Baseline."""
    # Pair first, then resample example-level differences so both models use identical draws.
    delta = distill - baseline
    indices = rng.integers(0, delta.size, size=(n_bootstrap, delta.size))
    return delta[indices].mean(axis=1)


def ci95(values: np.ndarray) -> tuple[float, float]:
    """Return the percentile-based 95% confidence interval of bootstrap values."""
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def direction(lo: float, hi: float) -> str:
    """Classify significance from whether the 95% confidence interval excludes zero."""
    if lo > 0:
        return "distill_higher"
    if hi < 0:
        return "baseline_higher"
    return "not_significant"


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write a result table to CSV using an explicit column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_arrays(predictions_dir: Path):
    """Load aligned correctness arrays for every model family and Core PUB task."""
    arrays = {}
    for pair in MODEL_PAIRS:
        for task, phenomenon in CORE_TASKS:
            arrays[(pair["family"], task)] = aligned_arrays(
                predictions_dir,
                pair["baseline_model"],
                pair["distill_model"],
                task,
                phenomenon,
            )
    return arrays


def task_rows(arrays, n_bootstrap: int, seed: int):
    """Compute observed task-level accuracy differences and paired-bootstrap confidence intervals."""
    rows = []
    rng = np.random.default_rng(seed)
    for pair in MODEL_PAIRS:
        for task, phenomenon in CORE_TASKS:
            b, d = arrays[(pair["family"], task)]
            values = bootstrap_deltas(b, d, n_bootstrap, rng)
            lo, hi = ci95(values)
            rows.append(
                {
                    "family": pair["family"],
                    "task": task,
                    "phenomenon": phenomenon,
                    "num_samples": len(b),
                    "baseline_model": pair["baseline_model"],
                    "distill_model": pair["distill_model"],
                    "baseline_accuracy": float(b.mean()),
                    "distill_accuracy": float(d.mean()),
                    "observed_delta": float(d.mean() - b.mean()),
                    "ci_lower_95": lo,
                    "ci_upper_95": hi,
                    "significant_direction": direction(lo, hi),
                    "n_bootstrap": n_bootstrap,
                    "seed": seed,
                }
            )
    return rows


def overall_rows(arrays, n_bootstrap: int, seed: int):
    """Compute the equal-task-weighted Core PUB difference and its paired-bootstrap confidence interval."""
    rows = []
    rng = np.random.default_rng(seed)
    for pair in MODEL_PAIRS:
        observed = []
        boot = []
        for task, _ in CORE_TASKS:
            b, d = arrays[(pair["family"], task)]
            observed.append(float(d.mean() - b.mean()))
            boot.append(bootstrap_deltas(b, d, n_bootstrap, rng))
        # Overall Core PUB uses an equal-weight macro-average across the four selected tasks.
        values = np.vstack(boot).mean(axis=0)
        lo, hi = ci95(values)
        delta = float(np.mean(observed))
        rows.append(
            {
                "family": pair["family"],
                "baseline_model": pair["baseline_model"],
                "distill_model": pair["distill_model"],
                "num_core_tasks": len(CORE_TASKS),
                "core_tasks": ";".join(t for t, _ in CORE_TASKS),
                "observed_core_delta": delta,
                "ci_lower_95": lo,
                "ci_upper_95": hi,
                "significant_direction": direction(lo, hi),
                "n_bootstrap": n_bootstrap,
                "seed": seed,
            }
        )
    return rows


def validate_against_summaries(task_results, overall_results, results_dir: Path) -> None:
    """Cross-check bootstrap point estimates against the deterministic Core PUB summary tables."""
    with (results_dir / "core_task_scores.csv").open("r", encoding="utf-8", newline="") as f:
        deterministic = list(csv.DictReader(f))
    lookup = {(r["model_key"], r["task_key"]): float(r["accuracy"]) for r in deterministic}

    for row in task_results:
        if abs(lookup[(row["baseline_model"], row["task"])] - float(row["baseline_accuracy"])) > 1e-12:
            raise ValueError("Baseline deterministic accuracy validation failed.")
        if abs(lookup[(row["distill_model"], row["task"])] - float(row["distill_accuracy"])) > 1e-12:
            raise ValueError("Distill deterministic accuracy validation failed.")

    with (results_dir / "core_model_comparison.csv").open("r", encoding="utf-8", newline="") as f:
        comparisons = {r["family"]: r for r in csv.DictReader(f)}
    for row in overall_results:
        expected = float(comparisons[row["family"]]["delta_core"])
        if abs(expected - float(row["observed_core_delta"])) > 1e-12:
            raise ValueError("Core overall delta validation failed.")


def main() -> None:
    """Run the final task-level and overall Core PUB paired-bootstrap analysis."""
    args = parse_args()
    predictions_dir = resolve(args.predictions_dir)
    output_dir = resolve(args.output_dir)
    results_dir = resolve(args.results_dir)

    arrays = load_arrays(predictions_dir)
    tasks = task_rows(arrays, args.n_bootstrap, args.seed)
    overall = overall_rows(arrays, args.n_bootstrap, args.seed)
    validate_against_summaries(tasks, overall, results_dir)

    write_csv(
        output_dir / "pub_bootstrap_core_task_level.csv",
        tasks,
        [
            "family", "task", "phenomenon", "num_samples",
            "baseline_model", "distill_model",
            "baseline_accuracy", "distill_accuracy", "observed_delta",
            "ci_lower_95", "ci_upper_95", "significant_direction",
            "n_bootstrap", "seed",
        ],
    )
    write_csv(
        output_dir / "pub_bootstrap_core_overall.csv",
        overall,
        [
            "family", "baseline_model", "distill_model",
            "num_core_tasks", "core_tasks", "observed_core_delta",
            "ci_lower_95", "ci_upper_95", "significant_direction",
            "n_bootstrap", "seed",
        ],
    )

    print(f"Wrote final Core task bootstrap: {output_dir / 'pub_bootstrap_core_task_level.csv'}")
    print(f"Wrote final Core overall bootstrap: {output_dir / 'pub_bootstrap_core_overall.csv'}")
    print(f"Bootstrap samples: {args.n_bootstrap}; seed: {args.seed}")


if __name__ == "__main__":
    main()
