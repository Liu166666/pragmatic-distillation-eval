"""Summarize final-scope PUB prediction files into Core result tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    compute_core_model_comparisons,
    compute_core_phenomenon_scores,
    compute_core_pragmatics_scores,
    summarize_prediction_files,
    write_core_outputs,
)


def parse_args() -> argparse.Namespace:
    """Parse paths used to summarize the final Core PUB prediction files."""
    parser = argparse.ArgumentParser(description="Summarize final Core PUB results.")
    parser.add_argument(
        "--predictions_dir",
        default="results/raw_predictions",
        help="Directory containing final PUB prediction JSONL files.",
    )
    parser.add_argument(
        "--results_dir",
        default="results",
        help="Directory where final Core summary CSV files are written.",
    )
    return parser.parse_args()


def resolve(path: str) -> Path:
    """Resolve a project-relative path against the repository root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main() -> None:
    """Aggregate final PUB predictions into the thesis result tables."""
    args = parse_args()
    predictions_dir = resolve(args.predictions_dir)
    results_dir = resolve(args.results_dir)

    task_rows = summarize_prediction_files(predictions_dir)
    phenomenon_rows = compute_core_phenomenon_scores(task_rows)
    core_rows = compute_core_pragmatics_scores(task_rows)
    comparison_rows = compute_core_model_comparisons(core_rows)

    write_core_outputs(
        task_rows=task_rows,
        phenomenon_rows=phenomenon_rows,
        core_rows=core_rows,
        comparison_rows=comparison_rows,
        results_dir=results_dir,
    )

    print(f"Final Core PUB task rows: {len(task_rows)}")
    print(f"Wrote: {results_dir / 'core_task_scores.csv'}")
    print(f"Wrote: {results_dir / 'core_phenomenon_scores.csv'}")
    print(f"Wrote: {results_dir / 'core_pragmatics_scores.csv'}")
    print(f"Wrote: {results_dir / 'core_model_comparison.csv'}")


if __name__ == "__main__":
    main()
