"""Convert raw PUB task JSONL files into the unified project format."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import read_jsonl, write_jsonl
from src.task_converter import CONVERTERS


TASKS = ["task_4", "task_12", "task_13", "task_14"]


def convert_all(raw_dir: Path, processed_dir: Path) -> None:
    """Convert each active raw PUB task into the unified candidate-scoring format."""
    for task in TASKS:
        input_path = raw_dir / f"{task}.jsonl"
        output_path = processed_dir / f"{task}_converted.jsonl"

        if not input_path.exists():
            print(f"Skipping {task}: missing input file {input_path}")
            continue

        records = read_jsonl(input_path)
        converted = CONVERTERS[task](records)
        write_jsonl(converted, output_path)
        print(f"Converted {len(converted)} records for {task}: {output_path}")


def main() -> None:
    """Convert all four active PUB Core tasks from data/raw to data/processed."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    convert_all(raw_dir, processed_dir)


if __name__ == "__main__":
    main()
