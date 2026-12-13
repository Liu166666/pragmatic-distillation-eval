"""Data loading helpers for PUB task conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> None:
    """Create the parent directory for a file path, or the directory itself."""
    path = Path(path)
    directory = path.parent if path.suffix else path
    if directory:
        directory.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file and return a list of dictionaries."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} in {path} is not a JSON object.")
            records.append(record)
    return records


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write a list of dictionaries to a JSONL file."""
    ensure_dir(path)
    with Path(path).open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
