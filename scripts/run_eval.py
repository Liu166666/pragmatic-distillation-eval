"""Run sequence log-likelihood evaluation on a converted PUB task."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import read_jsonl, write_jsonl
from src.evaluator import evaluate_task
from src.model_loader import get_model_name_from_config, load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    """Parse command-line options for one PUB model-task evaluation run."""
    parser = argparse.ArgumentParser(
        description="Evaluate a model on a converted PUB task."
    )
    parser.add_argument("--model", required=True, help="Model key in config.yaml.")
    parser.add_argument("--task", required=True, help="Task key in config.yaml.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional maximum number of samples to evaluate.",
    )
    parser.add_argument(
        "--output_dir",
        default="results/raw_predictions",
        help="Directory for raw prediction JSONL outputs.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    """Load the YAML project configuration."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_task_file_from_config(config: dict[str, Any], config_path: Path, task_key: str) -> Path:
    """Resolve the processed data file associated with a configured PUB task."""
    tasks = config.get("tasks")
    if not isinstance(tasks, dict):
        raise KeyError(f"No 'tasks' section found in config file: {config_path}")

    if task_key not in tasks:
        available = ", ".join(sorted(tasks)) or "none"
        raise KeyError(
            f"Task key {task_key!r} not found in {config_path}. "
            f"Available task keys: {available}"
        )

    task_config = tasks[task_key]
    if not isinstance(task_config, dict) or "file" not in task_config:
        raise KeyError(
            f"Task key {task_key!r} must map to a dictionary containing a 'file' field."
        )

    task_file = Path(task_config["file"])
    if not task_file.is_absolute():
        task_file = PROJECT_ROOT / task_file
    return task_file


def get_load_in_4bit(config: dict[str, Any], model_key: str, model_name: str) -> bool:
    """Determine whether 4-bit loading should be used, disabling it for lightweight debug models."""
    evaluation_config = config.get("evaluation", {})
    load_in_4bit = False
    if isinstance(evaluation_config, dict):
        load_in_4bit = bool(evaluation_config.get("load_in_4bit", False))

    debug_model_names = {"gpt2", "sshleifer/tiny-gpt2"}
    if "debug" in model_key.lower() or model_name in debug_model_names:
        return False

    return load_in_4bit


def main() -> None:
    """Run one configured PUB evaluation and write per-example predictions."""
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config = load_config(config_path)
    model_name = get_model_name_from_config(config_path, args.model)
    load_in_4bit = get_load_in_4bit(config, args.model, model_name)
    task_file = get_task_file_from_config(config, config_path, args.task)

    print(f"Model key: {args.model}")
    print(f"Model name: {model_name}")
    print(f"Task key: {args.task}")

    samples = read_jsonl(task_file)
    model, tokenizer = load_model_and_tokenizer(
        model_name,
        load_in_4bit=load_in_4bit,
    )
    predictions, accuracy = evaluate_task(
        model=model,
        tokenizer=tokenizer,
        samples=samples,
        max_samples=args.max_samples,
    )

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_path = output_dir / f"{args.model}_{args.task}.jsonl"
    write_jsonl(predictions, output_path)

    print(f"Evaluated samples: {len(predictions)}")
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
