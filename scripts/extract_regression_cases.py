"""Extract Core PUB transitions and cases for qualitative error analysis."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODEL_PAIRS = [
    {
        "family": "Qwen",
        "baseline_model": "qwen_math_7b",
        "distill_model": "distill_qwen_7b",
    },
    {
        "family": "Llama",
        "baseline_model": "llama_8b",
        "distill_model": "distill_llama_8b",
    },
]

CORE_TASKS = [
    ("task_4", "Implicature"),
    ("task_12", "Presupposition"),
    ("task_13", "Deixis"),
    ("task_14", "Reference"),
]

FOCUS_TASKS = {"task_4"}

TRANSITION_FIELDNAMES = [
    "family",
    "task",
    "phenomenon",
    "num_samples",
    "both_correct",
    "regression",
    "improvement",
    "both_wrong",
    "both_correct_rate",
    "regression_rate",
    "improvement_rate",
    "both_wrong_rate",
    "baseline_accuracy",
    "distill_accuracy",
    "delta_accuracy",
]

CASE_FIELDNAMES = [
    "family",
    "task",
    "phenomenon",
    "id",
    "context",
    "candidates",
    "gold_label",
    "gold_text",
    "baseline_prediction",
    "baseline_prediction_text",
    "baseline_scores",
    "distill_prediction",
    "distill_prediction_text",
    "distill_scores",
    "case_type",
    "baseline_gold_score",
    "distill_gold_score",
    "baseline_prediction_score",
    "distill_prediction_score",
    "baseline_gold_margin",
    "distill_gold_margin",
]

PRIMARY_SUMMARY_FIELDNAMES = [
    "family",
    "task",
    "phenomenon",
    "num_samples",
    "regression_count",
    "regression_rate",
    "improvement_count",
    "improvement_rate",
    "net_change_count",
    "delta_accuracy",
]

MANUAL_SAMPLE_FIELDNAMES = [
    "family",
    "task",
    "phenomenon",
    "id",
    "context",
    "candidates",
    "gold_text",
    "baseline_prediction_text",
    "distill_prediction_text",
    "baseline_scores",
    "distill_scores",
    "error_type",
    "analysis_notes",
    "confidence",
]

def parse_args() -> argparse.Namespace:
    """Parse command-line options for Core PUB transition and regression-case extraction."""
    parser = argparse.ArgumentParser(
        description="Verify the historical T4 sample and extract final T4 transitions."
    )
    parser.add_argument(
        "--predictions_dir",
        default="results/raw_predictions",
        help="Directory containing raw PUB prediction JSONL files.",
    )
    parser.add_argument(
        "--processed_dir",
        default="data/processed",
        help="Directory containing converted PUB task JSONL files.",
    )
    parser.add_argument(
        "--output_dir",
        default="recomputed/error_analysis",
        help="Directory where error analysis files are written.",
    )
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file and validate that each non-empty line contains a JSON object."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} in {path} is not a JSON object.")
            records.append(record)
    return records


def records_by_id(
    records: list[dict[str, Any]],
    path: Path,
    expected_task: str,
    expected_phenomenon: str,
) -> dict[str, dict[str, Any]]:
    """Index records by sample ID while checking uniqueness and required task metadata."""
    indexed: dict[str, dict[str, Any]] = {}
    for line_number, record in enumerate(records, start=1):
        if record.get("task") != expected_task:
            raise ValueError(
                f"{path}:{line_number} has task={record.get('task')!r}; "
                f"expected {expected_task!r}."
            )
        if record.get("phenomenon") != expected_phenomenon:
            raise ValueError(
                f"{path}:{line_number} has phenomenon={record.get('phenomenon')!r}; "
                f"expected {expected_phenomenon!r}."
            )
        if "id" not in record:
            raise ValueError(f"Missing id field in file: {path}")
        record_id = str(record["id"])
        if record_id in indexed:
            raise ValueError(f"Duplicate id {record_id!r} in file: {path}")
        indexed[record_id] = record
    return indexed


def sorted_ids(ids: set[str]) -> list[str]:
    """Return deterministic sample-ID ordering for aligned comparisons."""
    return sorted(
        ids,
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )


def validate_alignment(
    baseline_by_id: dict[str, dict[str, Any]],
    distill_by_id: dict[str, dict[str, Any]],
    processed_by_id: dict[str, dict[str, Any]],
    task_key: str,
    family: str,
) -> list[str]:
    """Verify that baseline, distilled, and processed records refer to the same sample IDs."""
    baseline_ids = set(baseline_by_id)
    distill_ids = set(distill_by_id)
    processed_ids = set(processed_by_id)

    if baseline_ids != distill_ids:
        missing_in_distill = sorted_ids(baseline_ids - distill_ids)
        missing_in_baseline = sorted_ids(distill_ids - baseline_ids)
        details = []
        if missing_in_distill:
            details.append(
                "ids missing in distill predictions: "
                + ", ".join(missing_in_distill[:10])
            )
        if missing_in_baseline:
            details.append(
                "ids missing in baseline predictions: "
                + ", ".join(missing_in_baseline[:10])
            )
        raise ValueError(
            f"Prediction ids do not align for {family} {task_key}: "
            + "; ".join(details)
        )

    missing_processed = sorted_ids(baseline_ids - processed_ids)
    if missing_processed:
        raise ValueError(
            f"Processed data is missing ids for {family} {task_key}: "
            + ", ".join(missing_processed[:10])
        )

    return sorted_ids(baseline_ids)


def validate_sample_fields(
    processed: dict[str, Any],
    baseline: dict[str, Any],
    distill: dict[str, Any],
    family: str,
    task_key: str,
    record_id: str,
) -> None:
    """Validate the fields needed to reconstruct gold labels, predictions, and candidate texts."""
    for source_name, prediction in [
        ("baseline", baseline),
        ("distill", distill),
    ]:
        if prediction.get("label") != processed.get("label"):
            raise ValueError(
                f"Label mismatch for {family} {task_key} id={record_id} "
                f"between processed and {source_name} prediction."
            )
        if prediction.get("candidates") != processed.get("candidates"):
            raise ValueError(
                f"Candidate mismatch for {family} {task_key} id={record_id} "
                f"between processed and {source_name} prediction."
            )


def prediction_text(candidates: list[Any], prediction: Any) -> str:
    """Return the textual candidate selected by a prediction index."""
    if isinstance(prediction, int) and 0 <= prediction < len(candidates):
        return str(candidates[prediction])
    raise ValueError(f"Invalid prediction index {prediction!r} for candidates.")


def score_at(scores: Any, index: Any) -> float | None:
    """Return a candidate score when the score list and index are valid."""
    if not isinstance(scores, list) or not isinstance(index, int):
        return None
    if not 0 <= index < len(scores):
        return None
    return float(scores[index])


def gold_margin(scores: Any, gold_label: Any) -> float | None:
    """Compute the gold candidate's score margin over the strongest non-gold candidate."""
    if not isinstance(scores, list) or not isinstance(gold_label, int):
        return None
    if not 0 <= gold_label < len(scores) or len(scores) <= 1:
        return None
    gold_score = float(scores[gold_label])
    wrong_scores = [float(score) for index, score in enumerate(scores) if index != gold_label]
    return gold_score - max(wrong_scores)


def make_case_record(
    *,
    family: str,
    task_key: str,
    phenomenon: str,
    record_id: str,
    processed: dict[str, Any],
    baseline: dict[str, Any],
    distill: dict[str, Any],
    case_type: str,
) -> dict[str, Any]:
    """Create a detailed regression or improvement record for qualitative inspection."""
    candidates = processed["candidates"]
    gold_label = processed["label"]
    baseline_prediction = baseline["prediction"]
    distill_prediction = distill["prediction"]

    return {
        "family": family,
        "task": task_key,
        "phenomenon": phenomenon,
        "id": record_id,
        "context": processed["context"],
        "candidates": candidates,
        "gold_label": gold_label,
        "gold_text": candidates[gold_label],
        "baseline_prediction": baseline_prediction,
        "baseline_prediction_text": prediction_text(candidates, baseline_prediction),
        "baseline_scores": baseline.get("scores"),
        "distill_prediction": distill_prediction,
        "distill_prediction_text": prediction_text(candidates, distill_prediction),
        "distill_scores": distill.get("scores"),
        "case_type": case_type,
        "baseline_gold_score": score_at(baseline.get("scores"), gold_label),
        "distill_gold_score": score_at(distill.get("scores"), gold_label),
        "baseline_prediction_score": score_at(baseline.get("scores"), baseline_prediction),
        "distill_prediction_score": score_at(distill.get("scores"), distill_prediction),
        "baseline_gold_margin": gold_margin(baseline.get("scores"), gold_label),
        "distill_gold_margin": gold_margin(distill.get("scores"), gold_label),
    }


def rate(count: int, total: int) -> float:
    """Return count / total, using 0.0 when total is zero."""
    return count / total if total else 0.0


def collect_outputs(
    predictions_dir: Path,
    processed_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Align model predictions, classify correctness transitions, and collect regression/improvement cases."""
    transition_rows: list[dict[str, Any]] = []
    regression_cases: list[dict[str, Any]] = []
    improvement_cases: list[dict[str, Any]] = []

    for pair in MODEL_PAIRS:
        for task_key, phenomenon in CORE_TASKS:
            baseline_path = predictions_dir / f"{pair['baseline_model']}_{task_key}.jsonl"
            distill_path = predictions_dir / f"{pair['distill_model']}_{task_key}.jsonl"
            processed_path = processed_dir / f"{task_key}_converted.jsonl"

            baseline_by_id = records_by_id(
                read_jsonl(baseline_path),
                baseline_path,
                task_key,
                phenomenon,
            )
            distill_by_id = records_by_id(
                read_jsonl(distill_path),
                distill_path,
                task_key,
                phenomenon,
            )
            processed_by_id = records_by_id(
                read_jsonl(processed_path),
                processed_path,
                task_key,
                phenomenon,
            )
            aligned_ids = validate_alignment(
                baseline_by_id,
                distill_by_id,
                processed_by_id,
                task_key,
                pair["family"],
            )

            both_correct = 0
            regression = 0
            improvement = 0
            both_wrong = 0

            for record_id in aligned_ids:
                processed = processed_by_id[record_id]
                baseline = baseline_by_id[record_id]
                distill = distill_by_id[record_id]
                validate_sample_fields(
                    processed,
                    baseline,
                    distill,
                    pair["family"],
                    task_key,
                    record_id,
                )

                baseline_correct = bool(baseline.get("correct"))
                distill_correct = bool(distill.get("correct"))
                # Partition each aligned example into one of four correctness transitions.
                if baseline_correct and distill_correct:
                    both_correct += 1
                elif baseline_correct and not distill_correct:
                    regression += 1
                    regression_cases.append(
                        make_case_record(
                            family=pair["family"],
                            task_key=task_key,
                            phenomenon=phenomenon,
                            record_id=record_id,
                            processed=processed,
                            baseline=baseline,
                            distill=distill,
                            case_type="regression",
                        )
                    )
                elif not baseline_correct and distill_correct:
                    improvement += 1
                    improvement_cases.append(
                        make_case_record(
                            family=pair["family"],
                            task_key=task_key,
                            phenomenon=phenomenon,
                            record_id=record_id,
                            processed=processed,
                            baseline=baseline,
                            distill=distill,
                            case_type="improvement",
                        )
                    )
                else:
                    both_wrong += 1

            num_samples = len(aligned_ids)
            baseline_accuracy = rate(both_correct + regression, num_samples)
            distill_accuracy = rate(both_correct + improvement, num_samples)
            delta_accuracy = distill_accuracy - baseline_accuracy
            transition_sum = both_correct + regression + improvement + both_wrong
            transition_delta = rate(improvement - regression, num_samples)

            if transition_sum != num_samples:
                raise ValueError(
                    f"Transition counts do not sum to N for {pair['family']} {task_key}."
                )
            if abs(delta_accuracy - transition_delta) > 1e-12:
                raise ValueError(
                    f"Delta validation failed for {pair['family']} {task_key}: "
                    f"{delta_accuracy!r} vs {transition_delta!r}."
                )

            transition_rows.append(
                {
                    "family": pair["family"],
                    "task": task_key,
                    "phenomenon": phenomenon,
                    "num_samples": num_samples,
                    "both_correct": both_correct,
                    "regression": regression,
                    "improvement": improvement,
                    "both_wrong": both_wrong,
                    "both_correct_rate": rate(both_correct, num_samples),
                    "regression_rate": rate(regression, num_samples),
                    "improvement_rate": rate(improvement, num_samples),
                    "both_wrong_rate": rate(both_wrong, num_samples),
                    "baseline_accuracy": baseline_accuracy,
                    "distill_accuracy": distill_accuracy,
                    "delta_accuracy": delta_accuracy,
                }
            )

    return transition_rows, regression_cases, improvement_cases


def make_primary_summary(transition_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize regression and improvement counts for the final error-analysis task T4."""
    rows = []
    for row in transition_rows:
        if row["task"] not in FOCUS_TASKS:
            continue
        net_change_count = int(row["improvement"]) - int(row["regression"])
        rows.append(
            {
                "family": row["family"],
                "task": row["task"],
                "phenomenon": row["phenomenon"],
                "num_samples": row["num_samples"],
                "regression_count": row["regression"],
                "regression_rate": row["regression_rate"],
                "improvement_count": row["improvement"],
                "improvement_rate": row["improvement_rate"],
                "net_change_count": net_change_count,
                "delta_accuracy": net_change_count / int(row["num_samples"]),
            }
        )
    return rows


def csv_value(value: Any) -> Any:
    """Serialize structured values into stable CSV-compatible representations."""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float):
        return repr(value)
    if value is None:
        return ""
    return value


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write case records to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> None:
    """Write tabular analysis rows to CSV with explicit field ordering."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fieldnames})


def validate_case_types(
    regression_cases: list[dict[str, Any]],
    improvement_cases: list[dict[str, Any]],
) -> None:
    """Verify that regression and improvement records satisfy their defining correctness predicates."""
    for case in regression_cases:
        if case["case_type"] != "regression":
            raise ValueError(f"Unexpected regression case_type: {case['case_type']!r}")
        if case["baseline_prediction"] != case["gold_label"]:
            raise ValueError(f"Regression case baseline not gold: {case}")
        if case["distill_prediction"] == case["gold_label"]:
            raise ValueError(f"Regression case distill is gold: {case}")

    for case in improvement_cases:
        if case["case_type"] != "improvement":
            raise ValueError(f"Unexpected improvement case_type: {case['case_type']!r}")
        if case["baseline_prediction"] == case["gold_label"]:
            raise ValueError(f"Improvement case baseline is gold: {case}")
        if case["distill_prediction"] != case["gold_label"]:
            raise ValueError(f"Improvement case distill not gold: {case}")


def print_transition_counts(rows: list[dict[str, Any]]) -> None:
    """Print Core PUB correctness-transition counts for a quick sanity check."""
    print("Core transition counts:")
    for row in rows:
        print(
            f"{row['family']} {row['task']} {row['phenomenon']} "
            f"N={row['num_samples']} both_correct={row['both_correct']} "
            f"regression={row['regression']} improvement={row['improvement']} "
            f"both_wrong={row['both_wrong']} delta={row['delta_accuracy']}"
        )


def print_focus_counts(rows: list[dict[str, Any]]) -> None:
    """Print regression-versus-improvement counts for T4 and T12."""
    print("Primary Task 4/12 regression vs improvement:")
    for row in rows:
        print(
            f"{row['family']} {row['task']} regression={row['regression_count']} "
            f"improvement={row['improvement_count']} delta={row['delta_accuracy']}"
        )


def print_first_manual_cases(rows: list[dict[str, Any]], count: int = 3) -> None:
    """Print a few sampled cases for manual inspection after extraction."""
    print("First sampled manual-analysis cases:")
    for row in rows[:count]:
        print(json.dumps(
            {
                "family": row["family"],
                "task": row["task"],
                "id": row["id"],
                "context": row["context"],
                "candidates": row["candidates"],
                "gold_text": row["gold_text"],
                "baseline_prediction_text": row["baseline_prediction_text"],
                "distill_prediction_text": row["distill_prediction_text"],
            },
            ensure_ascii=False,
            indent=2,
        ))


def historical_sample_keys(regression_cases):
    """Recreate historical two-stage draws, consuming T12 RNG draws for fidelity."""
    groups = [(p['family'], task) for p in MODEL_PAIRS for task in ('task_4','task_12')]
    pools = {g: [r for r in regression_cases if (r['family'],r['task']) == g] for g in groups}
    first_rng, second_rng = random.Random(42), random.Random(43)
    first = {g: first_rng.sample(pools[g],20) for g in groups}
    second = {}
    for g in groups:
        excluded = {str(r['id']) for r in first[g]}
        remaining = sorted((r for r in pools[g] if str(r['id']) not in excluded), key=lambda r:str(r['id']))
        second[g] = second_rng.sample(remaining,40)
    return {(r['family'],str(r['id'])) for g in groups if g[1]=='task_4' for r in first[g]+second[g]}


def main():
    args = parse_args()
    transitions, regressions, improvements = collect_outputs(resolve_path(args.predictions_dir), resolve_path(args.processed_dir))
    validate_case_types(regressions, improvements)
    target = resolve_path(args.output_dir)
    expected = historical_sample_keys(regressions)
    master = PROJECT_ROOT / 'results/error_analysis/manual_error_annotation_120_T4.csv'
    with master.open(encoding='utf-8-sig', newline='') as f:
        observed = {(r['family'],str(r['id'])) for r in csv.DictReader(f)}
    if expected != observed:
        raise ValueError(f'Historical sample mismatch: {expected-observed}; {observed-expected}')
    write_csv([r for r in transitions if r['task']=='task_4'], target/'core_transition_counts.csv', TRANSITION_FIELDNAMES)
    write_jsonl([r for r in regressions if r['task']=='task_4'], target/'core_regression_cases.jsonl')
    write_jsonl([r for r in improvements if r['task']=='task_4'], target/'core_improvement_cases.jsonl')
    write_csv(make_primary_summary(transitions),target/'primary_regression_summary.csv',PRIMARY_SUMMARY_FIELDNAMES)
    print('Verified 120 historical T4 sample IDs; manual annotations are not overwritten.')

if __name__ == '__main__':
    main()
