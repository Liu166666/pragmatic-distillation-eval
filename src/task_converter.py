"""Convert selected raw PUB tasks into the unified evaluation schema.

The final thesis uses T4 (Implicature), T12 (Presupposition), T13 (Deixis), and
T14 (Reference). Each converted sample contains a context, explicit candidate
interpretations, and a zero-based gold label for likelihood-based scoring.
"""

from __future__ import annotations

from typing import Any


YES_VALUES = {"yes", "y", "true"}


def _first_present(record: dict[str, Any], keys: list[str]) -> Any:
    """Return the first non-empty value found among alternative field names in a raw record."""
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _sample_id(record: dict[str, Any], index: int, task_name: str) -> str:
    """Return a stable sample identifier, falling back to a task-specific index when needed."""
    value = _first_present(record, ["id", "uid", "sample_id", "example_id"])
    return str(value) if value is not None else f"{task_name}_{index}"


def _answer(record: dict[str, Any]) -> Any:
    """Extract the gold answer from the alternative answer-field names used across PUB task files."""
    return _first_present(
        record,
        [
            "answer",
            "correct_answer",
            "correct answer",
            "correct",
            "gold",
            "gold_answer",
            "label",
            "target",
        ],
    )


def _normalize_text(value: Any) -> str:
    """Normalize scalar, list, or dictionary values into deterministic plain text."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(_normalize_text(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        return "\n".join(
            f"{key}: {_normalize_text(item)}"
            for key, item in value.items()
            if item not in (None, "")
        )
    return str(value).strip()


def _context_with_candidate_prompt(text: str) -> str:
    """Append the fixed candidate-introduction prompt used before scoring candidate interpretations."""
    text = text.strip()
    # The same delimiter is used for every candidate so only candidate content varies.
    return f"{text}\n\nCandidate Interpretation:\n" if text else "Candidate Interpretation:\n"


def _join_fields(record: dict[str, Any], keys: list[str]) -> str:
    """Join selected non-empty context fields while preserving their first occurrence."""
    parts: list[str] = []
    seen: set[str] = set()
    for key in keys:
        text = _normalize_text(record.get(key))
        if text and text not in seen:
            parts.append(text)
            seen.add(text)
    return "\n\n".join(parts)


def _make_sample(
    *,
    record: dict[str, Any],
    index: int,
    task: str,
    phenomenon: str,
    context: str,
    candidates: list[str],
    label: int,
) -> dict[str, Any]:
    """Construct one converted PUB sample in the unified evaluation schema."""
    return {
        "id": _sample_id(record, index, task),
        "task": task,
        "phenomenon": phenomenon,
        "context": _context_with_candidate_prompt(context),
        "candidates": candidates,
        "label": label,
        "answer_text": candidates[label],
    }


def _options(record: dict[str, Any]) -> list[str]:
    """Read and normalize the candidate options from a raw PUB multiple-choice sample."""
    raw_options = _first_present(record, ["options", "choices", "candidates"])
    if raw_options is None:
        raise ValueError("Task 4 sample is missing options/choices/candidates.")
    if isinstance(raw_options, dict):
        return [_normalize_text(value) for _, value in sorted(raw_options.items())]
    if isinstance(raw_options, list):
        return [_normalize_text(option) for option in raw_options]
    raise ValueError(f"Unsupported options format: {type(raw_options).__name__}")


def _option_label(options: list[str], answer: Any) -> int:
    """Map a raw gold answer representation to a zero-based candidate index."""
    if isinstance(answer, int):
        if 0 <= answer < len(options):
            return answer
        if 1 <= answer <= len(options):
            return answer - 1

    answer_text = _normalize_text(answer)
    if not answer_text:
        raise ValueError("Task 4 sample is missing a correct answer.")

    if answer_text.isdigit():
        numeric_answer = int(answer_text)
        if 0 <= numeric_answer < len(options):
            return numeric_answer
        if 1 <= numeric_answer <= len(options):
            return numeric_answer - 1

    answer_upper = answer_text.upper()
    if len(answer_upper) == 1 and "A" <= answer_upper <= "Z":
        candidate_index = ord(answer_upper) - ord("A")
        if 0 <= candidate_index < len(options):
            return candidate_index

    normalized_options = [option.strip().lower() for option in options]
    normalized_answer = answer_text.strip().lower()
    if normalized_answer in normalized_options:
        return normalized_options.index(normalized_answer)

    raise ValueError(f"Correct answer {answer_text!r} was not found in options.")



def convert_task_4(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert PUB Task 4 implicature samples."""
    converted = []
    for index, record in enumerate(records):
        candidates = _options(record)
        label = _option_label(candidates, _answer(record))
        context = _join_fields(record, ["pretext", "context", "story", "question"])
        converted.append(
            _make_sample(
                record=record,
                index=index,
                task="task_4",
                phenomenon="Implicature",
                context=context,
                candidates=candidates,
                label=label,
            )
        )
    return converted



def convert_task_12(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert PUB Task 12 presupposition samples."""
    candidates = [
        "The assumption is valid.",
        "The assumption is invalid.",
    ]
    converted = []
    for index, record in enumerate(records):
        answer = _normalize_text(_answer(record)).lower()
        label = 0 if answer == "valid" else 1
        context = _join_fields(record, ["pretext", "context", "statement", "question"])
        converted.append(
            _make_sample(
                record=record,
                index=index,
                task="task_12",
                phenomenon="Presupposition",
                context=context,
                candidates=candidates,
                label=label,
            )
        )
    return converted


def convert_task_13(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert PUB Task 13 deixis samples."""
    candidates = [
        "Yes, the statement is true.",
        "No, the statement is false.",
    ]
    converted = []
    for index, record in enumerate(records):
        answer = _normalize_text(_answer(record)).lower()
        label = 0 if answer in YES_VALUES else 1
        context = _join_fields(record, ["story", "context", "pretext", "question", "statement"])
        converted.append(
            _make_sample(
                record=record,
                index=index,
                task="task_13",
                phenomenon="Deixis",
                context=context,
                candidates=candidates,
                label=label,
            )
        )
    return converted


def convert_task_14(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert PUB Task 14 reference via metonymy samples."""
    converted = []
    for index, record in enumerate(records):
        candidates = _options(record)
        label = _option_label(candidates, _answer(record))
        context = _join_fields(record, ["pretext", "context", "story", "question"])
        converted.append(
            _make_sample(
                record=record,
                index=index,
                task="task_14",
                phenomenon="Reference",
                context=context,
                candidates=candidates,
                label=label,
            )
        )
    return converted


CONVERTERS = {
    "task_4": convert_task_4,
    "task_12": convert_task_12,
    "task_13": convert_task_13,
    "task_14": convert_task_14,
}
