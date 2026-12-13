"""Evaluation loop for converted PUB tasks.

Each sample contains a shared context, predefined candidate interpretations,
and a gold candidate index. The evaluator selects the candidate with the
highest length-normalized conditional log-likelihood and records both scores
and correctness for downstream statistical analysis.
"""

from __future__ import annotations

from typing import Any

from tqdm import tqdm

from src.scoring import score_candidates


def evaluate_task(
    model,
    tokenizer,
    samples: list[dict[str, Any]],
    max_samples: int | None = None,
    device=None,
) -> tuple[list[dict[str, Any]], float]:
    """Evaluate a converted PUB task with sequence log-likelihood scoring."""
    if max_samples is not None:
        samples = samples[:max_samples]

    predictions: list[dict[str, Any]] = []
    correct_count = 0

    for sample in tqdm(samples, desc="Evaluating", unit="sample"):
        scores = score_candidates(
            model=model,
            tokenizer=tokenizer,
            context=sample["context"],
            candidates=sample["candidates"],
            device=device,
        )
        # Top-1 prediction is the candidate with the highest normalized log-likelihood.
        prediction = max(range(len(scores)), key=scores.__getitem__)
        label = int(sample["label"])
        correct = prediction == label
        correct_count += int(correct)

        predictions.append(
            {
                "id": sample["id"],
                "task": sample["task"],
                "phenomenon": sample["phenomenon"],
                "label": label,
                "prediction": prediction,
                "correct": correct,
                "scores": scores,
                "candidates": sample["candidates"],
                "answer_text": sample["answer_text"],
            }
        )

    accuracy = correct_count / len(samples) if samples else 0.0
    return predictions, accuracy
