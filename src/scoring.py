"""Sequence log-likelihood scoring used for the PUB evaluation.

Candidate interpretations are appended to the same context and scored only on
their candidate tokens. Token log-probabilities are averaged over candidate
length so that candidates with different token counts remain comparable.
"""

from __future__ import annotations

import torch


def _infer_device(model: torch.nn.Module) -> torch.device:
    """Infer the device on which the model parameters are located."""
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def compute_normalized_log_likelihood(
    model: torch.nn.Module,
    tokenizer,
    context: str,
    candidate: str,
    device: torch.device | str | None = None,
) -> float:
    """Compute normalized conditional sequence log-likelihood for a candidate."""
    device = torch.device(device) if device is not None else _infer_device(model)

    context_ids = tokenizer(context, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ]
    candidate_ids = tokenizer(candidate, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ]

    if candidate_ids.shape[1] == 0:
        raise ValueError("Candidate must contain at least one token.")
    if context_ids.shape[1] == 0:
        raise ValueError("Context must contain at least one token for causal scoring.")

    # The context conditions the model; only the appended candidate tokens are scored.
    input_ids = torch.cat([context_ids, candidate_ids], dim=1).to(device)
    context_length = context_ids.shape[1]
    candidate_length = candidate_ids.shape[1]

    with torch.no_grad():
        logits = model(input_ids).logits
        log_probs = torch.log_softmax(logits, dim=-1)

        # Causal LMs predict token i from logits at position i - 1.
        # Candidate tokens begin at context_length, so their predictive logits are
        # positions context_length - 1 through context_length + candidate_length - 2.
        start = context_length - 1
        end = start + candidate_length
        candidate_log_probs = log_probs[:, start:end, :]
        target_ids = input_ids[:, context_length : context_length + candidate_length]

        token_log_probs = candidate_log_probs.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1),
        ).squeeze(-1)

    # Mean token log-probability implements the thesis length normalization.
    return float(token_log_probs.mean().item())


def score_candidates(
    model: torch.nn.Module,
    tokenizer,
    context: str,
    candidates: list[str],
    device: torch.device | str | None = None,
) -> list[float]:
    """Score each candidate with normalized conditional log-likelihood."""
    return [
        compute_normalized_log_likelihood(
            model=model,
            tokenizer=tokenizer,
            context=context,
            candidate=candidate,
            device=device,
        )
        for candidate in candidates
    ]
