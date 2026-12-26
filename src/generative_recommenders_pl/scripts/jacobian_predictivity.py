"""Metrics for actual and linear changes of catalogue-centered logits."""

import torch


def change_metrics(actual, predicted):
    """The relative error uses the actual change norm as its denominator."""
    actual_norm = float(actual.norm())
    predicted_norm = float(predicted.norm())
    error = float((actual - predicted).norm())
    cosine = None
    if actual_norm > 0 and predicted_norm > 0:
        cosine = float(torch.dot(actual / actual_norm, predicted / predicted_norm))
        cosine = max(-1.0, min(1.0, cosine))
    return dict(
        actual_l2_norm=actual_norm,
        predicted_l2_norm=predicted_norm,
        relative_l2_error=error / actual_norm if actual_norm > 0 else None,
        cosine_similarity=cosine,
    )
