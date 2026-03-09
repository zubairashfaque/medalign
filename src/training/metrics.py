"""Training-time metric computation."""

import numpy as np


def compute_sft_metrics(eval_pred) -> dict[str, float]:
    """Compute metrics for SFT evaluation.

    Args:
        eval_pred: EvalPrediction with predictions and label_ids.

    Returns:
        Dictionary of metric values.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Compute accuracy on non-padding tokens
    mask = labels != -100
    correct = (predictions[mask] == labels[mask]).sum()
    total = mask.sum()
    accuracy = correct / total if total > 0 else 0.0

    return {"accuracy": float(accuracy)}


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss.

    Args:
        loss: Cross-entropy loss value.

    Returns:
        Perplexity value.
    """
    return float(np.exp(loss))
