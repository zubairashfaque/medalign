"""Evaluation metrics for medical QA benchmarking."""

import numpy as np
from loguru import logger


def accuracy(predictions: list[str], references: list[str]) -> float:
    """Compute accuracy (exact match) between predictions and references.

    Args:
        predictions: List of predicted answers.
        references: List of reference answers.

    Returns:
        Accuracy score (0.0 to 1.0).
    """
    if not predictions:
        return 0.0
    correct = sum(
        pred.strip().lower() == ref.strip().lower() for pred, ref in zip(predictions, references)
    )
    return correct / len(predictions)


def macro_f1(predictions: list[str], references: list[str], labels: list[str]) -> float:
    """Compute macro-averaged F1 score.

    Args:
        predictions: List of predicted labels.
        references: List of reference labels.
        labels: List of unique label strings.

    Returns:
        Macro-averaged F1 score.
    """
    f1_scores = []
    for label in labels:
        tp = sum(
            1
            for p, r in zip(predictions, references)
            if p.strip().lower() == label and r.strip().lower() == label
        )
        fp = sum(
            1
            for p, r in zip(predictions, references)
            if p.strip().lower() == label and r.strip().lower() != label
        )
        fn = sum(
            1
            for p, r in zip(predictions, references)
            if p.strip().lower() != label and r.strip().lower() == label
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    return np.mean(f1_scores) if f1_scores else 0.0


def rouge_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

    Args:
        predictions: List of generated texts.
        references: List of reference texts.

    Returns:
        Dict with rouge1, rouge2, rougeL scores.
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        results = {"rouge1": [], "rouge2": [], "rougeL": []}

        for pred, ref in zip(predictions, references):
            scores = scorer.score(ref, pred)
            for key in results:
                results[key].append(scores[key].fmeasure)

        return {key: float(np.mean(values)) for key, values in results.items()}
    except ImportError:
        logger.warning("rouge-score not installed, returning zeros")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
