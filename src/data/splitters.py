"""Dataset splitting strategies for train/validation/test sets."""

from datasets import Dataset, DatasetDict
from loguru import logger


def train_val_test_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> DatasetDict:
    """Split dataset into train, validation, and test sets.

    Args:
        dataset: Input HuggingFace Dataset.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed for reproducibility.

    Returns:
        DatasetDict with 'train', 'validation', 'test' splits.
    """
    assert (
        abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    ), f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"

    # First split: train vs (val + test)
    train_test = dataset.train_test_split(test_size=(val_ratio + test_ratio), seed=seed)

    # Second split: val vs test
    val_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_test = train_test["test"].train_test_split(test_size=val_test_ratio, seed=seed)

    splits = DatasetDict(
        {
            "train": train_test["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        }
    )

    logger.info(
        f"Split dataset: train={len(splits['train'])}, "
        f"val={len(splits['validation'])}, test={len(splits['test'])}"
    )
    return splits
