"""Data validation and schema checking for medical QA datasets."""

from typing import Any

from datasets import Dataset
from loguru import logger
from pydantic import BaseModel, Field, field_validator


class SFTSample(BaseModel):
    """Schema for a single SFT training sample."""

    instruction: str = Field(min_length=1)
    output: str = Field(min_length=1)

    @field_validator("instruction", "output")
    @classmethod
    def not_empty_or_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field must not be empty or whitespace-only")
        return v


class DPOSample(BaseModel):
    """Schema for a single DPO preference pair."""

    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)


class EvalSample(BaseModel):
    """Schema for a single evaluation sample."""

    question: str = Field(min_length=1)
    answer: str


def validate_sft_dataset(dataset: Dataset) -> tuple[bool, list[str]]:
    """Validate an SFT dataset against the expected schema.

    Args:
        dataset: HuggingFace Dataset to validate.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    errors = []

    # Check required columns
    required_cols = {"instruction", "output"}
    missing = required_cols - set(dataset.column_names)
    if missing:
        errors.append(f"Missing columns: {missing}")
        return False, errors

    # Validate sample of rows
    sample_size = min(100, len(dataset))
    for i in range(sample_size):
        try:
            SFTSample(
                instruction=dataset[i]["instruction"],
                output=dataset[i]["output"],
            )
        except Exception as e:
            errors.append(f"Row {i}: {e}")

    is_valid = len(errors) == 0
    if is_valid:
        logger.info(f"Dataset validation passed ({len(dataset)} samples)")
    else:
        logger.warning(f"Dataset validation found {len(errors)} errors")

    return is_valid, errors


def validate_dataset_stats(dataset: Dataset) -> dict[str, Any]:
    """Compute basic statistics for a dataset.

    Args:
        dataset: HuggingFace Dataset.

    Returns:
        Dictionary of statistics.
    """
    instruction_lengths = [len(s["instruction"]) for s in dataset]
    output_lengths = [len(s["output"]) for s in dataset]

    return {
        "num_samples": len(dataset),
        "columns": dataset.column_names,
        "instruction_length": {
            "mean": sum(instruction_lengths) / len(instruction_lengths),
            "min": min(instruction_lengths),
            "max": max(instruction_lengths),
        },
        "output_length": {
            "mean": sum(output_lengths) / len(output_lengths),
            "min": min(output_lengths),
            "max": max(output_lengths),
        },
    }
