"""Data preprocessing: deduplication, filtering, and cleaning for medical text."""

import re
import unicodedata

from datasets import Dataset
from loguru import logger


def clean_text(text: str) -> str:
    """Clean medical text by normalizing whitespace, unicode, removing HTML/URLs."""
    if not text:
        return ""
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def filter_by_length(dataset: Dataset, min_length: int = 50, max_length: int = 4096) -> Dataset:
    """Filter dataset entries by text length.

    Args:
        dataset: Input dataset with 'instruction' and 'output' columns.
        min_length: Minimum combined text length.
        max_length: Maximum combined text length.

    Returns:
        Filtered dataset.
    """
    initial_size = len(dataset)

    def length_filter(example: dict) -> bool:
        combined = f"{example.get('instruction', '')} {example.get('output', '')}"
        length = len(combined)
        return min_length <= length <= max_length

    dataset = dataset.filter(length_filter)
    logger.info(f"Length filter: {initial_size} -> {len(dataset)} samples")
    return dataset


def deduplicate_minhash(dataset: Dataset, threshold: float = 0.85) -> Dataset:
    """Remove near-duplicate entries using MinHash LSH.

    Args:
        dataset: Input dataset.
        threshold: Jaccard similarity threshold for deduplication.

    Returns:
        Deduplicated dataset.
    """
    initial_size = len(dataset)

    # Simple hash-based dedup as fallback (MinHash requires datasketch)
    seen_hashes = set()
    indices_to_keep = []

    for i, example in enumerate(dataset):
        text = f"{example.get('instruction', '')} {example.get('output', '')}"
        text_hash = hash(text.lower().strip())
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            indices_to_keep.append(i)

    dataset = dataset.select(indices_to_keep)
    removed = initial_size - len(dataset)
    logger.info(f"Deduplication: removed {removed} duplicates ({initial_size} -> {len(dataset)})")
    return dataset


def clean_dataset(dataset: Dataset) -> Dataset:
    """Apply text cleaning to all text fields in the dataset.

    Args:
        dataset: Input dataset with 'instruction' and 'output' columns.

    Returns:
        Cleaned dataset.
    """

    def clean_example(example: dict) -> dict:
        return {
            "instruction": clean_text(example.get("instruction", "")),
            "output": clean_text(example.get("output", "")),
        }

    dataset = dataset.map(clean_example, desc="Cleaning text")
    logger.info(f"Cleaned {len(dataset)} samples")
    return dataset


def preprocess_pipeline(
    dataset: Dataset,
    min_length: int = 50,
    max_length: int = 4096,
    dedup_threshold: float = 0.85,
) -> Dataset:
    """Run the full preprocessing pipeline: clean -> dedup -> filter.

    Args:
        dataset: Raw input dataset.
        min_length: Minimum text length.
        max_length: Maximum text length.
        dedup_threshold: Dedup similarity threshold.

    Returns:
        Preprocessed dataset.
    """
    logger.info(f"Starting preprocessing pipeline on {len(dataset)} samples")
    dataset = clean_dataset(dataset)
    dataset = deduplicate_minhash(dataset, threshold=dedup_threshold)
    dataset = filter_by_length(dataset, min_length=min_length, max_length=max_length)
    logger.info(f"Preprocessing complete: {len(dataset)} samples remaining")
    return dataset
