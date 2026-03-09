#!/usr/bin/env python3
"""Data ingestion script for MedAlign.

Usage:
    python scripts/ingest_data.py --type sft
    python scripts/ingest_data.py --type rag
    python scripts/ingest_data.py --type eval
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.data.loaders import load_eval_dataset, load_rag_corpus, load_sft_dataset  # noqa: E402
from src.data.preprocessing import preprocess_pipeline  # noqa: E402
from src.data.splitters import train_val_test_split  # noqa: E402
from src.data.validators import validate_sft_dataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def ingest_sft(config_path: str) -> None:
    """Ingest and preprocess SFT training data."""
    config = load_config(config_path)
    dataset = load_sft_dataset(config)

    # Preprocess
    dataset = preprocess_pipeline(dataset)

    # Validate
    is_valid, errors = validate_sft_dataset(dataset)
    if not is_valid:
        logger.error(f"Validation errors: {errors}")
        sys.exit(1)

    # Split
    splits = train_val_test_split(dataset)

    # Save
    output_dir = Path("data/processed")
    for split_name, split_data in splits.items():
        split_path = output_dir / split_name
        split_data.save_to_disk(str(split_path))
        logger.info(f"Saved {split_name}: {len(split_data)} samples to {split_path}")


def ingest_rag(config_path: str) -> None:
    """Ingest RAG corpus data."""
    config = load_config(config_path)
    corpus = load_rag_corpus(config)

    output_path = Path("data/external/rag_corpus")
    corpus.save_to_disk(str(output_path))
    logger.info(f"Saved RAG corpus: {len(corpus)} documents to {output_path}")


def ingest_eval(config_path: str) -> None:
    """Ingest evaluation benchmark data."""
    config = load_config(config_path)
    output_dir = Path("data/external/eval")

    for benchmark in config.eval.benchmarks:
        ds = load_eval_dataset(benchmark.name, config)
        output_path = output_dir / benchmark.name
        ds.save_to_disk(str(output_path))
        logger.info(f"Saved {benchmark.name}: {len(ds)} samples to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedAlign data ingestion")
    parser.add_argument(
        "--type",
        choices=["sft", "rag", "eval"],
        required=True,
        help="Type of data to ingest",
    )
    parser.add_argument(
        "--config",
        default="configs/data/datasets.yaml",
        help="Path to dataset config",
    )
    args = parser.parse_args()

    setup_logging(level="INFO")
    set_seed(42)

    if args.type == "sft":
        ingest_sft(args.config)
    elif args.type == "rag":
        ingest_rag(args.config)
    elif args.type == "eval":
        ingest_eval(args.config)


if __name__ == "__main__":
    main()
