#!/usr/bin/env python3
"""Training entry point for MedAlign.

Usage:
    python scripts/train.py --config configs/train/sft.yaml
    python scripts/train.py --config configs/train/dpo.yaml
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.utils.config import load_config  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def train_sft(config) -> None:
    """Run SFT training pipeline."""
    from datasets import load_from_disk

    from src.models.model_factory import build_model
    from src.training.sft_trainer import run_sft

    model, tokenizer = build_model(config, mode="train")

    train_dataset = load_from_disk("data/processed/train")
    eval_dataset = load_from_disk("data/processed/validation")

    logger.info(f"Train: {len(train_dataset)}, Val: {len(eval_dataset)}")
    run_sft(model, tokenizer, train_dataset, eval_dataset, config)


def train_dpo(config) -> None:
    """Run DPO training pipeline."""
    from datasets import load_from_disk

    from src.models.model_factory import build_model
    from src.training.dpo_trainer import run_dpo

    # Load SFT model for DPO
    model, tokenizer = build_model(config, mode="train")

    # Load reference model (frozen SFT)
    ref_model, _ = build_model(config, mode="inference")

    train_dataset = load_from_disk("data/processed/dpo_pairs/train")
    eval_dataset = load_from_disk("data/processed/dpo_pairs/validation")

    logger.info(f"DPO Train: {len(train_dataset)}, Val: {len(eval_dataset)}")
    run_dpo(model, ref_model, tokenizer, train_dataset, eval_dataset, config)


def main() -> None:
    parser = argparse.ArgumentParser(description="MedAlign training")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to training config YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(
        level=config.get("logging", {}).get("level", "INFO"),
        wandb_enabled=config.get("logging", {}).get("wandb", {}).get("enabled", False),
        wandb_project=config.get("logging", {}).get("wandb", {}).get("project"),
        wandb_entity=config.get("logging", {}).get("wandb", {}).get("entity"),
    )
    set_seed(config.get("project", {}).get("seed", 42))

    training_type = config.training.get("type", "sft")
    logger.info(f"Starting {training_type} training...")

    if training_type == "sft":
        train_sft(config)
    elif training_type == "dpo":
        train_dpo(config)
    else:
        raise ValueError(f"Unknown training type: {training_type}")


if __name__ == "__main__":
    main()
