"""Optimizer and learning rate scheduler configuration."""

import torch
from loguru import logger
from omegaconf import DictConfig
from transformers import get_scheduler


def get_optimizer(model, config: DictConfig) -> torch.optim.Optimizer:
    """Create optimizer from config.

    Args:
        model: Model with parameters to optimize.
        config: Training config with optimizer parameters.

    Returns:
        Configured optimizer.
    """
    train_cfg = config.training
    lr = train_cfg.get("learning_rate", 2e-4)
    weight_decay = train_cfg.get("weight_decay", 0.01)

    # Only optimize trainable parameters (LoRA)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    logger.info(f"Created AdamW optimizer: lr={lr}, weight_decay={weight_decay}")
    return optimizer


def get_lr_scheduler(optimizer, config: DictConfig, num_training_steps: int):
    """Create learning rate scheduler from config.

    Args:
        optimizer: PyTorch optimizer.
        config: Training config with scheduler parameters.
        num_training_steps: Total number of training steps.

    Returns:
        Learning rate scheduler.
    """
    train_cfg = config.training
    scheduler_type = train_cfg.get("lr_scheduler", "cosine")
    warmup_ratio = train_cfg.get("warmup_ratio", 0.03)
    num_warmup_steps = int(num_training_steps * warmup_ratio)

    scheduler = get_scheduler(
        name=scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    logger.info(
        f"Created {scheduler_type} scheduler: "
        f"warmup={num_warmup_steps}/{num_training_steps} steps"
    )
    return scheduler
