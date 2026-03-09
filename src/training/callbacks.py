"""Training callbacks for monitoring and early stopping."""

import torch
from loguru import logger
from omegaconf import DictConfig
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class MemoryMonitorCallback(TrainerCallback):
    """Monitors GPU VRAM usage during training. Critical for 24GB GPUs."""

    def __init__(self, warn_threshold_gb: float = 22.0) -> None:
        self.warn_threshold_gb = warn_threshold_gb

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        if not torch.cuda.is_available():
            return
        allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
        if allocated_gb > self.warn_threshold_gb:
            logger.warning(
                f"[Step {state.global_step}] VRAM usage: {allocated_gb:.2f}GB "
                f"(threshold: {self.warn_threshold_gb}GB)"
            )


class LoggingCallback(TrainerCallback):
    """Enhanced logging callback with structured output."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict = None,
        **kwargs,
    ) -> None:
        if logs is None:
            return
        step = state.global_step
        if "loss" in logs:
            logger.info(f"[Step {step}] loss={logs['loss']:.4f}")
        if "eval_loss" in logs:
            logger.info(f"[Step {step}] eval_loss={logs['eval_loss']:.4f}")

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        logger.info(
            f"Training started: epochs={args.num_train_epochs}, "
            f"batch_size={args.per_device_train_batch_size}, "
            f"grad_accum={args.gradient_accumulation_steps}, "
            f"lr={args.learning_rate}"
        )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        logger.info(
            f"Training finished: {state.global_step} steps, " f"best_metric={state.best_metric}"
        )


def get_training_callbacks(config: DictConfig) -> list:
    """Get list of training callbacks based on config.

    Args:
        config: Training config.

    Returns:
        List of TrainerCallback instances.
    """
    callbacks = [
        LoggingCallback(),
        MemoryMonitorCallback(warn_threshold_gb=22.0),
    ]
    return callbacks
