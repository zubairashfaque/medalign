"""Supervised Fine-Tuning (SFT) trainer for medical QA with QLoRA."""

from pathlib import Path

from loguru import logger
from omegaconf import DictConfig
from transformers import TrainingArguments
from trl import SFTTrainer

from src.data.tokenizers import format_chatml
from src.training.callbacks import get_training_callbacks


def get_sft_training_args(config: DictConfig) -> TrainingArguments:
    """Create TrainingArguments from config for SFT.

    Args:
        config: Training config with SFT parameters.

    Returns:
        HuggingFace TrainingArguments.
    """
    train_cfg = config.training
    output_dir = train_cfg.get("output_dir", "models/checkpoints/sft")

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("epochs", 3),
        per_device_train_batch_size=train_cfg.get("batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        save_strategy=train_cfg.get("save_strategy", "steps"),
        save_steps=train_cfg.get("save_steps", 200),
        logging_steps=train_cfg.get("logging_steps", 10),
        eval_strategy=train_cfg.get("save_strategy", "steps"),
        eval_steps=train_cfg.get("eval_steps", 100),
        report_to="wandb",
        remove_unused_columns=False,
        seed=config.project.get("seed", 42),
    )


def formatting_func(example: dict) -> str:
    """Format a single example into ChatML for SFT.

    Args:
        example: Dict with 'instruction' and 'output' keys.

    Returns:
        Formatted ChatML string.
    """
    return format_chatml(example["instruction"], example["output"])


def run_sft(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    config: DictConfig,
) -> str:
    """Run SFT training loop.

    Args:
        model: PEFT model with LoRA adapters.
        tokenizer: HuggingFace tokenizer.
        train_dataset: Training dataset with 'instruction' and 'output' columns.
        eval_dataset: Validation dataset.
        config: Full training config.

    Returns:
        Path to the saved model checkpoint.
    """
    training_args = get_sft_training_args(config)
    callbacks = get_training_callbacks(config)

    max_seq_length = config.training.get("max_seq_length", 2048)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        max_seq_length=max_seq_length,
        tokenizer=tokenizer,
        packing=config.training.get("packing", False),
        callbacks=callbacks,
    )

    logger.info("Starting SFT training...")
    trainer.train()

    # Save final model
    final_dir = config.training.get("output_dir", "models/checkpoints/sft")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"SFT model saved to {final_dir}")

    # Merge and save full model
    merged_dir = "models/final/sft"
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    merged_model = trainer.model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    logger.info(f"Merged SFT model saved to {merged_dir}")

    return final_dir
