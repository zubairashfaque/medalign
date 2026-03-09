"""Direct Preference Optimization (DPO) trainer for model alignment."""

from pathlib import Path

from loguru import logger
from omegaconf import DictConfig
from transformers import TrainingArguments
from trl import DPOTrainer

from src.training.callbacks import get_training_callbacks


def get_dpo_training_args(config: DictConfig) -> TrainingArguments:
    """Create TrainingArguments from config for DPO.

    Args:
        config: Training config with DPO parameters.

    Returns:
        HuggingFace TrainingArguments.
    """
    train_cfg = config.training
    output_dir = train_cfg.get("output_dir", "models/checkpoints/dpo")

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("epochs", 1),
        per_device_train_batch_size=train_cfg.get("batch_size", 2),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 16),
        learning_rate=train_cfg.get("learning_rate", 5e-5),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        save_strategy=train_cfg.get("save_strategy", "steps"),
        save_steps=train_cfg.get("save_steps", 100),
        logging_steps=train_cfg.get("logging_steps", 10),
        report_to="wandb",
        remove_unused_columns=False,
        seed=config.project.get("seed", 42),
    )


def run_dpo(
    model,
    ref_model,
    tokenizer,
    train_dataset,
    eval_dataset,
    config: DictConfig,
) -> str:
    """Run DPO alignment training.

    Args:
        model: SFT-trained model to align.
        ref_model: Frozen reference model (SFT checkpoint).
        tokenizer: HuggingFace tokenizer.
        train_dataset: DPO preference pairs with 'prompt', 'chosen', 'rejected'.
        eval_dataset: Validation preference pairs.
        config: Full training config.

    Returns:
        Path to the saved model checkpoint.
    """
    training_args = get_dpo_training_args(config)
    callbacks = get_training_callbacks(config)
    beta = config.training.get("beta", 0.1)

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=beta,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        max_length=config.training.get("max_length", 1024),
        max_prompt_length=config.training.get("max_prompt_length", 512),
        callbacks=callbacks,
    )

    logger.info(f"Starting DPO training (beta={beta})...")
    trainer.train()

    # Save final model
    final_dir = config.training.get("output_dir", "models/checkpoints/dpo")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"DPO model saved to {final_dir}")

    # Merge and save
    merged_dir = "models/final/dpo"
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    merged_model = trainer.model.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    logger.info(f"Merged DPO model saved to {merged_dir}")

    return final_dir
