"""Model factory for building models from configuration."""

from loguru import logger
from omegaconf import DictConfig


def build_model(config: DictConfig, mode: str = "train") -> tuple:
    """Build model and tokenizer from config.

    Args:
        config: Full config with model specifications.
        mode: Either 'train' (loads with QLoRA) or 'inference' (loads merged).

    Returns:
        Tuple of (model, tokenizer).
    """
    from src.models.backbones.language import load_base_model, load_model_for_inference

    if mode == "train":
        logger.info("Building model for training (QLoRA)")
        return load_base_model(config)
    elif mode == "inference":
        model_path = config.model.get("checkpoint") or config.model.get("sft_model_path")
        base_model = config.model.get("base_model")
        logger.info(f"Building model for inference from {model_path}")
        return load_model_for_inference(model_path, base_model=base_model)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'train' or 'inference'.")
