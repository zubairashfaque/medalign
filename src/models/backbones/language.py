"""Language model backbone loading with QLoRA quantization support."""

import torch
from loguru import logger
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def get_bnb_config(config: DictConfig) -> BitsAndBytesConfig:
    """Create BitsAndBytes quantization config for 4-bit NF4.

    Args:
        config: Config with quantization parameters.

    Returns:
        BitsAndBytesConfig for 4-bit loading.
    """
    quant_cfg = config.model.quantization
    compute_dtype = getattr(torch, quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))

    return BitsAndBytesConfig(
        load_in_4bit=quant_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
    )


def get_lora_config(config: DictConfig) -> LoraConfig:
    """Create LoRA configuration from config.

    Args:
        config: Config with LoRA parameters.

    Returns:
        LoraConfig for PEFT.
    """
    lora_cfg = config.model.lora
    return LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )


def load_base_model(config: DictConfig) -> tuple:
    """Load base language model with 4-bit quantization and LoRA.

    Args:
        config: Full training config with model, quantization, and LoRA settings.

    Returns:
        Tuple of (model, tokenizer) ready for training.
    """
    model_name = config.model.base_model
    logger.info(f"Loading base model: {model_name}")

    # Quantization config
    bnb_config = get_bnb_config(config)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_config = get_lora_config(config)
    model = get_peft_model(model, lora_config)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Model loaded: {trainable_params:,} trainable / {total_params:,} total params "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    return model, tokenizer


def load_model_for_inference(
    model_path: str,
    base_model: str | None = None,
    device_map: str = "auto",
) -> tuple:
    """Load a fine-tuned model for inference (merges LoRA weights).

    Args:
        model_path: Path to the saved model/adapter.
        base_model: Base model name (if loading adapter only).
        device_map: Device mapping strategy.

    Returns:
        Tuple of (model, tokenizer).
    """
    from peft import PeftModel

    if base_model:
        logger.info(f"Loading base model {base_model} + adapter from {model_path}")
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, model_path)
        model = model.merge_and_unload()
    else:
        logger.info(f"Loading merged model from {model_path}")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model or model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer
