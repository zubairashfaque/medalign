"""Tokenizer wrapper with ChatML template formatting for medical QA."""

from loguru import logger

CHATML_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{instruction}<|im_end|>\n"
    "<|im_start|>assistant\n{output}<|im_end|>"
)

DEFAULT_SYSTEM_MESSAGE = (
    "You are MedAlign, a helpful and accurate medical assistant. "
    "Provide evidence-based answers and always recommend consulting "
    "a healthcare professional for medical decisions."
)


def format_chatml(
    instruction: str,
    output: str = "",
    system_message: str | None = None,
) -> str:
    """Format an instruction-output pair into ChatML format.

    Args:
        instruction: User question/instruction.
        output: Assistant response.
        system_message: Optional system message override.

    Returns:
        Formatted ChatML string.
    """
    system = system_message or DEFAULT_SYSTEM_MESSAGE
    return CHATML_TEMPLATE.format(system=system, instruction=instruction, output=output)


def format_chatml_inference(
    instruction: str,
    system_message: str | None = None,
) -> str:
    """Format a prompt for inference (no output section).

    Args:
        instruction: User question.
        system_message: Optional system message override.

    Returns:
        Formatted prompt for generation.
    """
    system = system_message or DEFAULT_SYSTEM_MESSAGE
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def get_tokenizer(model_name: str, max_length: int = 2048):
    """Load and configure tokenizer for the specified model.

    Args:
        model_name: HuggingFace model ID.
        max_length: Maximum sequence length.

    Returns:
        Configured tokenizer.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.model_max_length = max_length
    tokenizer.padding_side = "right"

    logger.info(f"Loaded tokenizer: {model_name} (max_length={max_length})")
    return tokenizer


def tokenize_dataset(dataset, tokenizer, max_length: int = 2048):
    """Tokenize a dataset formatted with ChatML.

    Args:
        dataset: HuggingFace Dataset with 'instruction' and 'output' columns.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.

    Returns:
        Tokenized dataset.
    """

    def tokenize_fn(examples: dict) -> dict:
        texts = [
            format_chatml(inst, out)
            for inst, out in zip(examples["instruction"], examples["output"])
        ]
        tokenized = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors=None,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    logger.info(f"Tokenized {len(tokenized)} samples (max_length={max_length})")
    return tokenized
