"""PubMedQA benchmark evaluation (500 test, yes/no/maybe classification)."""

from loguru import logger

PUBMEDQA_LABELS = ["yes", "no", "maybe"]


def extract_pubmedqa_answer(generated_text: str) -> str:
    """Extract yes/no/maybe answer from generated text.

    Args:
        generated_text: Model's generated response.

    Returns:
        Extracted answer (yes, no, or maybe).
    """
    text_lower = generated_text.strip().lower()

    # Check for explicit answer patterns
    for label in PUBMEDQA_LABELS:
        if text_lower.startswith(label):
            return label
        if f"the answer is {label}" in text_lower:
            return label
        if f"answer: {label}" in text_lower:
            return label

    # Fallback: check which label appears most prominently
    for label in PUBMEDQA_LABELS:
        if label in text_lower:
            return label

    return "maybe"  # Default fallback


def format_pubmedqa_prompt(question: str, context: str) -> str:
    """Format a PubMedQA question with context for the model.

    Args:
        question: The research question.
        context: PubMed abstract context.

    Returns:
        Formatted prompt string.
    """
    return (
        f"Based on the following medical research context, answer the question "
        f"with 'yes', 'no', or 'maybe'.\n\n"
        f"Context: {context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def evaluate_pubmedqa(
    model,
    tokenizer,
    dataset,
    max_new_tokens: int = 64,
    batch_size: int = 8,
) -> dict[str, float]:
    """Run PubMedQA benchmark evaluation.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        dataset: PubMedQA test dataset.
        max_new_tokens: Max tokens to generate.
        batch_size: Batch size for inference.

    Returns:
        Dict with accuracy and macro_f1 metrics.
    """
    from src.data.tokenizers import format_chatml_inference
    from src.evaluation.metrics import accuracy as compute_accuracy
    from src.evaluation.metrics import macro_f1

    predictions = []
    references = []

    for example in dataset:
        question = example.get("question", "")
        context = example.get("context", example.get("CONTEXTS", ""))
        if isinstance(context, list):
            context = " ".join(context)

        prompt = format_pubmedqa_prompt(question, context)
        full_prompt = format_chatml_inference(prompt)

        inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        pred = extract_pubmedqa_answer(generated)
        ref = example.get("final_decision", example.get("LONG_ANSWER", "maybe")).strip().lower()

        predictions.append(pred)
        references.append(ref)

    acc = compute_accuracy(predictions, references)
    f1 = macro_f1(predictions, references, PUBMEDQA_LABELS)

    logger.info(f"PubMedQA - Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}")
    return {"pubmedqa_accuracy": acc, "pubmedqa_macro_f1": f1}
