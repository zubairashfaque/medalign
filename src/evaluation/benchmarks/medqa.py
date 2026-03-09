"""MedQA USMLE benchmark evaluation (1,273 MCQs, 4-option)."""

from loguru import logger


def format_medqa_prompt(question: str, options: dict) -> str:
    """Format a MedQA USMLE multiple-choice question.

    Args:
        question: The medical question.
        options: Dict of answer options (A, B, C, D).

    Returns:
        Formatted prompt string.
    """
    prompt = "Answer the following USMLE-style medical question by selecting the correct option (A, B, C, or D).\n\n"
    prompt += f"Question: {question}\n\n"

    if isinstance(options, dict):
        for key, value in sorted(options.items()):
            prompt += f"{key}. {value}\n"
    elif isinstance(options, list):
        for i, opt in enumerate(options):
            letter = chr(65 + i)  # A, B, C, D
            prompt += f"{letter}. {opt}\n"

    prompt += "\nAnswer:"
    return prompt


def extract_mcq_answer(generated_text: str) -> str:
    """Extract MCQ answer (A/B/C/D) from generated text.

    Args:
        generated_text: Model's generated response.

    Returns:
        Extracted answer letter (A, B, C, or D).
    """
    text = generated_text.strip().upper()

    # Direct letter match
    if text and text[0] in "ABCD":
        return text[0]

    # Pattern matching
    for letter in "ABCD":
        if f"ANSWER IS {letter}" in text or f"ANSWER: {letter}" in text:
            return letter
        if f"({letter})" in text:
            return letter

    return "A"  # Default fallback


def evaluate_medqa(
    model,
    tokenizer,
    dataset,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    """Run MedQA USMLE benchmark evaluation.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        dataset: MedQA test dataset.
        max_new_tokens: Max tokens to generate.

    Returns:
        Dict with accuracy metric.
    """
    from src.data.tokenizers import format_chatml_inference
    from src.evaluation.metrics import accuracy as compute_accuracy

    predictions = []
    references = []

    for example in dataset:
        question = example.get("question", example.get("sent1", ""))
        options = example.get("options", example.get("ending0", {}))
        answer = example.get("answer_idx", example.get("label", "A"))

        if isinstance(answer, int):
            answer = chr(65 + answer)

        prompt = format_medqa_prompt(question, options)
        full_prompt = format_chatml_inference(prompt)

        inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        pred = extract_mcq_answer(generated)
        predictions.append(pred)
        references.append(str(answer).strip().upper())

    acc = compute_accuracy(predictions, references)
    logger.info(f"MedQA USMLE - Accuracy: {acc:.4f}")
    return {"medqa_accuracy": acc}
