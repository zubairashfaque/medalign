"""MedMCQA benchmark evaluation (6,100 MCQs)."""

from loguru import logger


def format_medmcqa_prompt(question: str, options: list[str]) -> str:
    """Format a MedMCQA multiple-choice question.

    Args:
        question: The medical question.
        options: List of 4 answer options.

    Returns:
        Formatted prompt string.
    """
    prompt = (
        "Answer the following medical question by selecting the correct option (A, B, C, or D).\n\n"
    )
    prompt += f"Question: {question}\n\n"

    for i, opt in enumerate(options):
        letter = chr(65 + i)
        prompt += f"{letter}. {opt}\n"

    prompt += "\nAnswer:"
    return prompt


def evaluate_medmcqa(
    model,
    tokenizer,
    dataset,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    """Run MedMCQA benchmark evaluation.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        dataset: MedMCQA test/validation dataset.
        max_new_tokens: Max tokens to generate.

    Returns:
        Dict with accuracy metric.
    """
    from src.data.tokenizers import format_chatml_inference
    from src.evaluation.benchmarks.medqa import extract_mcq_answer
    from src.evaluation.metrics import accuracy as compute_accuracy

    predictions = []
    references = []

    for example in dataset:
        question = example.get("question", "")
        options = [
            example.get("opa", ""),
            example.get("opb", ""),
            example.get("opc", ""),
            example.get("opd", ""),
        ]
        correct_idx = example.get("cop", 0)
        ref_answer = chr(65 + correct_idx)

        prompt = format_medmcqa_prompt(question, options)
        full_prompt = format_chatml_inference(prompt)

        inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        pred = extract_mcq_answer(generated)
        predictions.append(pred)
        references.append(ref_answer)

    acc = compute_accuracy(predictions, references)
    logger.info(f"MedMCQA - Accuracy: {acc:.4f}")
    return {"medmcqa_accuracy": acc}
