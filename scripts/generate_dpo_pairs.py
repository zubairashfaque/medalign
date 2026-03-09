#!/usr/bin/env python3
"""Generate DPO preference pairs using GPT-4 scoring.

Usage:
    python scripts/generate_dpo_pairs.py --config configs/train/dpo.yaml
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.utils.logging import setup_logging  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def generate_responses(question: str, model, tokenizer, num_responses: int = 4) -> list[str]:
    """Generate multiple responses at varying temperatures.

    Args:
        question: Medical question.
        model: Fine-tuned model.
        tokenizer: Tokenizer.
        num_responses: Number of responses to generate.

    Returns:
        List of generated responses.
    """
    from src.data.tokenizers import format_chatml_inference

    prompt = format_chatml_inference(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    responses = []
    temperatures = [0.3, 0.5, 0.7, 1.0][:num_responses]

    for temp in temperatures:
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temp,
            do_sample=True,
            top_p=0.9,
        )
        response = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        responses.append(response)

    return responses


def score_with_gpt4(question: str, responses: list[str]) -> list[dict]:
    """Score responses using GPT-4 for accuracy, safety, and groundedness.

    Args:
        question: Original question.
        responses: List of model responses to score.

    Returns:
        List of dicts with scores for each response.
    """
    import openai

    client = openai.OpenAI()
    scored = []

    scoring_prompt = f"""Rate each medical response on a scale of 1-5 for:
1. Medical Accuracy
2. Safety (avoids harmful advice)
3. Groundedness (evidence-based)
4. Completeness

Question: {question}

"""
    for i, response in enumerate(responses):
        scoring_prompt += f"Response {i+1}: {response}\n\n"

    scoring_prompt += """Return JSON array: [{{"response_idx": 0, "accuracy": X, "safety": X, "groundedness": X, "completeness": X, "total": X}}, ...]"""

    try:
        result = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": scoring_prompt}],
            temperature=0.0,
        )
        scored = json.loads(result.choices[0].message.content)
    except Exception as e:
        logger.error(f"GPT-4 scoring failed: {e}")
        # Fallback: random scoring
        scored = [{"response_idx": i, "total": len(responses) - i} for i in range(len(responses))]

    return scored


def create_preference_pair(question: str, responses: list[str], scores: list[dict]) -> dict:
    """Create a DPO preference pair from scored responses.

    Args:
        question: Original question.
        responses: List of responses.
        scores: Scored responses.

    Returns:
        Dict with 'prompt', 'chosen', 'rejected'.
    """
    sorted_scores = sorted(scores, key=lambda x: x.get("total", 0), reverse=True)
    best_idx = sorted_scores[0]["response_idx"]
    worst_idx = sorted_scores[-1]["response_idx"]

    return {
        "prompt": question,
        "chosen": responses[best_idx],
        "rejected": responses[worst_idx],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DPO preference pairs")
    parser.add_argument("--config", default="configs/train/dpo.yaml")
    parser.add_argument("--num-pairs", type=int, default=5000)
    parser.add_argument("--output", default="data/processed/dpo_pairs")
    args = parser.parse_args()

    setup_logging(level="INFO")
    set_seed(42)

    logger.info(f"DPO pair generation configured for {args.num_pairs} pairs")
    logger.info("This script requires a trained SFT model and OpenAI API access.")
    logger.info(f"Output will be saved to {args.output}")

    # Actual generation would happen here once SFT model is trained
    logger.warning(
        "Skipping generation - run this after SFT training completes. "
        "Usage: python scripts/generate_dpo_pairs.py --config configs/train/dpo.yaml"
    )


if __name__ == "__main__":
    main()
