"""RAG-augmented response generation with citations and safety disclaimers."""

from src.data.tokenizers import format_chatml_inference

RAG_SYSTEM_MESSAGE = (
    "You are MedAlign, a helpful and accurate medical assistant. "
    "Answer the question using ONLY the provided context. "
    "Cite sources using [Source N] notation. "
    "If the context is insufficient, say so explicitly. "
    "IMPORTANT: Always recommend consulting a healthcare professional."
)

SAFETY_DISCLAIMER = (
    "\n\nDisclaimer: This information is for educational purposes only "
    "and should not replace professional medical advice. "
    "Please consult a healthcare provider for medical decisions."
)


def build_rag_prompt(question: str, context_docs: list[dict]) -> str:
    """Build a RAG prompt with retrieved context.

    Args:
        question: User's medical question.
        context_docs: List of retrieved document dicts with 'text' key.

    Returns:
        Formatted prompt string.
    """
    context_parts = []
    for i, doc in enumerate(context_docs, 1):
        text = doc.get("text", "")
        context_parts.append(f"[Source {i}]: {text}")

    context_str = "\n\n".join(context_parts)

    prompt = (
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Provide a detailed, evidence-based answer citing the sources above."
    )

    return format_chatml_inference(prompt, system_message=RAG_SYSTEM_MESSAGE)


class RAGGenerator:
    """Generates responses using retrieved context."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 512) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens

    def generate(
        self,
        question: str,
        context_docs: list[dict],
        temperature: float = 0.7,
    ) -> dict:
        """Generate a RAG-augmented response.

        Args:
            question: User's medical question.
            context_docs: Retrieved and reranked documents.
            temperature: Sampling temperature.

        Returns:
            Dict with 'answer', 'sources', 'num_sources'.
        """
        prompt = build_rag_prompt(question, context_docs)

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
        )

        answer = self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

        # Append safety disclaimer
        answer = answer.strip() + SAFETY_DISCLAIMER

        sources = [
            {"index": i + 1, "text": doc.get("text", "")[:200], "score": doc.get("score", 0.0)}
            for i, doc in enumerate(context_docs)
        ]

        return {
            "answer": answer,
            "sources": sources,
            "num_sources": len(context_docs),
        }
