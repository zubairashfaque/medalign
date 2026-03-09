"""Cross-encoder reranking for retrieved documents."""

from loguru import logger


class CrossEncoderReranker:
    """Reranks retrieved documents using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
        top_k: int = 10,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.top_k = top_k
        logger.info(f"CrossEncoderReranker initialized: {model_name}")

    def rerank(self, query: str, documents: list[dict], top_k: int = None) -> list[dict]:
        """Rerank documents using cross-encoder scores.

        Args:
            query: Original query.
            documents: List of retrieved document dicts with 'text' key.
            top_k: Number of top results to return.

        Returns:
            Reranked list of document dicts with updated scores.
        """
        top_k = top_k or self.top_k

        if not documents:
            return []

        # Create query-document pairs
        pairs = [[query, doc["text"]] for doc in documents]
        scores = self.model.predict(pairs)

        # Add reranker scores
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)

        # Sort by reranker score
        reranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
