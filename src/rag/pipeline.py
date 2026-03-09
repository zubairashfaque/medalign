"""End-to-end RAG pipeline combining retrieval, reranking, and generation."""

from loguru import logger

from src.rag.generator import RAGGenerator
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever


class MedAlignRAGPipeline:
    """End-to-end RAG pipeline for medical QA.

    Orchestrates: query -> retrieve -> rerank -> generate -> {answer, sources, confidence}
    """

    def __init__(
        self,
        model,
        tokenizer,
        index_dir: str,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2",
        retriever_top_k: int = 50,
        reranker_top_k: int = 5,
        max_new_tokens: int = 512,
    ) -> None:
        self.retriever = HybridRetriever(
            index_dir=index_dir,
            embedding_model=embedding_model,
            top_k=retriever_top_k,
        )
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model,
            top_k=reranker_top_k,
        )
        self.generator = RAGGenerator(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
        )
        logger.info("MedAlignRAGPipeline initialized")

    def query(self, question: str, temperature: float = 0.7) -> dict:
        """Process a medical question through the full RAG pipeline.

        Args:
            question: User's medical question.
            temperature: Generation temperature.

        Returns:
            Dict with 'answer', 'sources', 'confidence', 'num_sources'.
        """
        # Step 1: Retrieve
        retrieved = self.retriever.retrieve(question)
        logger.debug(f"Retrieved {len(retrieved)} documents")

        # Step 2: Rerank
        reranked = self.reranker.rerank(question, retrieved)
        logger.debug(f"Reranked to {len(reranked)} documents")

        # Step 3: Generate
        result = self.generator.generate(question, reranked, temperature=temperature)

        # Step 4: Compute confidence
        if reranked:
            avg_score = sum(d.get("rerank_score", 0) for d in reranked) / len(reranked)
            result["confidence"] = min(max(avg_score, 0.0), 1.0)
        else:
            result["confidence"] = 0.0

        return result
