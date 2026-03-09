"""Hybrid retriever combining dense (FAISS) and sparse (BM25) search."""

import json
from pathlib import Path

import numpy as np
from loguru import logger


class HybridRetriever:
    """Hybrid retriever using FAISS dense search and BM25 sparse search.

    Combines results using reciprocal rank fusion (RRF).
    """

    def __init__(
        self,
        index_dir: str,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        top_k: int = 50,
    ) -> None:
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.top_k = top_k

        index_path = Path(index_dir)

        # Load FAISS index
        import faiss

        self.index = faiss.read_index(str(index_path / "index.faiss"))

        # Load documents and metadata
        with open(index_path / "documents.json") as f:
            self.documents = json.load(f)
        with open(index_path / "metadata.json") as f:
            self.metadata = json.load(f)

        # Load embedding model
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(embedding_model)

        # Build BM25 index
        from rank_bm25 import BM25Okapi

        tokenized_docs = [doc.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_docs)

        logger.info(
            f"HybridRetriever initialized: {len(self.documents)} docs, "
            f"dense_weight={dense_weight}, sparse_weight={sparse_weight}"
        )

    def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """Retrieve relevant documents using hybrid search.

        Args:
            query: Search query.
            top_k: Number of results to return.

        Returns:
            List of dicts with 'text', 'score', 'metadata', 'rank'.
        """
        top_k = top_k or self.top_k

        # Dense retrieval
        query_embedding = self.encoder.encode([query], normalize_embeddings=True).astype(np.float32)
        dense_scores, dense_indices = self.index.search(query_embedding, top_k)
        dense_results = {
            int(idx): float(score)
            for idx, score in zip(dense_indices[0], dense_scores[0])
            if idx >= 0
        }

        # Sparse retrieval (BM25)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_sparse_indices = np.argsort(bm25_scores)[-top_k:][::-1]
        sparse_results = {int(idx): float(bm25_scores[idx]) for idx in top_sparse_indices}

        # Reciprocal rank fusion
        fused_scores = self._reciprocal_rank_fusion(dense_results, sparse_results)

        # Build results
        results = []
        for idx, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]:
            results.append(
                {
                    "text": self.documents[idx],
                    "score": score,
                    "metadata": self.metadata[idx] if idx < len(self.metadata) else {},
                    "index": idx,
                }
            )

        return results

    def _reciprocal_rank_fusion(
        self,
        dense_results: dict[int, float],
        sparse_results: dict[int, float],
        k: int = 60,
    ) -> dict[int, float]:
        """Combine dense and sparse results using RRF.

        Args:
            dense_results: Dict of doc_idx -> dense score.
            sparse_results: Dict of doc_idx -> sparse score.
            k: RRF constant.

        Returns:
            Dict of doc_idx -> fused score.
        """
        fused = {}
        all_indices = set(dense_results.keys()) | set(sparse_results.keys())

        # Rank-based scoring
        dense_ranked = sorted(dense_results.items(), key=lambda x: x[1], reverse=True)
        sparse_ranked = sorted(sparse_results.items(), key=lambda x: x[1], reverse=True)

        dense_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(dense_ranked)}
        sparse_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(sparse_ranked)}

        for idx in all_indices:
            dense_rrf = self.dense_weight / (k + dense_rank_map.get(idx, len(dense_results) + 1))
            sparse_rrf = self.sparse_weight / (
                k + sparse_rank_map.get(idx, len(sparse_results) + 1)
            )
            fused[idx] = dense_rrf + sparse_rrf

        return fused
