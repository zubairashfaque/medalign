"""Build FAISS index from PubMed abstracts with BGE embeddings."""

from pathlib import Path

import numpy as np
from loguru import logger


def build_faiss_index(
    documents: list[str],
    metadata: list[dict],
    embedding_model: str = "BAAI/bge-large-en-v1.5",
    output_dir: str = "data/features/faiss_index",
    batch_size: int = 64,
) -> str:
    """Build a FAISS IVF index from documents with embeddings.

    Args:
        documents: List of document texts to index.
        metadata: List of metadata dicts (one per document).
        embedding_model: SentenceTransformer model ID for embeddings.
        output_dir: Directory to save the FAISS index and metadata.
        batch_size: Batch size for embedding computation.

    Returns:
        Path to the saved index directory.
    """
    import json

    import faiss
    from sentence_transformers import SentenceTransformer

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Compute embeddings
    logger.info(f"Loading embedding model: {embedding_model}")
    encoder = SentenceTransformer(embedding_model)

    logger.info(f"Computing embeddings for {len(documents)} documents...")
    embeddings = encoder.encode(
        documents,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype=np.float32)
    dim = embeddings.shape[1]

    logger.info(f"Building FAISS index (dim={dim}, n={len(documents)})...")

    # Use IVF index for large collections, flat for small
    if len(documents) > 10000:
        nlist = min(int(np.sqrt(len(documents))), 256)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
    else:
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    # Save index
    index_path = output_path / "index.faiss"
    faiss.write_index(index, str(index_path))

    # Save metadata
    meta_path = output_path / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Save documents
    docs_path = output_path / "documents.json"
    with open(docs_path, "w") as f:
        json.dump(documents, f, indent=2)

    logger.info(f"FAISS index saved to {output_path} ({index.ntotal} vectors, dim={dim})")
    return str(output_path)
