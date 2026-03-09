#!/usr/bin/env python3
"""Build FAISS index from RAG corpus.

Usage:
    python scripts/build_index.py --config configs/base.yaml
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger  # noqa: E402

from src.rag.indexer import build_faiss_index  # noqa: E402
from src.utils.logging import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--corpus-path", default="data/external/rag_corpus")
    parser.add_argument("--embedding-model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--output-dir", default="data/features/faiss_index")
    args = parser.parse_args()

    setup_logging(level="INFO")

    # Load corpus
    from datasets import load_from_disk

    logger.info(f"Loading corpus from {args.corpus_path}")
    corpus = load_from_disk(args.corpus_path)

    # Extract documents and metadata
    documents = []
    metadata = []
    for example in corpus:
        # Handle PubMedQA format
        context = example.get("context", example.get("CONTEXTS", ""))
        if isinstance(context, list):
            context = " ".join(context)
        question = example.get("question", example.get("QUESTION", ""))
        text = f"{question} {context}".strip()
        if text:
            documents.append(text)
            metadata.append({"question": question, "source": "pubmedqa"})

    logger.info(f"Extracted {len(documents)} documents for indexing")

    build_faiss_index(
        documents=documents,
        metadata=metadata,
        embedding_model=args.embedding_model,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
