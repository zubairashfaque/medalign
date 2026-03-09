"""POST /explain endpoint for retrieval source explanation."""

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.serving.schemas import ExplainRequest, ExplainResponse, Source

router = APIRouter()


@router.post("/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest) -> ExplainResponse:
    """Explain which sources would be retrieved for a question.

    Args:
        request: ExplainRequest with question.

    Returns:
        ExplainResponse with retrieved sources.
    """
    from src.serving.app import get_model_state

    state = get_model_state()
    if state.rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not available")

    try:
        retrieved = state.rag_pipeline.retriever.retrieve(request.question, top_k=request.top_k)
        reranked = state.rag_pipeline.reranker.rerank(
            request.question, retrieved, top_k=request.top_k
        )

        sources = [
            Source(
                index=i + 1,
                text=doc.get("text", "")[:300],
                score=doc.get("rerank_score", doc.get("score", 0.0)),
            )
            for i, doc in enumerate(reranked)
        ]

        return ExplainResponse(
            question=request.question,
            sources=sources,
            retrieval_method="hybrid",
        )

    except Exception as e:
        logger.error(f"Explain failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
