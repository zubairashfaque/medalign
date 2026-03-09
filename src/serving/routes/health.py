"""GET /health and GET /metrics endpoints."""

from fastapi import APIRouter

from src.serving.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    from src.serving.app import get_model_state

    state = get_model_state()
    return HealthResponse(
        status="healthy",
        model_loaded=state.model is not None,
        index_loaded=state.rag_pipeline is not None,
        version="0.1.0",
    )


@router.get("/metrics")
async def metrics() -> dict:
    """Basic metrics endpoint."""
    from src.serving.app import get_model_state

    state = get_model_state()
    return {
        "model_loaded": state.model is not None,
        "index_loaded": state.rag_pipeline is not None,
        "total_requests": state.request_count,
    }
