"""FastAPI application factory for MedAlign serving."""

from dataclasses import dataclass

from fastapi import FastAPI
from loguru import logger


@dataclass
class ModelState:
    """Container for loaded model and pipeline state."""

    model: object | None = None
    tokenizer: object | None = None
    rag_pipeline: object | None = None
    request_count: int = 0


_state = ModelState()


def get_model_state() -> ModelState:
    """Get the global model state."""
    return _state


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI app.
    """
    app = FastAPI(
        title="MedAlign API",
        description="Domain-Adaptive Medical LLM with RAG",
        version="0.1.0",
    )

    from src.serving.routes.explain import router as explain_router
    from src.serving.routes.health import router as health_router
    from src.serving.routes.predict import router as predict_router

    app.include_router(health_router, tags=["health"])
    app.include_router(predict_router, tags=["prediction"])
    app.include_router(explain_router, tags=["explainability"])

    @app.on_event("startup")
    async def startup_event() -> None:
        """Load model and RAG pipeline on startup."""
        logger.info("Starting MedAlign API...")
        # Model loading happens here when serving
        # For now, we defer loading to avoid startup delays in dev
        logger.info("API ready. Model will be loaded on first request or via config.")

    return app


# Create app instance for uvicorn
app = create_app()
