"""Pydantic v2 request/response schemas for the MedAlign API."""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Request schema for the /predict endpoint."""

    question: str = Field(..., min_length=1, description="Medical question")
    use_rag: bool = Field(default=True, description="Whether to use RAG retrieval")
    max_tokens: int = Field(default=512, ge=1, le=2048, description="Max tokens to generate")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")


class Source(BaseModel):
    """A single source document used in RAG."""

    index: int
    text: str
    score: float


class PredictResponse(BaseModel):
    """Response schema for the /predict endpoint."""

    answer: str
    sources: list[Source] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    model: str = Field(default="medalign")
    use_rag: bool = Field(default=True)


class HealthResponse(BaseModel):
    """Response schema for the /health endpoint."""

    model_config = {"protected_namespaces": ()}

    status: str = "healthy"
    model_loaded: bool = False
    index_loaded: bool = False
    version: str = "0.1.0"


class ExplainRequest(BaseModel):
    """Request schema for the /explain endpoint."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class ExplainResponse(BaseModel):
    """Response schema for the /explain endpoint."""

    question: str
    sources: list[Source]
    retrieval_method: str = "hybrid"
