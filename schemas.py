"""
schemas.py - Pydantic request/response models for all API endpoints.
"""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The interview question to answer",
        examples=["What is a decorator in Python?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of similar chunks to retrieve",
    )


class AskResponse(BaseModel):
    """Response body for the /ask endpoint."""

    answer: str
    sources: list[dict]
    question: str


class TrainResponse(BaseModel):
    """Response body for the /train endpoint."""

    status: str
    total_records: int
    total_chunks: int
    time_seconds: float


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str
    is_trained: bool
    document_count: int


class StatusResponse(BaseModel):
    """Response body for the /status endpoint."""

    is_trained: bool
    document_count: int
    embedding_model: str
    chroma_persist_dir: str
    hybrid_search: bool
    bm25_weight: float
    vector_weight: float
