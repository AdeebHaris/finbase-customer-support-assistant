"""
Pydantic schemas for chat requests, metadata-backed citations, and API responses.
"""

from pydantic import BaseModel, Field, field_validator


class SourceCitation(BaseModel):
    """Citation constructed strictly from retrieved chunk metadata (never LLM text)."""

    document: str
    section: str
    page: int | str
    category: str = ""
    clauses: str = ""
    excerpt: str = ""


class ChatRequest(BaseModel):
    """Incoming customer support question."""

    question: str = Field(..., max_length=1000, description="Customer question")
    conversation_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional session ID for follow-up context",
    )

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class ChatResponse(BaseModel):
    """Grounded chat response with metadata-only source citations."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    grounded: bool
    abstained: bool
    conversation_id: str
    standalone_query: str
    provider_used: str
    model_used: str
    fallback_used: bool = False


class ResetRequest(BaseModel):
    """Request to clear conversation memory for a session."""

    conversation_id: str = Field(..., min_length=1, max_length=128)


class ResetResponse(BaseModel):
    """Confirmation of conversation reset."""

    conversation_id: str
    cleared: bool


class HealthResponse(BaseModel):
    """Service health and readiness status."""

    status: str
    vector_store_ready: bool
    chunk_count: int
    primary_provider: str
