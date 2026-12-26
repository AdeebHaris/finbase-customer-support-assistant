"""
FastAPI routes for FinBase RAG chat, conversation reset, and health checks.
"""

from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResetRequest,
    ResetResponse,
)
from app.services.conversation_service import ConversationStore, run_chat_turn
from app.services.llm_service import ProviderError, RateLimitError
from app.services.retriever import HybridRetriever

router = APIRouter(prefix="/api", tags=["chat"])


def _get_retriever(request: Request) -> HybridRetriever:
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base retriever is not initialized.",
        )
    return retriever


def _get_store(request: Request) -> ConversationStore:
    store = getattr(request.app.state, "conversation_store", None)
    if store is None:
        store = ConversationStore()
        request.app.state.conversation_store = store
    return store


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service readiness, indexed chunk count, and configured primary provider."""
    retriever = getattr(request.app.state, "retriever", None)
    chunk_count = 0
    ready = False
    if retriever is not None:
        try:
            chunk_count = retriever.collection.count()
            ready = chunk_count > 0
        except Exception:
            ready = False

    return HealthResponse(
        status="ok" if ready else "degraded",
        vector_store_ready=ready,
        chunk_count=chunk_count,
        primary_provider=settings.LLM_PROVIDER,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    """Answer a customer support question using hybrid RAG and metadata citations."""
    retriever = _get_retriever(request)
    store = _get_store(request)

    try:
        chunk_count = retriever.collection.count()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Vector store is unavailable.",
        ) from exc

    if chunk_count == 0:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base index is empty. Please build the vector store first.",
        )

    try:
        return run_chat_turn(
            question=payload.question,
            conversation_id=payload.conversation_id,
            retriever=retriever,
            store=store,
            allow_fallback=True,
        )
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="All configured LLM providers are currently rate-limited. Please try again shortly.",
        ) from exc
    except ProviderError as exc:
        msg = str(exc).lower()
        status_code = 504 if "timed out" in msg or "timeout" in msg else 503
        raise HTTPException(
            status_code=status_code,
            detail="The language model service failed to respond in time. Please try again.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your request.",
        ) from exc


@router.post("/chat/reset", response_model=ResetResponse)
def reset_chat(request: Request, payload: ResetRequest) -> ResetResponse:
    """Clear stored conversation history for the given conversation_id."""
    store = _get_store(request)
    cleared = store.clear(payload.conversation_id)
    return ResetResponse(conversation_id=payload.conversation_id, cleared=cleared)
