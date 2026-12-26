"""
FastAPI application entrypoint for the FinBase RAG Customer Support Assistant.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.chat import router as chat_router
from app.services.conversation_service import ConversationStore
from app.services.retriever import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize HybridRetriever and ConversationStore once at startup."""
    app.state.conversation_store = ConversationStore()
    try:
        app.state.retriever = HybridRetriever(persist_dir=settings.VECTOR_DB_PATH)
    except Exception:
        app.state.retriever = None
    yield


app = FastAPI(
    title="FinBase Customer Support RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = list(
    dict.fromkeys(
        [
            settings.FRONTEND_URL,
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
