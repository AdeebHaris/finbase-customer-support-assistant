"""
FastAPI application entrypoint for the FinBase RAG Customer Support Assistant.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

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

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        """Serve built React SPA for all non-API routes (single-service Render deployment)."""
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
