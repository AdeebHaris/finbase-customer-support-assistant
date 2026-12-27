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
from app.services.embeddings import is_onnx_model_cached
from app.services.retriever import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate required knowledge-base artifacts and initialize retriever/store at startup."""
    if not settings.EXTRACTED_SECTIONS_PATH.is_file():
        raise RuntimeError(
            f"Missing extracted sections file: {settings.EXTRACTED_SECTIONS_PATH}. "
            "Run document extraction before starting the server."
        )

    if not is_onnx_model_cached():
        raise RuntimeError(
            f"ONNX embedding model not found at {settings.ONNX_MODEL_PATH}. "
            "Run build-time indexing (python -m app.services.vector_store) before starting the server."
        )

    retriever = HybridRetriever(persist_dir=settings.VECTOR_DB_PATH)
    if retriever.collection.count() == 0:
        raise RuntimeError(
            f"Vector index at {settings.VECTOR_DB_PATH} is missing or empty. "
            "Build the vector index before starting the server."
        )

    # Warm up ONNX session + Chroma HNSW index before first user request
    retriever.retrieve("warmup", top_k=1, mode=settings.RETRIEVAL_MODE)

    app.state.conversation_store = ConversationStore()
    app.state.retriever = retriever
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
