"""
Application configuration loaded from backend/.env (never hardcoded or logged).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


class Settings:
    """Central configuration for FinBase RAG assistant."""

    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    GROQ_REASONING_EFFORT: str = os.getenv("GROQ_REASONING_EFFORT", "high").strip().lower()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    VECTOR_DB_PATH: Path = (BASE_DIR / os.getenv("VECTOR_DB_PATH", "./vector_store")).resolve()
    DATA_DIR: Path = (BASE_DIR / "data").resolve()
    EXTRACTED_SECTIONS_PATH: Path = (DATA_DIR / "extracted" / "cleaned_sections.json").resolve()
    ONNX_MODEL_PATH: Path = (BASE_DIR / os.getenv("ONNX_MODEL_PATH", "./models/all-MiniLM-L6-v2")).resolve()
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:5173").strip()

    RETRIEVAL_MODE: str = "hybrid"
    RETRIEVAL_TOP_K: int = 4
    # Low sanity floor only; LLM decides refusals from expanded context
    RELEVANCE_THRESHOLD: float = 0.25
    # Context budget in estimated tokens (~4 chars/token) to stay well under Groq's 8,000 TPM
    CONTEXT_TOKEN_BUDGET: int = 2200
    LLM_TIMEOUT_SECONDS: float = 60.0


settings = Settings()

