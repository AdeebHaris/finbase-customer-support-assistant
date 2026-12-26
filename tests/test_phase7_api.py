"""
Phase 7 mocked FastAPI endpoint tests for /api/health, /api/chat, and /api/chat/reset.
Never calls external LLM APIs.
"""

from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.services.conversation_service import ConversationStore
from app.services.llm_service import (
    FIXED_ABSTENTION_MESSAGE,
    LLMGenerationResult,
    ProviderError,
    RateLimitError,
)


MOCK_CHUNK = {
    "id": "c1",
    "text": "The standard daily UPI transaction limit is ₹1,00,000.",
    "metadata": {
        "source": "sample_2.pdf",
        "section": "Section 1: UPI Limits",
        "page": "1",
        "category": "UPI & Payments",
        "clauses": "",
    },
    "vector_score": 0.78,
}


def _make_mock_retriever(chunk_count: int = 183) -> MagicMock:
    retriever = MagicMock()
    retriever.collection.count.return_value = chunk_count
    retriever.retrieve.return_value = [MOCK_CHUNK]
    return retriever


def test_health_endpoint_ready_and_degraded():
    with TestClient(app) as client:
        app.state.retriever = _make_mock_retriever(183)
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["vector_store_ready"] is True
        assert body["chunk_count"] == 183

        app.state.retriever = None
        res_deg = client.get("/api/health")
        assert res_deg.status_code == 200
        assert res_deg.json()["status"] == "degraded"
        assert res_deg.json()["vector_store_ready"] is False


def test_chat_empty_question_returns_422():
    with TestClient(app) as client:
        app.state.retriever = _make_mock_retriever()
        res = client.post("/api/chat", json={"question": "   "})
        assert res.status_code == 422


def test_chat_grounded_followup_refusal_and_reset():
    with TestClient(app) as client:
        app.state.retriever = _make_mock_retriever()
        app.state.conversation_store = ConversationStore()

        turn1 = LLMGenerationResult(
            evidence=["[CONTEXT 1] Daily UPI limit is ₹1,00,000."],
            answer="The standard daily UPI transaction limit is ₹1,00,000.",
            grounded=True,
            abstained=False,
            supporting_chunk_indices=[1],
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
            fallback_used=False,
            total_tokens=150,
        )
        turn2 = LLMGenerationResult(
            evidence=["[CONTEXT 1] Senior citizens earn 7.50% p.a."],
            answer="Senior citizens earn 7.50% p.a. on 1-year FDs.",
            grounded=True,
            abstained=False,
            supporting_chunk_indices=[1],
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
            fallback_used=False,
            total_tokens=160,
        )
        refusal = LLMGenerationResult(
            evidence=[],
            answer=FIXED_ABSTENTION_MESSAGE,
            grounded=False,
            abstained=True,
            supporting_chunk_indices=[],
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
            fallback_used=False,
            total_tokens=110,
        )

        with patch(
            "app.services.conversation_service.expand_chunks_to_sections",
            side_effect=lambda chunks, **kwargs: chunks,
        ), patch(
            "app.services.conversation_service.generate_grounded_answer",
            side_effect=[turn1, turn2, refusal],
        ), patch(
            "app.services.conversation_service.rewrite_followup_query",
            side_effect=[
                "What is the UPI daily limit?",
                "What is the 1-year FD rate for senior citizens?",
                "Does FinBase offer gold ETFs in Mars?",
            ],
        ):
            r1 = client.post(
                "/api/chat",
                json={"question": "What is the UPI daily limit?", "conversation_id": "s1"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["grounded"] is True
            assert d1["abstained"] is False
            assert len(d1["sources"]) == 1
            assert d1["sources"][0]["document"] == "sample_2.pdf"

            r2 = client.post(
                "/api/chat",
                json={"question": "What about senior citizens?", "conversation_id": "s1"},
            )
            assert r2.status_code == 200
            assert r2.json()["standalone_query"] == "What is the 1-year FD rate for senior citizens?"

            r3 = client.post(
                "/api/chat",
                json={"question": "Does FinBase offer gold ETFs in Mars?", "conversation_id": "s1"},
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["abstained"] is True
            assert d3["grounded"] is False
            assert d3["sources"] == []

        reset_res = client.post("/api/chat/reset", json={"conversation_id": "s1"})
        assert reset_res.status_code == 200
        assert reset_res.json() == {"conversation_id": "s1", "cleared": True}


def test_chat_error_handling_rate_limit_timeout_and_provider_error():
    with TestClient(app) as client:
        app.state.retriever = _make_mock_retriever()
        app.state.conversation_store = ConversationStore()

        with patch(
            "app.services.conversation_service.expand_chunks_to_sections",
            side_effect=lambda chunks, **kwargs: chunks,
        ):
            with patch(
                "app.services.conversation_service.generate_grounded_answer",
                side_effect=RateLimitError("429", is_daily_limit=True),
            ):
                r429 = client.post("/api/chat", json={"question": "UPI limit?"})
                assert r429.status_code == 429

            with patch(
                "app.services.conversation_service.generate_grounded_answer",
                side_effect=ProviderError("Gemini request timed out"),
            ):
                r504 = client.post("/api/chat", json={"question": "UPI limit?"})
                assert r504.status_code == 504

            with patch(
                "app.services.conversation_service.generate_grounded_answer",
                side_effect=ProviderError("Invalid JSON"),
            ):
                r503 = client.post("/api/chat", json={"question": "UPI limit?"})
                assert r503.status_code == 503


def test_startup_fails_loudly_when_extracted_sections_or_vector_index_missing(tmp_path):
    import pytest
    from app.config import settings

    missing_json = tmp_path / "missing_cleaned_sections.json"
    with patch.object(settings, "EXTRACTED_SECTIONS_PATH", missing_json):
        with pytest.raises(RuntimeError, match="Missing extracted sections file"):
            with TestClient(app):
                pass

    empty_retriever = _make_mock_retriever(chunk_count=0)
    with patch("app.main.HybridRetriever", return_value=empty_retriever):
        with pytest.raises(RuntimeError, match="Vector index.*missing or empty"):
            with TestClient(app):
                pass
