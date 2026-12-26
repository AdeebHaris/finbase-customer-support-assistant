"""Tests for Phase 5 dual-provider LLM service, abstention, and rate-limit fallback."""

from unittest.mock import patch

from app.services.llm_service import (
    GroundedLLMOutput,
    RateLimitError,
    generate_grounded_answer,
)


def _sample_chunks(vec_score: float = 0.72) -> list[dict]:
    return [
        {
            "id": "c1",
            "text": "Section 1: FinBase offers digital Fixed Deposits starting with a minimum deposit of ₹1,000.",
            "metadata": {"source": "sample_1.pdf", "page": 1, "section": "Section 1:"},
            "vector_score": vec_score,
            "bm25_score": 10.0,
            "score": 0.03,
        }
    ]


def test_abstains_below_relevance_threshold():
    res = generate_grounded_answer(
        "What is the 30-year home loan rate?",
        _sample_chunks(vec_score=0.25),
        relevance_threshold=0.40,
    )
    assert res.abstained is True
    assert res.grounded is False
    assert res.supporting_chunk_indices == []


def test_fallback_from_groq_to_gemini_on_rate_limit():
    fake_gemini_out = GroundedLLMOutput(
        answer="The minimum FD deposit is ₹1,000.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
    )
    with (
        patch("app.services.llm_service._call_groq", side_effect=RateLimitError("429")),
        patch("app.services.llm_service._call_gemini", return_value=fake_gemini_out),
        patch("app.services.llm_service.time.sleep", return_value=None),
    ):
        res = generate_grounded_answer(
            "What is the minimum FD deposit?",
            _sample_chunks(),
            provider="groq",
        )
    assert res.provider_used == "gemini"
    assert res.model_used == "gemini-3.8-flash"
    assert res.fallback_used is True
    assert res.grounded is True
    assert res.supporting_chunk_indices == [1]


def test_fallback_from_gemini_to_groq_on_rate_limit():
    fake_groq_out = GroundedLLMOutput(
        answer="The minimum FD deposit is ₹1,000.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
    )
    with (
        patch("app.services.llm_service._call_gemini", side_effect=RateLimitError("429")),
        patch("app.services.llm_service._call_groq", return_value=fake_groq_out),
        patch("app.services.llm_service.time.sleep", return_value=None),
    ):
        res = generate_grounded_answer(
            "What is the minimum FD deposit?",
            _sample_chunks(),
            provider="gemini",
        )
    assert res.provider_used == "groq"
    assert res.model_used == "openai/gpt-oss-120b"
    assert res.fallback_used is True
    assert res.grounded is True
