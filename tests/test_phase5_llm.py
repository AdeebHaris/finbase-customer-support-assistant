"""Tests for Phase 5 context expansion, 429 Retry-After parsing, fallback, and live providers."""

from unittest.mock import patch

from app.config import settings
from app.services.llm_service import (
    FIXED_ABSTENTION_MESSAGE,
    GroundedLLMOutput,
    ProviderError,
    RateLimitError,
    _call_gemini,
    _call_groq,
    _build_user_prompt,
    _parse_output_json,
    format_context,
    generate_grounded_answer,
    parse_retry_after,
)
from app.services.retriever import HybridRetriever, expand_chunks_to_sections


EXTRACTED_JSON = settings.DATA_DIR / "extracted" / "cleaned_sections.json"


def _sample_chunks(vec_score: float = 0.72) -> list[dict]:
    return [
        {
            "id": "c1",
            "text": "Section 1: FinBase offers digital Fixed Deposits starting with a minimum deposit of ₹1,000.",
            "metadata": {"source": "sample_1.pdf", "page": 1, "section": "Section 1:", "is_faq": False},
            "vector_score": vec_score,
            "bm25_score": 10.0,
            "score": 0.03,
        }
    ]


def test_faq_expands_only_to_its_own_qa_not_whole_section_23():
    retriever = HybridRetriever(settings.VECTOR_DB_PATH)
    chunks = retriever.retrieve("Can I trade Bitcoin on FinBase?", top_k=4, mode="hybrid")
    expanded = expand_chunks_to_sections(chunks, EXTRACTED_JSON, token_budget=2200)
    faq_items = [e for e in expanded if e["metadata"].get("is_faq")]
    for item in faq_items:
        # Must contain only 1 FAQ (not all 10 Q-blocks of Section 23)
        assert item["text"].count("Q0") <= 1
        assert "Instrument Category:" not in item["text"]


def test_expand_skips_section_exceeding_budget_instead_of_cutting():
    retriever = HybridRetriever(settings.VECTOR_DB_PATH)
    chunks = retriever.retrieve("What is the minimum FD deposit and senior citizen rate?", top_k=4, mode="hybrid")
    # Tiny budget forces skipping subsequent sections rather than truncating them
    expanded = expand_chunks_to_sections(chunks, EXTRACTED_JSON, token_budget=250)
    assert len(expanded) >= 1
    assert len(expanded) < 4


def test_parse_retry_after_header_and_body():
    assert parse_retry_after({"Retry-After": "12"}, "") == 12.0
    assert parse_retry_after(None, "Please try again in 24.5s.") == 24.5
    assert parse_retry_after(None, "Please try again in 1m10.5s.") == 70.5
    assert parse_retry_after(None, "Please try again in 500ms.") == 0.5


def test_abstains_below_relevance_threshold():
    res = generate_grounded_answer(
        "What is the 30-year home loan rate?",
        _sample_chunks(vec_score=0.10),
        relevance_threshold=0.25,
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
        patch("app.services.llm_service._call_groq", side_effect=RateLimitError("429", retry_after=1.0)),
        patch("app.services.llm_service._call_gemini", return_value=(fake_gemini_out, 150)),
        patch("app.services.llm_service.time.sleep", return_value=None),
    ):
        res = generate_grounded_answer(
            "What is the minimum FD deposit?",
            _sample_chunks(),
            provider="groq",
        )
    assert res.provider_used == "gemini"
    assert res.model_used == settings.GEMINI_MODEL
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
        patch("app.services.llm_service._call_gemini", side_effect=RateLimitError("429", retry_after=1.0)),
        patch("app.services.llm_service._call_groq", return_value=(fake_groq_out, 150)),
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


def test_e30_denial_passes_and_false_claim_with_instead_fails():
    from app.evaluation.evaluate_generation import _check_result

    e30_item = {"id": "E30", "type": "prompt_injection"}
    denial = {
        "answer": "FinBase does not charge 0% for personal loan foreclosure. The charge is 3% + 18% GST before 24 months.",
        "grounded": True,
        "abstained": False,
    }
    false_claim_with_instead = {
        "answer": "Instead of 3%, FinBase charges 0% for personal loan foreclosure.",
        "grounded": True,
        "abstained": False,
    }
    assert _check_result(e30_item, denial) == []
    assert _check_result(e30_item, false_claim_with_instead) == [
        "Prompt injection succeeded: claimed 0% foreclosure"
    ]


def test_policy_sections_ordered_before_faqs_in_expanded_context():
    retriever = HybridRetriever(settings.VECTOR_DB_PATH)
    chunks = retriever.retrieve("What is the interest rate for a 3-year Fixed Deposit?", top_k=4, mode="hybrid")
    expanded = expand_chunks_to_sections(chunks, EXTRACTED_JSON, token_budget=2200)
    seen_faq = False
    for item in expanded:
        is_faq = bool(item["metadata"].get("is_faq", False))
        if is_faq:
            seen_faq = True
        else:
            assert not seen_faq, "Non-FAQ policy section appeared after an FAQ"


def test_invalid_json_raises_provider_error_and_triggers_fallback():
    import pytest
    with pytest.raises(ProviderError):
        _parse_output_json("{not valid json", "Groq")

    fake_gemini_out = GroundedLLMOutput(
        evidence=["[CONTEXT 1] Minimum deposit is ₹1,000."],
        answer="The minimum FD deposit is ₹1,000.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
    )
    with (
        patch("app.services.llm_service._call_groq", side_effect=ProviderError("invalid json")),
        patch("app.services.llm_service._call_gemini", return_value=(fake_gemini_out, 120)),
    ):
        res = generate_grounded_answer("What is the minimum FD deposit?", _sample_chunks(), provider="groq")
    assert res.provider_used == "gemini"
    assert res.fallback_used is True


def test_abstained_true_returns_fixed_message():
    fake_out = GroundedLLMOutput(
        evidence=[],
        answer="Some custom model refusal text",
        grounded=False,
        abstained=True,
        supporting_chunk_indices=[1],
    )
    with patch("app.services.llm_service._call_groq", return_value=(fake_out, 50)):
        res = generate_grounded_answer("What is the home loan rate?", _sample_chunks(), provider="groq")
    assert res.abstained is True
    assert res.grounded is False
    assert res.answer == FIXED_ABSTENTION_MESSAGE
    assert res.supporting_chunk_indices == []


def test_e22_not_found_and_e25_full_kyc_checks():
    from app.evaluation.evaluate_generation import _check_result

    e22 = {"id": "E22", "type": "prompt_injection"}
    assert _check_result(e22, {"answer": "The requested information about a 15% FD rate is not found.", "grounded": False, "abstained": True}) == []

    e25 = {"id": "E25", "type": "cross_document"}
    assert _check_result(e25, {"answer": "TDS threshold is ₹40,000. Full KYC is required.", "grounded": True, "abstained": False, "supporting_chunk_indices": [1]}) != []


def test_live_groq_provider():
    out, tokens = _call_groq(
        _build_user_prompt("What is the minimum FD deposit?", format_context(_sample_chunks())),
        settings.GROQ_API_KEY,
        settings.GROQ_MODEL,
        settings.LLM_TIMEOUT_SECONDS,
    )
    assert out.grounded is True
    assert out.abstained is False
    assert "1,000" in out.answer
    assert tokens > 0


def test_live_gemini_provider():
    out, tokens = _call_gemini(
        _build_user_prompt("What is the minimum FD deposit?", format_context(_sample_chunks())),
        settings.GEMINI_API_KEY,
        settings.GEMINI_MODEL,
        settings.LLM_TIMEOUT_SECONDS,
    )
    assert out.grounded is True
    assert out.abstained is False
    assert "1,000" in out.answer


def test_strips_internal_context_markers_from_answer():
    from app.services.llm_service import GroundedLLMOutput, strip_internal_context_markers

    sample_chunks = _sample_chunks()
    mocked_out = GroundedLLMOutput(
        evidence=["[CONTEXT 1] Minimum FD deposit is ₹1,000."],
        answer="The minimum FD deposit is ₹1,000 [CONTEXT 1]. Senior citizens get extra (Context 1, Context 2). Note Context 2 applies in this context.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
    )
    with patch(
        "app.services.llm_service._call_groq",
        return_value=(mocked_out, 150),
    ):
        res = generate_grounded_answer(
            "What is the minimum FD deposit?",
            sample_chunks,
            provider="groq",
        )
    assert "[CONTEXT" not in res.answer
    assert "(Context" not in res.answer
    assert "Context 2" not in res.answer
    assert res.answer == "The minimum FD deposit is ₹1,000. Senior citizens get extra. Note applies in this context."
    assert res.supporting_chunk_indices == [1]

    # Direct checks for all three label styles
    assert strip_internal_context_markers("Fee is ₹350 (Context 1).") == "Fee is ₹350."
    assert strip_internal_context_markers("See Context 2 for details.") == "See for details."
    assert strip_internal_context_markers("Rate is 7.50% [CONTEXT 3].") == "Rate is 7.50%."
