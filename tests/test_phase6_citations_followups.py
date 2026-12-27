"""
Phase 6 mocked unit tests for metadata-only citations, follow-up rewriting,
and end-to-end conversation turns. Never calls external APIs.
"""

from unittest.mock import MagicMock, patch

from app.services.citation_service import build_citations
from app.services.conversation_service import (
    ConversationStore,
    rewrite_followup_query,
    run_chat_turn,
)
from app.services.llm_service import LLMGenerationResult, ProviderError, RateLimitError


SAMPLE_CHUNKS = [
    {
        "id": "c1",
        "text": "Senior citizens earn 7.50% p.a. for 1-year Fixed Deposits.",
        "metadata": {
            "source": "sample_1.pdf",
            "section": "Section 1: FD Interest Rates",
            "page": "2",
            "category": "Fixed Deposits",
            "clauses": "FD-01",
        },
        "vector_score": 0.72,
    },
    {
        "id": "c2",
        "text": "Senior citizens earn 7.50% p.a. for 1-year Fixed Deposits (table).",
        "metadata": {
            "source": "sample_1.pdf",
            "section": "Section 1: FD Interest Rates",
            "page": "2",
            "category": "Fixed Deposits",
            "clauses": "FD-02",
        },
        "vector_score": 0.68,
    },
    {
        "id": "c3",
        "text": "Minimum FD deposit is ₹1,000.",
        "metadata": {
            "source": "sample_1.pdf",
            "section": "Section 3: FD Eligibility",
            "page": "4",
            "category": "Fixed Deposits",
            "clauses": "",
        },
        "vector_score": 0.61,
    },
]


def test_citations_built_from_metadata_only():
    # Even if indices include duplicates or out-of-range, only valid unique metadata is returned
    citations = build_citations(
        chunks=SAMPLE_CHUNKS,
        supporting_chunk_indices=[1, 2, 3, 99],
        abstained=False,
    )
    assert len(citations) == 2
    assert citations[0].document == "sample_1.pdf"
    assert citations[0].section == "Section 1: FD Interest Rates"
    assert citations[0].page == "2"
    assert citations[1].document == "sample_1.pdf"
    assert citations[1].section == "Section 3: FD Eligibility"
    assert citations[1].page == "4"


def test_citations_empty_on_abstention():
    citations = build_citations(
        chunks=SAMPLE_CHUNKS,
        supporting_chunk_indices=[1, 3],
        abstained=True,
    )
    assert citations == []


def test_rewrite_skipped_when_no_history():
    with patch("app.services.conversation_service._call_groq_rewrite") as mock_groq, patch(
        "app.services.conversation_service._call_gemini_rewrite"
    ) as mock_gem:
        out = rewrite_followup_query("What is the FD rate?", history=[], provider="groq")
    assert out == "What is the FD rate?"
    mock_groq.assert_not_called()
    mock_gem.assert_not_called()


def test_rewrite_followup_fallback_and_safe_default():
    history = [
        {"role": "user", "content": "What is the 1-year FD rate?"},
        {"role": "assistant", "content": "The 1-year FD rate is 7.00% p.a."},
    ]
    # Primary rate-limits -> falls back to secondary
    with patch(
        "app.services.conversation_service._call_groq_rewrite",
        side_effect=RateLimitError("429", is_daily_limit=True),
    ), patch(
        "app.services.conversation_service._call_gemini_rewrite",
        return_value="What is the 1-year FD rate for a 65-year-old senior citizen?",
    ):
        rewritten = rewrite_followup_query(
            "What would my 65-year-old father get?",
            history=history,
            provider="groq",
        )
    assert rewritten == "What is the 1-year FD rate for a 65-year-old senior citizen?"

    # Both fail -> safely returns original question without crashing
    with patch(
        "app.services.conversation_service._call_groq_rewrite",
        side_effect=ProviderError("down"),
    ), patch(
        "app.services.conversation_service._call_gemini_rewrite",
        side_effect=ProviderError("down"),
    ):
        fallback_q = rewrite_followup_query(
            "What about premature withdrawal?",
            history=history,
            provider="groq",
        )
    assert fallback_q == "What about premature withdrawal?"


def test_run_chat_turn_followup_re_retrieves_and_cites():
    store = ConversationStore()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [SAMPLE_CHUNKS[0], SAMPLE_CHUNKS[2]]

    turn1_llm = LLMGenerationResult(
        evidence=["[CONTEXT 1] 1-year FD is 7.00% p.a."],
        answer="The 1-year FD rate is 7.00% p.a.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
        provider_used="gemini",
        model_used="gemini-3.5-flash-lite",
        fallback_used=False,
        total_tokens=200,
    )
    turn2_llm = LLMGenerationResult(
        evidence=["[CONTEXT 1] Senior citizens earn 7.50% p.a."],
        answer="For a 65-year-old senior citizen, the 1-year FD rate is 7.50% p.a.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
        provider_used="gemini",
        model_used="gemini-3.5-flash-lite",
        fallback_used=False,
        total_tokens=220,
    )

    with patch(
        "app.services.conversation_service.expand_chunks_to_sections",
        side_effect=lambda chunks, **kwargs: chunks,
    ), patch(
        "app.services.conversation_service.generate_grounded_answer",
        side_effect=[turn1_llm, turn2_llm],
    ), patch(
        "app.services.conversation_service._call_gemini_rewrite",
        return_value="What is the 1-year FD rate for a 65-year-old senior citizen?",
    ):
        res1 = run_chat_turn(
            question="What is the 1-year FD rate?",
            conversation_id="sess_1",
            retriever=mock_retriever,
            store=store,
            provider="gemini",
        )
        res2 = run_chat_turn(
            question="What would my 65-year-old father get?",
            conversation_id="sess_1",
            retriever=mock_retriever,
            store=store,
            provider="gemini",
        )

    assert res1.conversation_id == "sess_1"
    assert res1.standalone_query == "What is the 1-year FD rate?"
    assert len(res1.sources) == 1
    assert res1.sources[0].document == "sample_1.pdf"

    assert res2.standalone_query == "What is the 1-year FD rate for a 65-year-old senior citizen?"
    assert mock_retriever.retrieve.call_args_list[1].args[0] == (
        "What is the 1-year Fixed Deposit rate for a 65-year-old senior citizen?"
    )
    assert len(res2.sources) == 1
    assert res2.sources[0].section == "Section 1: FD Interest Rates"


def test_run_chat_turn_expands_split_section_from_extracted_sections_path():
    store = ConversationStore()
    partial_chunk = {
        "id": "partial_sec1",
        "text": "Section 1: Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage\nTenure Bucket: 3 years to 5 years | Regular Customer Rate (p.a.): 7.00% p.a.",
        "metadata": {
            "source": "sample_1.pdf",
            "section": "Section 1: Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage",
            "page": 1,
            "category": "fixed_deposits_wealth",
            "clauses": "",
            "is_faq": False,
        },
        "vector_score": 0.65,
    }
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [partial_chunk]

    captured_chunks = {}

    def _fake_generate(question, chunks, **kwargs):
        captured_chunks["chunks"] = chunks
        return LLMGenerationResult(
            evidence=["[CONTEXT 1] 1 year to less than 2 years: 7.50% p.a."],
            answer="The regular 1-year FD rate is 7.50% p.a.",
            grounded=True,
            abstained=False,
            supporting_chunk_indices=[1],
            provider_used="gemini",
            model_used="gemini-3.5-flash-lite",
            fallback_used=False,
            total_tokens=150,
        )

    with patch(
        "app.services.conversation_service.generate_grounded_answer",
        side_effect=_fake_generate,
    ):
        res = run_chat_turn(
            question="What is the standard 1-year FD interest rate?",
            conversation_id=None,
            retriever=mock_retriever,
            store=store,
            provider="gemini",
        )

    expanded = captured_chunks["chunks"]
    assert len(expanded) == 1
    assert "1 year to less than 2 years" in expanded[0]["text"]
    assert "7.50% p.a." in expanded[0]["text"]
    assert res.sources[0].document == "sample_1.pdf"
    assert "Section 1:" in res.sources[0].section


def test_excerpt_strips_table_markers_and_keeps_rows_readable():
    table_chunk = {
        "id": "t1",
        "text": (
            "Section 1: Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage\n"
            "[TABLE]\n"
            "Tenure Bucket | Regular Customer Rate (p.a.) | Senior Citizen Rate (60+ yrs)\n"
            "Tenure Bucket: 7 days to 180 days | Regular Customer Rate (p.a.): 5.50% p.a. | Senior Citizen Rate (60+ yrs): 6.00% p.a.\n"
            "Tenure Bucket: 1 year to less than 2 years | Regular Customer Rate (p.a.): 7.50% p.a. | Senior Citizen Rate (60+ yrs): 8.00% p.a.\n"
            "Tenure Bucket: 2 years to 3 years | Regular Customer Rate (p.a.): 7.25% p.a. | Senior Citizen Rate (60+ yrs): 7.75% p.a.\n"
            "Tenure Bucket: 3 years to 5 years | Regular Customer Rate (p.a.): 7.00% p.a. | Senior Citizen Rate (60+ yrs): 7.50% p.a.\n"
            "[/TABLE]\n"
        ),
        "metadata": {
            "source": "sample_1.pdf",
            "section": "Section 1: Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage",
            "page": 1,
            "category": "fixed_deposits_wealth",
            "clauses": "",
        },
    }
    citations = build_citations(
        chunks=[table_chunk],
        supporting_chunk_indices=[1],
        abstained=False,
    )
    assert len(citations) == 1
    excerpt = citations[0].excerpt
    assert "[TABLE]" not in excerpt
    assert "[/TABLE]" not in excerpt
    assert "1 year to less than 2 years" in excerpt
    assert "3 years to 5 years" in excerpt
    assert not excerpt.endswith("...")


def test_exact_greeting_returns_welcome_without_llm_or_retrieval():
    store = ConversationStore()
    mock_retriever = MagicMock()

    with patch(
        "app.services.conversation_service.generate_grounded_answer"
    ) as mock_gen:
        res_hi = run_chat_turn("hi", "g1", mock_retriever, store)
        res_hello = run_chat_turn("Hello!", "g1", mock_retriever, store)
        res_thanks = run_chat_turn("Thanks!", "g1", mock_retriever, store)
        res_ok = run_chat_turn("ok", "g1", mock_retriever, store)

    mock_retriever.retrieve.assert_not_called()
    mock_gen.assert_not_called()
    assert res_hi.abstained is False
    assert res_hi.sources == []
    assert "FinBase Support Assistant" in res_hi.answer
    assert "FinBase Support Assistant" in res_hello.answer
    assert "let me know" in res_thanks.answer.lower()
    assert "let me know" in res_ok.answer.lower()
    assert store.get_history("g1") == []


def test_question_starting_with_hi_runs_normal_rag():
    store = ConversationStore()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [SAMPLE_CHUNKS[0]]

    mocked_llm = LLMGenerationResult(
        evidence=["[CONTEXT 1] 1-year FD is 7.50% p.a."],
        answer="The 1-year FD rate is 7.50% p.a.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
        provider_used="gemini",
        model_used="gemini-3.5-flash-lite",
        fallback_used=False,
        total_tokens=120,
    )

    with patch(
        "app.services.conversation_service.expand_chunks_to_sections",
        side_effect=lambda chunks, **kwargs: chunks,
    ), patch(
        "app.services.conversation_service.generate_grounded_answer",
        return_value=mocked_llm,
    ):
        res = run_chat_turn(
            "Hi, what is the 1-year FD rate?",
            "g2",
            mock_retriever,
            store,
        )

    mock_retriever.retrieve.assert_called_once()
    assert "7.50% p.a." in res.answer
    assert len(res.sources) == 1


def test_question_hi_minimum_fd_and_timing_logs_no_question_or_keys(caplog):
    import logging

    store = ConversationStore()
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [SAMPLE_CHUNKS[2]]

    mocked_llm = LLMGenerationResult(
        evidence=["[CONTEXT 1] Minimum FD deposit is ₹1,000."],
        answer="The minimum Fixed Deposit amount is ₹1,000.",
        grounded=True,
        abstained=False,
        supporting_chunk_indices=[1],
        provider_used="gemini",
        model_used="gemini-3.5-flash-lite",
        fallback_used=False,
        retries=1,
        total_tokens=110,
    )

    with caplog.at_level(logging.INFO, logger="finbase.chat"), patch(
        "app.services.conversation_service.expand_chunks_to_sections",
        side_effect=lambda chunks, **kwargs: chunks,
    ), patch(
        "app.services.conversation_service.generate_grounded_answer",
        return_value=mocked_llm,
    ):
        res = run_chat_turn(
            "Hi, what is the minimum FD amount?",
            "timing_sess",
            mock_retriever,
            store,
        )

    assert "1,000" in res.answer
    assert len(res.sources) == 1
    timing_msgs = [r.message for r in caplog.records if "chat_timing" in r.message]
    assert len(timing_msgs) == 1
    msg = timing_msgs[0]
    for field in ("guardrail_ms=", "rewrite_ms=", "retrieval_ms=", "llm_ms=", "provider=gemini", "retries=1", "fallback=False"):
        assert field in msg
    assert "minimum FD amount" not in msg


def test_expand_banking_abbreviations_whole_words_only():
    from app.services.conversation_service import expand_banking_abbreviations

    assert expand_banking_abbreviations("What is the minimum FD amount?") == (
        "What is the minimum Fixed Deposit amount?"
    )
    assert expand_banking_abbreviations("Are FDs safe and what is the PL ROI?") == (
        "Are Fixed Deposits safe and what is the Personal Loan interest rate?"
    )
    # Whole-word only: words containing fd/pl/cc/roi as substrings must not change
    assert expand_banking_abbreviations("Check pdf refund account android") == (
        "Check pdf refund account android"
    )
