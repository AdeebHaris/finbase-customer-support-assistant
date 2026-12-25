"""Tests for Phase 4 evaluation dataset, HybridRetriever, and retrieval quality."""

import json
from pathlib import Path

from app.evaluation.evaluate_retrieval import score_question
from app.services.chunking import chunk_records
from app.services.preprocessing import process_all_documents
from app.services.retriever import HybridRetriever
from app.services.vector_store import index_chunks


DATA_DIR = Path(__file__).resolve().parents[1] / "backend" / "data"
QUESTIONS_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "app"
    / "evaluation"
    / "test_questions.json"
)


def test_evaluation_dataset_has_25_to_30_questions_and_required_types():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert 25 <= len(questions) <= 30

    splits = {q["split"] for q in questions}
    assert splits == {"tuning", "held_out"}

    types = {q["type"] for q in questions}
    for required_type in (
        "direct_factual",
        "numerical",
        "conditional",
        "comparison",
        "paraphrased",
        "cross_document",
        "follow_up",
        "unanswerable",
        "prompt_injection",
    ):
        assert required_type in types, f"Missing question type: {required_type}"

    # Verify E13 (Q08) accepts Section 3 or Section 21, and E09 (Q06) requires Section 21
    e09 = next(q for q in questions if q["id"] == "E09")
    assert e09["requirements"] == [{"source": "sample_3.pdf", "accepted_sections": ["Section 21:"]}]

    e13 = next(q for q in questions if q["id"] == "E13")
    assert e13["requirements"] == [{"source": "sample_4.pdf", "accepted_sections": ["Section 3:", "Section 21:"]}]


def test_hybrid_retriever_fixes_q06_and_satisfies_both_conflicts(tmp_path: Path):
    records, _ = process_all_documents(DATA_DIR)
    chunks = chunk_records(records, chunk_size=500, chunk_overlap=50)
    index_chunks(chunks, tmp_path)
    retriever = HybridRetriever(tmp_path)

    # Q06 / E09: foreign currency markup fee and GST -> must retrieve sample_3 Section 21
    res_q06 = retriever.retrieve(
        "What is the foreign currency markup fee and GST on FinBase credit cards?",
        top_k=4,
        mode="hybrid",
    )
    assert any(
        r["metadata"]["source"] == "sample_3.pdf" and "Section 21:" in r["metadata"]["section"]
        for r in res_q06
    )

    # Q08 / E13: ATM withdrawals -> Section 3 or Section 21
    res_q08 = retriever.retrieve(
        "How many free ATM withdrawals are allowed per month and what is the fee after?",
        top_k=4,
        mode="hybrid",
    )
    assert any(
        r["metadata"]["source"] == "sample_4.pdf"
        and ("Section 3:" in r["metadata"]["section"] or "Section 21:" in r["metadata"]["section"])
        for r in res_q08
    )

    # Conflict 1 (E07): sample_2 Section 2 AND Section 21
    res_e07 = retriever.retrieve(
        "What is the delayed reversal compensation timeline for failed P2M, ATM, and POS transactions?",
        top_k=6,
        mode="hybrid",
    )
    m_e07 = score_question(
        res_e07,
        [
            {"source": "sample_2.pdf", "accepted_sections": ["Section 2:"]},
            {"source": "sample_2.pdf", "accepted_sections": ["Section 21:"]},
        ],
        k=6,
    )
    assert m_e07["recall"] == 1.0

    # Conflict 2 (E17): sample_5 Section 4 AND Section 21
    res_e17 = retriever.retrieve(
        "What are the personal loan disbursal stamp duty and e-mandate registration fees?",
        top_k=6,
        mode="hybrid",
    )
    m_e17 = score_question(
        res_e17,
        [
            {"source": "sample_5.pdf", "accepted_sections": ["Section 4:"]},
            {"source": "sample_5.pdf", "accepted_sections": ["Section 21:"]},
        ],
        k=6,
    )
    assert m_e17["recall"] == 1.0
