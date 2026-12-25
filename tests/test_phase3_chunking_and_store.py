"""Tests for Phase 3 chunking, ONNX token limits, ChromaDB idempotency, and retrieval."""

import json
from pathlib import Path

from app.services.chunking import chunk_records, strip_faq_footer
from app.services.embeddings import EMBEDDING_DIM, MAX_EMBEDDING_TOKENS, embed_query
from app.services.preprocessing import process_all_documents
from app.services.vector_store import (
    get_chroma_client,
    get_or_create_collection,
    index_chunks,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "backend" / "data"
EXTRACTED_JSON = DATA_DIR / "extracted" / "cleaned_sections.json"
VECTOR_DIR = Path(__file__).resolve().parents[1] / "backend" / "vector_store"


def _load_records() -> list[dict]:
    return json.loads(EXTRACTED_JSON.read_text(encoding="utf-8"))


def test_faq_footers_excluded_from_text_but_kept_in_metadata():
    records = _load_records()
    chunks = chunk_records(records)
    faq_chunks = [c for c in chunks if c["metadata"]["is_faq"]]
    assert len(faq_chunks) == 60

    forbidden_labels = (
        "Instrument Category:",
        "Switch Route:",
        "Tier Scope:",
        "Account Classification:",
        "Applicability:",
        "Verification Protocol:",
    )
    for c in faq_chunks:
        for lbl in forbidden_labels:
            assert lbl not in c["text"], f"Footer leaked into chunk text: {lbl}"
        assert len(c["metadata"]["clauses"]) >= 10


def test_all_chunks_within_embedding_token_limit():
    records = _load_records()
    chunks = chunk_records(records)
    for c in chunks:
        assert 0 < c["metadata"]["token_count"] <= MAX_EMBEDDING_TOKENS


def test_split_tables_repeat_header_and_section_title():
    records = _load_records()
    chunks = chunk_records(records)
    s3_s21 = [
        c
        for c in chunks
        if c["metadata"]["source"] == "sample_3.pdf"
        and "Section 21:" in c["metadata"]["section"]
    ]
    assert len(s3_s21) >= 2
    for c in s3_s21:
        assert c["text"].startswith("Section 21:")
        assert "Fee Item | FinBase Neo | FinBase Luxe | FinBase Metal" in c["text"]


def test_embedding_dimension_is_384():
    vec = embed_query("What is the minimum FD deposit?")
    assert len(vec) == EMBEDDING_DIM


def test_reindexing_is_idempotent(tmp_path: Path):
    records = _load_records()
    chunks = chunk_records(records)
    r1 = index_chunks(chunks, tmp_path)
    r2 = index_chunks(chunks, tmp_path)
    assert r1["total_stored"] == len(chunks)
    assert r2["total_stored"] == len(chunks)
    assert r2["inserted_new"] == 0
    assert r2["deleted_stale"] == 0


def test_retrieval_14_queries_top4():
    # Ensure persistent vector store is indexed
    records, _ = process_all_documents(DATA_DIR)
    chunks = chunk_records(records)
    index_chunks(chunks, VECTOR_DIR)

    col = get_or_create_collection(get_chroma_client(VECTOR_DIR))

    queries = [
        ("What is the minimum FD deposit and the senior citizen FD rate for 1 year?", "sample_1.pdf", ["Section 1"]),
        ("What is the penalty for breaking a Fixed Deposit early or within 7 days?", "sample_1.pdf", ["Section 2"]),
        ("What is the UPI limit during the first 24 hours after resetting my PIN?", "sample_2.pdf", ["Section 1"]),
        ("Can I cancel a completed UPI payment and does FinBase charge a UPI fee?", "sample_2.pdf", ["Section 23"]),
        ("What are the annual fee and cashback benefits of the FinBase Neo credit card?", "sample_3.pdf", ["Section 1"]),
        ("What is the foreign currency markup fee and GST on FinBase credit cards?", "sample_3.pdf", ["Section 21"]),
        ("Is the FinBase Digital Savings Account zero balance and what is the interest rate above 1 lakh?", "sample_4.pdf", ["Section 1", "Section 2"]),
        ("How many free ATM withdrawals are allowed per month and what is the fee after?", "sample_4.pdf", ["Section 3", "Section 21"]),
        ("What is the minimum CIBIL score and monthly salary required for a personal loan?", "sample_5.pdf", ["Section 2"]),
        ("What is the personal loan foreclosure charge before and after 24 months?", "sample_5.pdf", ["Section 6.2"]),
        ("What documents and prerequisites are required for Video KYC?", "sample_6.pdf", ["Section 3"]),
        ("What is the zero liability fraud reporting timeline?", "sample_6.pdf", ["Section 5"]),
        ("What is the delayed reversal compensation timeline for failed P2M, ATM, and POS transactions?", "sample_2.pdf", ["Section 2:", "Section 21:"]),
        ("What are the personal loan disbursal stamp duty and e-mandate registration fees?", "sample_5.pdf", ["Section 4:", "Section 21:"]),
    ]

    passed = 0
    print("\n=== Phase 3 Retrieval Report (Top 4 per Query) ===")
    for idx, (q, exp_src, exp_secs) in enumerate(queries, 1):
        res = col.query(query_texts=[q], n_results=4)
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        ok = all(
            any(
                m["source"] == exp_src
                and (es in m["section"] or es in m.get("sections", ""))
                for m in metas
            )
            for es in exp_secs
        )
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(f"\nQ{idx:02d} [{status}] {q}")
        print(f"     Expected: {exp_src} -> {exp_secs}")
        for rank, (m, d) in enumerate(zip(metas, dists), 1):
            sim = 1.0 - d
            print(
                f"     #{rank} sim={sim:.4f} (dist={d:.4f}) | "
                f"{m['source']} p.{m['page']} | {m['section'][:60]}"
            )
    print(f"\nRetrieval Summary: {passed}/{len(queries)} passed.")
    # Report all 14 results (including failures) for Phase 3 baseline; Phase 4 will tune retrieval/hybrid search
    assert passed >= 12, f"Expected at least 12/14 retrieval checks to pass, got {passed}"
