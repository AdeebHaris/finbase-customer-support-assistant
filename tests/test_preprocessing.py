"""Tests for Phase 2 PDF extraction, cleaning, line joining, table merging, and deduplication."""

import json
from pathlib import Path

from app.services.preprocessing import join_wrapped_lines, merge_split_tables


EXTRACTED_JSON = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "data"
    / "extracted"
    / "cleaned_sections.json"
)


def _load_extracted() -> list[dict]:
    return json.loads(EXTRACTED_JSON.read_text(encoding="utf-8"))


def test_faq_deduplication_produces_60_records_with_all_codes_and_pages():
    records = _load_extracted()
    faqs = [r for r in records if r["metadata"]["is_faq"]]
    assert len(faqs) == 60

    by_source: dict[str, list[dict]] = {}
    for faq in faqs:
        by_source.setdefault(faq["metadata"]["source"], []).append(faq)

    assert len(by_source) == 6
    for src, src_faqs in by_source.items():
        assert len(src_faqs) == 10, f"{src} should have 10 unique FAQs"
        for faq in src_faqs:
            meta = faq["metadata"]
            assert meta["dedup_count"] == 10
            q_codes = [c for c in meta["clauses"] if c.startswith("Q")]
            assert len(q_codes) == 10, f"{src} FAQ missing Q-codes: {q_codes}"
            assert len(meta["pages"]) >= 5


def test_split_tables_joined_before_deduplication():
    records = _load_extracted()
    expected_merged = {
        "sample_1.pdf": ("Section 6:", "Section 14: Wealth Portfolio Risk & Asset Management Standards 14", 15),
        "sample_2.pdf": ("Section 4:", "Section 13: Payment Gateway Mechanics & Settlement Standards 13", 17),
        "sample_3.pdf": ("Section 4:", "Section 6: Credit Card Processing Rules & Security Standards 6", 17),
        "sample_4.pdf": ("Section 4:", "Section 18: Savings Account Telemetry & Operational Standards 18", 17),
        "sample_6.pdf": ("Section 7:", "Section 9: Information Security Architecture & Telemetry Standards 9", 14),
    }

    for src, (prefix, split_sec, expected_count) in expected_merged.items():
        matches = [
            r
            for r in records
            if r["metadata"]["source"] == src
            and r["metadata"]["section"].startswith(prefix)
        ]
        assert len(matches) == 1, f"{src} {prefix} should merge into 1 record"
        meta = matches[0]["metadata"]
        assert meta["dedup_count"] == expected_count
        assert split_sec in meta["sections"]
        assert matches[0]["text"].count("[TABLE]") == 1


def test_heading_only_records_removed_and_parent_attached():
    records = _load_extracted()
    s5 = [r for r in records if r["metadata"]["source"] == "sample_5.pdf"]

    # No record should have empty body or be only "Section 6: Prepayment..."
    for r in s5:
        lines = [ln for ln in r["text"].splitlines() if ln.strip()]
        assert len(lines) > 1, f"Heading-only record found: {r['text']}"

    sec6_subs = [
        r for r in s5 if r["metadata"]["section"].startswith("Section 6.")
    ]
    assert len(sec6_subs) == 3
    for sub in sec6_subs:
        assert (
            sub["metadata"].get("parent_section")
            == "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines"
        )


def test_wrapped_lines_joined_and_structure_preserved():
    sample_lines = [
        "Section 2: Premature Liquidation and Penalties",
        "• Premature Penalty: A penalty of 1.00% is deducted from the",
        "contracted interest rate applicable.",
        "[TABLE]",
        "Col A | Col B",
        "Col A: 1 | Col B: 2",
        "[/TABLE]",
    ]
    joined = join_wrapped_lines(sample_lines)
    assert joined == [
        "Section 2: Premature Liquidation and Penalties",
        "• Premature Penalty: A penalty of 1.00% is deducted from the contracted interest rate applicable.",
        "[TABLE]",
        "Col A | Col B",
        "Col A: 1 | Col B: 2",
        "[/TABLE]",
    ]


def test_merge_split_tables_unit():
    text = (
        "[TABLE]\nH1 | H2\nH1: a | H2: b\n[/TABLE]\n"
        "[TABLE]\nH1 | H2\nH1: c | H2: d\n[/TABLE]"
    )
    merged = merge_split_tables(text)
    assert merged.count("[TABLE]") == 1
    assert merged.count("[/TABLE]") == 1
    assert "H1: a | H2: b\nH1: c | H2: d" in merged


def test_no_box_chars_and_malformed_amounts_flagged():
    records = _load_extracted()
    all_text = "\n".join(r["text"] for r in records)
    assert "■" not in all_text
    assert "₹5,00,0" in all_text
    assert "₹1,00,0" in all_text
    assert "appears malformed in source PDF and is unclear" in all_text
