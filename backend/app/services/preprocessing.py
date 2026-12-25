"""
Text cleaning, section/FAQ parsing, wrapped-line joining, split-table merging,
malformed-amount flagging, and deduplication for extracted FinBase PDF pages.
"""

import json
import re
from pathlib import Path
from typing import Any

from app.services.document_loader import load_all_pdfs


# Malformed amounts that appear literally in the source PDFs (Rule 3)
MALFORMED_AMOUNT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"₹5,00,0(?!\d)"),
        " [Note: amount '₹5,00,0' appears malformed in source PDF and is unclear]",
    ),
    (
        re.compile(r"₹1,00,0(?!\d)"),
        " [Note: amount '₹1,00,0' appears malformed in source PDF and is unclear]",
    ),
]

SECTION_HEADING_RE = re.compile(
    r"^Section\s+(?P<num>\d+(?:\.\d+)?|[A-Z]+-EXT-\d+)\s*:\s*.+$"
)
SUBHEADING_RE = re.compile(r"^\d+\.\d+\s+[A-Z].+$")
FAQ_HEADING_RE = re.compile(r"^Q(\d{3})\s*:\s*.+$")
LIST_ITEM_RE = re.compile(r"^(?:[•\-]\s+|\d+\.\s+)")
TOC_LINE_RE = re.compile(r"^[•\-]\s*\[Section\s+.+?\]\(#section-\d+\)\s*$")

CLAUSE_CODE_RE = re.compile(
    r"\b(?:FB-(?:WLTH|PAY-MEC|CCO|SAV-OPS|OPS|SEC-STD|STD-[A-Z]+)-\d+"
    r"|WLTH-(?:POL|SEBI)-\d+|WLT-CAT-\d+"
    r"|PAY-(?:ERR|SOP|REC)-\d+"
    r"|CC-(?:SEC|RULE|BILL)-\d+"
    r"|SAV-(?:OPS|RULE|AUD)-\d+"
    r"|MET-PL-\d+|PL-(?:REG|VAL)-\d+|PL-(?:MICRO|CORE|PRIME|EXECUTIVE|\d+)"
    r"|SEC-(?:POL|LOG)-\d+|KYC-SEC-DIR-\d+|REG-\d+)\b"
)

# Bulleted footer labels in Section 23 FAQs (e.g., Applicability, Switch Route, etc.)
FAQ_FOOTER_PREFIX_RE = re.compile(
    r"^[•\-]\s*(?:Instrument Category|Risk-o-meter Rating|Tax implication|Verification reference|"
    r"Switch Route|Reconciliation code|Dispute turnaround time|"
    r"Tier Scope|Billing Engine Code|Customer notification|Dispute window|"
    r"Account Classification|Verification engine|Statement proof|Support resolution SLA|"
    r"Applicability|Verification note|Exception criteria|Escalation SLA|"
    r"Verification Protocol|Security Event Log|Escalation Protocol|Regulatory reporting window):",
    re.IGNORECASE,
)


def clean_line(line: str) -> str:
    """Normalize currency symbol, strip literal markdown, and flag malformed amounts."""
    text = re.sub(r"■\s*(?=\d)", "₹", line)
    text = text.replace("■", "₹")
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"[ \t]+", " ", text).strip()

    for pattern, note in MALFORMED_AMOUNT_PATTERNS:
        if pattern.search(text) and note.strip() not in text:
            text = text + note

    return text


def _is_structural_line(line: str) -> bool:
    """Return True if line starts a heading, FAQ, list item, or table boundary."""
    return bool(
        SECTION_HEADING_RE.match(line)
        or SUBHEADING_RE.match(line)
        or FAQ_HEADING_RE.match(line)
        or LIST_ITEM_RE.match(line)
        or line in ("[TABLE]", "[/TABLE]")
    )


def join_wrapped_lines(lines: list[str]) -> list[str]:
    """
    Join wrapped lines within sentences and bullets while keeping headings,
    list items, and table rows separate.
    """
    joined: list[str] = []
    in_table = False

    for line in lines:
        if line == "[TABLE]":
            in_table = True
            joined.append(line)
            continue
        if line == "[/TABLE]":
            in_table = False
            joined.append(line)
            continue
        if in_table:
            joined.append(line)
            continue

        if not joined or _is_structural_line(line):
            joined.append(line)
            continue

        prev = joined[-1]
        if _is_structural_line(prev) and not LIST_ITEM_RE.match(prev) and not FAQ_HEADING_RE.match(prev):
            # Previous line is a section/subsection heading or [/TABLE] — keep separate
            joined.append(line)
        else:
            # Continuation of a wrapped sentence, bullet, or FAQ question
            joined[-1] = f"{prev} {line}"

    return joined


def merge_split_tables(text: str) -> str:
    """
    Join consecutive [TABLE] blocks split across a page break when they share
    the exact same column header row.
    """
    pattern = re.compile(r"\[/TABLE\]\n\[TABLE\]\n([^\n]+)\n")
    lines = text.splitlines()
    # Find each [/TABLE] followed immediately by [TABLE] and compare headers
    out_lines: list[str] = []
    i = 0
    last_header: str | None = None
    in_table = False

    while i < len(lines):
        line = lines[i]
        if line == "[TABLE]":
            header = lines[i + 1] if i + 1 < len(lines) else ""
            if (
                out_lines
                and out_lines[-1] == "[/TABLE]"
                and last_header is not None
                and header == last_header
            ):
                # Drop previous [/TABLE], current [TABLE], and duplicate header row
                out_lines.pop()
                in_table = True
                i += 2
                continue
            last_header = header
            in_table = True
            out_lines.append(line)
            i += 1
            continue

        if line == "[/TABLE]":
            in_table = False
            out_lines.append(line)
            i += 1
            continue

        if not in_table:
            last_header = None
        out_lines.append(line)
        i += 1

    return "\n".join(out_lines)


def _extract_doc_header(first_page_text: str) -> dict[str, str]:
    """Extract document-level metadata from page 1."""
    header: dict[str, str] = {}
    patterns = {
        "document_code": r"^Document Code:\s*(.+)$",
        "effective_date": r"^Effective Date:\s*(.+)$",
        "issuing_authority": r"^Issuing Authority:\s*(.+)$",
        "classification": r"^Classification:\s*(.+)$",
    }
    for line in first_page_text.splitlines():
        cleaned = clean_line(line)
        if "document_title" not in header and cleaned.startswith("FinBase "):
            header["document_title"] = cleaned
            continue
        for key, pat in patterns.items():
            m = re.match(pat, cleaned)
            if m:
                header[key] = m.group(1).strip()
    return header


def _extract_clauses(text: str, faq_id: str | None = None) -> list[str]:
    """Extract policy/clause/FAQ identifiers from a passage."""
    found: list[str] = []
    if faq_id:
        found.append(faq_id)
    for m in CLAUSE_CODE_RE.finditer(text):
        code = m.group(0).rstrip("-")
        if code and code not in found:
            found.append(code)
    return found


def _faq_qa_signature(text: str) -> str:
    """
    Signature for FAQ entries: keep ONLY the question and answer body,
    ignoring clause numbers, line wrapping, and the bulleted footer.
    """
    qa_lines: list[str] = []
    for line in text.splitlines():
        if FAQ_FOOTER_PREFIX_RE.match(line):
            continue
        qa_lines.append(line)
    qa_text = " ".join(qa_lines)
    # Strip Q001: prefix, trailing (case N), and [Reference ...: Clause ...]
    qa_text = re.sub(r"^Q\d{3}\s*:\s*", "", qa_text)
    qa_text = re.sub(
        r"\((?:Wealth product query|Payment incident case|Card operational case|"
        r"Operational inquiry|Operational case|Security case)\s+\d+\)",
        "",
        qa_text,
    )
    qa_text = re.sub(r"\[Reference[^\]]+\]", "", qa_text)
    qa_text = re.sub(r"\s+", " ", qa_text).strip()
    return f"FAQ::{qa_text}"


def _section_dedup_signature(text: str) -> str:
    """
    Build a canonical signature for non-FAQ sections.
    Masks ONLY section numbers and clause/standard/metric/error codes so that
    passages differing in ANY value, rate, limit, or condition remain separate.
    """
    sig = text
    sig = re.sub(
        r"^(Section\s+)(\d+)(\s*:.*?)\s+\2$",
        r"\1{SEC}\3 {SEC}",
        sig,
        flags=re.MULTILINE,
    )
    sig = re.sub(r"\bSection\s+\d+(?=\s*:)", "Section {SEC}", sig)
    sig = re.sub(
        r"\b(Guideline|Protocol|Rule|Clause|Standard)\s+\d+(?=\.\d+)",
        r"\1 {SEC}",
        sig,
    )
    sig = re.sub(
        r"\b(FB-(?:WLTH|PAY-MEC|CCO|SAV-OPS|OPS|SEC-STD|STD-[A-Z]+)-)\d+\b",
        r"\1{CODE}",
        sig,
    )
    sig = re.sub(
        r"\b(PAY-ERR-|SAV-OPS-|CC-SEC-|MET-PL-)\d+\b",
        r"\1{CODE}",
        sig,
    )
    return f"SEC::{sig}"


def parse_document_sections(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Clean pages of a single PDF, join wrapped lines, merge split tables,
    remove heading-only parent sections (attaching parent_section to subsections),
    and split into section-level and FAQ-level records.
    """
    if not pages:
        return []

    source = pages[0]["metadata"]["source"]
    category = pages[0]["metadata"]["category"]
    doc_header = _extract_doc_header(pages[0]["text"])

    tagged_lines: list[tuple[int, str]] = []
    seen_toc = False
    for page_rec in pages:
        pno = page_rec["metadata"]["page"]
        for raw_line in page_rec["text"].splitlines():
            if TOC_LINE_RE.match(raw_line.strip()):
                continue
            cleaned = clean_line(raw_line)
            if not cleaned:
                continue
            if pno == 1 and not seen_toc:
                if cleaned == "Table of Contents":
                    seen_toc = True
                continue
            tagged_lines.append((pno, cleaned))

    records: list[dict[str, Any]] = []
    current_section = "General"
    pending_parent_section: str | None = None
    in_faq_directory = False
    current_faq_id: str | None = None
    buf_lines: list[str] = []
    buf_pages: list[int] = []

    def flush_buffer() -> None:
        nonlocal pending_parent_section
        if not buf_lines:
            return

        # Skip heading-only top-level sections and carry parent heading to subsections
        if len(buf_lines) == 1 and SECTION_HEADING_RE.match(buf_lines[0]):
            if "." not in SECTION_HEADING_RE.match(buf_lines[0]).group("num"):
                pending_parent_section = buf_lines[0]
            buf_lines.clear()
            buf_pages.clear()
            return

        joined_lines = join_wrapped_lines(buf_lines)
        body = merge_split_tables("\n".join(joined_lines).strip())
        if not body:
            buf_lines.clear()
            buf_pages.clear()
            return

        unique_pages = sorted(set(buf_pages))
        clauses = _extract_clauses(body, faq_id=current_faq_id)

        sec_match = SECTION_HEADING_RE.match(current_section)
        is_subsection = bool(sec_match and "." in sec_match.group("num"))
        parent_section = pending_parent_section if is_subsection else None
        if not is_subsection:
            pending_parent_section = None

        meta: dict[str, Any] = {
            "source": source,
            "category": category,
            "document_code": doc_header.get("document_code", ""),
            "effective_date": doc_header.get("effective_date", ""),
            "page": unique_pages[0],
            "pages": unique_pages,
            "section": current_section,
            "sections": [current_section],
            "clauses": clauses,
            "is_faq": current_faq_id is not None,
            "dedup_count": 1,
        }
        if parent_section:
            meta["parent_section"] = parent_section

        records.append({"text": body, "metadata": meta})
        buf_lines.clear()
        buf_pages.clear()

    for pno, line in tagged_lines:
        if SECTION_HEADING_RE.match(line):
            flush_buffer()
            current_section = line
            in_faq_directory = "FAQ Directory" in line
            current_faq_id = None
            buf_lines.append(line)
            buf_pages.append(pno)
            continue

        faq_match = FAQ_HEADING_RE.match(line)
        if in_faq_directory and faq_match:
            flush_buffer()
            current_faq_id = f"Q{faq_match.group(1)}"
            buf_lines.append(line)
            buf_pages.append(pno)
            continue

        buf_lines.append(line)
        buf_pages.append(pno)

    flush_buffer()
    return records


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Merge duplicate FAQs (matching Q&A, ignoring clause numbers, wrapping, and
    bulleted footer) and duplicate sections (identical apart from section/clause code),
    preserving ALL merged sections, clauses, and pages in metadata.
    """
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    deduped: list[dict[str, Any]] = []

    for rec in records:
        meta = rec["metadata"]
        sig = (
            _faq_qa_signature(rec["text"])
            if meta.get("is_faq")
            else _section_dedup_signature(rec["text"])
        )
        key = (meta["source"], sig)

        if key not in seen:
            seen[key] = rec
            deduped.append(rec)
        else:
            existing_meta = seen[key]["metadata"]
            existing_meta["dedup_count"] += 1
            for p in meta["pages"]:
                if p not in existing_meta["pages"]:
                    existing_meta["pages"].append(p)
            existing_meta["pages"].sort()
            for s in meta["sections"]:
                if s not in existing_meta["sections"]:
                    existing_meta["sections"].append(s)
            for c in meta["clauses"]:
                if c not in existing_meta["clauses"]:
                    existing_meta["clauses"].append(c)

    return deduped


def process_all_documents(
    data_dir: Path,
    output_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Load, clean, parse, and deduplicate all 6 PDFs.
    Optionally save cleaned JSON and per-PDF readable .txt files to output_dir.
    """
    all_pages = load_all_pdfs(data_dir)

    pages_by_source: dict[str, list[dict[str, Any]]] = {}
    for page in all_pages:
        src = page["metadata"]["source"]
        pages_by_source.setdefault(src, []).append(page)

    all_deduped_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for src, src_pages in sorted(pages_by_source.items()):
        raw_recs = parse_document_sections(src_pages)
        deduped_recs = deduplicate_records(raw_recs)
        all_deduped_records.extend(deduped_recs)

        faq_count = sum(1 for r in deduped_recs if r["metadata"]["is_faq"])
        non_faq_count = len(deduped_recs) - faq_count
        remaining_boxes = sum(r["text"].count("■") for r in deduped_recs)
        stats[src] = {
            "pages": len(src_pages),
            "raw_records": len(raw_recs),
            "deduped_records": len(deduped_recs),
            "faq_records": faq_count,
            "non_faq_records": non_faq_count,
            "remaining_box_chars": remaining_boxes,
        }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "cleaned_sections.json"
        json_path.write_text(
            json.dumps(all_deduped_records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        for src in sorted(pages_by_source.keys()):
            src_recs = [r for r in all_deduped_records if r["metadata"]["source"] == src]
            txt_lines: list[str] = []
            for r in src_recs:
                m = r["metadata"]
                parent = f" | Parent: {m['parent_section']}" if m.get("parent_section") else ""
                txt_lines.append(
                    f"=== {m['source']} | Pages: {m['pages']} | "
                    f"Sections: {m['sections']}{parent} | Clauses: {m['clauses']} | "
                    f"Merged: {m['dedup_count']}x ==="
                )
                txt_lines.append(r["text"])
                txt_lines.append("")
            txt_path = output_dir / f"{Path(src).stem}_cleaned.txt"
            txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    return all_deduped_records, stats


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    data_path = base_dir / "data"
    out_path = data_path / "extracted"
    records, summary = process_all_documents(data_path, out_path)
    total_faqs = sum(s["faq_records"] for s in summary.values())
    print("Extraction & Cleaning Summary:")
    print(json.dumps(summary, indent=2))
    print(f"Total deduplicated records: {len(records)} (FAQs: {total_faqs}, Non-FAQ: {len(records) - total_faqs})")
    print(f"Saved outputs to: {out_path}")
