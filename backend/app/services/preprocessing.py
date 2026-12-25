"""
Text cleaning, section/FAQ parsing, malformed-amount flagging, and strict
deduplication for extracted FinBase PDF pages.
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
    r"^Section\s+(?:\d+(?:\.\d+)?|[A-Z]+-EXT-\d+)\s*:\s*.+$"
)
FAQ_HEADING_RE = re.compile(r"^Q(\d{3})\s*:\s*.+$")
TOC_LINE_RE = re.compile(r"^[•\-]\s*\[Section\s+.+?\]\(#section-\d+\)\s*$")
CLAUSE_CODE_RE = re.compile(
    r"\b(?:FB-(?:WLTH|PAY-MEC|CCO|SAV-OPS|OPS|SEC-STD|STD-[A-Z]+)-\d+"
    r"|WLTH-(?:POL|SEBI)-\d+|WLT-CAT-\d+"
    r"|PAY-(?:ERR|SOP|REC)-\d+"
    r"|CC-(?:SEC|RULE|BILL)-\d+"
    r"|SAV-(?:OPS|RULE|AUD)-\d+"
    r"|MET-PL-\d+|PL-(?:REG|VAL|MICRO|CORE|PRIME|EXECUTIVE)-\d*"
    r"|SEC-(?:POL|LOG)-\d+|KYC-SEC-DIR-\d+|REG-\d+)\b"
)


def clean_line(line: str) -> str:
    """Normalize currency symbol, strip literal markdown, and flag malformed amounts."""
    # Replace black square ■ with ₹ (in these PDFs, ■ is always the missing ₹ glyph)
    text = re.sub(r"■\s*(?=\d)", "₹", line)
    text = text.replace("■", "₹")

    # Strip literal markdown bold and inline code backticks
    text = text.replace("**", "").replace("`", "")

    # Collapse runs of spaces/tabs while preserving content
    text = re.sub(r"[ \t]+", " ", text).strip()

    # Flag malformed amounts without altering the original digits
    for pattern, note in MALFORMED_AMOUNT_PATTERNS:
        if pattern.search(text) and note.strip() not in text:
            text = text + note

    return text


def _extract_doc_header(first_page_text: str) -> dict[str, str]:
    """Extract document-level metadata from page 1."""
    header: dict[str, str] = {}
    patterns = {
        "document_title": r"^FinBase .+$",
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
            if key == "document_title":
                continue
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


def _dedup_signature(text: str) -> str:
    """
    Build a canonical signature for strict deduplication (Rule 1).
    Masks ONLY section numbers and clause/FAQ/telemetry codes so that passages
    differing in ANY value, rate, limit, or condition remain separate.
    """
    sig = text
    # Mask Section N: ... N (both leading and optional trailing section number)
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
    # Mask standard/policy/metric/error/FAQ codes
    sig = re.sub(
        r"\b(FB-(?:WLTH|PAY-MEC|CCO|SAV-OPS|OPS|SEC-STD|STD-[A-Z]+)-)\d+\b",
        r"\1{CODE}",
        sig,
    )
    sig = re.sub(
        r"\b(PAY-ERR-|PAY-SOP-|PAY-REC-|WLTH-POL-|WLTH-SEBI-|CC-SEC-|CC-RULE-|CC-BILL-|"
        r"SAV-OPS-|SAV-RULE-|SAV-AUD-|MET-PL-|PL-REG-|PL-VAL-|SEC-POL-|SEC-LOG-)\d+\b",
        r"\1{CODE}",
        sig,
    )
    # Mask FAQ item numbers and trailing case numbers
    sig = re.sub(r"^Q\d{3}\s*:", "Q{CODE}:", sig, flags=re.MULTILINE)
    sig = re.sub(
        r"\(((?:Wealth product query|Payment incident case|Card operational case|"
        r"Operational inquiry|Operational case|Security case)\s+)\d+\)",
        r"(\1{CODE})",
        sig,
    )
    return sig


def parse_document_sections(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Clean pages of a single PDF and split them into section-level and FAQ-level
    records with full metadata (source, category, pages, section, clauses).
    """
    if not pages:
        return []

    source = pages[0]["metadata"]["source"]
    category = pages[0]["metadata"]["category"]
    doc_header = _extract_doc_header(pages[0]["text"])

    # Flatten cleaned lines with their source page number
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
    in_faq_directory = False
    current_faq_id: str | None = None
    buf_lines: list[str] = []
    buf_pages: list[int] = []

    def flush_buffer() -> None:
        if not buf_lines:
            return
        body = "\n".join(buf_lines).strip()
        if not body:
            return
        unique_pages = sorted(set(buf_pages))
        clauses = _extract_clauses(body, faq_id=current_faq_id)
        records.append(
            {
                "text": body,
                "metadata": {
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
                },
            }
        )
        buf_lines.clear()
        buf_pages.clear()

    for pno, line in tagged_lines:
        sec_match = SECTION_HEADING_RE.match(line)
        if sec_match:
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
    Merge ONLY records whose text is identical apart from section number or clause code,
    preserving ALL merged sections, clauses, and page numbers in metadata.
    """
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    deduped: list[dict[str, Any]] = []

    for rec in records:
        meta = rec["metadata"]
        sig = _dedup_signature(rec["text"])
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

    all_raw_records: list[dict[str, Any]] = []
    all_deduped_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for src, src_pages in sorted(pages_by_source.items()):
        raw_recs = parse_document_sections(src_pages)
        deduped_recs = deduplicate_records(raw_recs)
        all_raw_records.extend(raw_recs)
        all_deduped_records.extend(deduped_recs)

        remaining_boxes = sum(r["text"].count("■") for r in deduped_recs)
        stats[src] = {
            "pages": len(src_pages),
            "raw_records": len(raw_recs),
            "deduped_records": len(deduped_recs),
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
                txt_lines.append(
                    f"=== {m['source']} | Pages: {m['pages']} | "
                    f"Sections: {m['sections']} | Clauses: {m['clauses']} | "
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
    print("Extraction & Cleaning Summary:")
    print(json.dumps(summary, indent=2))
    print(f"Total deduplicated records: {len(records)}")
    print(f"Saved outputs to: {out_path}")
