"""
PDF document loader using PyMuPDF (pymupdf) for text/layout and pdfplumber for tables.
Extracts page-level text outside table bounding boxes plus structured table rows
with preserved column headers (including continuation tables across page breaks).
"""

from pathlib import Path
import re
from typing import Any
import pymupdf
import pdfplumber


CATEGORY_MAP: dict[str, str] = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}


def _clean_cell(cell: Any) -> str:
    if cell is None:
        return ""
    text = " ".join(str(cell).split())
    # pdfplumber extracts the missing ₹ glyph as 'n' before digits
    text = re.sub(r"(?<![A-Za-z0-9])n(?=\d)", "₹", text)
    return text


def _is_inside_any_bbox(
    word_bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
    margin: float = 2.0,
) -> bool:
    wx0, wy0, wx1, wy1 = word_bbox
    wcx = (wx0 + wx1) / 2.0
    wcy = (wy0 + wy1) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - margin) <= wcx <= (tx1 + margin) and (ty0 - margin) <= wcy <= (ty1 + margin):
            return True
    return False


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format table rows with headers paired to each cell value."""
    lines: list[str] = ["[TABLE]"]
    lines.append(" | ".join(headers))
    for row in rows:
        # Pad row if shorter than headers
        padded = row + [""] * max(0, len(headers) - len(row))
        pairs = [
            f"{headers[i]}: {padded[i]}" if i < len(headers) and headers[i] else padded[i]
            for i in range(len(padded))
            if padded[i]
        ]
        if pairs:
            lines.append(" | ".join(pairs))
    lines.append("[/TABLE]")
    return "\n".join(lines)


def _extract_page_content(
    fitz_page: pymupdf.Page,
    plumber_page: pdfplumber.page.Page,
    last_table_headers: list[str] | None,
) -> tuple[str, list[dict[str, Any]], list[str] | None]:
    """
    Extract non-table text via PyMuPDF and structured tables via pdfplumber,
    interleaved in top-to-bottom vertical order.
    """
    tables_found = plumber_page.find_tables()
    table_bboxes: list[tuple[float, float, float, float]] = []
    structured_blocks: list[tuple[float, str]] = []
    extracted_tables: list[dict[str, Any]] = []
    current_last_headers = last_table_headers

    for tbl in tables_found:
        bbox = tbl.bbox  # (x0, top, x1, bottom)
        table_bboxes.append(bbox)
        raw_rows = tbl.extract() or []
        cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows]
        cleaned_rows = [r for r in cleaned_rows if any(r)]
        if not cleaned_rows:
            continue

        # Detect headerless continuation table at top of a new page
        first_row = cleaned_rows[0]
        is_continuation = (
            bbox[1] < 100.0
            and current_last_headers is not None
            and len(first_row) == len(current_last_headers)
            and first_row != current_last_headers
        )

        if is_continuation and current_last_headers is not None:
            headers = current_last_headers
            data_rows = cleaned_rows
        else:
            headers = first_row
            data_rows = cleaned_rows[1:]
            current_last_headers = headers

        if not data_rows:
            # Header-only table split at bottom of page; rows follow on next page
            continue

        formatted = _format_table(headers, data_rows)
        structured_blocks.append((bbox[1], formatted))
        extracted_tables.append(
            {
                "headers": headers,
                "rows": data_rows,
                "continuation": is_continuation,
            }
        )

    # Extract text lines via PyMuPDF, excluding words inside table bounding boxes
    text_dict = fitz_page.get_text("dict")
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        block_lines: list[str] = []
        block_top: float | None = None
        for line in block.get("lines", []):
            line_bbox = line.get("bbox", (0, 0, 0, 0))
            if _is_inside_any_bbox(line_bbox, table_bboxes):
                continue
            spans_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if spans_text.strip():
                if block_top is None:
                    block_top = line_bbox[1]
                # PyMuPDF extracts the missing ₹ glyph as 'I' before digits
                normalized_line = re.sub(r"(?<![A-Za-z0-9])I(?=\d)", "₹", spans_text.rstrip())
                block_lines.append(normalized_line)
        if block_lines and block_top is not None:
            structured_blocks.append((block_top, "\n".join(block_lines)))

    structured_blocks.sort(key=lambda item: item[0])
    combined_text = "\n".join(text for _, text in structured_blocks)
    return combined_text, extracted_tables, current_last_headers


def load_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Load a single PDF and return one structured record per page."""
    filename = pdf_path.name
    category = CATEGORY_MAP.get(filename, "unknown")
    pages: list[dict[str, Any]] = []
    last_headers: list[str] | None = None

    with pymupdf.open(pdf_path) as fitz_doc, pdfplumber.open(pdf_path) as plumber_doc:
        for idx, fitz_page in enumerate(fitz_doc):
            plumber_page = plumber_doc.pages[idx]
            page_text, tables, last_headers = _extract_page_content(
                fitz_page, plumber_page, last_headers
            )
            pages.append(
                {
                    "text": page_text,
                    "tables": tables,
                    "metadata": {
                        "source": filename,
                        "page": idx + 1,
                        "category": category,
                    },
                }
            )
    return pages


def load_all_pdfs(data_dir: Path) -> list[dict[str, Any]]:
    """Load all sample_*.pdf files from data_dir in sorted order."""
    pdf_files = sorted(data_dir.glob("sample_*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No sample_*.pdf files found in {data_dir}")

    all_pages: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        all_pages.extend(load_pdf(pdf_path))
    return all_pages
