"""
Section-aware, FAQ-aware, and table-aware document chunking.
- Excludes FAQ bulleted footers from chunk text (codes remain in metadata).
- Enforces token count <= MAX_SAFE_TOKENS (250 <= 256 model limit) so nothing is truncated.
- Repeats section title and table header row whenever a table is split.
"""

import hashlib
import re
from typing import Any
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.embeddings import MAX_EMBEDDING_TOKENS, count_tokens
from app.services.preprocessing import FAQ_FOOTER_PREFIX_RE


DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
MAX_SAFE_TOKENS = MAX_EMBEDDING_TOKENS - 6  # 250 tokens (safety margin under 256)

TABLE_BLOCK_RE = re.compile(r"(\[TABLE\]\n.*?\n\[/TABLE\])", re.DOTALL)


def strip_faq_footer(text: str) -> str:
    """Remove the rotating bulleted metadata footer from FAQ text."""
    kept = [ln for ln in text.splitlines() if not FAQ_FOOTER_PREFIX_RE.match(ln)]
    return "\n".join(kept).strip()


def _format_header_prefix(section_heading: str, parent_section: str | None = None) -> str:
    if parent_section:
        return f"{parent_section}\n{section_heading}"
    return section_heading


def _split_large_table(
    table_block: str,
    header_prefix: str,
    chunk_size: int,
    max_tokens: int = MAX_SAFE_TOKENS,
) -> list[str]:
    """Split a large [TABLE] block by rows while repeating section title and table header."""
    lines = table_block.splitlines()
    if len(lines) <= 3:
        return [f"{header_prefix}\n{table_block}"]

    header_line = lines[1]
    data_lines = [ln for ln in lines[2:-1] if ln.strip()]
    prefix = f"{header_prefix}\n[TABLE]\n{header_line}\n"
    suffix = "\n[/TABLE]"

    chunks: list[str] = []
    current_rows: list[str] = []

    for row in data_lines:
        candidate_rows = current_rows + [row]
        candidate = prefix + "\n".join(candidate_rows) + suffix
        if current_rows and (len(candidate) > chunk_size or count_tokens(candidate) > max_tokens):
            chunks.append(prefix + "\n".join(current_rows) + suffix)
            current_rows = [row]
        else:
            current_rows = candidate_rows

    if current_rows:
        chunks.append(prefix + "\n".join(current_rows) + suffix)

    return chunks


def _enforce_token_limit(
    pieces: list[str],
    header_prefix: str,
    chunk_overlap: int,
    max_tokens: int = MAX_SAFE_TOKENS,
) -> list[str]:
    """Ensure every piece is <= max_tokens using the embedding model's tokenizer."""
    token_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_tokens,
        chunk_overlap=min(30, max(0, chunk_overlap // 3)),
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: list[str] = []
    for piece in pieces:
        if count_tokens(piece) <= max_tokens:
            out.append(piece)
            continue
        # Sub-split by token count, preserving section title prefix
        sub_pieces = token_splitter.split_text(piece)
        for sp in sub_pieces:
            if not sp.startswith(header_prefix):
                sp_with_hdr = f"{header_prefix}\n{sp}"
                if count_tokens(sp_with_hdr) <= max_tokens:
                    sp = sp_with_hdr
            out.append(sp)
    return out


def _build_chunk_metadata(
    base_meta: dict[str, Any],
    chunk_index: int,
    chunk_text: str,
    token_count: int,
) -> dict[str, Any]:
    """Convert record metadata into ChromaDB-compatible scalar types."""
    content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
    pages = base_meta.get("pages", [base_meta.get("page", 1)])
    sections = base_meta.get("sections", [base_meta.get("section", "General")])
    clauses = base_meta.get("clauses", [])

    meta: dict[str, Any] = {
        "source": str(base_meta.get("source", "")),
        "category": str(base_meta.get("category", "")),
        "document_code": str(base_meta.get("document_code", "")),
        "effective_date": str(base_meta.get("effective_date", "")),
        "page": int(base_meta.get("page", 1)),
        "pages": ", ".join(str(p) for p in pages),
        "section": str(base_meta.get("section", "General")),
        "sections": " | ".join(sections),
        "clauses": ", ".join(clauses),
        "is_faq": bool(base_meta.get("is_faq", False)),
        "dedup_count": int(base_meta.get("dedup_count", 1)),
        "chunk_index": chunk_index,
        "token_count": int(token_count),
        "content_hash": content_hash,
    }
    if base_meta.get("parent_section"):
        meta["parent_section"] = str(base_meta["parent_section"])
    return meta


def chunk_records(
    records: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_tokens: int = MAX_SAFE_TOKENS,
) -> list[dict[str, Any]]:
    """
    Split deduplicated section/FAQ records into retrieval-ready chunks.
    - Strips FAQ bulleted footers from text (keeping codes in metadata).
    - Keeps FAQ Q&A intact unless it exceeds max_tokens.
    - Splits large tables by row while repeating section title and table header.
    - Guarantees every chunk has token_count <= max_tokens (<= 256 limit).
    """
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[dict[str, Any]] = []

    for rec_idx, rec in enumerate(records):
        meta = rec["metadata"]
        is_faq = bool(meta.get("is_faq", False))
        text = strip_faq_footer(rec["text"]) if is_faq else rec["text"].strip()

        section_heading = meta.get("section", "General")
        parent_section = meta.get("parent_section")
        header_prefix = _format_header_prefix(section_heading, parent_section)

        if is_faq and count_tokens(text) <= max_tokens:
            piece_texts = [text]
        elif len(text) <= chunk_size and count_tokens(text) <= max_tokens:
            piece_texts = [text]
        elif "[TABLE]" in text:
            parts = TABLE_BLOCK_RE.split(text)
            piece_texts = []
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if part.startswith("[TABLE]"):
                    candidate = f"{header_prefix}\n{part}"
                    if len(candidate) <= chunk_size and count_tokens(candidate) <= max_tokens:
                        piece_texts.append(candidate)
                    else:
                        piece_texts.extend(
                            _split_large_table(part, header_prefix, chunk_size, max_tokens)
                        )
                elif part in (section_heading, header_prefix):
                    # Skip heading-only text before a table; table chunks already include header_prefix
                    continue
                else:
                    sub_pieces = char_splitter.split_text(part)
                    for sp in sub_pieces:
                        if not sp.startswith(section_heading):
                            sp = f"{header_prefix}\n{sp}"
                        piece_texts.append(sp)
        else:
            sub_pieces = char_splitter.split_text(text)
            piece_texts = []
            for sp in sub_pieces:
                if not sp.startswith(section_heading):
                    sp = f"{header_prefix}\n{sp}"
                piece_texts.append(sp)

        piece_texts = _enforce_token_limit(piece_texts, header_prefix, chunk_overlap, max_tokens)

        for j, piece in enumerate(piece_texts):
            tok_len = count_tokens(piece)
            chunk_meta = _build_chunk_metadata(meta, j, piece, tok_len)
            raw_id = f"{meta['source']}::{rec_idx}::{j}::{chunk_meta['content_hash']}"
            chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:24]
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": piece,
                    "metadata": chunk_meta,
                }
            )

    return all_chunks
