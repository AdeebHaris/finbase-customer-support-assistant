"""
Hybrid retriever combining ChromaDB vector similarity search with BM25Okapi
keyword search via Reciprocal Rank Fusion (RRF).
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from rank_bm25 import BM25Okapi

from app.services.chunking import strip_faq_footer
from app.services.vector_store import (
    DEFAULT_COLLECTION_NAME,
    get_chroma_client,
    get_or_create_collection,
)


def _tokenize_bm25(text: str) -> list[str]:
    """Tokenize text for BM25, preserving numbers, percentages, and ₹/+/terms."""
    raw = re.findall(r"[a-z0-9₹%+.\-]+", text.lower())
    return [tok.strip(".,:;()[]") for tok in raw if tok.strip(".,:;()[]")]


class HybridRetriever:
    """
    Retrieves top-K chunks from ChromaDB using either:
    - mode="vector": cosine similarity from ONNX all-MiniLM-L6-v2 embeddings
    - mode="hybrid": Reciprocal Rank Fusion (RRF) of vector + BM25Okapi rankings
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.client = get_chroma_client(persist_dir)
        self.collection = get_or_create_collection(self.client, collection_name)
        self._bm25: BM25Okapi | None = None
        self._corpus_ids: list[str] = []
        self._corpus_docs: list[str] = []
        self._corpus_metas: list[dict[str, Any]] = []
        self._build_bm25_index()

    def _build_bm25_index(self) -> None:
        data = self.collection.get(include=["documents", "metadatas"])
        self._corpus_ids = data.get("ids", [])
        self._corpus_docs = data.get("documents", [])
        self._corpus_metas = data.get("metadatas", [])
        if self._corpus_docs:
            tokenized = [_tokenize_bm25(doc) for doc in self._corpus_docs]
            self._bm25 = BM25Okapi(tokenized)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: Literal["vector", "hybrid"] = "hybrid",
        category: str | None = None,
        rrf_k: int = 60,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top_k chunks for query.
        Returns dicts with: id, text, metadata, vector_score, bm25_score, score.
        """
        if not self._corpus_ids:
            return []

        where_filter = {"category": category} if category else None
        candidate_k = min(len(self._corpus_ids), max(top_k * 4, 20))

        vec_res = self.collection.query(
            query_texts=[query],
            n_results=candidate_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        vec_ids = vec_res["ids"][0]
        vec_docs = vec_res["documents"][0]
        vec_metas = vec_res["metadatas"][0]
        vec_dists = vec_res["distances"][0]

        vec_scores_by_id: dict[str, float] = {}
        vec_rank_by_id: dict[str, int] = {}
        doc_by_id: dict[str, str] = {}
        meta_by_id: dict[str, dict[str, Any]] = {}

        for rank, (cid, doc, meta, dist) in enumerate(
            zip(vec_ids, vec_docs, vec_metas, vec_dists), 1
        ):
            sim = 1.0 - float(dist)
            vec_scores_by_id[cid] = sim
            vec_rank_by_id[cid] = rank
            doc_by_id[cid] = doc
            meta_by_id[cid] = meta

        if mode == "vector" or self._bm25 is None:
            results = []
            for cid in vec_ids[:top_k]:
                sim = vec_scores_by_id[cid]
                results.append(
                    {
                        "id": cid,
                        "text": doc_by_id[cid],
                        "metadata": meta_by_id[cid],
                        "vector_score": sim,
                        "bm25_score": 0.0,
                        "score": sim,
                    }
                )
            return results

        # BM25 ranking across corpus (respecting optional category filter)
        q_tokens = _tokenize_bm25(query)
        bm25_raw = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self._corpus_ids)

        bm25_candidates: list[tuple[str, float]] = []
        for idx, cid in enumerate(self._corpus_ids):
            meta = self._corpus_metas[idx]
            if category and meta.get("category") != category:
                continue
            bm25_candidates.append((cid, float(bm25_raw[idx])))
            doc_by_id.setdefault(cid, self._corpus_docs[idx])
            meta_by_id.setdefault(cid, meta)

        bm25_candidates.sort(key=lambda x: x[1], reverse=True)
        bm25_scores_by_id = {cid: sc for cid, sc in bm25_candidates}
        bm25_rank_by_id = {
            cid: rank
            for rank, (cid, sc) in enumerate(bm25_candidates[:candidate_k], 1)
            if sc > 0.0
        }

        all_candidate_ids = set(vec_rank_by_id.keys()) | set(bm25_rank_by_id.keys())
        fused: list[tuple[str, float]] = []
        for cid in all_candidate_ids:
            score = 0.0
            if cid in vec_rank_by_id:
                score += vector_weight / (rrf_k + vec_rank_by_id[cid])
            if cid in bm25_rank_by_id:
                score += bm25_weight / (rrf_k + bm25_rank_by_id[cid])
            fused.append((cid, score))

        fused.sort(key=lambda x: x[1], reverse=True)

        results = []
        for cid, rrf_score in fused[:top_k]:
            results.append(
                {
                    "id": cid,
                    "text": doc_by_id[cid],
                    "metadata": meta_by_id[cid],
                    "vector_score": vec_scores_by_id.get(cid, 0.0),
                    "bm25_score": bm25_scores_by_id.get(cid, 0.0),
                    "score": rrf_score,
                }
            )
        return results


@lru_cache(maxsize=4)
def _load_section_lookup(extracted_json_path: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """
    Build lookup maps from cleaned_sections.json:
    - non_faq_map: (source, section) -> full section record
    - faq_map: (source, first_clause) -> single FAQ record (never whole Section 23)
    """
    if not extracted_json_path.exists():
        raise FileNotFoundError(f"Extracted sections file not found: {extracted_json_path}")
    records = json.loads(extracted_json_path.read_text(encoding="utf-8"))
    non_faq_map: dict[tuple[str, str], dict[str, Any]] = {}
    faq_map: dict[tuple[str, str], dict[str, Any]] = {}

    for rec in records:
        meta = rec["metadata"]
        src = meta["source"]
        if meta.get("is_faq"):
            for clause in meta.get("clauses", []):
                faq_map[(src, clause)] = rec
        else:
            non_faq_map[(src, meta["section"])] = rec
    return non_faq_map, faq_map


def expand_chunks_to_sections(
    chunks: list[dict[str, Any]],
    extracted_json_path: Path,
    token_budget: int = 2200,
) -> list[dict[str, Any]]:
    """
    Expand each matched chunk to its full parent section/table (or its own single FAQ Q&A),
    deduplicated in rank order. Skips any whole section that would exceed token_budget
    instead of cutting it.
    """
    non_faq_map, faq_map = _load_section_lookup(extracted_json_path)
    expanded: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    used_tokens = 0

    for chunk in chunks:
        meta = chunk.get("metadata", {})
        src = meta.get("source", "")
        sec = meta.get("section", "")
        is_faq = bool(meta.get("is_faq", False))

        full_text = chunk.get("text", "")
        full_meta = dict(meta)

        if is_faq:
            # Expand ONLY to this single FAQ's Q&A (without footer), never whole Section 23
            clauses_list = [c.strip() for c in str(meta.get("clauses", "")).split(",") if c.strip()]
            rec = next((faq_map[(src, c)] for c in clauses_list if (src, c) in faq_map), None)
            if rec is not None:
                full_text = strip_faq_footer(rec["text"])
            dedup_key = (src, "FAQ", full_text[:80])
        else:
            rec = non_faq_map.get((src, sec))
            if rec is not None:
                parent_sec = rec["metadata"].get("parent_section")
                full_text = f"{parent_sec}\n{rec['text']}" if parent_sec else rec["text"]
            dedup_key = (src, sec, "")

        if dedup_key in seen_keys:
            continue

        # Conservative token estimate (~3.5 chars/token for financial numbers/tables)
        est_tokens = max(1, int(len(full_text) / 3.5))
        if expanded and (used_tokens + est_tokens > token_budget):
            # Skip whole section/table that doesn't fit instead of cutting it
            continue

        seen_keys.add(dedup_key)
        used_tokens += est_tokens
        expanded.append(
            {
                "id": chunk.get("id", ""),
                "text": full_text,
                "metadata": full_meta,
                "vector_score": chunk.get("vector_score", 0.0),
                "bm25_score": chunk.get("bm25_score", 0.0),
                "score": chunk.get("score", 0.0),
            }
        )

    # Order policy sections and tables before FAQs, preserving rank order within each group
    non_faqs = [item for item in expanded if not item["metadata"].get("is_faq", False)]
    faqs = [item for item in expanded if item["metadata"].get("is_faq", False)]
    return non_faqs + faqs
