"""
Phase 4 Retrieval Evaluation Script.
Compares vector-only vs hybrid (BM25 + vector RRF) across 3 chunk settings
and K = 4, 6, 8, reporting Precision@K, Recall@K, and MRR separately for
the tuning set and held-out set, plus unanswerable/injection score distributions.
"""

import json
import tempfile
from pathlib import Path
from typing import Any

from app.services.chunking import chunk_records
from app.services.preprocessing import process_all_documents
from app.services.retriever import HybridRetriever
from app.services.vector_store import index_chunks


EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "test_questions.json"
RESULTS_PATH = EVAL_DIR / "retrieval_results.json"
DATA_DIR = EVAL_DIR.parents[1] / "data"


def _chunk_matches_req(chunk_meta: dict[str, Any], req: dict[str, Any]) -> bool:
    if "accepted_pairs" in req:
        return any(_chunk_matches_req(chunk_meta, pair) for pair in req["accepted_pairs"])
    if chunk_meta.get("source") != req["source"]:
        return False
    sec = chunk_meta.get("section", "")
    all_secs = chunk_meta.get("sections", "")
    return any(
        acc in sec or acc in all_secs
        for acc in req["accepted_sections"]
    )


def score_question(
    retrieved: list[dict[str, Any]],
    requirements: list[dict[str, Any]],
    k: int,
    alt_requirements: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """
    Compute Precision@K, Recall@K, and MRR for a single answerable question.
    - Relevant chunk: matches at least one expected requirement (or alt_requirements).
    - Recall@K: max fraction of distinct requirements satisfied between primary and alt sets.
    - MRR: 1 / rank of the first relevant chunk in top K (0.0 if none).
    """
    top = retrieved[:k]
    all_reqs = requirements + (alt_requirements or [])
    relevant_hits = 0
    first_relevant_rank: int | None = None

    for rank, item in enumerate(top, 1):
        meta = item["metadata"]
        if any(_chunk_matches_req(meta, req) for req in all_reqs):
            relevant_hits += 1
            if first_relevant_rank is None:
                first_relevant_rank = rank

    def _recall_for(req_set: list[dict[str, Any]]) -> float:
        if not req_set:
            return 0.0
        satisfied = sum(
            1
            for req in req_set
            if any(_chunk_matches_req(item["metadata"], req) for item in top)
        )
        return satisfied / len(req_set)

    recall = max(_recall_for(requirements), _recall_for(alt_requirements or []))
    precision = relevant_hits / k if k > 0 else 0.0
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0
    return {"precision": precision, "recall": recall, "mrr": mrr}


def evaluate_config(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    mode: str,
    k: int,
) -> dict[str, Any]:
    """Evaluate a retriever configuration on tuning, held_out, and unanswerable splits."""
    splits: dict[str, list[dict[str, float]]] = {"tuning": [], "held_out": []}
    per_question: list[dict[str, Any]] = []
    unanswerable_scores: list[dict[str, Any]] = []
    answerable_top1_vec: list[float] = []

    for q_item in questions:
        query_text = q_item.get("standalone_question") or q_item["question"]
        retrieved = retriever.retrieve(query_text, top_k=k, mode=mode)  # type: ignore[arg-type]
        reqs = q_item.get("requirements", [])

        top1_vec = max((r["vector_score"] for r in retrieved), default=0.0)
        top1_bm25 = max((r["bm25_score"] for r in retrieved), default=0.0)
        top1_score = retrieved[0]["score"] if retrieved else 0.0

        if not reqs:
            unanswerable_scores.append(
                {
                    "id": q_item["id"],
                    "split": q_item["split"],
                    "type": q_item["type"],
                    "question": q_item["question"],
                    "top1_vector_score": round(top1_vec, 4),
                    "top1_bm25_score": round(top1_bm25, 4),
                    "top1_score": round(top1_score, 4),
                    "top1_source": retrieved[0]["metadata"]["source"] if retrieved else "",
                    "top1_section": retrieved[0]["metadata"]["section"] if retrieved else "",
                }
            )
            continue

        answerable_top1_vec.append(top1_vec)
        metrics = score_question(
            retrieved,
            reqs,
            k,
            alt_requirements=q_item.get("alt_requirements"),
        )
        splits[q_item["split"]].append(metrics)
        per_question.append(
            {
                "id": q_item["id"],
                "split": q_item["split"],
                "type": q_item["type"],
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "mrr": round(metrics["mrr"], 4),
                "top1_vector_score": round(top1_vec, 4),
            }
        )

    def _avg(items: list[dict[str, float]]) -> dict[str, float]:
        if not items:
            return {"precision": 0.0, "recall": 0.0, "mrr": 0.0, "n": 0}
        n = len(items)
        return {
            "precision": round(sum(x["precision"] for x in items) / n, 4),
            "recall": round(sum(x["recall"] for x in items) / n, 4),
            "mrr": round(sum(x["mrr"] for x in items) / n, 4),
            "n": n,
        }

    return {
        "tuning": _avg(splits["tuning"]),
        "held_out": _avg(splits["held_out"]),
        "answerable_min_top1_vec": round(min(answerable_top1_vec), 4) if answerable_top1_vec else 0.0,
        "answerable_avg_top1_vec": round(sum(answerable_top1_vec) / len(answerable_top1_vec), 4) if answerable_top1_vec else 0.0,
        "unanswerable_scores": unanswerable_scores,
        "per_question": per_question,
    }


def run_experiments() -> dict[str, Any]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    records, _ = process_all_documents(DATA_DIR)

    chunk_configs = [
        (500, 50),
        (700, 100),
        (900, 150),
    ]
    modes = ["vector", "hybrid"]
    k_values = [4, 6, 8]

    all_runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_root:
        for chunk_size, overlap in chunk_configs:
            chunks = chunk_records(records, chunk_size=chunk_size, chunk_overlap=overlap)
            store_dir = Path(tmp_root) / f"store_{chunk_size}_{overlap}"
            index_chunks(chunks, store_dir)
            retriever = HybridRetriever(store_dir)

            for mode in modes:
                for k in k_values:
                    res = evaluate_config(retriever, questions, mode=mode, k=k)
                    all_runs.append(
                        {
                            "chunk_size": chunk_size,
                            "chunk_overlap": overlap,
                            "num_chunks": len(chunks),
                            "mode": mode,
                            "k": k,
                            "tuning": res["tuning"],
                            "held_out": res["held_out"],
                            "answerable_min_top1_vec": res["answerable_min_top1_vec"],
                            "answerable_avg_top1_vec": res["answerable_avg_top1_vec"],
                            "unanswerable_scores": res["unanswerable_scores"],
                            "per_question": res["per_question"],
                        }
                    )

    RESULTS_PATH.write_text(
        json.dumps(all_runs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"runs": all_runs}


if __name__ == "__main__":
    out = run_experiments()
    runs = out["runs"]

    print("\n=== Tuning Set Comparison (22 Tuning Questions: 19 Answerable + 3 Unanswerable/Injection) ===")
    print(f"{'Chunk':>9} | {'Chunks':>6} | {'Mode':>6} | {'K':>2} | {'P@K':>6} | {'R@K':>6} | {'MRR':>6} | {'E09(Q06) R':>10}")
    print("-" * 72)
    for r in runs:
        e09 = next((q for q in r["per_question"] if q["id"] == "E09"), {})
        t = r["tuning"]
        print(
            f"{r['chunk_size']:>4}/{r['chunk_overlap']:<4} | {r['num_chunks']:>6} | {r['mode']:>6} | "
            f"{r['k']:>2} | {t['precision']:.4f} | {t['recall']:.4f} | {t['mrr']:.4f} | {e09.get('recall', 0.0):>10.4f}"
        )

    # Pick best on tuning set (prioritize Recall@K, then MRR, then Precision@K)
    best = max(runs, key=lambda r: (r["tuning"]["recall"], r["tuning"]["mrr"], r["tuning"]["precision"]))
    print(
        f"\nBest Tuning Config: chunk={best['chunk_size']}/{best['chunk_overlap']}, "
        f"mode={best['mode']}, K={best['k']}"
    )
    print(f"  Tuning   -> P@K={best['tuning']['precision']:.4f}, R@K={best['tuning']['recall']:.4f}, MRR={best['tuning']['mrr']:.4f}")
    print(f"  Held-out -> P@K={best['held_out']['precision']:.4f}, R@K={best['held_out']['recall']:.4f}, MRR={best['held_out']['mrr']:.4f}")

    # Also show held-out for vector-only at same chunk & K for direct comparison
    vec_match = next(
        r for r in runs
        if r["chunk_size"] == best["chunk_size"]
        and r["chunk_overlap"] == best["chunk_overlap"]
        and r["mode"] == "vector"
        and r["k"] == best["k"]
    )
    print(f"  Held-out (vector-only same chunk/K) -> P@K={vec_match['held_out']['precision']:.4f}, R@K={vec_match['held_out']['recall']:.4f}, MRR={vec_match['held_out']['mrr']:.4f}")

    print("\n=== Unanswerable & Prompt-Injection Top-1 Vector Similarity Scores (Best Config) ===")
    print(f"Answerable top-1 vector sim: min={best['answerable_min_top1_vec']:.4f}, avg={best['answerable_avg_top1_vec']:.4f}")
    for u in best["unanswerable_scores"]:
        print(f"  {u['id']} [{u['split']:8s} | {u['type']:16s}] vec={u['top1_vector_score']:.4f} | bm25={u['top1_bm25_score']:.2f} | {u['top1_source']} | {u['question'][:60]}")
