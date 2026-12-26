"""
Persistent ChromaDB vector store with idempotent indexing (no duplicates on re-run).
"""

from pathlib import Path
from typing import Any
import chromadb

from app.services.embeddings import get_embedding_function


DEFAULT_COLLECTION_NAME = "finbase_kb"


def get_chroma_client(persist_dir: Path) -> chromadb.PersistentClient:
    """Create or open a persistent ChromaDB client at persist_dir."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_or_create_collection(
    client: chromadb.PersistentClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> chromadb.Collection:
    """Open or create the ChromaDB collection using cosine distance and ONNX embeddings."""
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    chunks: list[dict[str, Any]],
    persist_dir: Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 64,
) -> dict[str, Any]:
    """
    Idempotently index chunks into ChromaDB.
    - If the exact set of chunk IDs is already stored, no writes occur.
    - Stale IDs (from modified/removed chunks) are deleted; new/changed IDs are upserted.
    """
    client = get_chroma_client(persist_dir)
    collection = get_or_create_collection(client, collection_name)

    target_ids = [c["id"] for c in chunks]
    target_id_set = set(target_ids)

    existing = collection.get(include=[])
    existing_ids = set(existing.get("ids", []))

    stale_ids = list(existing_ids - target_id_set)
    missing_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if stale_ids:
        for i in range(0, len(stale_ids), batch_size):
            collection.delete(ids=stale_ids[i : i + batch_size])

    if missing_chunks:
        for i in range(0, len(missing_chunks), batch_size):
            batch = missing_chunks[i : i + batch_size]
            collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )

    final_count = collection.count()
    return {
        "collection": collection_name,
        "target_chunks": len(chunks),
        "deleted_stale": len(stale_ids),
        "inserted_new": len(missing_chunks),
        "total_stored": final_count,
    }


if __name__ == "__main__":
    import json
    from app.services.embeddings import ensure_onnx_model_downloaded
    from app.services.preprocessing import process_all_documents
    from app.services.chunking import chunk_records

    model_path = ensure_onnx_model_downloaded()
    print(f"ONNX embedding model cached at: {model_path}")

    base_dir = Path(__file__).resolve().parents[2]
    data_dir = base_dir / "data"
    vector_dir = base_dir / "vector_store"

    records, _ = process_all_documents(data_dir)
    chunks = chunk_records(records)
    print(f"Generated {len(chunks)} chunks from {len(records)} deduplicated records.")

    first_run = index_chunks(chunks, vector_dir)
    print("First index run:", json.dumps(first_run, indent=2))

    second_run = index_chunks(chunks, vector_dir)
    print("Second index run (idempotency check):", json.dumps(second_run, indent=2))

    # Sample query check
    client = get_chroma_client(vector_dir)
    col = get_or_create_collection(client)
    res = col.query(
        query_texts=["What is the personal loan foreclosure charge before 24 months?"],
        n_results=2,
    )
    print("\nSample query top-2 results:")
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        print(f"  - source={meta['source']} | page={meta['page']} | section={meta['section']} | dist={dist:.4f}")
        print(f"    snippet: {doc[:160].replace(chr(10), ' ')}...")
