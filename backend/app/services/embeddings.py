"""
ONNX embedding wrapper using ChromaDB's built-in ONNXMiniLM_L6_V2
(all-MiniLM-L6-v2, 384 dimensions, 256-token max sequence length) —
avoids PyTorch and sentence-transformers to stay well within 512 MB RAM.
"""

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2 (ONNX)"
EMBEDDING_DIM = 384
MAX_EMBEDDING_TOKENS = 256

_embedding_fn: ONNXMiniLM_L6_V2 | None = None


def get_embedding_function() -> ONNXMiniLM_L6_V2:
    """Return a cached singleton instance of the ONNX MiniLM embedding function."""
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = ONNXMiniLM_L6_V2()
    return _embedding_fn


def count_tokens(text: str) -> int:
    """Count actual (unpadded) WordPiece tokens using the ONNX MiniLM tokenizer."""
    fn = get_embedding_function()
    enc = fn.tokenizer.encode(text)
    return sum(enc.attention_mask)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate 384-d embeddings for a list of document chunks."""
    fn = get_embedding_function()
    vectors = fn(texts)
    return [list(map(float, v)) for v in vectors]


def embed_query(query: str) -> list[float]:
    """Generate a 384-d embedding for a single query string."""
    return embed_texts([query])[0]
