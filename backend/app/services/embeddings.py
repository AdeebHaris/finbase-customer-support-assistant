"""
ONNX embedding wrapper using ChromaDB's built-in ONNXMiniLM_L6_V2
(all-MiniLM-L6-v2, 384 dimensions, 256-token max sequence length) —
avoids PyTorch and sentence-transformers to stay well within 512 MB RAM.
"""

from pathlib import Path
import onnxruntime as ort
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.config import settings

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2 (ONNX)"
EMBEDDING_DIM = 384
MAX_EMBEDDING_TOKENS = 256

_embedding_fn: ONNXMiniLM_L6_V2 | None = None


def get_embedding_function() -> ONNXMiniLM_L6_V2:
    """Return a cached singleton instance of the ONNX MiniLM embedding function."""
    global _embedding_fn
    if _embedding_fn is None:
        settings.ONNX_MODEL_PATH.mkdir(parents=True, exist_ok=True)
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = settings.ONNX_MODEL_PATH
        fn = ONNXMiniLM_L6_V2()
        model_file = settings.ONNX_MODEL_PATH / ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME / "model.onnx"
        if model_file.is_file():
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            fn.model = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        _embedding_fn = fn
    return _embedding_fn


def is_onnx_model_cached() -> bool:
    """Return True if the extracted ONNX model files already exist in ONNX_MODEL_PATH."""
    model_file = settings.ONNX_MODEL_PATH / ONNXMiniLM_L6_V2.EXTRACTED_FOLDER_NAME / "model.onnx"
    return model_file.is_file()


def ensure_onnx_model_downloaded() -> Path:
    """Download/extract the ONNX model into settings.ONNX_MODEL_PATH during build."""
    fn = get_embedding_function()
    fn._download_model_if_not_exists()
    # Trigger tokenizer + ONNX session initialization once
    _ = fn(["warmup"])
    return settings.ONNX_MODEL_PATH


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
