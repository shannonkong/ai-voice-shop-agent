"""Embedding models, swappable through EMBEDDING_MODEL.

* Any sentence-transformers model name (default: all-MiniLM-L6-v2, 384 dims,
  fast on CPU), or a local model folder. Before every load,
  `ensure_model_files()` downloads with retries and checks that config, weights
  and tokenizer are all on disk, so a half-finished download fails with a clear
  message instead of the loader's misleading "unrecognized processing class".
* "hash": a tiny deterministic embedder with no download, used by the tests.
  It only matches shared words, so never use it for the real index.

Vectors are L2-normalized, so inner product = cosine similarity.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _stderr(*args) -> None:
    # Never stdout: the MCP server speaks its protocol over stdout (stdio transport).
    print(*args, file=sys.stderr)

# Some models expect instruction prefixes on queries vs documents.
_PREFIXES = {
    "e5": ("query: ", "passage: "),
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
}


class Embedder:
    name: str
    dim: int

    def embed_docs(self, texts: list[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError


# Formats sentence-transformers never needs; skipping them avoids large, pointless downloads.
_IGNORE = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot",
           "tf_model*", "flax_model*", "rust_model*", "*.tflite"]
_TOKENIZER_FILES = ("tokenizer.json", "vocab.txt", "sentencepiece.bpe.model", "spiece.model", "tokenizer.model")


def verify_model_dir(path: str | Path) -> None:
    """Raise with the exact missing pieces if a model folder can't be loaded."""
    path = Path(path)
    missing = []
    if not (path / "config.json").exists():
        missing.append("config.json")
    if not (list(path.glob("*.safetensors")) or (path / "pytorch_model.bin").exists()):
        missing.append("model weights (*.safetensors or pytorch_model.bin)")
    if not any((path / f).exists() for f in _TOKENIZER_FILES):
        missing.append("tokenizer files (tokenizer.json or vocab.txt)")
    if missing:
        raise FileNotFoundError(f"Model folder {path} is incomplete; missing: {', '.join(missing)}")


def ensure_model_files(name: str, retries: int = 3, log=_stderr, _sleep=time.sleep) -> str:
    """Make sure every file the model needs is on disk, and return its local folder.

    Runs before every model load (index build, search, MCP server). Downloads
    explicitly with retries instead of relying on the loader, whose catch-all
    error hides failed downloads, then checks that config, weights and tokenizer
    are all present. Offline with a complete cache: uses the cache.
    """
    if Path(name).is_dir():
        verify_model_dir(name)
        return str(name)

    from huggingface_hub import list_repo_files, snapshot_download

    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            ignore = list(_IGNORE)
            try:
                if any(f.endswith(".safetensors") for f in list_repo_files(name)):
                    ignore += ["*.bin", "*.pt"]           # safetensors present: skip duplicate weights
            except Exception:  # noqa: BLE001  (listing is an optimization only)
                pass
            path = snapshot_download(name, ignore_patterns=ignore)
            verify_model_dir(path)
            return path
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < retries:
                log(f"Model download/check failed (attempt {attempt}/{retries}): {e}. Retrying …")
                _sleep(2 * attempt)

    try:  # offline, but maybe everything is already cached
        path = snapshot_download(name, local_files_only=True)
        verify_model_dir(path)
        log("Network unavailable; using the complete cached copy of the model.")
        return path
    except Exception:  # noqa: BLE001
        pass

    raise RuntimeError(
        f"Could not get a complete copy of embedding model {name!r} after {retries} attempts.\n"
        f"Last error: {last}\n\n"
        "Check your internet connection, then run the command again (finished files are reused).\n"
        "For a step-by-step report, run:  python scripts/check_embedding_env.py"
    ) from last


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, name: str = DEFAULT_MODEL, log=_stderr):
        from sentence_transformers import SentenceTransformer  # heavy import, only when used

        self.name = name
        local = ensure_model_files(name, log=log)
        try:
            self.model = SentenceTransformer(local)
        except (ValueError, OSError) as e:
            raise RuntimeError(
                f"All files for {name!r} are present in {local}, but loading still failed: {e}\n"
                "This points to a library version problem. Run  python scripts/check_embedding_env.py\n"
                "and, if the tokenizer loads but the model doesn't, pin a known-good pair:\n"
                '    python -m pip install "sentence-transformers==3.3.1" "transformers==4.46.3"'
            ) from e
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()   # renamed in newer sentence-transformers; works with both
        key = next((k for k in _PREFIXES if k in name.lower()), None)
        self.q_prefix, self.d_prefix = _PREFIXES.get(key, ("", ""))

    def embed_docs(self, texts, batch_size=64, progress=False):
        texts = [self.d_prefix + t for t in texts]
        v = self.model.encode(texts, batch_size=batch_size, show_progress_bar=progress,
                              normalize_embeddings=True, convert_to_numpy=True)
        return v.astype("float32")

    def embed_query(self, text):
        v = self.model.encode([self.q_prefix + text], normalize_embeddings=True, convert_to_numpy=True)
        return v.astype("float32")[0]


class HashEmbedder(Embedder):
    """Bag-of-words hashed into `dim` buckets. Test-only."""

    def __init__(self, dim: int = 256):
        self.name, self.dim = "hash", dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_docs(self, texts, batch_size=64, progress=False):
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), "float32")

    def embed_query(self, text):
        return self._vec(text)


def get_embedder(name: str | None = None) -> Embedder:
    name = name or os.getenv("EMBEDDING_MODEL") or DEFAULT_MODEL
    if name == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(name)
