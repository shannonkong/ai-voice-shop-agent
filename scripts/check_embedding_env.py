"""Diagnose embedding-model loading problems.

    python scripts/check_embedding_env.py

Prints package versions, what is in the Hugging Face cache for the model, and
tries each loading step separately so the failing one is obvious.
"""
import os
import platform
import sys
import traceback
from pathlib import Path

MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def step(name, fn):
    print(f"\n--- {name}")
    try:
        out = fn()
        print("OK" + (f": {out}" if out else ""))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {type(e).__name__}: {e}")
        print("".join(traceback.format_exception(e)[-3:]).rstrip())
        return False


print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()}")
for pkg in ("sentence_transformers", "transformers", "tokenizers", "huggingface_hub", "torch"):
    try:
        mod = __import__(pkg)
        print(f"  {pkg:22} {getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"  {pkg:22} NOT IMPORTABLE ({type(e).__name__}: {e})")


def cache_listing():
    from huggingface_hub import constants
    root = Path(constants.HF_HUB_CACHE) / f"models--{MODEL.replace('/', '--')}"
    if not root.exists():
        return f"no cache folder yet at {root}"
    lines = [str(root)]
    for p in sorted(root.rglob("*")):
        if p.is_file() or p.is_symlink():
            size = p.stat().st_size if p.exists() else -1
            kind = "link" if p.is_symlink() else "file"
            lines.append(f"    {kind} {size:>12,}  {p.relative_to(root)}")
    return "\n".join(lines)


def download_vocab():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(MODEL, "vocab.txt")
    return f"{p} ({Path(p).stat().st_size:,} bytes)"


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    return f"{type(tok).__name__}, {len(tok):,} tokens"


def load_model():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL)
    v = m.encode(["stainless steel cleaner"], normalize_embeddings=True)
    return f"dim {v.shape[1]}"


step("Cache contents", cache_listing)
step("Download vocab.txt", download_vocab)
step("Load tokenizer (transformers)", load_tokenizer)
step("Load model + encode (sentence-transformers)", load_model)
print("\nPaste everything above into the chat.")
