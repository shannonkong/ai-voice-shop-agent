"""Build the FAISS index from data/processed/products.parquet.

    python scripts/build_index.py                     # full catalog, EMBEDDING_MODEL from .env
    python scripts/build_index.py --limit 500         # quick trial run
    python scripts/build_index.py --model BAAI/bge-small-en-v1.5
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.rag.embed import get_embedder  # noqa: E402
from voiceshop.rag.index import build_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", type=Path, default=ROOT / "data" / "processed" / "products.parquet")
    ap.add_argument("--reviews", type=Path, default=ROOT / "data" / "processed" / "reviews.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / os.getenv("INDEX_DIR", "data/index"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    if not a.products.exists():
        sys.exit(f"{a.products} not found. Run scripts/build_data_2023.py first.")
    manifest = build_index(a.products, a.reviews, a.out, get_embedder(a.model), a.batch_size, a.limit)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
