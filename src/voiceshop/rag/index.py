"""Build the vector index over products.parquet.

Writes to INDEX_DIR (default data/index/):
    vectors.faiss   FAISS IndexFlatIP over normalized embeddings (exact cosine search)
    docs.parquet    the product rows the searcher needs, in index order (row i = vector i)
    reviews.parquet top review snippets, for citations in results
    manifest.json   model, dimension, counts, build time, source file fingerprint

21K products is small enough for an exact (flat) index: no training, no recall
loss, and filtered search stays exact.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .embed import Embedder, get_embedder

DOC_COLUMNS = [
    "doc_id", "sku", "title", "brand", "brand_source", "category", "category_path",
    "price", "price_flag", "size_oz", "price_per_oz",
    "rating", "rating_count", "rating_source",
    "ingredients", "ingredients_source", "scent", "attributes", "hazards",
    "features", "url", "image_url", "embed_text",
]


def _fingerprint(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def build_index(products_path: str | Path, reviews_path: str | Path | None,
                out_dir: str | Path, embedder: Embedder | None = None,
                batch_size: int = 64, limit: int | None = None, log=print) -> dict:
    import faiss

    products_path, out_dir = Path(products_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embedder = embedder or get_embedder()

    docs = pd.read_parquet(products_path)
    if limit:
        docs = docs.head(limit)
    docs = docs[[c for c in DOC_COLUMNS if c in docs.columns]].reset_index(drop=True)

    log(f"Embedding {len(docs):,} products with {embedder.name} …")
    t0 = time.time()
    vecs = embedder.embed_docs(docs["embed_text"].fillna("").tolist(), batch_size=batch_size, progress=True)
    log(f"  done in {time.time() - t0:.0f}s, shape {vecs.shape}")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(np.ascontiguousarray(vecs, dtype="float32"))
    faiss.write_index(index, str(out_dir / "vectors.faiss"))
    docs.to_parquet(out_dir / "docs.parquet", index=False)

    if reviews_path and Path(reviews_path).exists():
        rev = pd.read_parquet(reviews_path)
        rev[rev["doc_id"].isin(set(docs["doc_id"]))].to_parquet(out_dir / "reviews.parquet", index=False)

    manifest = {
        "model": embedder.name,
        "dim": int(vecs.shape[1]),
        "count": int(index.ntotal),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "products_file": products_path.name,
        "products_sha1": _fingerprint(products_path),
        "index_type": "IndexFlatIP (exact cosine)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
