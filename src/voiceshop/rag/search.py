"""Hybrid retrieval over the product index: what `rag.search` runs.

    query + filters
      │
      ├─ metadata filters  → the allowed set (price, rating, brand, category, tags, hazards)
      ├─ vector search     → FAISS, restricted to the allowed set (exact)
      ├─ keyword search    → BM25 over the same text, restricted to the allowed set
      └─ fusion            → reciprocal-rank fusion (RRF) of the two rankings
            │
            └─ sort        → relevance | rating | price | price_per_oz,
                             applied only to the most relevant `candidates`, so a
                             cheap but off-topic item never wins on price alone

Ratings are ranked by a weighted (Bayesian) average so a 5.0 from 3 ratings
does not beat a 4.6 from 2,000. Every result carries its `doc_id` and up to two
review snippets with their own ids, for citations.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .embed import Embedder, get_embedder

RRF_K = 60
_STOP = {
    "a", "an", "and", "the", "for", "of", "to", "in", "on", "with", "is", "it", "that",
    "this", "my", "i", "me", "need", "want", "looking", "find", "some", "something",
    "under", "over", "below", "less", "than", "dollars", "dollar", "please", "recommend",
}


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP]


@dataclass
class Filters:
    max_price: float | None = None
    min_price: float | None = None
    include_unpriced: bool = False          # with a price filter, keep products whose price is unknown
    min_rating: float | None = None
    min_rating_count: int | None = None
    brands: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    attributes_all: list[str] = field(default_factory=list)   # e.g. ["plant_based", "stainless_safe"]
    attributes_any: list[str] = field(default_factory=list)
    exclude_hazards: list[str] = field(default_factory=list)  # e.g. ["contains_bleach"]
    scent: str | None = None
    exclude_doc_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Filters":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)


def _clean(v):
    """JSON-safe scalars/lists (numpy arrays -> lists, NaN -> None)."""
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(float(v)) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


class HybridSearcher:
    def __init__(self, docs: pd.DataFrame, index, embedder: Embedder,
                 reviews: pd.DataFrame | None = None, manifest: dict | None = None,
                 prior_weight: int = 20):
        from rank_bm25 import BM25Okapi

        self.docs = docs.reset_index(drop=True)
        self.index = index
        self.embedder = embedder
        self.manifest = manifest or {}
        self.n = len(self.docs)
        self._matrix = None

        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in self.docs["embed_text"].fillna("")])

        r = self.docs["rating"].astype(float)
        v = self.docs["rating_count"].fillna(0).astype(float)
        c = float(np.nanmean(r)) if r.notna().any() else 0.0
        self.weighted = ((v / (v + prior_weight)) * r.fillna(c)
                         + (prior_weight / (v + prior_weight)) * c).to_numpy(dtype=float, copy=True)
        self.weighted[r.isna().to_numpy()] = np.nan

        self.reviews: dict[str, list[dict]] = {}
        if reviews is not None and len(reviews):
            top = reviews.sort_values("helpful_vote", ascending=False).groupby("doc_id").head(2)
            for row in top.itertuples():
                self.reviews.setdefault(row.doc_id, []).append(
                    {"review_id": row.review_id, "stars": _clean(row.stars), "snippet": row.snippet})

        self._cat = self.docs["category_path"].map(lambda p: " > ".join(p) if p is not None else "").str.lower()
        self._brand = self.docs["brand"].fillna("").str.lower()
        self._attrs = self.docs["attributes"].map(lambda a: set(a) if a is not None else set())
        self._haz = self.docs["hazards"].map(lambda a: set(a) if a is not None else set())

    # ---- loading -------------------------------------------------------

    @classmethod
    def load(cls, index_dir: str | Path, embedder: Embedder | None = None) -> "HybridSearcher":
        import faiss

        index_dir = Path(index_dir)
        manifest = json.loads((index_dir / "manifest.json").read_text())
        embedder = embedder or get_embedder(manifest["model"])
        if embedder.name != manifest["model"]:
            raise ValueError(f"Index was built with {manifest['model']!r} but the embedder is "
                             f"{embedder.name!r}. Rebuild the index or set EMBEDDING_MODEL to match.")
        docs = pd.read_parquet(index_dir / "docs.parquet")
        rev_path = index_dir / "reviews.parquet"
        reviews = pd.read_parquet(rev_path) if rev_path.exists() else None
        return cls(docs, faiss.read_index(str(index_dir / "vectors.faiss")), embedder, reviews, manifest)

    # ---- filters -------------------------------------------------------

    def mask(self, f: Filters) -> np.ndarray:
        d, m = self.docs, np.ones(self.n, dtype=bool)
        price = d["price"].astype(float)
        if f.max_price is not None or f.min_price is not None:
            ok = pd.Series(True, index=d.index)
            if f.max_price is not None:
                ok &= price <= f.max_price
            if f.min_price is not None:
                ok &= price >= f.min_price
            m &= (ok | price.isna()).to_numpy() if f.include_unpriced else ok.to_numpy()
        if f.min_rating is not None:
            m &= (d["rating"].astype(float) >= f.min_rating).to_numpy()
        if f.min_rating_count is not None:
            m &= (d["rating_count"].fillna(0) >= f.min_rating_count).to_numpy()
        if f.brands:
            wanted = [b.lower().strip() for b in f.brands if b.strip()]
            m &= self._brand.map(lambda b: bool(b) and any(w in b or b in w for w in wanted)).to_numpy()
        if f.categories:
            wanted = [c.lower() for c in f.categories]
            m &= self._cat.map(lambda p: any(w in p for w in wanted)).to_numpy()
        if f.attributes_all:
            need = set(f.attributes_all)
            m &= self._attrs.map(lambda a: need <= a).to_numpy()
        if f.attributes_any:
            any_ = set(f.attributes_any)
            m &= self._attrs.map(lambda a: bool(a & any_)).to_numpy()
        if f.exclude_hazards:
            bad = set(f.exclude_hazards)
            m &= self._haz.map(lambda h: not (h & bad)).to_numpy()
        if f.scent:
            scent = d["scent"].fillna("")
            unscented = scent.str.contains(r"unscented|fragrance[- ]free|free (?:&|and) clear|no scent", case=False) \
                | self._attrs.map(lambda a: "fragrance_free" in a)
            if f.scent.strip().lower() in ("scented", "any", "any scent", "fragranced"):
                # "Scented" means it HAS a listed scent; matching the word would also hit "Unscented".
                m &= ((scent != "") & ~unscented).to_numpy()
            else:
                m &= (scent.str.contains(rf"\b{re.escape(f.scent)}", case=False) & ~unscented).to_numpy()
        if f.exclude_doc_ids:
            m &= ~d["doc_id"].isin(f.exclude_doc_ids).to_numpy()
        return m

    # ---- retrieval -----------------------------------------------------

    def _dense(self, query: str, allowed: np.ndarray, k: int) -> dict[int, float]:
        """Doc row -> cosine similarity, for the top k allowed docs."""
        import faiss

        q = self.embedder.embed_query(query).reshape(1, -1).astype("float32")
        k = min(k, len(allowed))
        if len(allowed) == self.n:
            sims, ids = self.index.search(q, k)
            return {int(i): float(s) for i, s in zip(ids[0], sims[0]) if i >= 0}
        try:
            sel = faiss.IDSelectorBatch(allowed.astype("int64"))
            sims, ids = self.index.search(q, k, params=faiss.SearchParameters(sel=sel))
            return {int(i): float(s) for i, s in zip(ids[0], sims[0]) if i >= 0}
        except (AttributeError, TypeError):  # older faiss without search params: exact numpy fallback
            if self._matrix is None:
                self._matrix = self.index.reconstruct_n(0, self.index.ntotal)
            scores = self._matrix[allowed] @ q[0]
            return {int(allowed[i]): float(scores[i]) for i in np.argsort(-scores)[:k]}

    def _keyword(self, query: str, allowed: np.ndarray, k: int) -> dict[int, float]:
        """Doc row -> BM25 score, for the top k allowed docs with any keyword hit."""
        toks = tokenize(query)
        if not toks:
            return {}
        scores = self.bm25.get_scores(toks)[allowed]
        return {int(allowed[i]): float(scores[i]) for i in np.argsort(-scores)[:k] if scores[i] > 0}

    def search(self, query: str, filters: Filters | dict | None = None, k: int = 5,
               sort: str = "relevance", candidates: int = 50, pool: int = 200,
               min_relevance: float = 0.5) -> dict:
        """`min_relevance` (0-1) drops candidates much weaker than the best match, so a
        sort by price or rating only reorders products that actually fit the query."""
        if sort not in ("relevance", "rating", "price", "price_per_oz"):
            raise ValueError("sort must be relevance, rating, price or price_per_oz")
        f = filters if isinstance(filters, Filters) else Filters.from_dict(filters)
        allowed = np.flatnonzero(self.mask(f))
        out = {"query": query, "filters": asdict(f), "sort": sort, "matched": int(len(allowed)), "results": []}
        if not len(allowed):
            return out

        dense, kw = self._dense(query, allowed, pool), self._keyword(query, allowed, pool)
        rank_d = {i: r for r, i in enumerate(sorted(dense, key=dense.get, reverse=True), 1)}
        rank_k = {i: r for r, i in enumerate(sorted(kw, key=kw.get, reverse=True), 1)}
        pool_ids = set(dense) | set(kw)
        rrf = {i: (1 / (RRF_K + rank_d[i]) if i in rank_d else 0) + (1 / (RRF_K + rank_k[i]) if i in rank_k else 0)
               for i in pool_ids}

        # Relevance relative to the best match on each signal (0-1), averaged.
        d_max = max(dense.values(), default=0) or 1.0
        k_max = max(kw.values(), default=0) or 1.0
        def rel(i: int) -> float:
            parts = [max(dense.get(i, 0.0), 0.0) / d_max]
            if kw:
                parts.append(kw.get(i, 0.0) / k_max)
            return sum(parts) / len(parts)
        relevance = {i: rel(i) for i in pool_ids}

        top = sorted(pool_ids, key=rrf.get, reverse=True)[:candidates]
        kept = [i for i in top if relevance[i] >= min_relevance] or top[:1]
        out["dropped_low_relevance"] = len(top) - len(kept)
        top = kept

        d = self.docs
        if sort == "rating":
            top.sort(key=lambda i: -np.nan_to_num(self.weighted[i], nan=-1))
        elif sort in ("price", "price_per_oz"):
            col = d[sort].astype(float)
            top.sort(key=lambda i: (math.isnan(col.iat[i]), col.iat[i] if not math.isnan(col.iat[i]) else 0))

        for rank, i in enumerate(top[:k], 1):
            row = d.iloc[i]
            item = {c: _clean(row[c]) for c in d.columns if c not in ("embed_text", "features", "category_path")}
            item.update({
                "rank": rank,
                "category_path": " > ".join(_clean(row["category_path"]) or []),
                "weighted_rating": _clean(self.weighted[i]),
                "price_known": bool(pd.notna(row["price"])),
                "review_snippets": self.reviews.get(row["doc_id"], []),
                "scores": {"relevance": round(relevance[i], 3), "rrf": round(rrf[i], 5),
                           "dense_rank": rank_d.get(i), "keyword_rank": rank_k.get(i)},
            })
            out["results"].append(item)
        return out
