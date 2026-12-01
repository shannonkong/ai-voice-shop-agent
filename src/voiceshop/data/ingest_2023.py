"""Ingestion for Amazon Reviews 2023 (McAuley Lab), Health & Household category.

meta_Health_and_Household.jsonl.gz  ->  products.parquet   (household-cleaning slice)
Health_and_Household.jsonl.gz       ->  reviews.parquet    (top-k reviews per product)

Why streaming
-------------
The category holds ~797K products and ~25.6M reviews, far too much to load into
memory. Both files are read one line at a time:

1. `profile_categories()` counts category paths so the slice can be checked
   before committing to it.
2. `load_meta_slice()` keeps only products whose category path matches the
   slice (default: Household Cleaning) and normalizes them.
3. `collect_reviews()` keeps the best `per_product` reviews for those products.
   A cheap regex reads each line's `parent_asin` first and only parses the JSON
   for products in the slice, so most of the 25M lines are skipped fast.

Ratings
-------
`rating` is Amazon's `average_rating` (`rating_source = "amazon"`). When that is
missing but reviews exist, it falls back to the mean of review stars
(`rating_source = "review_mean"`). The Answerer must cite the source and never
present a fallback as Amazon's rating.
"""
from __future__ import annotations

import gzip
import hashlib
import html
import heapq
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .ingest import (
    CLEANING_ATTRIBUTES,
    CLEANING_HAZARDS,
    CLEANING_INGREDIENTS,
    find_hazards,
    find_phrases,
    find_tags,
    guess_brands,
    parse_price,
    parse_size_oz,
)

PRODUCT_COLUMNS = [
    "id", "doc_id", "sku", "title", "brand", "brand_source", "store",
    "category", "category_path", "price", "price_flag", "size_oz", "price_per_oz",
    "rating", "rating_count", "rating_source", "reviews_kept",
    "features", "description", "ingredients", "ingredients_source", "scent",
    "attributes", "hazards", "details", "url", "image_url", "embed_text",
]
REVIEW_COLUMNS = [
    "review_id", "product_id", "doc_id", "stars", "title", "snippet",
    "helpful_vote", "verified_purchase", "timestamp",
]


@dataclass
class Slice2023Config:
    name: str = "household_cleaning"
    # Matched against the joined category path, e.g.
    # "Health & Household > Household Supplies > Household Cleaning > All-Purpose Cleaners"
    category_pattern: str = r"\bHousehold Cleaning\b"
    # Non-cleaning items Amazon files under cleaning categories (seen in the real data).
    exclude_pattern: str | None = (
        r"\bhand (cleaner|sanitizer|soap|wash|scrub)s?\b|\bsanitizer gel\b|\bblade fuses?\b|\bfuses?\b|"
        r"physical therapy|drug disposal|\bfor her\b|feminine|\bmakeup\b|\bcontact lens\b|"
        r"\bdog shampoo\b|\bpet shampoo\b|\bbody wash\b|\bface wash\b"
    )
    # Prices above this are treated as data errors or bulk lots: flagged, kept out of budget filters.
    max_price: float = 500.0
    # Optional quality cut: drop products with fewer ratings than this.
    min_rating_count: int = 0
    # Optional cap: keep the N most-rated products (None = keep all).
    max_products: int | None = None
    reviews_per_product: int = 5
    min_review_chars: int = 40
    snippet_chars: int = 300
    attribute_patterns: dict = field(default_factory=lambda: dict(CLEANING_ATTRIBUTES))
    hazard_patterns: dict = field(default_factory=lambda: dict(CLEANING_HAZARDS))
    ingredient_patterns: list = field(default_factory=lambda: list(CLEANING_INGREDIENTS))


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

def iter_jsonl(path: str | Path) -> Iterator[str]:
    """Yield raw lines from a .jsonl or .jsonl.gz file."""
    path = Path(path)
    # Trust the bytes, not the extension: browsers sometimes unzip a download
    # but keep ".gz", or save a compressed file without it.
    with open(path, "rb") as raw:
        is_gzip = raw.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gzip else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line


def _details(raw) -> dict:
    """`details` is a dict in the raw files and a JSON string in the HF parquet copy."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return {}


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, list):
        return [x for x in v if x not in (None, "")]
    return [v]


_TAG_RE = re.compile(r"<[^>]+>")


def _clean(s) -> str:
    """Whitespace-normalize, decode HTML entities, drop tags like <br /> and broken characters."""
    t = html.unescape(str(s or ""))
    t = _TAG_RE.sub(" ", t).replace("\ufffd", "")   # drop broken characters ("Bona\ufffd")
    return re.sub(r"\s+", " ", t).strip()


def _num(v) -> float | None:
    if v is None or v == "" or str(v).lower() == "none":
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v else None
    lo, _ = parse_price(v)
    return lo


def _detail(d: dict, *keys: str) -> str:
    low = {k.lower(): v for k, v in d.items()}
    for k in keys:
        v = low.get(k.lower())
        if v not in (None, ""):
            return _clean(v if not isinstance(v, list) else ", ".join(map(str, v)))
    return ""


def doc_id_for(parent_asin: str) -> str:
    return f"amz2023-{parent_asin}"


# --------------------------------------------------------------------------
# Step 1: profile categories
# --------------------------------------------------------------------------

def profile_categories(meta_path: str | Path, depth: int = 3, limit: int | None = None) -> pd.Series:
    """Count products per category path (first `depth` levels)."""
    counts: Counter = Counter()
    for i, line in enumerate(iter_jsonl(meta_path)):
        if limit and i >= limit:
            break
        cats = _as_list(json.loads(line).get("categories"))
        counts[" > ".join(cats[:depth]) or "(none)"] += 1
    return pd.Series(counts, name="products").sort_values(ascending=False)


# --------------------------------------------------------------------------
# Step 2: products
# --------------------------------------------------------------------------

def normalize_meta(rec: dict, cfg: Slice2023Config) -> dict:
    d = _details(rec.get("details"))
    asin = rec.get("parent_asin") or rec.get("asin") or ""
    title = _clean(rec.get("title"))
    cats = [_clean(c) for c in _as_list(rec.get("categories"))]
    features = [_clean(f) for f in _as_list(rec.get("features")) if len(_clean(f)) > 3]
    description = " ".join(_clean(x) for x in _as_list(rec.get("description")))

    store = _clean(rec.get("store"))
    brand = _detail(d, "Brand", "Brand Name", "Manufacturer")
    brand_source = "details" if brand else ("store" if store else "missing")
    brand = brand or store

    price = _num(rec.get("price"))
    price_flag = ""
    if price is not None and price > cfg.max_price:
        price, price_flag = None, "outlier"
    size_text = _detail(d, "Liquid Volume", "Item Volume", "Volume", "Size", "Unit Count", "Item Weight")
    size_oz = parse_size_oz(size_text, title)

    rating = _num(rec.get("average_rating"))
    rating_count = rec.get("rating_number")
    rating_count = int(rating_count) if isinstance(rating_count, (int, float)) and rating_count == rating_count else None

    blob = " . ".join([title, *features, description, json.dumps(d)])
    # Only real ingredient fields count; "Scent" is kept separately, never as an ingredient.
    ingr = _detail(d, "Ingredients", "Active Ingredients")
    ingr_src = "details" if ingr else ""
    if not ingr:
        ingr = find_phrases(blob, cfg.ingredient_patterns)
        ingr_src = "mined" if ingr else ""

    images = _as_list(rec.get("images"))
    image_url = None
    if images and isinstance(images[0], dict):
        image_url = images[0].get("large") or images[0].get("hi_res") or images[0].get("thumb")

    return {
        "id": asin,
        "doc_id": doc_id_for(asin),
        "sku": asin,
        "title": title,
        "brand": brand,
        "brand_source": brand_source,
        "store": store,
        "category": cats[-1] if cats else "",
        "category_path": cats,
        "price": price,
        "price_flag": price_flag,
        "size_oz": size_oz,
        "price_per_oz": round(price / size_oz, 3) if (price and size_oz) else None,
        "rating": rating,
        "rating_count": rating_count,
        "rating_source": "amazon" if rating is not None else None,
        "reviews_kept": 0,
        "features": features,
        "description": description,
        "ingredients": ingr,
        "ingredients_source": ingr_src,
        "scent": _detail(d, "Scent"),
        "attributes": find_tags(blob, cfg.attribute_patterns),
        "hazards": find_hazards(blob, cfg.hazard_patterns),
        "details": json.dumps(d, ensure_ascii=False) if d else "",
        "url": f"https://www.amazon.com/dp/{asin}" if asin else None,
        "image_url": image_url,
        "embed_text": "",
    }


_NO_BRAND = {"", "generic", "unbranded", "unknown", "n/a", "na", "none", "brand"}


def fix_brands(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing brands from shared title prefixes; merge case-only spelling variants."""
    if df.empty:
        return df
    df = df.copy()
    missing = df["brand"].fillna("").str.strip().str.lower().isin(_NO_BRAND)
    if missing.any():
        guessed = guess_brands(df["title"])
        # A guess must look like a name: "4 Gallon Gel…" must not yield brand "4".
        guessed = guessed.where(guessed.str.contains(r"[A-Za-z]{2,}", regex=True), "")
        df.loc[missing, "brand"] = guessed[missing]
        df.loc[missing, "brand_source"] = np.where(guessed[missing] != "", "title_guess", "missing")
    # 'MRS. MEYER'S CLEAN DAY' and 'Mrs. Meyer's Clean Day' -> the most common spelling.
    key = df["brand"].fillna("").str.strip().str.lower()
    canon = (df.assign(_k=key).groupby("_k")["brand"]
             .agg(lambda b: b.value_counts().index[0]))
    df["brand"] = key.map(canon).fillna("")
    return df


def load_meta_slice(meta_path: str | Path, cfg: Slice2023Config | None = None) -> pd.DataFrame:
    cfg = cfg or Slice2023Config()
    inc = re.compile(cfg.category_pattern, re.I)
    exc = re.compile(cfg.exclude_pattern, re.I) if cfg.exclude_pattern else None
    rows = []
    seen: set[str] = set()
    for line in iter_jsonl(meta_path):
        rec = json.loads(line)
        path = " > ".join(_as_list(rec.get("categories")))
        if not inc.search(path):
            continue
        title = rec.get("title") or ""
        if exc and exc.search(f"{title} {path}"):
            continue
        row = normalize_meta(rec, cfg)
        if not row["id"] or not row["title"] or row["id"] in seen:
            continue
        seen.add(row["id"])
        rows.append(row)

    df = pd.DataFrame(rows, columns=PRODUCT_COLUMNS)
    df = fix_brands(df)
    if cfg.min_rating_count:
        df = df[df["rating_count"].fillna(0) >= cfg.min_rating_count]
    if cfg.max_products:
        df = df.sort_values("rating_count", ascending=False, na_position="last").head(cfg.max_products)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 3: reviews
# --------------------------------------------------------------------------

_PARENT_RE = re.compile(r'"parent_asin":\s*"([^"]+)"')


def _review_score(r: dict) -> tuple:
    """Higher is better: helpful votes, then verified, then length (capped)."""
    return (
        int(r.get("helpful_vote") or r.get("helpful_votes") or 0),
        1 if r.get("verified_purchase") else 0,
        min(len(r.get("text") or ""), 600),
    )


def collect_reviews(review_path: str | Path, product_ids: set[str],
                    cfg: Slice2023Config | None = None, log=None,
                    progress_every: int = 1_000_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (top reviews per product, per-product star stats over ALL their reviews)."""
    cfg = cfg or Slice2023Config()
    heaps: dict[str, list] = {}
    stars_sum: Counter = Counter()
    stars_n: Counter = Counter()
    tie = 0

    for n, line in enumerate(iter_jsonl(review_path), 1):
        if log and n % progress_every == 0:
            log(f"      … {n:,} review lines read, {sum(stars_n.values()):,} matched")
        m = _PARENT_RE.search(line)
        pid = m.group(1) if m else None
        if pid not in product_ids:
            continue
        r = json.loads(line)
        stars = _num(r.get("rating"))
        if stars is not None:
            stars_sum[pid] += stars
            stars_n[pid] += 1
        text = _clean(r.get("text"))
        if len(text) < cfg.min_review_chars:
            continue
        tie += 1
        item = (_review_score(r), tie, r)
        h = heaps.setdefault(pid, [])
        if len(h) < cfg.reviews_per_product:
            heapq.heappush(h, item)
        elif item[:2] > h[0][:2]:
            heapq.heapreplace(h, item)

    rows = []
    for pid, h in heaps.items():
        for _, _, r in sorted(h, key=lambda x: x[:2], reverse=True):
            text = _clean(r.get("text"))
            snippet = text if len(text) <= cfg.snippet_chars else text[: cfg.snippet_chars].rsplit(" ", 1)[0] + "…"
            uid = f"{pid}|{r.get('user_id', '')}|{r.get('timestamp') or r.get('sort_timestamp') or ''}"
            rows.append({
                "review_id": "rev-" + hashlib.sha1(uid.encode()).hexdigest()[:12],
                "product_id": pid,
                "doc_id": doc_id_for(pid),
                "stars": _num(r.get("rating")),
                "title": _clean(r.get("title")),
                "snippet": snippet,
                "helpful_vote": int(r.get("helpful_vote") or r.get("helpful_votes") or 0),
                "verified_purchase": bool(r.get("verified_purchase")),
                "timestamp": r.get("timestamp") or r.get("sort_timestamp"),
            })
    reviews = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    stats = pd.DataFrame({
        "product_id": list(stars_n),
        "review_star_mean": [round(stars_sum[p] / stars_n[p], 2) for p in stars_n],
        "review_star_n": [stars_n[p] for p in stars_n],
    })
    return reviews, stats


# --------------------------------------------------------------------------
# Step 4: join + embed text
# --------------------------------------------------------------------------

def build_embed_text(r: pd.Series, snippets: list[str], max_chars: int = 2000) -> str:
    parts = [r["title"]]
    if r["brand"]:
        parts.append(f"Brand: {r['brand']}")
    if len(r["category_path"]):
        parts.append("Category: " + " > ".join(r["category_path"]))
    if len(r["features"]):
        parts.append("Features: " + "; ".join(r["features"]))
    if r["description"]:
        parts.append(r["description"][:600])
    if r["ingredients"]:
        parts.append(f"Ingredients: {r['ingredients']}")
    if r["scent"]:
        parts.append(f"Scent: {r['scent']}")
    if len(r["attributes"]):
        parts.append("Attributes: " + ", ".join(a.replace("_", " ") for a in r["attributes"]))
    if snippets:
        parts.append("Customer reviews: " + " | ".join(snippets))
    return "\n".join(parts)[:max_chars]


def finalize(products: pd.DataFrame, reviews: pd.DataFrame, stats: pd.DataFrame,
             snippets_in_embed: int = 3) -> pd.DataFrame:
    p = products.copy()
    if len(stats):
        p = p.merge(stats, left_on="id", right_on="product_id", how="left").drop(columns="product_id")
    else:
        p["review_star_mean"], p["review_star_n"] = np.nan, np.nan
    fallback = p["rating"].isna() & p["review_star_mean"].notna()
    p.loc[fallback, "rating"] = p.loc[fallback, "review_star_mean"]
    p.loc[fallback, "rating_count"] = p.loc[fallback, "review_star_n"]
    p.loc[fallback, "rating_source"] = "review_mean"
    p = p.drop(columns=["review_star_mean", "review_star_n"])

    by_pid = reviews.groupby("product_id")["snippet"].apply(list).to_dict() if len(reviews) else {}
    p["reviews_kept"] = p["id"].map(lambda i: len(by_pid.get(i, [])))
    p["embed_text"] = [build_embed_text(r, by_pid.get(r["id"], [])[:snippets_in_embed]) for _, r in p.iterrows()]
    return p[PRODUCT_COLUMNS]


@dataclass
class Report2023:
    slice_name: str
    products: int
    reviews_kept: int
    coverage: dict
    warnings: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


def coverage(p: pd.DataFrame) -> dict:
    rate = lambda m: round(float(m.mean()), 3) if len(p) else 0.0
    return {
        "price": rate(p["price"].notna()),
        "price_outliers_removed": int((p["price_flag"] == "outlier").sum()),
        "price_per_oz": rate(p["price_per_oz"].notna()),
        "rating_amazon": rate(p["rating_source"] == "amazon"),
        "rating_review_mean": rate(p["rating_source"] == "review_mean"),
        "rating_missing": rate(p["rating"].isna()),
        "brand_details": rate(p["brand_source"] == "details"),
        "brand_store": rate(p["brand_source"] == "store"),
        "brand_title_guess": rate(p["brand_source"] == "title_guess"),
        "ingredients_details": rate(p["ingredients_source"] == "details"),
        "ingredients_mined": rate(p["ingredients_source"] == "mined"),
        "scent": rate(p["scent"].str.len() > 0),
        "has_reviews": rate(p["reviews_kept"] > 0),
        "has_attributes": rate(p["attributes"].map(len) > 0),
        "has_hazard_tag": rate(p["hazards"].map(len) > 0),
    }


def run(meta_path: str | Path, review_path: str | Path | None,
        out_dir: str | Path = "data/processed",
        cfg: Slice2023Config | None = None, log=print) -> Report2023:
    cfg = cfg or Slice2023Config()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"[1/3] Filtering metadata for slice '{cfg.name}' …")
    products = load_meta_slice(meta_path, cfg)
    log(f"      {len(products):,} products")

    if review_path:
        log("[2/3] Streaming reviews (skips non-slice lines fast) …")
        reviews, stats = collect_reviews(review_path, set(products["id"]), cfg, log=log)
        log(f"      kept {len(reviews):,} reviews for {reviews['product_id'].nunique():,} products")
    else:
        reviews, stats = pd.DataFrame(columns=REVIEW_COLUMNS), pd.DataFrame()

    log("[3/3] Joining and writing parquet …")
    products = finalize(products, reviews, stats)
    products.to_parquet(out_dir / "products.parquet", index=False)
    reviews.to_parquet(out_dir / "reviews.parquet", index=False)

    rep = Report2023(cfg.name, len(products), len(reviews), coverage(products))
    if len(products) < 150:
        rep.warnings.append(f"Only {len(products)} products: widen category_pattern (run --profile).")
    if rep.coverage["price"] < 0.6:
        rep.warnings.append("Many products have no crawl-time price: budget filters will rely on web.search for those.")
    if not review_path:
        rep.warnings.append("No review file given: reviews.parquet is empty and embeddings have no review snippets.")
    (out_dir / "ingest_report.json").write_text(rep.to_json())
    return rep
