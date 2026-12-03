"""Match live web listings to catalog products and flag conflicts.

Google Shopping returns many lookalikes (other brands, other sizes), so a web
price is attached to a catalog product only when the listing's brand matches
and its title is similar enough. Disagreements are kept and shown, not hidden.
"""
from __future__ import annotations

import re

_STOP = {"the", "and", "for", "with", "of", "a", "an", "in", "to", "by", "pack", "count", "ct", "oz", "fl",
         "ounce", "ounces", "spray", "bottle", "new", "set", "pk", "x", "1", "2", "3", "4", "6", "12"}


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOP and len(w) > 1}


def similarity(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def brand_match(brand: str, listing_title: str) -> bool:
    bt = tokens(brand)
    return bool(bt) and bt <= tokens(listing_title)


def search_query_for(product: dict, max_words: int = 8) -> str:
    title = re.sub(r"[,(|\-–].*$", "", product.get("title") or "").strip() or (product.get("title") or "")
    words = title.split()[:max_words]
    q = " ".join(words)
    brand = product.get("brand") or ""
    return q if q.lower().startswith(brand.lower()) else f"{brand} {q}".strip()


def best_offer(product: dict, listings: list[dict], min_sim: float = 0.3) -> dict | None:
    """The best-matching priced listing for `product`, or None if nothing matches well enough."""
    best, best_score = None, 0.0
    for r in listings:
        if r.get("price") is None:
            continue
        sim = similarity(product.get("title", ""), r.get("title", ""))
        has_brand = brand_match(product.get("brand") or "", r.get("title", ""))
        if not has_brand and sim < 0.6:
            continue
        score = sim + (0.2 if has_brand else 0.0)
        if score > best_score and (sim >= min_sim or has_brand and sim >= min_sim / 2):
            best, best_score = r, score
    if not best:
        return None
    return {"seller": best.get("source"), "price": best.get("price"), "url": best.get("url"),
            "availability": best.get("availability"), "title": best.get("title"),
            "match_score": round(best_score, 3)}


def price_conflict(catalog_price: float | None, live_price: float | None,
                   rel: float = 0.2, abs_usd: float = 3.0) -> str | None:
    if catalog_price is None or live_price is None:
        return None
    diff = live_price - catalog_price
    if abs(diff) >= abs_usd and abs(diff) / catalog_price >= rel:
        direction = "higher" if diff > 0 else "lower"
        return (f"Live price ${live_price:.2f} is {direction} than the catalog price ${catalog_price:.2f} "
                f"(catalog data is from 2023; live listings change).")
    return None
