"""Try the hybrid search from the command line.

    python scripts/search_cli.py "eco-friendly stainless steel cleaner" --max-price 15
    python scripts/search_cli.py "streak free glass cleaner" --sort rating --exclude-hazard contains_ammonia
    python scripts/search_cli.py "floor cleaner for hardwood" --attr plant_based --json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.rag.search import HybridSearcher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--index", type=Path, default=ROOT / os.getenv("INDEX_DIR", "data/index"))
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--sort", default="relevance", choices=["relevance", "rating", "price", "price_per_oz"])
    ap.add_argument("--max-price", type=float)
    ap.add_argument("--min-rating", type=float)
    ap.add_argument("--min-ratings", type=int, dest="min_rating_count")
    ap.add_argument("--include-unpriced", action="store_true")
    ap.add_argument("--brand", action="append", default=[], dest="brands")
    ap.add_argument("--category", action="append", default=[], dest="categories")
    ap.add_argument("--attr", action="append", default=[], dest="attributes_all")
    ap.add_argument("--exclude-hazard", action="append", default=[], dest="exclude_hazards")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    s = HybridSearcher.load(a.index)
    t1 = time.time()
    filters = {k: getattr(a, k) for k in ("max_price", "min_rating", "min_rating_count", "include_unpriced",
                                          "brands", "categories", "attributes_all", "exclude_hazards")}
    res = s.search(a.query, filters, k=a.k, sort=a.sort)
    t2 = time.time()

    if a.json:
        print(json.dumps(res, indent=2))
        return
    print(f"{res['matched']:,} products pass the filters, {res.get('dropped_low_relevance', 0)} weak matches dropped "
          f"(load {t1 - t0:.1f}s, search {1000 * (t2 - t1):.0f}ms)\n")
    for r in res["results"]:
        price = f"${r['price']:.2f}" if r["price_known"] else "price unknown"
        print(f"{r['rank']}. {r['title'][:90]}")
        n = f"{int(r['rating_count']):,}" if r["rating_count"] is not None else "?"
        print(f"   {r['brand'] or '?'} · {price} · {r['rating']}★ ({n} ratings, weighted {r['weighted_rating']}) · "
              f"{r['category']} · {r['doc_id']} · relevance {r['scores']['relevance']}")
        if r["attributes"]:
            print(f"   tags: {', '.join(r['attributes'])}" + (f" · hazards: {', '.join(r['hazards'])}" if r["hazards"] else ""))
        for sn in r["review_snippets"][:1]:
            text = sn["snippet"] if len(sn["snippet"]) <= 120 else sn["snippet"][:120] + "…"
            print(f"   review {sn['review_id']} ({sn['stars']}★): {text}")
        print()


if __name__ == "__main__":
    main()
