"""Build the catalog from Amazon Reviews 2023 (Health & Household).

Put the two downloaded files (leave them .gz) in data/raw/, then:

    python scripts/build_data_2023.py --profile            # 1. see category counts (~1-2 min)
    python scripts/build_data_2023.py                      # 2. build products + reviews parquet

Options:
    --pattern REGEX        category regex for the slice (default: Household Cleaning)
    --min-ratings N        drop products with fewer than N ratings
    --max-products N       keep the N most-rated products
    --reviews-per-product  reviews kept per product (default 5)
    --no-reviews           skip the (slow) review pass
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshop.data import ingest_2023 as ing  # noqa: E402

RAW = ROOT / "data" / "raw"


def find(name: str) -> Path | None:
    for cand in (RAW / f"{name}.gz", RAW / name):
        if cand.exists():
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, default=None)
    ap.add_argument("--reviews", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--pattern", default=None)
    ap.add_argument("--min-ratings", type=int, default=0)
    ap.add_argument("--max-products", type=int, default=None)
    ap.add_argument("--reviews-per-product", type=int, default=5)
    ap.add_argument("--no-reviews", action="store_true")
    a = ap.parse_args()

    # Fail fast: the slow review pass runs before anything is written.
    if not a.profile:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            sys.exit("pyarrow is required to write parquet. Install it with:\n"
                     "    python -m pip install pyarrow\nthen run this script again.")

    meta = a.meta or find("meta_Health_and_Household.jsonl")
    if not meta:
        sys.exit(f"Put meta_Health_and_Household.jsonl.gz in {RAW}")

    t0 = time.time()
    if a.profile:
        prof = ing.profile_categories(meta, depth=a.depth)
        print(prof.head(60).to_string())
        hits = prof[prof.index.str.contains(a.pattern or "Household Cleaning", case=False, regex=True)]
        print(f"\nMatching the slice pattern: {hits.sum():,} products across {len(hits)} paths")
        print(f"({time.time() - t0:.0f}s)")
        return

    reviews = None if a.no_reviews else (a.reviews or find("Health_and_Household.jsonl"))
    if not a.no_reviews and not reviews:
        sys.exit(f"Put Health_and_Household.jsonl.gz in {RAW}, or pass --no-reviews")

    cfg = ing.Slice2023Config(min_rating_count=a.min_ratings, max_products=a.max_products,
                              reviews_per_product=a.reviews_per_product)
    if a.pattern:
        cfg.category_pattern = a.pattern
    rep = ing.run(meta, reviews, a.out, cfg)
    print(rep.to_json())
    for w in rep.warnings:
        print("WARNING:", w)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
