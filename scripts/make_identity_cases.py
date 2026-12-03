"""Generate "find this exact product" cases from YOUR catalog, with exact doc ids.

    python scripts/make_identity_cases.py              # 12 products x 2 phrasings -> eval/identity_cases.yaml
    python scripts/make_identity_cases.py --n 20 --seed 3

Picks well-known products (most ratings, brand and price known), spread across categories,
and writes two ways of asking for each:
  * full name:   "How much is the Bona Hardwood Floor Cleaner Spray?"
  * spoken name: "Bona floor cleaner price"   (brand + the main product words, how people talk)

A case passes only if the TOP pick is that product (or a listing of the same product in another
size or pack: same brand, title at least 80% similar), and the answer quotes its price.
Cases are marked `stable`, so eval_text.py asks each one --repeats times (default 3):
that shows whether it finds the right product every single time.
eval_text.py picks up eval/identity_cases.yaml automatically.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from voiceshop.agents.reconcile import similarity, tokens  # noqa: E402

_GENERIC = {"cleaner", "cleaning", "spray", "refill", "pack", "count", "ounce", "oz", "fl", "bottle", "value", "size",
            "scent", "scented", "original", "new", "professional", "concentrate", "concentrated", "multi", "surface",
            "household", "home", "for", "with", "and", "the", "of"}


_SEP = re.compile(r"\s+[-–—|]\s+|[,(|:–—]|\s+-\s*|\s*-\s+")       # real separators, not the hyphen in "Plant-Based"
_SIZE = re.compile(r"^(\d+([.,]\d+)?(oz|fl|ml|l|g|kg|lb|lbs|ct|count|pack|pk|x|gal|gallon|liter|litre|ounce|ounces)?|x\d+)$", re.I)


def product_words(title: str, brand: str) -> list[str]:
    """The words that name the product, brand and sizes removed, in title order:
    'Stardrops - The Pink Stuff - Miracle Cleaning Paste 850g' -> ['The', 'Pink', 'Stuff', 'Miracle', 'Cleaning', 'Paste']."""
    bt = tokens(brand)
    words: list[str] = []
    for seg in _SEP.split(title or ""):
        seg_words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'&.+-]*", seg)
                     if w.lower().strip(".") not in bt and not _SIZE.match(w)]
        words += seg_words
        if len(words) >= 10:
            break
    return words


def _ambiguous(query_words: list[str], brand: str, others: list[str]) -> bool:
    """True if another product of the brand (not a size/pack of the target) contains every query word."""
    q = tokens(" ".join(query_words)) - tokens(brand)
    return any(q <= tokens(o) for o in others) if q else bool(others)


def full_name(brand: str, title: str, others: list[str]) -> str | None:
    """Shortest leading run of product words (3..10) that no other product of the brand also matches."""
    words = product_words(title, brand)
    for n in range(min(3, len(words)), len(words) + 1):
        if not _ambiguous(words[:n], brand, others):
            return " ".join([brand] + words[:n])
    return None


def spoken_name(brand: str, title: str, others: list[str]) -> str | None:
    """How people say it: brand + the distinctive words, generic ones dropped ('Bona hardwood floor cleaner')."""
    words = product_words(title, brand)
    key = [w.lower() for w in words if w.lower() not in _GENERIC and w.lower() not in ("the", "a", "an")]
    kind = next((w.lower() for w in words if w.lower() in ("cleaner", "wipes", "polish", "spray", "remover", "detergent", "paste")), "")
    for n in range(min(2, len(key)), min(len(key), 6) + 1):
        pick = key[:n] + ([kind] if kind and kind not in key[:n] else [])
        if not _ambiguous(pick, brand, others):
            return " ".join([brand] + pick)
    return None


def same_product(a: str, b: str, brand: str) -> bool:
    """Another size or pack of the same product."""
    def core(title):     # ignore words that differ between sizes and packs ("refill", "value pack")
        return " ".join(w for w in product_words(title, brand) if w.lower() not in _GENERIC)
    return similarity(core(a), core(b)) >= 0.8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--products", default=str(ROOT / "data" / "processed" / "products.parquet"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "eval" / "identity_cases.yaml"))
    args = ap.parse_args()

    df = pd.read_parquet(args.products)
    if "rating_count" not in df.columns:
        sys.exit("This products.parquet has no rating_count column: build the 2023 catalog first (scripts/build_data_2023.py).")
    ok = df[df["brand"].fillna("").str.len().between(2, 30) & df["price"].notna()
            & (df.get("price_flag", pd.Series("", index=df.index)).fillna("") == "")]
    ok = ok.sort_values("rating_count", ascending=False)
    # Spread across categories, best-known first; one product per brand.
    chosen, brands = [], set()
    per_cat = max(1, args.n // max(1, ok["category"].nunique()) + 1)
    for _, grp in ok.groupby("category", sort=False):
        for _, r in grp.head(per_cat * 3).iterrows():
            if r["brand"].lower() not in brands and sum(c["category"] == r["category"] for c in chosen) < per_cat:
                chosen.append(r)
                brands.add(r["brand"].lower())
    chosen = sorted(chosen, key=lambda r: -(r["rating_count"] or 0))     # extra candidates replace skipped ones

    cases, skipped = [], []
    for r in chosen:
        same = ok[(ok["brand"].str.lower() == r["brand"].lower())]
        # Other listings of the same product (sizes, packs) also count as the right answer.
        alts = [d for d, t in zip(same["doc_id"], same["title"]) if d == r["doc_id"] or same_product(t, r["title"], r["brand"])]
        others = [t for d, t in zip(same["doc_id"], same["title"]) if d not in alts]
        full = full_name(r["brand"], r["title"], others)
        if not full:
            skipped.append(r["title"][:70])
            continue
        expect = {"min_picks": 1, "top_doc_id": alts, "price_stated": True}
        slug = re.sub(r"[^a-z0-9]+", "-", r["brand"].lower()).strip("-")[:20]
        note = f"{r['title'][:90]} | ${r['price']:.2f} | {int(r['rating_count'] or 0):,} ratings"
        cases.append({"id": f"idgen-{slug}-full", "category": "identity", "group": f"identity-{slug}", "stable": True,
                      "query": f"How much is the {full}?", "target": note, "expect": expect})
        spoken = spoken_name(r["brand"], r["title"], others)
        if spoken:
            cases.append({"id": f"idgen-{slug}-spoken", "category": "identity", "group": f"identity-{slug}", "stable": True,
                          "query": f"{spoken} price", "target": note, "expect": expect})
        if len({c["group"] for c in cases}) >= args.n:
            break

    header = ("# Generated by scripts/make_identity_cases.py from your catalog. Re-run it to regenerate.\n"
              "# Each product is asked for two ways; the top pick must be that product (doc ids listed) and\n"
              "# the answer must quote its price. `target` is the product, for reading the report.\n")
    Path(args.out).write_text(header + yaml.safe_dump({"cases": cases}, sort_keys=False, allow_unicode=True, width=140),
                              encoding="utf-8")
    n_products = len({c["group"] for c in cases})
    print(f"Wrote {len(cases)} cases for {n_products} products to {args.out}")
    for c in cases:
        print(f"  {c['query']:<70s} -> {c['target'][:60]}")
    if skipped:
        print(f"Skipped {len(skipped)} product(s) whose name can't be told apart from the brand's other products:")
        for s in skipped:
            print(f"  {s}")


if __name__ == "__main__":
    main()
