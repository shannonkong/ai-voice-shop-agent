"""Sanity-check the built catalog: python scripts/inspect_catalog.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)

p = pd.read_parquet(P / "products.parquet")
r = pd.read_parquet(P / "reviews.parquet")

def h(t): print(f"\n== {t} " + "=" * max(0, 60 - len(t)))

def some(df, n, seed=0):
    return df.sample(min(n, len(df)), random_state=seed) if len(df) else df

h("Size")
print(f"{len(p):,} products, {len(r):,} reviews, {p.id.is_unique=}, {p.doc_id.is_unique=}")

h("Leaf categories (top 20)")
print(p.category.value_counts().head(20).to_string())

h("Price ($), products with a price")
print(p.price.describe().round(2).to_string())
print(f"under $15: {(p.price < 15).sum():,}   over $200: {(p.price > 200).sum():,}")

h("Rating")
print(p.rating.describe().round(2).to_string())
print(f"rating_count median: {p.rating_count.median():.0f}   with <10 ratings: {(p.rating_count < 10).mean():.0%}")

h("Top brands")
print(p.brand.value_counts().head(15).to_string())

h("Ingredients (from details), sample")
print(some(p.loc[p.ingredients_source == "details", ["title", "ingredients"]], 5).to_string())

h("Scent, top values")
print(p.scent.replace("", pd.NA).value_counts().head(10).to_string())

h("Tags")
print(p.attributes.explode().value_counts().to_string())
print(p.hazards.explode().value_counts().to_string())

h("Check the slice: titles that may not be cleaning products")
odd = p[~p.title.str.contains(r"clean|wipe|detergent|soap|spray|scrub|disinfect|polish|remover|sponge|mop|brush|bleach|laundry|dish|cloth|towel|deodor|freshen|degreas|duster|glass|stain",
                               case=False, regex=True)]
print(f"{len(odd):,} titles without an obvious cleaning word; sample:")
print(some(odd[["title", "category"]], 12, 1).to_string())

h("One product's embed text")
print(p.embed_text.iloc[0])
