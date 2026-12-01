"""Tests for the Amazon Reviews 2023 ingestion, on small plain-JSONL fixtures that
mimic the real meta / review formats (3 cleaners + 1 vitamin). Fixtures are stored
uncompressed so nothing (browser, Windows Explorer) can silently unzip and rename
them; gzip reading is tested separately below."""
from pathlib import Path

import pandas as pd

from voiceshop.data import ingest_2023 as ing

FIX = Path(__file__).parent / "fixtures"
META = FIX / "meta_2023_sample.jsonl"
REVIEWS = FIX / "reviews_2023_sample.jsonl"


def test_profile_categories():
    prof = ing.profile_categories(META, depth=3)
    assert prof["Health & Household > Household Supplies > Household Cleaning"] == 3
    assert prof.sum() == 4


def test_meta_slice_and_fields():
    p = ing.load_meta_slice(META).set_index("id")
    assert set(p.index) == {"B0ECO00001", "B0BRT00002", "B0GRN00004"}   # vitamin excluded

    eco = p.loc["B0ECO00001"]
    assert eco["doc_id"] == "amz2023-B0ECO00001"
    assert (eco["brand"], eco["brand_source"]) == ("EcoShine", "details")
    assert (eco["rating"], eco["rating_count"], eco["rating_source"]) == (4.6, 2310, "amazon")
    assert eco["size_oz"] == 16.0 and eco["price_per_oz"] == round(11.49 / 16, 3)
    assert {"plant_based", "ammonia_free", "stainless_safe"} <= set(eco["attributes"])
    assert eco["url"] == "https://www.amazon.com/dp/B0ECO00001"
    assert eco["image_url"] == "https://img/eco.jpg"
    assert eco["scent"] == "Lemon"
    assert eco["ingredients_source"] == "mined" and "lemon oil" in eco["ingredients"]   # Scent is not an ingredient

    bleach = p.loc["B0BRT00002"]
    assert bleach["price"] is None or pd.isna(bleach["price"])        # "None" string -> missing
    assert bleach["ingredients_source"] == "details"                  # details given as a JSON string
    assert "Sodium Hypochlorite" in bleach["ingredients"]
    assert "contains_bleach" in set(bleach["hazards"])
    assert bleach["brand_source"] == "store"

    dish = p.loc["B0GRN00004"]
    assert dish["price"] == 18.50 and dish["size_oz"] == 128.0
    assert (dish["brand"], dish["brand_source"]) == ("Greenway", "title_guess")
    assert dish["ingredients_source"] == "mined"


def test_caps():
    cfg = ing.Slice2023Config(min_rating_count=100)
    assert list(ing.load_meta_slice(META, cfg)["id"]) == ["B0ECO00001"]
    cfg = ing.Slice2023Config(max_products=2)
    assert len(ing.load_meta_slice(META, cfg)) == 2


def test_reviews_and_rating_fallback(tmp_path):
    rep = ing.run(META, REVIEWS, tmp_path, log=lambda *_: None)
    p = pd.read_parquet(tmp_path / "products.parquet").set_index("id")
    r = pd.read_parquet(tmp_path / "reviews.parquet")

    assert list(p.reset_index().columns) == ing.PRODUCT_COLUMNS
    assert set(r["product_id"]) == {"B0ECO00001", "B0BRT00002"}       # vitamin reviews skipped
    eco_r = r[r.product_id == "B0ECO00001"]
    assert len(eco_r) == 2                                             # "bad" is too short
    assert eco_r.iloc[0]["helpful_vote"] == 40                         # most helpful first
    assert r["doc_id"].str.startswith("amz2023-").all() and r["review_id"].is_unique

    # Amazon rating kept as-is; missing rating falls back to the mean of ALL review stars.
    assert p.loc["B0ECO00001", "rating_source"] == "amazon"
    bleach = p.loc["B0BRT00002"]
    assert (bleach["rating"], bleach["rating_count"], bleach["rating_source"]) == (3.0, 2, "review_mean")
    assert pd.isna(p.loc["B0GRN00004", "rating"]) is False             # has Amazon rating 4.2

    assert "Customer reviews: Leaves my fridge streak-free" in p.loc["B0ECO00001", "embed_text"]
    assert p.loc["B0ECO00001", "reviews_kept"] == 2
    assert rep.products == 3 and rep.reviews_kept == 4


def test_run_without_reviews(tmp_path):
    rep = ing.run(META, None, tmp_path, log=lambda *_: None)
    assert rep.reviews_kept == 0
    assert any("No review file" in w for w in rep.warnings)


def _write_meta(path, recs):
    import json
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _rec(asin, title, price=9.99, brand=None, store="", cats=("Health & Household", "Household Supplies", "Household Cleaning", "All-Purpose Cleaners")):
    return {"title": title, "average_rating": 4.0, "rating_number": 10, "features": [], "description": [],
            "price": price, "images": [], "store": store, "categories": list(cats),
            "details": ({"Brand": brand} if brand else {}), "parent_asin": asin}


def test_real_data_fixes(tmp_path):
    """Issues found in the real catalog: price outliers, off-topic items, brand gaps and casing."""
    meta = tmp_path / "meta.jsonl"
    _write_meta(meta, [
        _rec("A1", "Mrs. Meyer's Multi-Surface Cleaner, Lemon", brand="Mrs. Meyer's Clean Day"),
        _rec("A2", "Mrs. Meyer's Glass Cleaner", brand="Mrs. Meyer's Clean Day"),
        _rec("A3", "Mrs. Meyer's Tub Cleaner", brand="MRS. MEYER'S CLEAN DAY"),
        _rec("A4", "Industrial Degreaser Drum 55 gal", price=34355.69, brand="Zep"),
        _rec("A5", "4 Gallon Gel Hand Cleaner 70 Percent Alcohol"),
        _rec("A6", "WirthCo 24390 Standard Blade Fuse 40A"),
        _rec("B1", "Bona Hardwood Floor Cleaner Spray", brand="Generic"),
        _rec("B2", "Bona Hardwood Floor Mop Refill"),
        _rec("B3", "Bona Stone Tile Cleaner"),
        _rec("C1", "4 Pack Scrub Sponges, Non-Scratch"),
    ])
    p = ing.load_meta_slice(meta).set_index("id")

    assert not {"A5", "A6"} & set(p.index)                         # hand cleaner, fuse excluded
    assert set(p.loc[["A1", "A2", "A3"], "brand"]) == {"Mrs. Meyer's Clean Day"}
    assert pd.isna(p.loc["A4", "price"]) and p.loc["A4", "price_flag"] == "outlier"
    assert pd.isna(p.loc["A4", "price_per_oz"])
    assert (p.loc["B1", "brand"], p.loc["B1", "brand_source"]) == ("Bona", "title_guess")   # "Generic" replaced
    assert p.loc["B2", "brand"] == "Bona"
    assert p.loc["C1", "brand"] == "" and p.loc["C1", "brand_source"] == "missing"          # never "4"


def test_html_cleaned():
    assert ing._clean("Great!<br /><br />Works &amp; shines") == "Great! Works & shines"


def test_negated_hazards_are_not_tagged():
    from voiceshop.data.ingest import CLEANING_HAZARDS, find_hazards
    neg = [
        "Non-corrosive, biodegradable formula",
        "No ammonia, bleach or phosphates",
        "Contains no ammonia",
        "Free of bleach and dyes",
        "Ammonia, bleach and phosphate free",
        "Our ammonia-free spray",
        "Does not contain sodium hypochlorite",
    ]
    for text in neg:
        assert find_hazards(text, CLEANING_HAZARDS) == [], text
    pos = {
        "Corrosive. Causes burns.": "corrosive",
        "Contains ammonia. Do not mix with bleach.": "contains_ammonia",
        "No phosphates. Contains bleach (sodium hypochlorite).": "contains_bleach",
        "Flammable aerosol": "flammable",
    }
    for text, tag in pos.items():
        assert tag in find_hazards(text, CLEANING_HAZARDS), text


def test_safety_claim_tags_and_broken_chars():
    from voiceshop.data.ingest import CLEANING_ATTRIBUTES, find_tags
    assert "pet_safe" in find_tags("Hardwood cleaner safe around pets", CLEANING_ATTRIBUTES)
    assert "kid_safe" in find_tags("Kid-safe formula", CLEANING_ATTRIBUTES)
    assert ing._clean("Bona� Hardwood") == "Bona Hardwood"


def test_gzip_and_mislabeled_files(tmp_path):
    """Real downloads arrive gzipped, unzipped, or unzipped but still named .gz."""
    import gzip
    raw = META.read_bytes()
    gz = tmp_path / "meta.jsonl.gz"
    gz.write_bytes(gzip.compress(raw))
    plain_named_gz = tmp_path / "plain.jsonl.gz"
    plain_named_gz.write_bytes(raw)
    gz_named_plain = tmp_path / "gz.jsonl"
    gz_named_plain.write_bytes(gzip.compress(raw))
    for path in (gz, plain_named_gz, gz_named_plain):
        assert sum(1 for _ in ing.iter_jsonl(path)) == 4, path.name
