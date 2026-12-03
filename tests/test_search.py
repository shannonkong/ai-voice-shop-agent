"""Index + hybrid search tests on a small synthetic catalog.

Uses the test-only "hash" embedder (word overlap), so these tests check the
plumbing (filters, fusion, sorting, citations), not semantic quality.
"""
import numpy as np
import pandas as pd
import pytest

from voiceshop.rag.embed import HashEmbedder
from voiceshop.rag.index import build_index
from voiceshop.rag.search import Filters, HybridSearcher, tokenize


def _p(doc, title, price, rating, n, attrs=(), haz=(), brand="Acme", cat="All-Purpose Cleaners", scent=""):
    return {
        "doc_id": doc, "sku": doc[-4:], "title": title, "brand": brand, "brand_source": "details",
        "category": cat, "category_path": ["Health & Household", "Household Cleaning", cat],
        "price": price, "price_flag": "", "size_oz": 16.0,
        "price_per_oz": (price / 16 if price == price and price is not None else None),
        "rating": rating, "rating_count": n, "rating_source": "amazon",
        "ingredients": "", "ingredients_source": "", "scent": scent,
        "attributes": list(attrs), "hazards": list(haz), "features": [],
        "url": f"https://www.amazon.com/dp/{doc}", "image_url": None,
        "embed_text": f"{title}. Category: {cat}. Attributes: {' '.join(attrs)}",
    }


@pytest.fixture(scope="module")
def searcher(tmp_path_factory):
    d = tmp_path_factory.mktemp("idx")
    rows = [
        _p("amz2023-S1", "EcoShine stainless steel cleaner spray plant based", 11.49, 4.6, 2000,
           ["plant_based", "stainless_safe", "eco_friendly"], brand="EcoShine", cat="Metal Polishes", scent="Lemon"),
        _p("amz2023-S2", "Steel Pro stainless steel cleaner polish", 24.99, 4.8, 900,
           ["stainless_safe"], brand="Weiman", cat="Metal Polishes"),
        _p("amz2023-S3", "Budget stainless steel cleaner wipes", 6.99, 5.0, 3,
           ["stainless_safe"], brand="Generic Co", cat="Metal Polishes"),
        _p("amz2023-S4", "Stainless steel cleaner unknown price", np.nan, 4.5, 400,
           ["stainless_safe", "plant_based"], cat="Metal Polishes"),
        _p("amz2023-G1", "Streak free glass cleaner with ammonia", 4.99, 4.4, 5000,
           [], ["contains_ammonia"], brand="Windex", cat="Glass Cleaners"),
        _p("amz2023-G2", "Ammonia free glass cleaner vinegar", 7.49, 4.5, 1200,
           ["ammonia_free"], brand="Method", cat="Glass Cleaners"),
        _p("amz2023-B1", "Bathroom bleach cleaner spray", 3.99, 4.7, 8000,
           ["disinfectant"], ["contains_bleach"], brand="Clorox", cat="Bathroom Cleaners"),
    ]
    prod = d / "products.parquet"
    pd.DataFrame(rows).to_parquet(prod, index=False)
    rev = d / "reviews.parquet"
    pd.DataFrame([
        {"review_id": "rev-1", "product_id": "S1", "doc_id": "amz2023-S1", "stars": 5.0, "title": "",
         "snippet": "No streaks on my fridge.", "helpful_vote": 30, "verified_purchase": True, "timestamp": 1},
        {"review_id": "rev-2", "product_id": "S1", "doc_id": "amz2023-S1", "stars": 4.0, "title": "",
         "snippet": "Smells like lemon.", "helpful_vote": 2, "verified_purchase": True, "timestamp": 2},
        {"review_id": "rev-3", "product_id": "S1", "doc_id": "amz2023-S1", "stars": 3.0, "title": "",
         "snippet": "Fine.", "helpful_vote": 0, "verified_purchase": True, "timestamp": 3},
    ]).to_parquet(rev, index=False)
    m = build_index(prod, rev, d / "index", HashEmbedder(), log=lambda *_: None)
    assert m["count"] == 7 and m["model"] == "hash"
    return HybridSearcher.load(d / "index", HashEmbedder())


def ids(res):
    return [r["doc_id"] for r in res["results"]]


def test_tokenize_drops_filler():
    assert tokenize("I need a stainless-steel cleaner under 15 dollars") == ["stainless", "steel", "cleaner", "15"]


def test_relevance_and_citations(searcher):
    res = searcher.search("stainless steel cleaner", k=4)
    assert set(ids(res)) == {"amz2023-S1", "amz2023-S2", "amz2023-S3", "amz2023-S4"}
    top = next(r for r in res["results"] if r["doc_id"] == "amz2023-S1")
    assert [s["review_id"] for s in top["review_snippets"]] == ["rev-1", "rev-2"]   # 2 most helpful
    assert top["url"].endswith("amz2023-S1") and top["scores"]["rrf"] > 0


def test_budget_filter_excludes_unknown_price_by_default(searcher):
    res = searcher.search("stainless steel cleaner", {"max_price": 15})
    assert set(ids(res)) == {"amz2023-S1", "amz2023-S3"}
    res = searcher.search("stainless steel cleaner", {"max_price": 15, "include_unpriced": True})
    assert "amz2023-S4" in ids(res)
    assert next(r for r in res["results"] if r["doc_id"] == "amz2023-S4")["price_known"] is False


def test_attribute_brand_category_filters(searcher):
    assert ids(searcher.search("cleaner", {"attributes_all": ["plant_based", "stainless_safe"]})) \
        in (["amz2023-S1", "amz2023-S4"], ["amz2023-S4", "amz2023-S1"])
    assert ids(searcher.search("cleaner", {"brands": ["windex"]})) == ["amz2023-G1"]
    assert set(ids(searcher.search("cleaner", {"categories": ["glass"]}))) == {"amz2023-G1", "amz2023-G2"}
    assert ids(searcher.search("cleaner", Filters(scent="lemon"))) == ["amz2023-S1"]


def test_hazard_exclusion(searcher):
    res = searcher.search("glass cleaner", {"exclude_hazards": ["contains_ammonia"]})
    assert "amz2023-G1" not in ids(res) and "amz2023-G2" in ids(res)


def test_weighted_rating_beats_tiny_sample(searcher):
    """S3 has 5.0 from 3 ratings; S2 has 4.8 from 900 and must rank above it."""
    res = searcher.search("stainless steel cleaner", sort="rating", k=4)
    order = ids(res)
    assert order.index("amz2023-S2") < order.index("amz2023-S3")


def test_price_sort_puts_unknown_last(searcher):
    order = ids(searcher.search("stainless steel cleaner", sort="price", k=4))
    assert order[0] == "amz2023-S3" and order[-1] == "amz2023-S4"


def test_no_matches(searcher):
    res = searcher.search("cleaner", {"max_price": 1})
    assert res["matched"] == 0 and res["results"] == []


def test_results_are_json_safe(searcher):
    import json
    json.dumps(searcher.search("stainless steel cleaner", {"include_unpriced": True, "max_price": 30}))


def test_model_mismatch_is_caught(searcher, tmp_path):
    class Other(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.name = "some-other-model"
    # Rebuild a tiny index, then load it with a different embedder name.
    searcher.docs.head(2).assign(rating=4.0).to_parquet(tmp_path / "p.parquet", index=False)
    build_index(tmp_path / "p.parquet", None, tmp_path / "i", HashEmbedder(), log=lambda *_: None)
    with pytest.raises(ValueError, match="Rebuild the index"):
        HybridSearcher.load(tmp_path / "i", Other())


def test_relevance_gate_blocks_off_topic_cheap_items(searcher):
    """The $3.99 bathroom bleach spray shares only 'cleaner' with the query; it must not win on price."""
    res = searcher.search("stainless steel cleaner", sort="price", k=5)
    assert "amz2023-B1" not in ids(res)
    assert res["dropped_low_relevance"] >= 1
    assert all(r["scores"]["relevance"] >= 0.5 for r in res["results"])


def test_scented_filter_never_returns_unscented(tmp_path):
    rows = [_p("amz2023-A", "Floor cleaner lemon", 9.0, 4.5, 100, scent="Lemon"),
            _p("amz2023-B", "Floor cleaner unscented", 9.0, 4.5, 100, ["fragrance_free"], scent="Unscented"),
            _p("amz2023-C", "Floor cleaner plain", 9.0, 4.5, 100, scent=""),
            _p("amz2023-D", "Floor cleaner lavender", 9.0, 4.5, 100, scent="Lavender & Rose")]
    pd.DataFrame(rows).to_parquet(tmp_path / "p.parquet", index=False)
    build_index(tmp_path / "p.parquet", None, tmp_path / "i", HashEmbedder(), log=lambda *_: None)
    s = HybridSearcher.load(tmp_path / "i", HashEmbedder())
    got = lambda scent: {r["doc_id"] for r in s.search("floor cleaner", {"scent": scent}, k=5, min_relevance=0)["results"]}
    assert got("scented") == {"amz2023-A", "amz2023-D"}
    assert got("lavender") == {"amz2023-D"}
