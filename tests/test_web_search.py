"""web.search internals with a fake Serper (httpx.MockTransport): no network, no credits."""
import httpx
import pytest

from voiceshop.mcp_server.web import WebSearch, WebSearchError, allowed_result, normalize, parse_price

SHOPPING = {"shopping": [
    {"title": "Bayes Stainless Steel Cleaner 16 oz", "source": "Amazon.com", "link": "https://www.google.com/shopping/product/1",
     "price": "$11.98", "delivery": "Free delivery by Fri", "rating": 4.5, "ratingCount": 795, "position": 1},
    {"title": "Bayes Stainless Steel Cleaner", "source": "Walmart", "link": "https://www.walmart.com/ip/123",
     "price": "$9.47", "delivery": "Out of stock", "position": 2},
    {"title": "Bayes Cleaner (sketchy reseller)", "source": "CheapStuffNow", "link": "https://cheapstuff.example/x",
     "price": "$4.00", "position": 3},
]}
WEB = {"organic": [
    {"title": "Bayes Stainless Steel Cleaner - Amazon", "link": "https://www.amazon.com/dp/B09V6N9JLJ",
     "snippet": "In Stock. $11.98. Plant-based...", "position": 1},
    {"title": "Review blog", "link": "https://someblog.example/bayes", "snippet": "Great cleaner", "position": 2},
]}


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(payloads=None, status=200, **kw):
    calls = []

    def handler(req: httpx.Request):
        calls.append(req)
        if status != 200:
            return httpx.Response(status, text="nope")
        return httpx.Response(200, json=(payloads or {}).get(req.url.path.strip("/"), {}))

    clock = kw.pop("clock", FakeClock())
    ws = WebSearch(api_key="test-key", client=httpx.Client(transport=httpx.MockTransport(handler)), clock=clock,
                   allowed=["amazon.com", "walmart.com", "target.com", "homedepot.com"], **kw)
    return ws, calls, clock


def test_parse_price():
    assert parse_price("$1,299.99") == 1299.99 and parse_price("from $9") == 9.0
    assert parse_price("call for price") is None and parse_price(12.5) == 12.5


def test_normalize_shopping_fields():
    r = normalize("shopping", SHOPPING)[0]
    assert (r["price"], r["rating"], r["rating_count"], r["source"]) == (11.98, 4.5, 795, "Amazon.com")
    assert r["availability"] == "in_stock" and r["url"].startswith("https://")
    assert normalize("shopping", SHOPPING)[1]["availability"] == "out_of_stock"


def test_allowlist_uses_host_or_seller_name():
    allowed = ["amazon.com", "homedepot.com"]
    assert allowed_result("https://www.amazon.com/dp/X", "", allowed)
    assert allowed_result("https://www.google.com/shopping/1", "The Home Depot", allowed)
    assert not allowed_result("https://cheapstuff.example/x", "CheapStuffNow", allowed)
    # Google Shopping seller names often carry a suffix
    assert allowed_result("https://www.google.com/shopping/2", "Amazon.com - Seller", allowed)
    assert allowed_result("https://www.google.com/shopping/3", "Home Depot", allowed)
    assert not allowed_result("https://www.google.com/shopping/4", "eBay - amazon_deals", allowed)


def test_shopping_search_filters_and_caches():
    ws, calls, _ = make({"shopping": SHOPPING})
    out = ws.search("Bayes stainless steel cleaner", mode="shopping", num=5)
    assert [r["source"] for r in out["results"]] == ["Amazon.com", "Walmart"]
    assert out["filtered_out"] == 1 and out["cached"] is False and out["fetched_at"]
    assert calls[0].headers["X-API-KEY"] == "test-key"

    again = ws.search("  bayes   STAINLESS steel cleaner ", mode="shopping", num=5)   # same query, normalized
    assert again["cached"] is True and len(calls) == 1


def test_web_mode_and_no_restriction():
    ws, _, _ = make({"search": WEB})
    assert len(ws.search("bayes cleaner", mode="web")["results"]) == 1
    assert len(ws.search("bayes cleaner", mode="web", restrict_domains=False)["results"]) == 2


def test_cache_expires_after_ttl():
    ws, calls, clock = make({"shopping": SHOPPING}, ttl=180)
    ws.search("x")
    clock.t += 181
    assert ws.search("x")["cached"] is False and len(calls) == 2


def test_rate_limit_then_recovers():
    ws, calls, clock = make({"shopping": SHOPPING}, per_minute=2)
    ws.search("a"), ws.search("b")
    with pytest.raises(WebSearchError) as e:
        ws.search("c")
    assert e.value.retry_after_s and len(calls) == 2
    assert ws.search("a")["cached"] is True          # cache hits don't count against the limit
    clock.t += 61
    ws.search("c")
    assert len(calls) == 3


def test_errors_are_clear():
    ws, _, _ = make(status=401)
    with pytest.raises(WebSearchError, match="API key"):
        ws.search("x")
    ws, _, _ = make(status=429)
    with pytest.raises(WebSearchError, match="credits"):
        ws.search("x")
    nokey = WebSearch(api_key="", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    with pytest.raises(WebSearchError, match="SERPER_API_KEY"):
        nokey.search("x")


def test_default_allowlist_matches_real_seller_names():
    """Seller names seen in a real Serper shopping response (Dec 2026)."""
    from voiceshop.mcp_server.web import DEFAULT_ALLOWED
    allowed = DEFAULT_ALLOWED.split(",")
    g = "https://www.google.com/shopping/x"
    for seller in ["Walmart - Tier Ten", "Lowe's", "Abt Electronics & Appliances", "WebstaurantStore.com",
                   "Hy-Vee", "Target", "Costco", "Sam's Club", "CVS Pharmacy", "The Home Depot"]:
        assert allowed_result(g, seller, allowed), seller
    for seller in ["eBay - bux1443", "Culinary Depot", "Bortek Shop", "koalaeco.com", "Sears - Mac Marvel's"]:
        assert not allowed_result(g, seller, allowed), seller
