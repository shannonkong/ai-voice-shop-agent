"""Live web search behind the `web.search` MCP tool.

Provider: Serper (Google results through Serper's official API; no page scraping).
    mode="shopping" -> https://google.serper.dev/shopping  (product listings with prices)
    mode="web"      -> https://google.serper.dev/search    (regular web results)

Every result is normalized to
    {title, url, snippet, price?, availability?, rating?, rating_count?, source, position}

Controls required by the brief:
* TTL cache (WEB_CACHE_TTL_SECONDS, default 180 s): repeat queries cost no credits.
* Rate limit (WEB_RATE_LIMIT_PER_MIN, default 20): a sliding one-minute window;
  over the limit returns an error with `retry_after_s` instead of calling the API.
* Domain allowlist (WEB_ALLOWED_DOMAINS): results from other sites are dropped
  and counted in `filtered_out`.
* Source URLs on every result, and the logging in toollog.py.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx
from cachetools import TTLCache

SERPER_URL = {"web": "https://google.serper.dev/search", "shopping": "https://google.serper.dev/shopping"}
DEFAULT_ALLOWED = "amazon.com,walmart.com,target.com,homedepot.com,lowes.com,costco.com,samsclub.com,bjs.com,kroger.com,meijer.com,hy-vee.com,cvs.com,walgreens.com,staples.com,webstaurantstore.com,abt.com"

_PRICE_RE = re.compile(r"\$\s?(\d{1,5}(?:,\d{3})*(?:\.\d{1,2})?)")
_AVAIL = [
    (re.compile(r"out of stock|currently unavailable|sold out|unavailable", re.I), "out_of_stock"),
    (re.compile(r"in stock|available now|ships (today|tomorrow)|free delivery|delivery by", re.I), "in_stock"),
]


class WebSearchError(Exception):
    def __init__(self, message: str, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class RateLimiter:
    """At most `per_minute` calls in any 60-second window."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            now = self.clock()
            while self.calls and now - self.calls[0] >= 60:
                self.calls.popleft()
            if len(self.calls) >= self.per_minute:
                wait = 60 - (now - self.calls[0])
                raise WebSearchError(f"rate limit of {self.per_minute}/min reached", retry_after_s=round(wait, 1))
            self.calls.append(now)


def parse_price(text) -> float | None:
    if isinstance(text, (int, float)):
        return float(text)
    m = _PRICE_RE.search(str(text or ""))
    return float(m.group(1).replace(",", "")) if m else None


def parse_availability(*texts) -> str | None:
    blob = " ".join(str(t) for t in texts if t)
    for pat, label in _AVAIL:
        if pat.search(blob):
            return label
    return None


def _domain_key(d: str) -> str:
    """'homedepot.com' -> 'homedepot'; 'The Home Depot' -> 'homedepot'."""
    d = d.lower().strip()
    d = re.sub(r"^(www\.)", "", d)
    d = d.split("/")[0]
    d = re.sub(r"\.(com|net|org|co|us)$", "", d)
    return re.sub(r"^the|[^a-z0-9]", "", d)


def allowed_result(url: str, source: str, allowed: list[str]) -> bool:
    if not allowed:
        return True
    host = (urlparse(url).hostname or "").lower()
    keys = {_domain_key(a) for a in allowed}
    if any(host == a or host.endswith("." + a) for a in allowed):
        return True
    # Shopping links often go through google.com; judge those by the seller name, which
    # may carry a suffix ("Walmart - Seller", "Amazon.com - Seller", "Target.com").
    seller = _domain_key(source) if source else ""
    return bool(seller) and any(seller.startswith(k) for k in keys)


def normalize(mode: str, payload: dict) -> list[dict]:
    items = payload.get("shopping" if mode == "shopping" else "organic") or []
    out = []
    for i, r in enumerate(items, 1):
        url = r.get("link") or r.get("url") or ""
        source = r.get("source") or (urlparse(url).hostname or "")
        snippet = r.get("snippet") or r.get("delivery") or ""
        price_text = r.get("price") or (r.get("attributes") or {}).get("Price") or r.get("priceRange")
        price = parse_price(price_text) if price_text else parse_price(snippet)
        out.append({
            "title": r.get("title") or "",
            "url": url,
            "snippet": snippet,
            "price": price,
            "price_text": str(price_text) if price_text else None,
            "availability": parse_availability(r.get("delivery"), snippet, r.get("title")),
            "rating": float(r["rating"]) if isinstance(r.get("rating"), (int, float)) else None,
            "rating_count": int(r["ratingCount"]) if isinstance(r.get("ratingCount"), (int, float)) else None,
            "source": source,
            "position": r.get("position", i),
        })
    return out


class WebSearch:
    def __init__(self, api_key: str | None = None, ttl: int | None = None, per_minute: int | None = None,
                 allowed: list[str] | None = None, client: httpx.Client | None = None, clock=time.monotonic):
        self.provider = os.getenv("WEB_SEARCH_PROVIDER", "serper").lower()
        if self.provider != "serper":
            raise ValueError(f"WEB_SEARCH_PROVIDER={self.provider!r} is not implemented; use 'serper'.")
        self.api_key = api_key if api_key is not None else os.getenv("SERPER_API_KEY", "")
        ttl = ttl if ttl is not None else int(os.getenv("WEB_CACHE_TTL_SECONDS", "180"))
        self.cache: TTLCache = TTLCache(maxsize=256, ttl=ttl, timer=clock)
        self.limiter = RateLimiter(per_minute if per_minute is not None
                                   else int(os.getenv("WEB_RATE_LIMIT_PER_MIN", "20")), clock)
        raw = allowed if allowed is not None else os.getenv("WEB_ALLOWED_DOMAINS", DEFAULT_ALLOWED).split(",")
        self.allowed = [a.strip().lower() for a in raw if a.strip()]
        self.client = client or httpx.Client(timeout=15)
        self.lock = threading.Lock()

    def search(self, query: str, mode: str = "shopping", num: int = 5, restrict_domains: bool = True) -> dict:
        """Returns {results, filtered_out, cached, fetched_at}; raises WebSearchError."""
        query = " ".join(query.split())[:300]
        if not query:
            raise WebSearchError("empty query")
        if mode not in SERPER_URL:
            raise WebSearchError("mode must be 'shopping' or 'web'")
        key = (mode, query.lower(), num, restrict_domains)
        with self.lock:
            hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}

        if not self.api_key:
            raise WebSearchError("SERPER_API_KEY is not set in .env")
        self.limiter.acquire()   # cache hits above never count against the limit
        try:
            resp = self.client.post(
                SERPER_URL[mode],
                headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                json={"q": query, "gl": "us", "hl": "en", "num": max(num, 10) if restrict_domains else num},
            )
        except httpx.HTTPError as e:
            raise WebSearchError(f"network error: {type(e).__name__}: {e}") from e
        if resp.status_code in (401, 403):
            raise WebSearchError("Serper rejected the API key (check SERPER_API_KEY)")
        if resp.status_code == 429:
            raise WebSearchError("Serper rate limit or out of credits", retry_after_s=60)
        if resp.status_code >= 400:
            raise WebSearchError(f"Serper HTTP {resp.status_code}: {resp.text[:200]}")

        results = normalize(mode, resp.json())
        kept = [r for r in results if not restrict_domains or allowed_result(r["url"], r["source"], self.allowed)]
        out = {
            "results": kept[:num],
            "filtered_out": len(results) - len(kept),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cached": False,
        }
        with self.lock:
            self.cache[key] = {k: v for k, v in out.items() if k != "cached"}
        return out
