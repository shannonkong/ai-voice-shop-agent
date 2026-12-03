"""MCP server "voice-shop" exposing two tools:

    rag.search   private catalog: hybrid search over Amazon Reviews 2023 (household cleaning)
    web.search   live web: Serper shopping/web results, cached, rate-limited, allowlisted

Tool names, descriptions and JSON schemas (input AND output) are generated from
the typed signatures below and served through standard MCP tool discovery
(`tools/list`). Every call is logged to logs/tool_calls.jsonl.

Run:
    python scripts/run_mcp.py                       # stdio (what the agent uses); loads the index first (~20 s)
    python scripts/run_mcp.py --transport http      # streamable HTTP on MCP_HTTP_PORT
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Literal

import anyio
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from ..data.ingest import CLEANING_ATTRIBUTES, CLEANING_HAZARDS
from .toollog import ToolLog
from .web import WebSearch, WebSearchError

Attribute = Literal[tuple(CLEANING_ATTRIBUTES)]   # type: ignore[valid-type]
Hazard = Literal[tuple(CLEANING_HAZARDS)]         # type: ignore[valid-type]


# ---------------------------------------------------------------- schemas

class RagFilters(BaseModel):
    """Metadata filters applied BEFORE ranking. Omit a field to leave it open."""
    max_price: float | None = Field(None, ge=0, description="Maximum catalog price in USD.")
    min_price: float | None = Field(None, ge=0, description="Minimum catalog price in USD.")
    include_unpriced: bool = Field(False, description="With a price filter, also return products whose price is unknown (about half the catalog). Check those with web.search.")
    min_rating: float | None = Field(None, ge=1, le=5, description="Minimum average star rating.")
    min_rating_count: int | None = Field(None, ge=0, description="Minimum number of ratings.")
    brands: list[str] = Field(default_factory=list, description="Brand names; case-insensitive partial match.")
    categories: list[str] = Field(default_factory=list, description="Category words matched against the category path, e.g. 'glass', 'floor', 'metal polishes'.")
    attributes_all: list[Attribute] = Field(default_factory=list, description="Product must have ALL of these tags (seller claims mined from the listing).")
    attributes_any: list[Attribute] = Field(default_factory=list, description="Product must have AT LEAST ONE of these tags.")
    exclude_hazards: list[Hazard] = Field(default_factory=list, description="Drop products whose listing mentions these hazards.")
    scent: str | None = Field(None, description="'scented' for any listed scent, or a scent word like 'lemon' or 'lavender'. For unscented products use attributes_all ['fragrance_free'] instead.")
    exclude_doc_ids: list[str] = Field(default_factory=list, description="doc_ids to leave out (e.g. already shown).")


class ReviewSnippet(BaseModel):
    review_id: str
    stars: float | None
    snippet: str


class RagResult(BaseModel):
    doc_id: str = Field(description="Citation key for this product (amz2023-<ASIN>).")
    sku: str = Field(description="Amazon parent ASIN.")
    title: str
    brand: str | None
    price: float | None = Field(description="Catalog price when the dataset was collected; null if unknown.")
    price_known: bool
    price_flag: str | None = Field(description="'outlier' if the listed price was implausible and removed.")
    size_oz: float | None
    price_per_oz: float | None
    rating: float | None
    rating_count: int | None
    rating_source: str | None = Field(description="'amazon' (product page average) or 'review_mean' (mean of review stars).")
    weighted_rating: float | None = Field(description="Rating adjusted for number of ratings; used by sort='rating'.")
    ingredients: str | None
    ingredients_source: str | None = Field(description="'details' (listed by seller) or 'mined' (phrases from text).")
    scent: str | None
    attributes: list[str]
    hazards: list[str]
    category: str | None
    category_path: str | None
    url: str | None
    review_snippets: list[ReviewSnippet]
    scores: dict


class RagSearchOutput(BaseModel):
    query: str
    sort: str
    matched: int = Field(description="Products that passed the filters before ranking.")
    dropped_low_relevance: int = 0
    results: list[RagResult]
    index: dict = Field(default_factory=dict, description="Embedding model, build time and size of the index searched.")
    error: str | None = None


class WebResult(BaseModel):
    title: str
    url: str = Field(description="Source URL; cite it.")
    snippet: str
    price: float | None = None
    price_text: str | None = None
    availability: str | None = Field(None, description="'in_stock' / 'out_of_stock' inferred from listing text, or null if unknown.")
    rating: float | None = None
    rating_count: int | None = None
    source: str = Field(description="Seller or site name.")
    position: int


class WebSearchOutput(BaseModel):
    query: str
    mode: str
    provider: str = "serper"
    cached: bool = False
    fetched_at: str | None = Field(None, description="When the live data was fetched (UTC). Quote it with live prices.")
    filtered_out: int = Field(0, description="Results dropped because their site is not on the allowlist.")
    results: list[WebResult] = Field(default_factory=list)
    error: str | None = None
    retry_after_s: float | None = None


# ---------------------------------------------------------------- state

_searcher = None
_searcher_lock = threading.Lock()
_web: WebSearch | None = None
_log = ToolLog()


def _index_dir() -> Path:
    return Path(os.getenv("INDEX_DIR", "data/index"))


def get_searcher():
    """Load the index once (model + BM25 take ~15 s); later calls reuse it."""
    global _searcher
    with _searcher_lock:
        if _searcher is None:
            print(f"[voice-shop] loading index from {_index_dir()} (embedding model + keyword index, "
                  "~15-30 s) …", file=sys.stderr, flush=True)
            from ..rag.search import HybridSearcher
            t0 = time.perf_counter()
            _searcher = HybridSearcher.load(_index_dir())
            print(f"[voice-shop] index loaded in {time.perf_counter() - t0:.1f}s "
                  f"({_searcher.n:,} products)", file=sys.stderr, flush=True)
        return _searcher


def get_web() -> WebSearch:
    global _web
    if _web is None:
        _web = WebSearch()
    return _web


# ---------------------------------------------------------------- server

mcp = FastMCP(
    "voice-shop",
    log_level=os.getenv("MCP_LOG_LEVEL", "WARNING"),   # per-request INFO lines go to stderr; keep it quiet
    instructions=(
        "Product discovery tools for household cleaning products. Prefer rag.search for product "
        "facts (private catalog; cite doc_id). Use web.search for current price or availability, "
        "or when the user says current, latest, available now, or in stock; cite its URLs and fetched_at."
    ),
)


@mcp.tool(
    name="rag.search",
    description=(
        "Search the private household-cleaning catalog (Amazon Reviews 2023, ~21K products) with "
        "hybrid vector + keyword retrieval and metadata filters. Returns ranked products with doc_id "
        "citations, rating source, tags, hazards and review snippets (each with review_id)."
    ),
)
async def rag_search(
    query: str = Field(description="What the user wants, in plain words (e.g. 'streak-free stainless steel cleaner')."),
    filters: RagFilters | None = Field(None, description="Optional metadata filters."),
    k: int = Field(5, ge=1, le=10, description="Number of results."),
    sort: Literal["relevance", "rating", "price", "price_per_oz"] = Field(
        "relevance", description="Order among relevant products. Unknown prices sort last."),
) -> RagSearchOutput:
    t0 = time.perf_counter()
    f = (filters or RagFilters()).model_dump()
    try:
        # Blocking work runs in a worker thread so the server's event loop stays responsive.
        s = await anyio.to_thread.run_sync(get_searcher)
        res = await anyio.to_thread.run_sync(lambda: s.search(query, f, k=k, sort=sort))
        out = RagSearchOutput(
            query=query, sort=sort, matched=res["matched"],
            dropped_low_relevance=res.get("dropped_low_relevance", 0),
            results=[RagResult(**{k2: r.get(k2) for k2 in RagResult.model_fields}) for r in res["results"]],
            index={k2: s.manifest.get(k2) for k2 in ("model", "built_at", "count")},
        )
        _log.write("rag.search", {"query": query, "filters": f, "k": k, "sort": sort}, started=t0,
                   n_results=len(out.results), sources=[r.doc_id for r in out.results],
                   extra={"matched": out.matched})
        return out
    except Exception as e:  # noqa: BLE001  (tool errors go back to the agent, not crash the server)
        msg = f"{type(e).__name__}: {e}"
        _log.write("rag.search", {"query": query, "filters": f, "k": k, "sort": sort}, started=t0, error=msg)
        return RagSearchOutput(query=query, sort=sort, matched=0, results=[], error=msg)


@mcp.tool(
    name="web.search",
    description=(
        "Live web search through the Serper API. mode='shopping' returns current product listings "
        "with prices; mode='web' returns regular web results. Results are limited to allowlisted "
        "retail sites, cached for a few minutes, and rate-limited. Every result has a source URL."
    ),
)
async def web_search(
    query: str = Field(description="Search words; include brand and product name to match a catalog item."),
    mode: Literal["shopping", "web"] = Field("shopping", description="'shopping' for prices, 'web' for general info."),
    num: int = Field(5, ge=1, le=10, description="Number of results."),
    restrict_domains: bool = Field(True, description="Keep only allowlisted retail sites (WEB_ALLOWED_DOMAINS)."),
) -> WebSearchOutput:
    t0 = time.perf_counter()
    args = {"query": query, "mode": mode, "num": num, "restrict_domains": restrict_domains}
    try:
        res = await anyio.to_thread.run_sync(
            lambda: get_web().search(query, mode=mode, num=num, restrict_domains=restrict_domains))
        out = WebSearchOutput(query=query, mode=mode, cached=res["cached"], fetched_at=res["fetched_at"],
                              filtered_out=res["filtered_out"], results=[WebResult(**r) for r in res["results"]])
        _log.write("web.search", args, started=t0, n_results=len(out.results), cache_hit=out.cached,
                   sources=[r.url for r in out.results], extra={"filtered_out": out.filtered_out})
        return out
    except WebSearchError as e:
        _log.write("web.search", args, started=t0, error=str(e))
        return WebSearchOutput(query=query, mode=mode, error=str(e), retry_after_s=e.retry_after_s)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        _log.write("web.search", args, started=t0, error=msg)
        return WebSearchOutput(query=query, mode=mode, error=msg)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="voice-shop MCP server")
    ap.add_argument("--transport", choices=["stdio", "http"], default=os.getenv("MCP_TRANSPORT", "stdio"))
    ap.add_argument("--port", type=int, default=int(os.getenv("MCP_HTTP_PORT", "8765")))
    ap.add_argument("--lazy", action="store_true", help="Load the index on the first rag.search instead of at startup.")
    a = ap.parse_args(argv)

    # Load the index BEFORE serving, on the main thread: no request ever waits on a
    # half-loaded index, and no heavy imports (torch, faiss) run on a side thread.
    # A client simply waits ~20 s for the server to finish starting.
    if not a.lazy:
        try:
            get_searcher()
        except Exception as e:  # noqa: BLE001  (web.search still works; rag.search will report the error)
            print(f"[voice-shop] index not loaded at startup: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    print(f"[voice-shop] ready ({a.transport})", file=sys.stderr, flush=True)
    if a.transport == "http":
        mcp.settings.port = a.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
