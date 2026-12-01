"""The MCP server through a real MCP client session (in memory): discovery, schemas,
both tools, error handling and the audit log."""
import json

import anyio
import httpx
import pandas as pd
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from voiceshop.mcp_server import server as srv
from voiceshop.mcp_server.toollog import ToolLog
from voiceshop.mcp_server.web import WebSearch
from voiceshop.rag.embed import HashEmbedder
from voiceshop.rag.index import build_index
from voiceshop.rag.search import HybridSearcher

from test_search import _p  # reuse the synthetic product builder


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    rows = [
        _p("amz2023-S1", "EcoShine stainless steel cleaner plant based", 11.49, 4.6, 2000,
           ["plant_based", "stainless_safe", "eco_friendly"], brand="EcoShine", cat="Metal Polishes"),
        _p("amz2023-S2", "Steel Pro stainless steel cleaner polish", 24.99, 4.8, 900, ["stainless_safe"], brand="Weiman"),
        _p("amz2023-G1", "Glass cleaner with ammonia", 4.99, 4.4, 5000, [], ["contains_ammonia"], brand="Windex"),
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "p.parquet", index=False)
    build_index(tmp_path / "p.parquet", None, tmp_path / "index", HashEmbedder(), log=lambda *_: None)
    monkeypatch.setattr(srv, "_searcher", HybridSearcher.load(tmp_path / "index", HashEmbedder()))

    shopping = {"shopping": [{"title": "EcoShine Stainless Cleaner", "source": "Amazon.com",
                              "link": "https://www.amazon.com/dp/X", "price": "$12.99", "position": 1}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=shopping)))
    monkeypatch.setattr(srv, "_web", WebSearch(api_key="secret-test-key", client=client, allowed=["amazon.com"]))
    log = ToolLog(tmp_path / "tool_calls.jsonl")
    monkeypatch.setattr(srv, "_log", log)
    return log


def call(coro_fn):
    async def main():
        async with create_connected_server_and_client_session(srv.mcp._mcp_server) as c:
            return await coro_fn(c)
    return anyio.run(main)


def test_discovery_names_and_schemas(setup):
    tools = call(lambda c: c.list_tools()).tools
    by = {t.name: t for t in tools}
    assert set(by) == {"rag.search", "web.search"}
    rag_in = by["rag.search"].inputSchema
    assert rag_in["required"] == ["query"] and {"filters", "k", "sort"} <= set(rag_in["properties"])
    assert by["rag.search"].outputSchema and by["web.search"].outputSchema
    schema_text = json.dumps(rag_in)
    assert "plant_based" in schema_text and "contains_bleach" in schema_text   # tag enums are discoverable


def test_rag_search_through_mcp(setup):
    r = call(lambda c: c.call_tool("rag.search", {
        "query": "stainless steel cleaner", "filters": {"max_price": 15, "attributes_any": ["plant_based"]}, "k": 3}))
    out = r.structuredContent
    assert not r.isError and out["error"] is None
    assert [x["doc_id"] for x in out["results"]] == ["amz2023-S1"]
    assert out["results"][0]["rating_source"] == "amazon" and out["index"]["model"] == "hash"


def test_invalid_args_rejected_by_schema(setup):
    r = call(lambda c: c.call_tool("rag.search", {"query": "x", "k": 50}))
    assert r.isError
    r = call(lambda c: c.call_tool("rag.search", {"query": "x", "filters": {"attributes_all": ["made_up_tag"]}}))
    assert r.isError


def test_web_search_through_mcp_and_log(setup):
    r = call(lambda c: c.call_tool("web.search", {"query": "EcoShine stainless cleaner", "num": 3}))
    out = r.structuredContent
    assert out["results"][0]["price"] == 12.99 and out["results"][0]["url"] == "https://www.amazon.com/dp/X"
    call(lambda c: c.call_tool("web.search", {"query": "EcoShine stainless cleaner", "num": 3}))   # cached
    recs = [json.loads(l) for l in setup.path.read_text().splitlines()]
    assert [x["tool"] for x in recs] == ["web.search", "web.search"]
    assert recs[0]["cache_hit"] is False and recs[1]["cache_hit"] is True
    assert recs[0]["sources"] == ["https://www.amazon.com/dp/X"] and "latency_ms" in recs[0]
    assert "secret-test-key" not in setup.path.read_text()   # API keys never reach the log


def test_tool_errors_return_to_agent_not_crash(setup, monkeypatch):
    monkeypatch.setattr(srv, "_web", WebSearch(api_key="", client=httpx.Client()))
    out = call(lambda c: c.call_tool("web.search", {"query": "x"})).structuredContent
    assert out["results"] == [] and "SERPER_API_KEY" in out["error"]
