"""End-to-end check of the MCP server through a real MCP client over stdio.

    python scripts/mcp_smoke.py                    # discovery + one rag.search + one web.search
    python scripts/mcp_smoke.py --no-web           # skip web.search (saves a Serper credit)
    python scripts/mcp_smoke.py --export-schemas   # also write docs/mcp_tools.json

Starts scripts/run_mcp.py as a subprocess, lists its tools (MCP discovery),
prints each tool's input schema, then calls the tools and prints a summary.
"""
import argparse
import asyncio
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = timedelta(seconds=180)   # fail with an error instead of waiting forever


async def run(a) -> None:
    # Pass the full environment: by default the MCP client forwards only a short list of
    # variables (12 on Windows), which drops conda's settings for the server process.
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "scripts" / "run_mcp.py")],
                                   cwd=str(ROOT), env=dict(os.environ))
    print("Starting the server (it loads the search index first, ~20 s) …", flush=True)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        init = await asyncio.wait_for(s.initialize(), timeout=TIMEOUT.total_seconds())
        print(f"Connected to {init.serverInfo.name} (protocol {init.protocolVersion})")
        tools = (await s.list_tools()).tools
        print(f"\nDiscovered {len(tools)} tools:")
        for t in tools:
            print(f"  - {t.name}: inputs {list(t.inputSchema.get('properties', {}))}"
                  f"; output schema {'yes' if t.outputSchema else 'no'}")
        if a.export_schemas:
            out = ROOT / "docs" / "mcp_tools.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps([t.model_dump(exclude_none=True) for t in tools], indent=2))
            print(f"\nWrote schemas to {out}")

        print("\nrag.search('eco-friendly stainless steel cleaner', max_price=15, eco tags) …")
        t0 = time.perf_counter()
        r = await s.call_tool("rag.search", read_timeout_seconds=TIMEOUT, arguments={
            "query": "eco-friendly stainless steel cleaner",
            "filters": {"max_price": 15, "attributes_any": ["eco_friendly", "plant_based", "biodegradable"]},
            "k": 3})
        print(f"  answered in {time.perf_counter() - t0:.1f}s")
        rag = r.structuredContent or json.loads(r.content[0].text)
        if rag.get("error"):
            print("  ERROR:", rag["error"])
        for x in rag.get("results", []):
            print(f"  {x['doc_id']}  ${x['price']}  {x['rating']}★  {x['title'][:70]}")

        if not a.no_web and rag.get("results"):
            top = rag["results"][0]
            brand, title = top["brand"] or "", top["title"][:60]
            q = title if title.lower().startswith(brand.lower()) else f"{brand} {title}".strip()
            print(f"\nweb.search('{q}', mode=shopping) …")
            w = await s.call_tool("web.search", {"query": q, "mode": "shopping", "num": 3}, read_timeout_seconds=TIMEOUT)
            web = w.structuredContent or json.loads(w.content[0].text)
            if web.get("error"):
                print("  ERROR:", web["error"])
            print(f"  cached={web.get('cached')} filtered_out={web.get('filtered_out')} fetched_at={web.get('fetched_at')}")
            for x in web.get("results", []):
                print(f"  {x['source']:<15} {x['price_text'] or '-':>9}  {x['availability'] or '?':<12} {x['url'][:70]}")
        print("\nEvery call above was logged to logs/tool_calls.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--export-schemas", action="store_true")
    asyncio.run(run(ap.parse_args()))
