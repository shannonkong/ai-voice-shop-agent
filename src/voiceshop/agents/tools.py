"""MCP tool client used by the agent: one persistent MCP session, called synchronously.

The agent reaches both tools only through MCP (discovery + call_tool), exactly
like any MCP client:
* mode="stdio"  starts scripts/run_mcp.py as a subprocess (real runs, UI, eval).
* mode="memory" connects to a FastMCP server object in-process (tests).

The session lives on a background event loop, so LangGraph nodes (and later the
Streamlit UI) can call `client.call("rag.search", {...})` like a normal function.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class ToolError(RuntimeError):
    pass


class MCPToolClient:
    def __init__(self, mode: str = "stdio", server=None, timeout_s: float = 180):
        self.mode, self.server, self.timeout = mode, server, timeout_s
        self.session = None
        self.tools: list = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

    # ---- lifecycle -------------------------------------------------------

    async def _lifecycle(self) -> None:
        self._stop = asyncio.Event()
        try:
            if self.mode == "memory":
                from mcp.shared.memory import create_connected_server_and_client_session
                async with create_connected_server_and_client_session(self.server._mcp_server) as s:
                    await self._serve(s)
            else:
                from mcp import ClientSession, StdioServerParameters
                from mcp.client.stdio import stdio_client
                # Full environment: the MCP default forwards only a few variables (12 on
                # Windows), which drops conda's settings for the server process.
                params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "scripts" / "run_mcp.py")],
                                               cwd=str(ROOT), env=dict(os.environ))
                async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
                    await s.initialize()
                    await self._serve(s)
        except BaseException as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    async def _serve(self, session) -> None:
        self.session = session
        self.tools = (await session.list_tools()).tools
        self._ready.set()
        await self._stop.wait()

    def start(self) -> "MCPToolClient":
        def run():
            self._loop = asyncio.new_event_loop()
            self._loop.run_until_complete(self._lifecycle())
        self._thread = threading.Thread(target=run, daemon=True, name="mcp-client")
        self._thread.start()
        if not self._ready.wait(self.timeout):
            raise ToolError(f"MCP server did not start within {self.timeout:.0f}s")
        if self._error:
            raise ToolError(f"MCP server failed to start: {self._error}") from self._error
        return self

    def close(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---- calls ---------------------------------------------------------

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def llm_tool_specs(self) -> list[dict]:
        """Discovered tools as LLM function definitions (names made API-safe: rag.search -> rag_search)."""
        return [{"type": "function", "function": {
            "name": t.name.replace(".", "_"), "description": t.description or "",
            "parameters": simplify_schema(t.inputSchema)}} for t in self.tools]

    def call(self, name: str, args: dict) -> dict:
        if self.session is None:
            raise ToolError("MCP client not started")
        fut = asyncio.run_coroutine_threadsafe(
            self.session.call_tool(name, args, read_timeout_seconds=timedelta(seconds=self.timeout)), self._loop)
        res = fut.result(self.timeout + 5)
        if res.isError:
            text = " ".join(getattr(c, "text", "") for c in res.content)
            raise ToolError(f"{name} rejected the call: {text[:300]}")
        if res.structuredContent is not None:
            return res.structuredContent
        return json.loads(res.content[0].text)


def simplify_schema(schema: dict) -> dict:
    """Inline $refs and turn Optional (anyOf [X, null]) into X: the plain JSON-schema
    subset every provider's function calling accepts."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            if "anyOf" in node:
                options = [o for o in node["anyOf"] if o.get("type") != "null"]
                merged = walk(options[0]) if len(options) == 1 else {"anyOf": [walk(o) for o in options]}
                for k in ("description", "default"):
                    if k in node:
                        merged = {**merged, k: node[k]}
                return merged
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    def mark_optional(node):
        # Gemini's converter treats any nested property WITHOUT a "default" as required,
        # which would force the model to invent values for every optional filter.
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                req = set(node.get("required") or [])
                for k, v in props.items():
                    if k not in req and isinstance(v, dict) and "default" not in v:
                        v["default"] = None
            for v in node.values():
                mark_optional(v)
        elif isinstance(node, list):
            for v in node:
                mark_optional(v)

    out = walk(schema)
    mark_optional(out)
    out.pop("default", None)
    return out
