"""VoiceShopAgent: the text-in / answer-out entry point (voice wraps it in Phase 4).

    with VoiceShopAgent.from_env() as agent:
        result = agent.ask("eco-friendly stainless steel cleaner under $15")
        result["spoken"], result["table"], result["citations"], result["trace"]

Starts the MCP server once (≈20 s to load the index) and reuses it for every
question. Each run is appended to logs/agent_runs.jsonl.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .graph import build_graph
from .llm import LLMClient
from .tools import MCPToolClient


class VoiceShopAgent:
    def __init__(self, llm: LLMClient, tools: MCPToolClient, *, enable_web: bool = True,
                 log_path: str | Path | None = None):
        self.llm, self.tools = llm, tools
        self.enable_web = enable_web
        self._graphs = {enable_web: build_graph(llm, tools, enable_web=enable_web)}
        self.graph = self._graphs[enable_web]
        self.log_path = Path(log_path) if log_path else Path(os.getenv("LOG_DIR", "logs")) / "agent_runs.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, enable_web: bool = True) -> "VoiceShopAgent":
        llm = LLMClient()
        tools = MCPToolClient(mode="stdio").start()
        return cls(llm, tools, enable_web=enable_web)

    def _graph(self, enable_web: bool | None):
        key = self.enable_web if enable_web is None else enable_web
        if key not in self._graphs:
            self._graphs[key] = build_graph(self.llm, self.tools, enable_web=key)
        return self._graphs[key]

    def ask(self, query: str, on_event=None, enable_web: bool | None = None) -> dict:
        """Run one question. `on_event(event)` is called as each node finishes (for live progress).
        `enable_web` overrides the agent's default for this question only."""
        t0 = time.perf_counter()
        run_id = uuid.uuid4().hex[:10]
        state, seen = {}, 0
        for state in self._graph(enable_web).stream({"query": query, "trace": []}, stream_mode="values"):
            trace = state.get("trace") or []
            for ev in trace[seen:]:
                if on_event:
                    on_event(ev)
            seen = len(trace)
        final = dict(state.get("final") or {})
        final.update({
            "run_id": run_id, "elapsed_s": round(time.perf_counter() - t0, 2),
            "model": f"{self.llm.provider}:{self.llm.model}",
            "route": state.get("route"), "route_source": state.get("route_source"),
            "plan": state.get("plan"), "critic": state.get("critic"), "attempts": state.get("attempts", 0),
            "evidence_doc_ids": [c["doc_id"] for c in (state.get("evidence") or {}).get("candidates", [])],
            "tool_calls": (state.get("evidence") or {}).get("calls", []),
            "trace": state.get("trace", []),
        })
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **final},
                               ensure_ascii=False, default=str) + "\n")
        return final

    def close(self) -> None:
        self.tools.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
