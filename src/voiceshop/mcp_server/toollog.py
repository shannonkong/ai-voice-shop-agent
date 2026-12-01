"""Audit log for every MCP tool call: one JSON object per line in logs/tool_calls.jsonl.

Each record: timestamp, tool, arguments, cache hit, latency, result count,
sources (URLs for web.search, doc_ids for rag.search) and any error. API keys
are never logged. The UI's step log and the ProofAgent analysis read this file.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


class ToolLog:
    def __init__(self, path: str | Path | None = None):
        root = Path(os.getenv("LOG_DIR", "logs"))
        self.path = Path(path) if path else root / "tool_calls.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, tool: str, args: dict, *, started: float, n_results: int = 0,
              sources: list[str] | None = None, cache_hit: bool = False,
              error: str | None = None, extra: dict | None = None) -> dict:
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "tool": tool,
            "args": args,
            "cache_hit": cache_hit,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "n_results": n_results,
            "sources": sources or [],
            "error": error,
        }
        if extra:
            rec.update(extra)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec
