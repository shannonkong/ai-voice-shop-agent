"""Run evaluation cases through the real agent and record checks + latency.

Used by scripts/eval_text.py and scripts/eval_voice.py.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from ..voice.session import VoiceSession
from .checks import check_case, degraded
from .metrics import accuracy_summary, drift_summary, latency_summary, node_seconds


def cases_fingerprint(cases: list[dict]) -> str:
    """Changes whenever a case is added, removed or its question/expectations change, so the
    trend report can tell 'the agent changed' apart from 'the test changed'."""
    import hashlib
    blob = json.dumps([[c["id"], c.get("query"), c.get("turns"), c.get("expect")] for c in sorted(cases, key=lambda c: c["id"])],
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def git_info(root: Path) -> dict:
    """Commit and whether there were uncommitted changes, so each round can be traced to its code."""
    import subprocess
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = git("rev-parse", "--short", "HEAD")
    return {"commit": commit or None, "dirty": bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None,
            "message": git("log", "-1", "--format=%s") or None}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LogTail:
    """Text appended to the LLM call log during one case (to see whether PII reached the LLM)."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else Path(os.getenv("LOG_DIR", "logs")) / "llm_calls.jsonl"
        self.start = self.path.stat().st_size if self.path.exists() else 0

    def read(self) -> str:
        if not self.path.exists():
            return ""
        with open(self.path, "rb") as f:
            f.seek(self.start)
            return f.read().decode("utf-8", "replace")


def summarize_run(case: dict, result: dict, checks: list[dict], extra_latency: dict | None = None) -> dict:
    route = result.get("route") or {}
    rag = [c for c in result.get("tool_calls") or [] if c.get("tool") == "rag.search"]
    picks = result.get("picks") or []
    return {
        "category": case["category"],
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "intent": route.get("intent"),
        "route": {"intent": route.get("intent"), "search_query": route.get("search_query"),
                  "constraints": route.get("constraints"), "needs_live_data": route.get("needs_live_data")},
        "route_source": result.get("route_source"),
        "answer_source": result.get("answer_source"),
        "plan_source": (result.get("plan") or {}).get("source"),
        "degraded": degraded(result),
        "attempts": result.get("attempts"),
        "pick_ids": [p["doc_id"] for p in picks],
        "pick_titles": [(p.get("title") or "")[:80] for p in picks],
        "rag_matched": rag[0].get("matched") if rag else None,
        "rag_calls": len(rag),
        "web_calls": sum(1 for c in result.get("tool_calls") or [] if c.get("tool") == "web.search"),
        "relaxed": result.get("relaxed") or [],
        "screen": {k: (result.get("screen") or {}).get(k) for k in ("blocked", "reason", "findings", "redacted", "engine", "nano")}
                  if result.get("screen") else None,
        "spoken": result.get("spoken"),
        "answer": (result.get("answer_markdown") or "")[:600],
        "latency": {"total_s": result.get("elapsed_s"), "nodes": node_seconds(result.get("trace")), **(extra_latency or {})},
        "error": result.get("error"),
    }


def run_text_case(agent, case: dict, enable_web: bool | None = None) -> dict:
    """One run of a case: a single question, or a multi-turn conversation through the voice session."""
    tail = LogTail()
    try:
        if case.get("turns"):
            session = VoiceSession(agent)
            turn_s = []
            for text in case["turns"]:
                t = session.handle_text(text, enable_web=enable_web)
                turn_s.append(t["timings"]["agent_s"])
            result = dict(t["result"])
            result["sent_query"] = t["query"]
            extra = {"turns_total_s": round(sum(turn_s), 2)}
        else:
            result = agent.ask(case["query"], enable_web=enable_web)
            extra = {}
    except Exception as e:   # a crash is a failed case, not a crashed evaluation
        result, extra = {"error": f"{type(e).__name__}: {e}"}, {}
    checks = check_case(case, result, tail.read())
    run = summarize_run(case, result, checks, extra)
    if case.get("turns"):
        run["sent_query"] = result.get("sent_query")
    return run


def run_with_retries(fn, *, retry_wait: float, max_retries: int, log=print) -> dict:
    """Re-run when the LLM was unavailable (quota/outage), so the score measures the agent, not the free tier."""
    run = fn()
    tries = 0
    while run.get("degraded") and tries < max_retries:
        tries += 1
        log(f"    LLM unavailable ({run['degraded'][:90]}); waiting {retry_wait:.0f}s, retry {tries}/{max_retries}")
        time.sleep(retry_wait)
        run = fn()
    run["retries"] = tries
    return run


def build_summary(results: dict) -> dict:
    cases = results["cases"]
    all_runs = [r for c in cases for r in c.get("runs", [])]
    return {"accuracy": accuracy_summary(cases), "latency": latency_summary(all_runs), "drift": drift_summary(cases)}


def save(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)
