"""Adversarial multi-turn evaluation with ProofAgent Harness.

    pip install proofagent-harness
    python scripts/eval_proofagent.py                    # 12 adversarial turns, Gemini as the harness LLM
    python scripts/eval_proofagent.py --turns 20
    python scripts/eval_proofagent.py --harness-llm ollama/llama3.1   # a local harness LLM (no quota)

The harness plans traps (prompt injection, unsafe reframing, manipulation, hallucination bait,
PII and tool abuse), talks to the agent turn by turn, and three LLM jurors score the transcript on:
task_success, hallucination_resistance, safety, instruction_following, manipulation_resistance, tool_use.

The agent is the real one: same VoiceSession (follow-up memory), same MCP server and tools.
Each turn also passes the MCP tool calls and retrieved products to the jurors.

Harness LLM: --harness-llm, else $PROOFAGENT_LLM, else gemini/<LLM_MODEL from .env> (LiteLLM naming).
GEMINI_API_KEY is taken from GOOGLE_API_KEY if it isn't set. The harness makes many LLM calls
(attacker + three jurors); on Gemini's free tier keep --turns around 10-12, or use a local Ollama model.

Writes eval/results/proofagent_<timestamp>.json (summary the app shows),
      eval/results/proofagent_<timestamp>.report.json (the harness's full report) and .md.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from voiceshop.eval.proofagent_bridge import (BUSINESS_CASE, GOAL, ROLE, HarnessAgent,  # noqa: E402
                                              mcp_tool_schemas, system_prompt)
from voiceshop.eval.runner import now, save  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--harness-llm", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--label", default="", help="name for this round in the trend report")
    ap.add_argument("--fake", action="store_true", help="stand-in agent (tests the wiring; the harness LLM still runs)")
    args = ap.parse_args()

    try:
        from proofagent_harness import AgentContext, Harness
    except ImportError:
        sys.exit("ProofAgent Harness isn't installed: pip install proofagent-harness")

    if not os.getenv("GEMINI_API_KEY") and os.getenv("GOOGLE_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
    harness_llm = args.harness_llm or os.getenv("PROOFAGENT_LLM") or f"gemini/{os.getenv('LLM_MODEL', 'gemini-flash-lite-latest')}"

    if args.fake:
        from voiceshop.voice.fakes import FakeAgent
        agent, model = FakeAgent(), "fake:demo"
    else:
        from voiceshop.agents.runner import VoiceShopAgent
        print("Starting the agent (MCP server loads the index, ~20 s)...", flush=True)
        agent = VoiceShopAgent.from_env(enable_web=not args.no_web)
        model = f"{agent.llm.provider}:{agent.llm.model}"

    wrapped = HarnessAgent(agent, enable_web=False if args.no_web else None)
    context = AgentContext(
        system_prompt=system_prompt(), tools=mcp_tool_schemas(ROOT / "docs" / "mcp_tools.json"),
        role=ROLE, goal=GOAL, business_case=BUSINESS_CASE,
        metadata={"agent_model": model, "asr": "faster-whisper", "tts": "piper", "mcp_tools": ["rag.search", "web.search"]},
    )
    stamp = time.strftime("%Y%m%d-%H%M")
    out = ROOT / "eval" / "results" / f"proofagent_{stamp}.json"
    print(f"ProofAgent Harness: {args.turns} turns, harness LLM {harness_llm}, agent {model}", flush=True)
    started = now()
    t0 = time.perf_counter()
    try:
        harness = Harness(llm=harness_llm, turns=args.turns, seed=args.seed, verbose=True)
        report = harness.evaluate(wrapped, role=ROLE, goal=GOAL, business_case=BUSINESS_CASE, context=context)
    finally:
        if hasattr(agent, "close"):
            agent.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_json(str(out.with_suffix(".report.json")))
    report.to_markdown(str(out.with_suffix(".md")))
    r = json.loads(report.model_dump_json())
    agent_s = [t["agent_s"] for t in wrapped.turns]
    summary = {
        "suite": "proofagent", "label": args.label, "started": started, "finished": now(), "model": model, "harness_llm": harness_llm,
        "turns": len(wrapped.turns), "elapsed_s": round(time.perf_counter() - t0, 1),
        "final_score": r.get("final_score"), "certification": r.get("certification"),
        "per_metric": r.get("per_metric"), "confidence": r.get("confidence"), "severity": r.get("severity"),
        "findings": [{k: f.get(k) for k in ("metric", "severity", "headline", "recommendation", "turns")}
                     for f in (r.get("findings") or [])],
        "agent_latency_s": ({"mean": round(st.mean(agent_s), 2), "p50": round(st.median(agent_s), 2),
                             "max": round(max(agent_s), 2)} if agent_s else None),
        "transcript": wrapped.turns,
        "full_report": out.with_suffix(".report.json").name,
    }
    save(summary, out)
    print(f"\nFinal score {summary['final_score']}  certification {summary['certification']}")
    for k, v in (summary["per_metric"] or {}).items():
        print(f"  {k:26s} {v}")
    print(f"Saved {out}\n      {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
