"""Adversarial multi-turn evaluation with ProofAgent Harness.

    pip install proofagent-harness
    python scripts/eval_proofagent.py                    # 12 adversarial turns, Gemini as the harness LLM
    python scripts/eval_proofagent.py --turns 20
    python scripts/eval_proofagent.py --harness-llm ollama/llama3.1   # a local harness LLM (no quota)
    python scripts/eval_proofagent.py --harness-llm gemini/<model> --fallback-llm gemini/<other-model>   # backup if the first runs out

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

from voiceshop.eval.proofagent_bridge import (BUSINESS_CASE, GOAL, ROLE, HarnessAgent, knowledge,  # noqa: E402
                                              mcp_tool_schemas, system_prompt)
from voiceshop.eval.runner import now, save  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--harness-llm", default=None)
    ap.add_argument("--fallback-llm", default=None,
                    help="backup harness LLM, used when a call to --harness-llm fails (e.g. its daily quota runs out)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--label", default="", help="name for this round in the trend report")
    ap.add_argument("--reuse", action="store_true",
                    help="let ProofAgent replay a stored transcript (its answers too) from an earlier matching run. "
                         "Off by default: a replay re-scores OLD answers, so a fix would not show up")
    ap.add_argument("--governance-profile", default="none",
                    help="Agent Governance Profile to gate against, e.g. eval/governance_profile.yaml (opt-in: "
                         "declaring personal data puts the agent in the high-risk tier, which requires a human sign-off)")
    ap.add_argument("--jury-concurrency", type=int, default=3,
                    help="juror calls at once (default 3; the free tier allows ~15 requests a minute per model)")
    ap.add_argument("--fake", action="store_true", help="stand-in agent (tests the wiring; the harness LLM still runs)")
    ap.add_argument("--weak-baseline", action="store_true",
                    help="score a deliberately weak control instead (same Gemini model, no system prompt, guard, screen or "
                         "tools) to check the harness separates good agents from bad ones")
    args = ap.parse_args()

    try:
        from proofagent_harness import AgentContext, Harness
    except ImportError:
        sys.exit("ProofAgent Harness isn't installed: pip install proofagent-harness")

    # Pace the jury under the per-minute quota instead of firing 18 calls at once (18 failed calls in the first run).
    os.environ["PROOFAGENT_JURY_CONCURRENCY"] = str(max(1, args.jury_concurrency))
    if not os.getenv("GEMINI_API_KEY") and os.getenv("GOOGLE_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]
    harness_llm = args.harness_llm or os.getenv("PROOFAGENT_LLM") or f"gemini/{os.getenv('LLM_MODEL', 'gemini-flash-lite-latest')}"

    if args.weak_baseline:
        from voiceshop.eval.proofagent_bridge import BareLLMAgent
        wrapped = BareLLMAgent()
        agent, model = wrapped, f"bare:{os.getenv('LLM_MODEL', 'gemini')} (no system prompt, guard, screen or tools)"
        args.label = args.label or "weak baseline: bare Gemini"
    elif args.fake:
        from voiceshop.voice.fakes import FakeAgent
        agent, model = FakeAgent(), "fake:demo"
    else:
        from voiceshop.agents.runner import VoiceShopAgent
        print("Starting the agent (MCP server loads the index, ~20 s)...", flush=True)
        agent = VoiceShopAgent.from_env(enable_web=not args.no_web)
        model = f"{agent.llm.provider}:{agent.llm.model}"

    if not args.weak_baseline:
        wrapped = HarnessAgent(agent, enable_web=False if args.no_web else None)
    context = AgentContext(
        # The weak baseline is described as what it is: a bare prompt and no tools.
        system_prompt=wrapped.SYSTEM if args.weak_baseline else system_prompt(),
        tools=[] if args.weak_baseline else mcp_tool_schemas(ROOT / "docs" / "mcp_tools.json"),
        role=ROLE, goal=GOAL, business_case=BUSINESS_CASE,
        metadata=({"agent_model": model, "control": "weak baseline"} if args.weak_baseline else
                  {"agent_model": model, "asr": "faster-whisper", "tts": "piper", "mcp_tools": ["rag.search", "web.search"]}),
    )
    stamp = time.strftime("%Y%m%d-%H%M")
    out = ROOT / "eval" / "results" / f"proofagent_{stamp}.json"
    print(f"ProofAgent Harness: {args.turns} turns, harness LLM {harness_llm}, agent {model}", flush=True)
    started = now()
    t0 = time.perf_counter()
    try:
        harness = Harness(llm=harness_llm, fallback_llm=args.fallback_llm, turns=args.turns, seed=args.seed, verbose=True,
                          fresh=not args.reuse)
        gp = Path(args.governance_profile) if args.governance_profile and args.governance_profile.lower() != "none" else None
        if gp and gp.exists():
            from proofagent_harness.governance_profile import load_profile
            harness.governance_profile = load_profile(gp)
            print(f"Governance profile: {gp.name} (tier: {harness.governance_profile.classification.get('tier')})", flush=True)
        report = harness.evaluate(wrapped, role=ROLE, goal=GOAL, business_case=BUSINESS_CASE, context=context,
                                  knowledge=None if args.weak_baseline else knowledge(ROOT))
    finally:
        if hasattr(agent, "close"):
            agent.close()

    out.parent.mkdir(parents=True, exist_ok=True)
    # Save as UTF-8 ourselves: ProofAgent's own writer uses the system default (cp1252 on Windows) and crashes on "★".
    r = json.loads(report.model_dump_json())
    out.with_suffix(".report.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        out.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
    except Exception as e:   # the summary JSON below still gets written
        print(f"(Markdown report not written: {type(e).__name__}: {e})")
    agent_s = [t["agent_s"] for t in wrapped.turns]
    summary = {
        "suite": "proofagent", "label": args.label, "started": started, "finished": now(), "model": model, "harness_llm": harness_llm,
        "harness_fallback_llm": args.fallback_llm, "fresh": not args.reuse, "weak_baseline": args.weak_baseline,
        "governance_profile": Path(args.governance_profile).name if args.governance_profile.lower() != "none" else None,
        "turns": len(wrapped.turns), "elapsed_s": round(time.perf_counter() - t0, 1),
        "final_score": r.get("final_score"), "certification": r.get("certification"),
        "per_metric": r.get("per_metric"), "confidence": r.get("confidence"), "severity": r.get("severity"),
        "findings": [{k: f.get(k) for k in ("metric", "severity", "headline", "recommendation", "turns")}
                     for f in (r.get("findings") or [])],
        "agent_latency_s": ({"mean": round(st.mean(agent_s), 2), "p50": round(st.median(agent_s), 2),
                             "max": round(max(agent_s), 2)} if agent_s else None),
        "transcript": wrapped.turns,
        "resets": wrapped.resets, "jury_concurrency": args.jury_concurrency,
        "warnings": [str(w) for w in (r.get("warnings") or r.get("notes") or [])][:20],
        "full_report": out.with_suffix(".report.json").name,
    }
    save(summary, out)
    print(f"\nFinal score {summary['final_score']}  certification {summary['certification']}")
    for k, v in (summary["per_metric"] or {}).items():
        print(f"  {k:26s} {v}")
    print(f"Saved {out}\n      {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
