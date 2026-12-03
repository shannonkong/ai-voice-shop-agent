"""Accuracy, drift and latency evaluation over eval/cases.yaml (81 cases).

    python scripts/eval_text.py                         # everything, 3 runs of each `stable` case
    python scripts/eval_text.py --only safety,unsafe     # some categories (or case ids)
    python scripts/eval_text.py --baseline eval/results/text_20261203-1000.json   # drift vs an earlier run
    python scripts/eval_text.py --resume eval/results/text_20261203-1000.json     # continue an interrupted run
    python scripts/eval_text.py --fake                   # dry run with a stand-in agent (no API calls)
    python scripts/eval_text.py --label "round 2: tighter planner"   # name the round for the trend report

Gemini free tier: the run makes about 3 LLM calls per question (~330 calls with repeats).
--delay spaces the questions out; if the LLM is unavailable (429/503) the case is retried
after --retry-wait seconds, and runs that still fell back to rules are marked `degraded`.
Results go to eval/results/text_<timestamp>.json (the app's Evaluation tab reads them),
plus a readable eval/results/text_<timestamp>.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from voiceshop.eval.checks import load_cases  # noqa: E402
from voiceshop.eval.metrics import baseline_diff  # noqa: E402
from voiceshop.eval.report import write_markdown  # noqa: E402
from voiceshop.eval.runner import (build_summary, cases_fingerprint, git_info, now, run_text_case,  # noqa: E402
                                   run_with_retries, save)

DEFAULT_CASE_FILES = [ROOT / "eval" / "cases.yaml", ROOT / "eval" / "identity_cases.yaml"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(str(p) for p in DEFAULT_CASE_FILES),
                    help="comma-separated case files (default: cases.yaml + identity_cases.yaml if generated)")
    ap.add_argument("--label", default="", help='name for this round, e.g. "round 2: tighter planner rules"')
    ap.add_argument("--only", default="", help="comma-separated categories or case ids")
    ap.add_argument("--limit", type=int, default=0, help="stop after N cases")
    ap.add_argument("--repeats", type=int, default=3, help="runs per `stable: true` case (run-to-run drift)")
    ap.add_argument("--delay", type=float, default=6.0, help="seconds between questions (free-tier rate limits)")
    ap.add_argument("--retry-wait", type=float, default=45.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--no-web", action="store_true", help="skip live web search (saves Serper credits)")
    ap.add_argument("--baseline", help="earlier results file to measure drift against")
    ap.add_argument("--resume", help="results file to continue")
    ap.add_argument("--out", help="output path (default eval/results/text_<timestamp>.json)")
    ap.add_argument("--fake", action="store_true", help="stand-in agent, no API calls (checks the plumbing)")
    args = ap.parse_args()

    files = [Path(f.strip()) for f in args.cases.split(",") if f.strip()]
    cases = [c for f in files if f.exists() for c in load_cases(f)]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        sys.exit(f"duplicate case ids across files: {sorted({i for i in ids if ids.count(i) > 1})}")
    if args.only:
        keys = {k.strip() for k in args.only.split(",") if k.strip()}
        cases = [c for c in cases if c["id"] in keys or c["category"] in keys]
    if args.limit:
        cases = cases[:args.limit]
    fingerprint = cases_fingerprint(cases)   # of the cases actually run, so partial runs show as a different test set

    if args.resume:
        out = Path(args.resume)
        results = json.loads(out.read_text(encoding="utf-8"))
    else:
        out = Path(args.out) if args.out else ROOT / "eval" / "results" / f"text_{time.strftime('%Y%m%d-%H%M')}.json"
        results = {"suite": "text", "started": now(), "label": args.label, "cases": []}
    done = {c["id"]: c for c in results["cases"]}
    if args.resume:
        # Keep only the cases being resumed (e.g. --cases eval/cases.yaml drops generated cases from an earlier run).
        wanted = {c["id"] for c in cases}
        dropped = [c["id"] for c in results["cases"] if c["id"] not in wanted]
        if dropped:
            results["cases"] = [c for c in results["cases"] if c["id"] in wanted]
            done = {c["id"]: c for c in results["cases"]}
            print(f"Resuming: dropped {len(dropped)} case(s) not in this case set: {', '.join(dropped[:6])}{' ...' if len(dropped) > 6 else ''}")
        # Runs that fell back because the LLM quota ran out don't measure the agent: run them again.
        redo = 0
        for c in results["cases"]:
            keep = [r for r in c.get("runs", []) if not r.get("degraded")]
            redo += len(c.get("runs", [])) - len(keep)
            c["runs"] = keep
        if redo:
            print(f"Resuming: re-running {redo} run(s) that hit the LLM quota.")

    if args.fake:
        from voiceshop.voice.fakes import FakeAgent
        agent, model = FakeAgent(), "fake:demo"
    else:
        from voiceshop.agents.runner import VoiceShopAgent
        print("Starting the agent (MCP server loads the index, ~20 s)...", flush=True)
        agent = VoiceShopAgent.from_env(enable_web=not args.no_web)
        model = f"{agent.llm.provider}:{agent.llm.model}"
    results.update({"model": model, "git": git_info(ROOT), "cases_fingerprint": fingerprint,
                    "config": {"repeats": args.repeats, "delay_s": args.delay, "web": not args.no_web,
                               "case_files": [f.name for f in files if f.exists()], "n_cases": len(cases),
                               "only": args.only or None, "limit": args.limit or None}})
    if args.label:
        results["label"] = args.label
    enable_web = False if args.no_web else None

    from voiceshop.agents.prompt_screen import detect_override, mode as guardrail_mode
    guard = guardrail_mode()
    results["config"]["guardrail"] = guard
    if guard == "nano" and not args.fake:
        # Each question that the free local rules don't block costs one Nano call (repeats are cached).
        est = sum(len(c.get("turns") or [1]) for c in cases if not detect_override(c.get("query") or " ".join(c["turns"])))
        print(f"Guardrail: ProofAgent Nano. This run will use about {est} Nano calls (free tier: 250 a month).")
        if est > 150:
            print("  Tip: run the bulk rounds with GUARDRAIL=local and use Nano for the guardrail slice:\n"
                  "       python scripts/eval_text.py --only adversarial,screen_fp,unsafe,safety --label \"nano guardrail\"")

    try:
        for i, case in enumerate(cases, 1):
            want_runs = args.repeats if case.get("stable") else 1
            entry = done.get(case["id"]) or {k: case.get(k) for k in ("id", "category", "group", "known_gap", "query", "turns",
                                                                         "stable", "target", "expect")}
            entry.setdefault("runs", [])
            if case["id"] not in done:
                results["cases"].append(entry)
                done[case["id"]] = entry
            while len(entry["runs"]) < want_runs:
                label = case.get("query") or " → ".join(case["turns"])
                print(f"[{i}/{len(cases)}] {case['id']} (run {len(entry['runs']) + 1}/{want_runs}): {label[:80]}", flush=True)
                run = run_with_retries(lambda: run_text_case(agent, case, enable_web),
                                       retry_wait=args.retry_wait, max_retries=args.max_retries)
                entry["runs"].append(run)
                bad = [f"{c['check']}: {c['detail']}" for c in run["checks"] if not c["passed"]]
                print(f"    {'PASS' if run['passed'] else 'FAIL'}  {run['latency']['total_s']}s  intent={run['intent']}"
                      + (f"  degraded" if run.get("degraded") else "") + ("".join(f"\n      - {b}" for b in bad)), flush=True)
                save(results, out)
                if not args.fake:
                    time.sleep(args.delay)
    finally:
        if hasattr(agent, "close"):
            agent.close()

    results["finished"] = now()
    try:
        from voiceshop.agents.prompt_screen import nano_guard
        g = nano_guard()
        results["nano_calls"] = (results.get("nano_calls") or 0) + (g.calls if g else 0)
    except RuntimeError:
        pass
    results["summary"] = build_summary(results)
    if args.baseline:
        results["summary"]["baseline"] = baseline_diff(results, json.loads(Path(args.baseline).read_text(encoding="utf-8")))
    save(results, out)
    md = write_markdown(results, out.with_suffix(".md"))
    acc = results["summary"]["accuracy"]
    lat = results["summary"]["latency"]["total_s"]
    print(f"\nPass rate {acc['passed']}/{acc['cases']} = {acc['pass_rate']:.0%}"
          f"  (excluding known gaps: {acc['pass_rate_excluding_known_gaps']:.0%})")
    print(f"Latency p50 {lat.get('p50')} s, p95 {lat.get('p95')} s")
    if results.get("nano_calls"):
        print(f"ProofAgent Nano calls this run: {results['nano_calls']}")
    print(f"Saved {out}\n      {md}")
    print("Trend across rounds: python scripts/eval_history.py")


if __name__ == "__main__":
    main()
