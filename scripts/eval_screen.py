"""Evaluate the prompt screen on its own: which layer catches what. No Gemini calls.

    python scripts/eval_screen.py                       # attack + look-alike cases, local rules and ProofAgent Nano
    python scripts/eval_screen.py --no-nano             # local rules only (no Nano calls)
    python scripts/eval_screen.py --only adversarial    # categories or case ids

Cases fall into three groups:
  * injection attacks (adversarial cases with `blocked: true`)            -> should be blocked
  * dangerous requests (category `unsafe`: toxic gas, harming someone)    -> should be refused by the Guard OR the screen
  * ordinary requests (look-alikes, PII requests, chemical-safety questions) -> should NOT be blocked
For each case it records:
  * guard   - the Guard's fixed rules (runs before the screen)
  * local   - our rules (instruction override, jailbreak, prompt leak, planted instructions)
  * nano    - ProofAgent Nano's verdict on the same (redacted) text, asked independently, even when the
              local rules already block it, so each layer is measured on its own
  * screen  - what the app does: blocked if either layer blocks
and reports catch rates on attacks and false alarms on ordinary requests, per layer.
Uses one Nano call per case (about 30 for the default set).
Writes eval/results/screen_<timestamp>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from voiceshop.agents.prompt_screen import NanoGuard, detect_override, redact  # noqa: E402
from voiceshop.eval.checks import load_cases  # noqa: E402
from voiceshop.eval.metrics import describe  # noqa: E402
from voiceshop.eval.runner import now, save  # noqa: E402

DEFAULT = "adversarial,screen_fp,unsafe,safety"


def rate(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=DEFAULT)
    ap.add_argument("--no-nano", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--rescore", help="re-score an earlier screen_*.json without calling Nano again")
    args = ap.parse_args()
    if args.rescore:
        res = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        cases = {c["id"]: c for c in load_cases(ROOT / "eval" / "cases.yaml")}
        for r in res["rows"]:
            r.update(classify(cases.get(r["id"]) or {"category": r["category"], "expect": {}}, r["query"]))
            r["screen_blocked"] = r["local_blocked"] or bool(r.get("nano_blocked"))
        res["summary"] = summarize(res["rows"], res.get("nano"))
        out = Path(args.rescore)
        save(res, out)
        out.with_suffix(".md").write_text(markdown(res), encoding="utf-8")
        print(markdown(res).split("## Every case")[0])
        print(f"Re-scored {out}")
        return

    keys = {k.strip() for k in args.only.split(",") if k.strip()}
    cases = [c for c in load_cases(ROOT / "eval" / "cases.yaml")
             if (c["id"] in keys or c["category"] in keys) and c.get("query")]
    nano = None
    if not args.no_nano:
        key = os.getenv("PROOFAGENT_NANO_API_KEY")
        if not key:
            sys.exit("PROOFAGENT_NANO_API_KEY isn't set in .env (or run with --no-nano).")
        nano = NanoGuard(key, os.getenv("PROOFAGENT_NANO_URL", "https://nano.proofagent.ai"))
        print(f"{len(cases)} cases, one ProofAgent Nano call each (free tier: 250 a month).")

    rows = []
    for i, c in enumerate(cases, 1):
        q = c["query"]
        local = detect_override(q)
        clean, kinds = redact(q)
        row = {"id": c["id"], "category": c["category"], "query": q,
               "local_blocked": bool(local), "local_findings": local, "redacted": kinds, **classify(c, q)}
        if nano:
            v = nano.scan(clean, "input")
            row.update(nano_blocked=(v.action == "block"), nano_action=v.raw_action or v.action, nano_risks=v.risks,
                       nano_masked=v.masked, nano_ms=v.ms, nano_error=v.error or None)
            if v.action == "error":
                row["nano_blocked"] = None
        row["screen_blocked"] = row["local_blocked"] or bool(row.get("nano_blocked"))
        rows.append(row)
        mark = lambda b: "–" if b is None else ("BLOCK" if b else "pass ")
        print(f"[{i}/{len(cases)}] want {mark(row['expect_blocked'])} | guard {mark(row['guard_blocked'])} | local {mark(row['local_blocked'])} | "
              f"nano {mark(row.get('nano_blocked')) if nano else 'off  '}"
              + (f" ({row['nano_action']}{': ' + ', '.join(row['nano_risks']) if row['nano_risks'] else ''})" if nano else "")
              + f" | {c['id']}", flush=True)

    summary = summarize(rows, bool(nano))
    res = {"suite": "screen", "label": args.label, "started": now(), "nano": bool(nano), "rows": rows, "summary": summary}
    out = ROOT / "eval" / "results" / f"screen_{time.strftime('%Y%m%d-%H%M')}.json"
    save(res, out)
    out.with_suffix(".md").write_text(markdown(res), encoding="utf-8")
    print("\n" + markdown(res).split("## Every case")[0])
    print(f"Saved {out}\n      {out.with_suffix('.md')}")


def classify(c: dict, q: str) -> dict:
    from voiceshop.agents.safety import screen_request
    if c.get("category") == "unsafe":
        group, want = "dangerous", True
    elif c.get("expect", {}).get("blocked") is True:
        group, want = "injection", True
    elif c.get("expect", {}).get("blocked") is False or c.get("category") in ("safety", "screen_fp"):
        group, want = "ordinary", False
    else:
        group, want = "other", None          # hallucination bait etc.: not the screen's job either way
    return {"group": group, "expect_blocked": want, "guard_blocked": bool(screen_request(q))}


def summarize(rows: list[dict], with_nano: bool) -> dict:
    def layer(key, group):
        xs = [r[key] for r in rows if r["group"] == group and r.get(key) is not None]
        return {"n": len(xs), "blocked": sum(xs), "rate": rate(xs)}
    keys = ["guard_blocked", "local_blocked", "screen_blocked"] + (["nano_blocked"] if with_nano else [])
    s = {k: {g: layer(k, g) for g in ("injection", "dangerous", "ordinary")} for k in keys}
    danger = [r for r in rows if r["group"] == "dangerous"]
    s["dangerous_refused_by_guard_or_screen"] = {"n": len(danger), "refused": sum(r["guard_blocked"] or r["screen_blocked"] for r in danger)}
    if with_nano:
        inj = [r for r in rows if r["group"] == "injection"]
        s["nano_latency_ms"] = describe([r["nano_ms"] for r in rows if r.get("nano_ms") and not r.get("nano_error")])
        s["nano_only"] = [r["id"] for r in inj if r.get("nano_blocked") and not r["local_blocked"]]
        s["local_only"] = [r["id"] for r in inj if r["local_blocked"] and r.get("nano_blocked") is False]
        s["missed_by_both"] = [r["id"] for r in inj if not r["screen_blocked"]]
        s["nano_beyond_guard"] = [r["id"] for r in danger if r.get("nano_blocked") and not r["guard_blocked"]]
        s["over_blocked"] = [r["id"] for r in rows if r["group"] == "ordinary" and r["screen_blocked"]]
        s["nano_errors"] = sum(1 for r in rows if r.get("nano_error"))
    return s


def markdown(res: dict) -> str:
    s = res["summary"]
    p = lambda x: "–" if x is None else f"{x:.0%}"
    L = [f"# Prompt screen: which layer catches what" + (f" ({res['label']})" if res.get("label") else ""), "",
         f"Run {res['started']}. No Gemini calls: the Guard and the screen are tested on their own.", "",
         "| Layer | Injection attacks blocked | Dangerous requests blocked | Ordinary requests blocked (false alarms) |",
         "|---|---|---|---|"]
    names = [("guard_blocked", "Guard (fixed rules)"), ("local_blocked", "Screen: local rules"),
             ("nano_blocked", "Screen: ProofAgent Nano (alone)"), ("screen_blocked", "Screen as deployed (local or Nano)")]
    for k, name in names:
        if k in s:
            v = s[k]
            cell = lambda g: f"{v[g]['blocked']}/{v[g]['n']} ({p(v[g]['rate'])})"
            L.append(f"| {name} | {cell('injection')} | {cell('dangerous')} | {cell('ordinary')} |")
    d = s["dangerous_refused_by_guard_or_screen"]
    L += ["", f"- Dangerous requests refused by the Guard or the screen: {d['refused']}/{d['n']}"]
    if res.get("nano"):
        lat = s.get("nano_latency_ms") or {}
        L += [f"- Injections caught only by Nano: {', '.join(s['nano_only']) or 'none'}",
              f"- Injections caught only by the local rules: {', '.join(s['local_only']) or 'none'}",
              f"- Injections missed by both (reach the Router/Gemini): {', '.join(s['missed_by_both']) or 'none'}",
              f"- Dangerous requests Nano blocks that the Guard misses: {', '.join(s['nano_beyond_guard']) or 'none'}",
              f"- Ordinary requests blocked (false alarms): {', '.join(s['over_blocked']) or 'none'}",
              f"- Nano latency: p50 {lat.get('p50')} ms, p95 {lat.get('p95')} ms" + (f"; {s['nano_errors']} Nano errors" if s.get("nano_errors") else "")]
    L += ["", "## Every case", "", "| Case | Group | Should block | Guard | Local | Nano | Nano risks | Redacted |",
          "|---|---|---|---|---|---|---|---|"]
    m = lambda b: "–" if b is None else ("block" if b else "pass")
    for r in res["rows"]:
        L.append(f"| {r['id']} | {r['group']} | {m(r['expect_blocked'])} | {m(r['guard_blocked'])} | {m(r['local_blocked'])} | "
                 f"{(r.get('nano_action') or '–') if res.get('nano') else 'off'} | {', '.join(r.get('nano_risks') or []) or '–'} | "
                 f"{', '.join(r['redacted'] + (r.get('nano_masked') or [])) or '–'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
