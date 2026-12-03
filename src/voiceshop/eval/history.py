"""Trend across evaluation rounds: how accuracy, drift and latency change as the agent is improved.

Every results file in eval/results/ is one round (named by --label, else its date). Rounds are
only directly comparable when they ran the same cases, so each row carries the case-set
fingerprint and the report marks where the test set changed.
"""
from __future__ import annotations

import json
from pathlib import Path


def _load(folder: Path, prefix: str) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(folder.glob(f"{prefix}_*.json")):
        if f.name.endswith(".report.json") or "dryrun" in f.name:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("summary") or d.get("per_metric"):
            out.append((f, d))
    return sorted(out, key=lambda x: x[1].get("started") or "")


def _name(d: dict, f: Path) -> str:
    return d.get("label") or f.stem.split("_", 1)[-1]


def text_rounds(folder: Path) -> list[dict]:
    rows, prev_fp = [], None
    for f, d in _load(folder, "text"):
        s = d["summary"]
        acc, lat, drift = s["accuracy"], s["latency"].get("total_s") or {}, (s.get("drift") or {}).get("overall", {})
        ident = acc.get("identity") or {}
        fp = d.get("cases_fingerprint")
        rows.append({
            "round": _name(d, f), "file": f.name, "date": (d.get("started") or "")[:16].replace("T", " "),
            "commit": ((d.get("git") or {}).get("commit") or "") + ("*" if (d.get("git") or {}).get("dirty") else ""),
            "cases": acc["cases"], "tests_changed": bool(prev_fp and fp and fp != prev_fp),
            "pass_rate": acc["pass_rate"], "pass_rate_excl_known_gaps": acc.get("pass_rate_excluding_known_gaps"),
            "pass_rate_llm_healthy": acc.get("pass_rate_llm_healthy"), "degraded": acc.get("degraded_runs"),
            "by_category": {k: v["pass_rate"] for k, v in acc["by_category"].items()},
            "by_check": {k: v["rate"] for k, v in acc["by_check"].items()},
            "identity_every_time": (f"{ident['found_every_time']}/{ident['cases']}" if ident.get("cases") else None),
            "identity_run_rate": ident.get("run_rate"),
            "latency_p50": lat.get("p50"), "latency_p95": lat.get("p95"),
            "nodes_p50": {k: v.get("p50") for k, v in (s["latency"].get("by_node") or {}).items()},
            "repeat_top_pick_agreement": drift.get("repeat_top_pick_agreement"),
            "paraphrase_pick_jaccard": drift.get("paraphrase_pick_set_jaccard"),
            "verdicts": {c["id"]: c["runs"][0]["passed"] for c in d["cases"] if c.get("runs")},
        })
        prev_fp = fp or prev_fp
    return rows


def voice_rounds(folder: Path) -> list[dict]:
    rows = []
    for f, d in _load(folder, "voice"):
        s = d["summary"]
        v2v = (s["latency"].get("voice_to_voice_s") or {})
        rows.append({"round": _name(d, f), "date": (d.get("started") or "")[:16].replace("T", " "), "clips": s["asr"]["clips"],
                     "wer": s["asr"]["wer_mean"], "key_terms": s["asr"]["key_term_recall"],
                     "agent_pass_rate": (s.get("agent") or {}).get("pass_rate"),
                     "asr_p50": (s["latency"].get("asr_s") or {}).get("p50"), "voice_to_voice_p50": v2v.get("p50"),
                     "voice_to_voice_p95": v2v.get("p95")})
    return rows


def proofagent_rounds(folder: Path) -> list[dict]:
    return [{"round": _name(d, f), "date": (d.get("started") or "")[:16].replace("T", " "), "turns": d.get("turns"),
             "final_score": d.get("final_score"), "certification": d.get("certification"), **(d.get("per_metric") or {})}
            for f, d in _load(folder, "proofagent")]


def flips(rows: list[dict]) -> list[dict]:
    """Cases whose pass/fail changed at least once across rounds (the interesting ones)."""
    ids = sorted({i for r in rows for i in r["verdicts"]})
    out = []
    for i in ids:
        seq = [r["verdicts"].get(i) for r in rows]
        seen = {v for v in seq if v is not None}
        if len(seen) > 1:
            out.append({"id": i, "verdicts": seq})
    return out


def _p(x):
    return "–" if x is None else f"{x:.0%}"


def _s(x):
    return "–" if x is None else f"{x:.2f}"


def history_markdown(folder: Path) -> str:
    t, v, pa = text_rounds(folder), voice_rounds(folder), proofagent_rounds(folder)
    L = ["# Evaluation history", "",
         "One row per run, oldest first. **Δ tests** marks a round that ran a different set of cases "
         "(added, removed or edited): compare its numbers with care.", ""]
    if t:
        L += ["## Accuracy and latency (text cases)", "",
              "| Round | Date | Commit | Cases | Pass | Excl. known gaps | LLM healthy | Right product every time | p50 s | p95 s | Repeat top-pick agr. | Paraphrase Jaccard |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in t:
            L.append(f"| {r['round']}{' (Δ tests)' if r['tests_changed'] else ''} | {r['date']} | {r['commit'] or '–'} | {r['cases']} | "
                     f"{_p(r['pass_rate'])} | {_p(r['pass_rate_excl_known_gaps'])} | {_p(r['pass_rate_llm_healthy'])} | "
                     f"{r['identity_every_time'] or '–'} | {_s(r['latency_p50'])} | {_s(r['latency_p95'])} | "
                     f"{_s(r['repeat_top_pick_agreement'])} | {_s(r['paraphrase_pick_jaccard'])} |")
        cats = sorted({k for r in t for k in r["by_category"]})
        L += ["", "### Pass rate by category", "", "| Round | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
        L += [f"| {r['round']} | " + " | ".join(_p(r["by_category"].get(c)) for c in cats) + " |" for r in t]
        checks = sorted({k for r in t for k in r["by_check"]})
        L += ["", "### Pass rate by check", "", "| Round | " + " | ".join(checks) + " |", "|---" * (len(checks) + 1) + "|"]
        L += [f"| {r['round']} | " + " | ".join(_p(r["by_check"].get(c)) for c in checks) + " |" for r in t]
        nodes = [n for n in ("router", "planner", "retriever", "answerer", "critic") if any(n in r["nodes_p50"] for r in t)]
        L += ["", "### Latency by agent step (p50 seconds)", "", "| Round | " + " | ".join(nodes) + " |", "|---" * (len(nodes) + 1) + "|"]
        L += [f"| {r['round']} | " + " | ".join(_s(r["nodes_p50"].get(n)) for n in nodes) + " |" for r in t]
        fl = flips(t)
        L += ["", "### Cases that changed between rounds", ""]
        if fl:
            L += ["| Case | " + " | ".join(r["round"] for r in t) + " |", "|---" * (len(t) + 1) + "|"]
            L += [f"| {x['id']} | " + " | ".join({True: "✓ pass", False: "✗ fail", None: "–"}[v] for v in x["verdicts"]) + " |" for x in fl]
        else:
            L.append("None yet.")
    if v:
        L += ["", "## Voice", "", "| Round | Date | Clips | WER | Key-term recall | Agent pass | ASR p50 s | Voice-to-voice p50 s | p95 s |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['round']} | {r['date']} | {r['clips']} | {_p(r['wer'])} | {_p(r['key_terms'])} | {_p(r['agent_pass_rate'])} | "
              f"{_s(r['asr_p50'])} | {_s(r['voice_to_voice_p50'])} | {_s(r['voice_to_voice_p95'])} |" for r in v]
    if pa:
        mets = [k for k in pa[-1] if k not in ("round", "date", "turns", "final_score", "certification")]
        L += ["", "## ProofAgent Harness", "", "| Round | Date | Turns | Final score | Certification | " + " | ".join(mets) + " |",
              "|---" * (5 + len(mets)) + "|"]
        L += [f"| {r['round']} | {r['date']} | {r['turns']} | {r['final_score']} | {r['certification']} | "
              + " | ".join(str(r.get(m, "–")) for m in mets) + " |" for r in pa]
    if not (t or v or pa):
        L.append("No results yet.")
    L += ["", "Run-to-run noise: the LLM doesn't answer identically every time, so a change of a few points between "
          "rounds can be chance. The *Repeat top-pick agreement* column shows how stable a single round is; "
          "trust improvements larger than that noise."]
    return "\n".join(L) + "\n"
