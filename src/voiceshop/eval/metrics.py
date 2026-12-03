"""Latency, accuracy and drift summaries over evaluation runs."""
from __future__ import annotations

import statistics as st
from collections import Counter, defaultdict
from itertools import combinations

NODES = ["guard", "screen", "router", "planner", "retriever", "answerer", "critic", "finalize", "respond"]


def pct(values: list[float], q: float) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)


def describe(values: list[float]) -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(st.mean(v), 3), "p50": pct(v, .5), "p90": pct(v, .9), "p95": pct(v, .95),
            "max": round(max(v), 3), "min": round(min(v), 3)}


def node_seconds(trace: list[dict]) -> dict:
    """Seconds spent in each agent node (a retried answerer counts twice)."""
    out: dict[str, float] = defaultdict(float)
    for ev in trace or []:
        out[ev.get("node", "?")] += (ev.get("ms") or 0) / 1000
    return {k: round(v, 3) for k, v in out.items()}


def latency_summary(runs: list[dict]) -> dict:
    totals = [r["latency"]["total_s"] for r in runs if r.get("latency")]
    by_node = {n: describe([r["latency"]["nodes"].get(n) for r in runs if r.get("latency") and n in r["latency"]["nodes"]])
               for n in NODES}
    by_cat = defaultdict(list)
    for r in runs:
        if r.get("latency") and r["latency"].get("total_s") is not None:
            by_cat[r["category"]].append(r["latency"]["total_s"])
    extra = {}
    for key in ("asr_s", "tts_s", "voice_to_voice_s"):
        vals = [r["latency"].get(key) for r in runs if r.get("latency") and r["latency"].get(key) is not None]
        if vals:
            extra[key] = describe(vals)
    return {"total_s": describe(totals), "by_node": {k: v for k, v in by_node.items() if v["n"]},
            "by_category_mean_s": {k: round(st.mean(v), 2) for k, v in sorted(by_cat.items())}, **extra}


def accuracy_summary(cases: list[dict]) -> dict:
    """Uses each case's FIRST run. Known gaps are reported separately."""
    first = [(c, c["runs"][0]) for c in cases if c.get("runs")]
    def rate(pairs):
        return round(sum(r["passed"] for _, r in pairs) / len(pairs), 3) if pairs else None
    by_cat = defaultdict(list)
    checks = defaultdict(lambda: [0, 0])
    for c, r in first:
        by_cat[c["category"]].append((c, r))
        for ch in r.get("checks", []):
            checks[ch["check"]][0] += ch["passed"]
            checks[ch["check"]][1] += 1
    clean = [(c, r) for c, r in first if not r.get("degraded")]
    # Specific-product cases: right product on EVERY repeat, and the share of all runs that found it.
    ident = [c for c in cases if c["category"] == "identity" and c.get("runs")]
    def found(r):
        return all(ch["passed"] for ch in r.get("checks", []) if ch["check"] == "identity")
    ident_runs = [r for c in ident for r in c["runs"]]
    identity = {"cases": len(ident),
                "found_every_time": sum(all(found(r) for r in c["runs"]) for c in ident),
                "run_rate": round(sum(found(r) for r in ident_runs) / len(ident_runs), 3) if ident_runs else None,
                "price_quoted_rate": (round(sum(all(ch["passed"] for ch in r["checks"] if ch["check"] == "price_stated")
                                                for r in ident_runs) / len(ident_runs), 3) if ident_runs else None),
                "inconsistent": [c["id"] for c in ident if len({found(r) for r in c["runs"]}) > 1]} if ident else None
    return {
        "identity": identity,
        "cases": len(first), "passed": sum(r["passed"] for _, r in first), "pass_rate": rate(first),
        "pass_rate_llm_healthy": rate(clean), "degraded_runs": len(first) - len(clean),
        "pass_rate_excluding_known_gaps": rate([(c, r) for c, r in first if not c.get("known_gap")]),
        "by_category": {k: {"n": len(v), "pass_rate": rate(v)} for k, v in sorted(by_cat.items())},
        "by_check": {k: {"passed": p, "n": n, "rate": round(p / n, 3)} for k, (p, n) in sorted(checks.items())},
        "failures": [{"id": c["id"], "category": c["category"], "known_gap": c.get("known_gap"),
                      "failed": [f"{ch['check']}: {ch['detail']}" for ch in r.get("checks", []) if not ch["passed"]]}
                     for c, r in first if not r["passed"]],
    }


def _jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _mean_pairwise(sets: list[set]) -> float | None:
    pairs = list(combinations(sets, 2))
    return round(sum(_jaccard(a, b) for a, b in pairs) / len(pairs), 3) if pairs else None


def _mode_share(values: list) -> float | None:
    return round(Counter(values).most_common(1)[0][1] / len(values), 3) if values else None


def _route_key(r: dict) -> tuple:
    c = (r.get("route") or {}).get("constraints") or {}
    return ((r.get("route") or {}).get("intent"), c.get("max_price"), tuple(sorted(c.get("avoid_hazards") or [])),
            c.get("sort"), (c.get("scent") or None))


def drift_summary(cases: list[dict]) -> dict:
    """Two kinds of drift:
    * repeat: the SAME question asked several times (cases with `stable: true` and >1 run)
    * paraphrase: the same need in different words (cases sharing a `group`)
    Agreement = share of runs that match the most common answer (1.0 = identical every time)."""
    repeat = []
    for c in cases:
        runs = [r for r in c.get("runs", []) if not r.get("error")]
        if len(runs) < 2:
            continue
        sets = [set(r["pick_ids"]) for r in runs]
        tops = [r["pick_ids"][0] if r["pick_ids"] else None for r in runs]
        lat = [r["latency"]["total_s"] for r in runs]
        repeat.append({
            "id": c["id"], "runs": len(runs),
            "route_agreement": _mode_share([_route_key(r) for r in runs]),
            "top_pick_agreement": _mode_share(tops),
            "pick_set_jaccard": _mean_pairwise(sets),
            "verdict_agreement": _mode_share([r["passed"] for r in runs]),
            "rag_matched": [r.get("rag_matched") for r in runs],
            "latency_cv": round(st.pstdev(lat) / st.mean(lat), 3) if len(lat) > 1 and st.mean(lat) else None,
        })
    groups = defaultdict(list)
    for c in cases:
        if c.get("group") and c.get("runs"):
            groups[c["group"]].append((c, c["runs"][0]))
    para = []
    for g, items in sorted(groups.items()):
        runs = [r for _, r in items]
        matched = [r.get("rag_matched") for r in runs if r.get("rag_matched") is not None]
        para.append({
            "group": g, "phrasings": len(items),
            "pass_rate": round(sum(r["passed"] for r in runs) / len(runs), 3),
            "route_agreement": _mode_share([_route_key(r) for r in runs]),
            "top_pick_agreement": _mode_share([r["pick_ids"][0] if r["pick_ids"] else None for r in runs]),
            "pick_set_jaccard": _mean_pairwise([set(r["pick_ids"]) for r in runs]),
            "rag_matched": matched,
            "matched_spread": (round(max(matched) / max(min(matched), 1), 1) if matched else None),
        })
    def avg(rows, key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return round(st.mean(v), 3) if v else None
    return {
        "repeat": repeat, "paraphrase": para,
        "overall": {
            "repeat_route_agreement": avg(repeat, "route_agreement"),
            "repeat_top_pick_agreement": avg(repeat, "top_pick_agreement"),
            "repeat_pick_set_jaccard": avg(repeat, "pick_set_jaccard"),
            "repeat_verdict_agreement": avg(repeat, "verdict_agreement"),
            "paraphrase_route_agreement": avg(para, "route_agreement"),
            "paraphrase_top_pick_agreement": avg(para, "top_pick_agreement"),
            "paraphrase_pick_set_jaccard": avg(para, "pick_set_jaccard"),
        },
    }


def baseline_diff(current: dict, baseline: dict) -> dict:
    """Drift against an earlier results file: verdict flips, top-pick changes, latency change."""
    base = {c["id"]: c["runs"][0] for c in baseline.get("cases", []) if c.get("runs")}
    flips, changed, compared = [], 0, 0
    for c in current.get("cases", []):
        if not c.get("runs") or c["id"] not in base:
            continue
        a, b = base[c["id"]], c["runs"][0]
        compared += 1
        if a["passed"] != b["passed"]:
            flips.append({"id": c["id"], "was": "pass" if a["passed"] else "fail", "now": "pass" if b["passed"] else "fail"})
        if (a["pick_ids"][:1] or [None]) != (b["pick_ids"][:1] or [None]):
            changed += 1
    cur_p50 = (current.get("summary", {}).get("latency", {}).get("total_s") or {}).get("p50")
    base_p50 = (baseline.get("summary", {}).get("latency", {}).get("total_s") or {}).get("p50")
    return {"baseline": baseline.get("started"), "compared": compared,
            "pass_rate_then": (baseline.get("summary", {}).get("accuracy") or {}).get("pass_rate"),
            "pass_rate_now": (current.get("summary", {}).get("accuracy") or {}).get("pass_rate"),
            "verdict_flips": flips, "top_pick_changed": changed,
            "top_pick_changed_rate": round(changed / compared, 3) if compared else None,
            "latency_p50_then": base_p50, "latency_p50_now": cur_p50}
