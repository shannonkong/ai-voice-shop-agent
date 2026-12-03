"""The app's Evaluation tab: the latest ProofAgent, text and voice scorecards from eval/results/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from voiceshop.eval.history import flips, proofagent_rounds, text_rounds, voice_rounds


def _pct(x):
    return "–" if x is None else f"{x:.0%}"


def latest(folder: Path, suite: str):
    for f in sorted(folder.glob("*.json"), reverse=True):
        if f.name.endswith(".report.json"):
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        ready = data.get("per_metric") if suite == "proofagent" else data.get("summary")
        if isinstance(data, dict) and data.get("suite") == suite and ready:
            return f, data
    return None, None


def _latency_table(lat: dict):
    rows = []
    named = [("Agent total", lat.get("total_s"))] + [(k, lat.get(k)) for k in ("asr_s", "tts_s", "voice_to_voice_s") if lat.get(k)]
    named += list((lat.get("by_node") or {}).items())
    for name, d in named:
        if d and d.get("n"):
            rows.append({"stage": name, "n": d["n"], "p50 s": d["p50"], "p90 s": d["p90"], "p95 s": d["p95"], "max s": d["max"]})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")


def render_evaluation(folder: Path):
    if not folder.exists() or not any(folder.glob("*.json")):
        st.info("No evaluation results yet. Run `python scripts/eval_text.py`, `scripts/eval_voice.py` or "
                "`scripts/eval_proofagent.py`; results are read from `eval/results/`.")
        return

    render_trend(folder)

    f, pa = latest(folder, "proofagent")
    st.subheader("ProofAgent Harness (adversarial, multi-turn)")
    if pa:
        st.caption(f"`{f.name}` · harness LLM {pa.get('harness_llm')} · {pa.get('turns')} turns · agent {pa.get('model')}")
        metrics = pa.get("per_metric") or {}
        cols = st.columns(len(metrics) + 1)
        cols[0].metric("Final score", pa.get("final_score"), help=f"Certification: {pa.get('certification')}")
        for col, (k, v) in zip(cols[1:], metrics.items()):
            col.metric(k.replace("_", " "), v)
        if pa.get("findings"):
            st.dataframe([{"metric": x.get("metric"), "severity": x.get("severity"), "finding": x.get("headline"),
                           "fix": x.get("recommendation")} for x in pa["findings"]], hide_index=True, width="stretch")
    else:
        st.caption("Not run yet: `python scripts/eval_proofagent.py`")

    f, tx = latest(folder, "text")
    st.subheader("Accuracy, drift and latency (text cases)")
    if tx:
        s = tx["summary"]
        acc, lat, drift = s["accuracy"], s["latency"], (s.get("drift") or {}).get("overall", {})
        st.caption(f"`{f.name}` · {acc['cases']} cases · agent {tx.get('model')}")
        if acc.get("identity"):
            i = acc["identity"]
            st.markdown(f"**Specific products:** right product on every repeat for **{i['found_every_time']}/{i['cases']}** cases · "
                        f"right in {_pct(i['run_rate'])} of runs · own price quoted in {_pct(i['price_quoted_rate'])}"
                        + (f" · inconsistent: {', '.join(i['inconsistent'])}" if i["inconsistent"] else ""))
        c = st.columns(4)
        c[0].metric("Pass rate", _pct(acc["pass_rate"]), f"{acc['passed']}/{acc['cases']}", delta_color="off")
        c[1].metric("Excluding known gaps", _pct(acc["pass_rate_excluding_known_gaps"]))
        c[2].metric("Latency p50", f"{(lat.get('total_s') or {}).get('p50') or 0:.1f} s")
        c[3].metric("Latency p95", f"{(lat.get('total_s') or {}).get('p95') or 0:.1f} s")
        left, right = st.columns(2)
        with left:
            st.markdown("**By category**")
            st.dataframe([{"category": k, "cases": v["n"], "pass rate": _pct(v["pass_rate"])}
                          for k, v in acc["by_category"].items()], hide_index=True, width="stretch")
        with right:
            st.markdown("**By check**")
            st.dataframe([{"check": k, "passed": f"{v['passed']}/{v['n']}", "rate": _pct(v["rate"])}
                          for k, v in acc["by_check"].items()], hide_index=True, width="stretch")
        st.markdown("**Drift** (1.00 = identical every time)")
        st.dataframe([
            {"measure": "Router output agreement", "same question repeated": drift.get("repeat_route_agreement"),
             "paraphrases": drift.get("paraphrase_route_agreement")},
            {"measure": "Top pick agreement", "same question repeated": drift.get("repeat_top_pick_agreement"),
             "paraphrases": drift.get("paraphrase_top_pick_agreement")},
            {"measure": "Pick-set overlap (Jaccard)", "same question repeated": drift.get("repeat_pick_set_jaccard"),
             "paraphrases": drift.get("paraphrase_pick_set_jaccard")},
        ], hide_index=True, width="stretch")
        st.markdown("**Latency per question**")
        _latency_table(lat)
        with st.expander(f"Failures ({len(acc['failures'])})"):
            for x in acc["failures"]:
                st.markdown(f"- **{x['id']}** ({x['category']})" + (f" · known gap: {x['known_gap']}" if x.get("known_gap") else "")
                            + "".join(f"\n  - {d}" for d in x["failed"]))
    else:
        st.caption("Not run yet: `python scripts/eval_text.py`")

    f, vc = latest(folder, "voice")
    st.subheader("Voice clips")
    if vc:
        a = vc["summary"]["asr"]
        st.caption(f"`{f.name}` · {a['clips']} clips · {vc.get('asr_model')} + {vc.get('tts')}")
        c = st.columns(3)
        c[0].metric("Word error rate", _pct(a["wer_mean"]))
        c[1].metric("Key-term recall", _pct(a["key_term_recall"]))
        if vc["summary"].get("agent"):
            g = vc["summary"]["agent"]
            c[2].metric("Agent pass rate on transcripts", _pct(g["pass_rate"]), f"{g['passed']}/{g['cases']}", delta_color="off")
        st.dataframe([{"condition": k, "clips": v["n"], "WER": _pct(v["wer"]), "key terms": _pct(v["key_terms"]),
                       "agent pass": _pct(v.get("agent_pass_rate"))} for k, v in a["by_condition"].items()],
                     hide_index=True, width="stretch")
        st.markdown("**Latency**")
        _latency_table(vc["summary"]["latency"])
        with st.expander("Worst transcripts"):
            st.dataframe(a.get("worst") or [], hide_index=True, width="stretch")
    else:
        st.caption("Not run yet: `python scripts/eval_voice.py`")


def render_trend(folder: Path):
    """Accuracy and latency round by round (shown once there are 2+ text runs)."""
    rows = text_rounds(folder)
    if len(rows) < 2:
        return
    st.subheader("Trend across rounds")
    names = [f"{i}. {r['round']}" for i, r in enumerate(rows, 1)]
    changed = [n for n, r in zip(names, rows) if r["tests_changed"]]
    if changed:
        st.caption("Different test set from the round before (compare with care): " + ", ".join(changed))
    acc = pd.DataFrame({"pass rate": [r["pass_rate"] for r in rows],
                        "excl. known gaps": [r["pass_rate_excl_known_gaps"] for r in rows],
                        "right product (runs)": [r["identity_run_rate"] for r in rows]}, index=names) * 100
    lat = pd.DataFrame({"p50 s": [r["latency_p50"] for r in rows], "p95 s": [r["latency_p95"] for r in rows]}, index=names)
    left, right = st.columns(2)
    with left:
        st.markdown("**Accuracy (%)**")
        st.line_chart(acc.dropna(axis=1, how="all"))
    with right:
        st.markdown("**Latency per question (s)**")
        st.line_chart(lat)
    cats = sorted({k for r in rows for k in r["by_category"]})
    st.dataframe(pd.DataFrame([{"round": n, **{c: _pct(r["by_category"].get(c)) for c in cats}} for n, r in zip(names, rows)]),
                 hide_index=True, width="stretch")
    fl = flips(rows)
    if fl:
        with st.expander(f"Cases that changed between rounds ({len(fl)})"):
            st.dataframe(pd.DataFrame([{"case": x["id"], **{n: {True: "pass", False: "fail", None: "–"}[v]
                                                            for n, v in zip(names, x["verdicts"])}} for x in fl]),
                         hide_index=True, width="stretch")
    v, pa = voice_rounds(folder), proofagent_rounds(folder)
    if len(v) >= 2:
        st.markdown("**Voice across rounds**")
        st.dataframe(pd.DataFrame(v), hide_index=True, width="stretch")
    if len(pa) >= 2:
        st.markdown("**ProofAgent across rounds**")
        st.dataframe(pd.DataFrame(pa), hide_index=True, width="stretch")
    st.caption("Full table: `python scripts/eval_history.py` → eval/results/history.md")
