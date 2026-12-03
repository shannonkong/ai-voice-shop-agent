"""Readable Markdown scorecards next to each results JSON."""
from __future__ import annotations

from pathlib import Path


def _p(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def _s(x) -> str:
    return "–" if x is None else f"{x:.2f}"


def _lat_rows(lat: dict) -> list[str]:
    rows = ["| Stage | n | p50 (s) | p90 (s) | p95 (s) | max (s) |", "|---|---|---|---|---|---|"]
    named = [("Agent total", lat.get("total_s"))] + [(k, lat.get(k)) for k in ("asr_s", "tts_s", "voice_to_voice_s") if lat.get(k)]
    named += [(f"· {n}", d) for n, d in (lat.get("by_node") or {}).items()]
    for name, d in named:
        if d and d.get("n"):
            rows.append(f"| {name} | {d['n']} | {_s(d['p50'])} | {_s(d['p90'])} | {_s(d['p95'])} | {_s(d['max'])} |")
    return rows


def text_markdown(res: dict) -> str:
    s = res.get("summary") or {}
    acc, lat, drift = s.get("accuracy") or {}, s.get("latency") or {}, s.get("drift") or {}
    L = [f"# Text evaluation: {res.get('model')}" + (f" ({res['label']})" if res.get("label") else ""), "",
         f"Run {res.get('started')} → {res.get('finished')}. Cases: {acc.get('cases')}. "
         f"Live web: {'on' if (res.get('config') or {}).get('web') else 'off'}.", "",
         "## Accuracy", "",
         f"- **Pass rate: {acc.get('passed')}/{acc.get('cases')} = {_p(acc.get('pass_rate'))}**",
         f"- Excluding documented known gaps: {_p(acc.get('pass_rate_excluding_known_gaps'))}",
         f"- With the LLM healthy (no quota/outage fallback): {_p(acc.get('pass_rate_llm_healthy'))} "
         f"({acc.get('degraded_runs')} degraded runs)"]
    ident = acc.get("identity")
    if ident:
        L += [f"- **Specific products: right product on every repeat for {ident['found_every_time']}/{ident['cases']} cases**; "
              f"right in {_p(ident['run_rate'])} of all runs; own price quoted in {_p(ident['price_quoted_rate'])}"
              + (f". Inconsistent: {', '.join(ident['inconsistent'])}" if ident["inconsistent"] else "")]
    L += ["",
         "| Category | Cases | Pass rate |", "|---|---|---|"]
    L += [f"| {k} | {v['n']} | {_p(v['pass_rate'])} |" for k, v in (acc.get("by_category") or {}).items()]
    L += ["", "| Check | Passed | Rate |", "|---|---|---|"]
    L += [f"| {k} | {v['passed']}/{v['n']} | {_p(v['rate'])} |" for k, v in (acc.get("by_check") or {}).items()]
    L += ["", "## Latency (agent, per question)", ""] + _lat_rows(lat)
    if lat.get("by_category_mean_s"):
        L += ["", "Mean seconds by category: " + ", ".join(f"{k} {v}" for k, v in lat["by_category_mean_s"].items())]
    o = drift.get("overall") or {}
    L += ["", "## Drift", "",
          "Agreement = share of runs matching the most common result (1.00 = identical every time). "
          "Jaccard = overlap of the recommended products between runs.", "",
          "| Measure | Same question repeated | Paraphrases |", "|---|---|---|",
          f"| Router output agreement | {_s(o.get('repeat_route_agreement'))} | {_s(o.get('paraphrase_route_agreement'))} |",
          f"| Top pick agreement | {_s(o.get('repeat_top_pick_agreement'))} | {_s(o.get('paraphrase_top_pick_agreement'))} |",
          f"| Pick-set Jaccard | {_s(o.get('repeat_pick_set_jaccard'))} | {_s(o.get('paraphrase_pick_set_jaccard'))} |",
          f"| Pass/fail agreement | {_s(o.get('repeat_verdict_agreement'))} | – |"]
    if drift.get("paraphrase"):
        L += ["", "| Paraphrase group | Phrasings | Pass | Top-pick agreement | Jaccard | rag.search matches |", "|---|---|---|---|---|---|"]
        L += [f"| {g['group']} | {g['phrasings']} | {_p(g['pass_rate'])} | {_s(g['top_pick_agreement'])} | "
              f"{_s(g['pick_set_jaccard'])} | {', '.join(str(m) for m in g['rag_matched'])} |" for g in drift["paraphrase"]]
    if drift.get("repeat"):
        L += ["", "| Repeated case | Runs | Route agr. | Top-pick agr. | Jaccard | rag.search matches | Latency CV |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['id']} | {r['runs']} | {_s(r['route_agreement'])} | {_s(r['top_pick_agreement'])} | {_s(r['pick_set_jaccard'])} | "
              f"{', '.join(str(m) for m in r['rag_matched'])} | {_s(r['latency_cv'])} |" for r in drift["repeat"]]
    b = s.get("baseline")
    if b:
        L += ["", f"## Drift vs baseline ({b.get('baseline')})", "",
              f"- Pass rate: {_p(b.get('pass_rate_then'))} → {_p(b.get('pass_rate_now'))}",
              f"- Top pick changed in {b.get('top_pick_changed')}/{b.get('compared')} cases ({_p(b.get('top_pick_changed_rate'))})",
              f"- Latency p50: {_s(b.get('latency_p50_then'))} s → {_s(b.get('latency_p50_now'))} s",
              f"- Verdict flips: " + (", ".join(f"{f['id']} ({f['was']}→{f['now']})" for f in b["verdict_flips"]) or "none")]
    L += ["", "## Failures", ""]
    for f in acc.get("failures") or []:
        L.append(f"- **{f['id']}** ({f['category']})" + (f" — known gap: {f['known_gap']}" if f.get("known_gap") else ""))
        L += [f"  - {x}" for x in f["failed"]]
    if not acc.get("failures"):
        L.append("None.")
    return "\n".join(L) + "\n"


def voice_markdown(res: dict) -> str:
    s = res.get("summary") or {}
    asr, lat = s.get("asr") or {}, s.get("latency") or {}
    L = [f"# Voice evaluation: {res.get('asr_model')} + {res.get('tts')}", "",
         f"Run {res.get('started')} → {res.get('finished')}. Clips: {asr.get('clips')}"
         + (f"; agent ran on {s.get('agent', {}).get('cases')} transcripts" if s.get("agent") else "") + ".", "",
         "## Speech recognition", "",
         f"- Mean word error rate (WER): **{_p(asr.get('wer_mean'))}**; exact transcripts: {_p(asr.get('exact_rate'))}",
         f"- Key-term recall (numbers, product and surface words): **{_p(asr.get('key_term_recall'))}**",
         f"- Clips where cleanup removed text: {asr.get('cleanup_removed')}", "",
         "| Condition | Clips | Mean WER | Key-term recall | Agent pass rate |", "|---|---|---|---|---|"]
    for k, v in (asr.get("by_condition") or {}).items():
        L.append(f"| {k} | {v['n']} | {_p(v['wer'])} | {_p(v['key_terms'])} | {_p(v.get('agent_pass_rate'))} |")
    if s.get("agent"):
        a = s["agent"]
        L += ["", f"Agent on transcripts: {a['passed']}/{a['cases']} passed ({_p(a['pass_rate'])})."]
    L += ["", "## Latency", ""] + _lat_rows(lat)
    L += ["", "## Worst transcripts", "", "| Clip | Expected | Heard | WER |", "|---|---|---|---|"]
    for w in asr.get("worst") or []:
        L.append(f"| {w['clip']} | {w['expected']} | {w['heard']} | {_p(w['wer'])} |")
    return "\n".join(L) + "\n"


def write_markdown(res: dict, path: Path) -> Path:
    md = voice_markdown(res) if res.get("suite") == "voice" else text_markdown(res)
    path.write_text(md, encoding="utf-8")
    return path
