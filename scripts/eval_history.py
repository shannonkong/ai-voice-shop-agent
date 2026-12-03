"""Trend across evaluation rounds: accuracy, drift and latency, round by round.

    python scripts/eval_history.py          # writes eval/results/history.md and history.json, prints the main table

Workflow for iterating:
    python scripts/eval_text.py --label "round 1: baseline"
    ... change something ...
    python scripts/eval_text.py --label "round 2: tighter planner rules"
    python scripts/eval_history.py

The app's Evaluation tab shows the same trend as charts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voiceshop.eval.history import history_markdown, proofagent_rounds, text_rounds, voice_rounds  # noqa: E402


def main() -> None:
    folder = ROOT / "eval" / "results"
    folder.mkdir(parents=True, exist_ok=True)
    md = history_markdown(folder)
    (folder / "history.md").write_text(md, encoding="utf-8")
    t = text_rounds(folder)
    (folder / "history.json").write_text(json.dumps(
        {"text": [{k: v for k, v in r.items() if k != "verdicts"} for r in t],
         "voice": voice_rounds(folder), "proofagent": proofagent_rounds(folder)}, indent=1), encoding="utf-8")
    if t:
        print(f"{'round':40s} {'cases':>5s} {'pass':>6s} {'p50 s':>7s} {'p95 s':>7s}")
        for r in t:
            print(f"{r['round'][:40]:40s} {r['cases']:>5d} {r['pass_rate']:>6.0%} {r['latency_p50'] or 0:>7.2f} {r['latency_p95'] or 0:>7.2f}"
                  + ("   (different test set)" if r["tests_changed"] else ""))
    print(f"\nWrote {folder / 'history.md'}")


if __name__ == "__main__":
    main()
