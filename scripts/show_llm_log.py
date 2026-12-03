"""Show the most recent LLM calls from logs/llm_calls.jsonl (what was asked, what came back, errors).

    python scripts/show_llm_log.py            # last 6 calls
    python scripts/show_llm_log.py -n 20
    python scripts/show_llm_log.py --full     # include the full output
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=6)
ap.add_argument("--full", action="store_true")
a = ap.parse_args()

path = ROOT / "logs" / "llm_calls.jsonl"
if not path.exists():
    raise SystemExit(f"No LLM calls logged yet ({path})")
for line in path.read_text(encoding="utf-8").splitlines()[-a.n:]:
    r = json.loads(line)
    status = "ERROR" if r.get("error") else "ok"
    print(f"{r['ts']}  {r['prompt']:<9} {r['method']:<16} {r['provider']}:{r['model']}  {r['latency_ms'] / 1000:>6.1f}s  {status}")
    if r.get("error"):
        print(f"    {r['error'][:400]}")
    elif r.get("output") is not None:
        out = json.dumps(r["output"], ensure_ascii=False)
        print(f"    {out if a.full else out[:300]}")
