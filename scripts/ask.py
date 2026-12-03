"""Ask the agent a question from the command line (text in, full answer out).

    python scripts/ask.py "eco-friendly stainless steel cleaner under 15 dollars"
    python scripts/ask.py "what's the current price of Method glass cleaner" --trace
    python scripts/ask.py --interactive            # keep the server loaded, ask several questions
    python scripts/ask.py "..." --no-web           # skip web.search (saves Serper credits)
    python scripts/ask.py "..." --json             # full result as JSON
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import os  # noqa: E402
os.chdir(ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.agents.runner import VoiceShopAgent  # noqa: E402


def show(r: dict, trace: bool) -> None:
    print(f"\n🔊 {r['spoken']}\n")
    if r.get("answer_markdown") and r["answer_markdown"] != r["spoken"]:
        print(r["answer_markdown"], "\n")
    if r.get("table"):
        print(f"{'#':<2} {'Product':<52} {'Price':>9} {'Live':>22} {'Rating':>14}  Citation")
        for row in r["table"]:
            print(f"{row['rank']:<2} {row['product'][:52]:<52} {row['price']:>9} {row['live_price'][:22]:>22} "
                  f"{row['rating']:>14}  {row['citation']}")
        print()
    for c in r.get("caveats", []):
        print(f"⚠ {c}")
    if r.get("follow_up"):
        print(f"↪ {r['follow_up']}")
    cites = [c for c in r.get("citations", []) if c["type"] != "catalog"]
    for c in cites:
        print(f"[{c['id']}] {c.get('label', '')[:80]} {c.get('url') or ''}")
    print(f"\n{r['intent']} · {r['elapsed_s']}s · {r['model']} · router: {r.get('route_source')} · "
          f"answer: {r.get('answer_source', '-')} · critic: {'passed' if (r.get('critic') or {}).get('passed', True) else 'failed'}")
    if trace:
        print("\nTrace:")
        for e in r["trace"]:
            print(f"  {e['node']:<10} {e['ms']:>8.0f} ms  {e['summary']}")
            if e["node"] == "critic":
                for i in (e["details"].get("report") or {}).get("issues", []):
                    print(f"  {'':<10} {'':>8}     {'✗' if i['blocking'] else '·'} {i['code']}: {i['detail'][:150]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--interactive", "-i", action="store_true")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not a.query and not a.interactive:
        ap.error("give a query or --interactive")

    print("Starting the agent (loads the search index, ~20 s) …", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    with VoiceShopAgent.from_env(enable_web=not a.no_web) as agent:
        print(f"Ready in {time.perf_counter() - t0:.0f}s · tools: {', '.join(agent.tools.tool_names())}", file=sys.stderr)
        queries = [a.query] if a.query else []
        while True:
            if not queries:
                if not a.interactive:
                    break
                try:
                    q = input("\nAsk (empty to quit): ").strip()
                except EOFError:
                    break
                if not q:
                    break
                queries.append(q)
            def progress(ev):
                print(f"  ✓ {ev['node']:<10} {ev['ms'] / 1000:>6.1f}s  {ev['summary'][:90]}", file=sys.stderr, flush=True)
            r = agent.ask(queries.pop(0), on_event=progress)
            print(json.dumps(r, indent=2, default=str)) if a.json else show(r, a.trace)


if __name__ == "__main__":
    main()
