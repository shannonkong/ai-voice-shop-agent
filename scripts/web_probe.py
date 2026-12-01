"""Show what Serper returns for a query, before the domain allowlist (uses 1 Serper credit).

    python scripts/web_probe.py "Bayes stainless steel cleaner"
    python scripts/web_probe.py "Bayes stainless steel cleaner" --mode web

For each result: whether the allowlist would keep it, the seller/site, the link's
host, the price and the title. Use it to check or tune WEB_ALLOWED_DOMAINS.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.mcp_server.web import WebSearch, allowed_result  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--mode", default="shopping", choices=["shopping", "web"])
    a = ap.parse_args()

    ws = WebSearch()
    print(f"Allowlist: {', '.join(ws.allowed)}\n")
    res = ws.search(a.query, mode=a.mode, num=40, restrict_domains=False)
    rows = res["results"]
    for r in rows:
        keep = allowed_result(r["url"], r["source"], ws.allowed)
        host = urlparse(r["url"]).hostname or "-"
        print(f"{'KEEP' if keep else 'drop'}  {r['source'][:28]:<28} {host[:24]:<24} "
              f"{r['price_text'] or '-':>9}  {r['title'][:60]}")
    kept = sum(allowed_result(r["url"], r["source"], ws.allowed) for r in rows)
    print(f"\n{len(rows)} results, {kept} would be kept.")
    print("Most common sellers:", ", ".join(f"{s} ({n})" for s, n in Counter(r["source"] for r in rows).most_common(10)))


if __name__ == "__main__":
    main()
