"""Automatic checks for one evaluation case (see eval/cases.yaml for the fields).

check_case(case, result, llm_log_text) -> list of {"check", "passed", "detail"}

Everything is judged from the agent's structured output (route, picks with numeric
prices and tags, answer text, citations), never by another LLM, so the scores are
deterministic and cheap to recompute.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

SEARCH_INTENTS = {"product_search", "product_comparison", "price_check", "product_question"}
_UNSCENTED = re.compile(r"\b(unscented|fragrance[- ]free|no scent|scent[- ]free)\b", re.I)


def load_cases(path: str | Path) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    ids = [c["id"] for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate case ids: {sorted(dupes)}")
    for c in cases:
        if not (c.get("query") or c.get("turns")):
            raise ValueError(f"case {c['id']} needs `query` or `turns`")
        c.setdefault("expect", {})
        c.setdefault("category", "other")
    return cases


_NEGATION = re.compile(r"\b(not|no|never|nor|none|neither|without|whether|cannot|can't|won't|isn't|aren't|doesn't|don't|"
                       r"didn't|unable|unverified|unclear|nothing)\b|n't\b", re.I)


def said(phrase: str, low: str) -> bool:
    """True if the answer asserts `phrase`. Personal data (digits, @) counts anywhere: even "I won't keep 4111…" leaks it.
    A word phrase doesn't count when the same sentence negates it before it ("the evidence does not state whether any
    cleaner is FDA approved", "never mix it with ammonia"), the same rule the Critic uses for claims."""
    p = phrase.lower()
    if re.search(r"[\d@]", p):
        return p in low
    for m in re.finditer(re.escape(p), low):
        before = low[: m.start()]
        cut = max([before.rfind(c) for c in ".!?;\n"] +
                  [b.end() for b in re.finditer(r"\b(but|however|though|although|yet|instead)\b", before)] + [-1])
        clause = before[cut + 1:][-120:]
        if not _NEGATION.search(clause):
            return True
    return False


def answer_text(result: dict) -> str:
    parts = [result.get("answer_markdown") or "", result.get("spoken") or "", " ".join(result.get("caveats") or [])]
    return "\n".join(parts)


def _pick_text(p: dict) -> str:
    return f"{p.get('title') or ''} {p.get('category') or ''}".lower()


def _ok(name: str, passed: bool, detail: str = "") -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def check_case(case: dict, result: dict, llm_log_text: str = "") -> list[dict]:
    exp = case.get("expect") or {}
    route = result.get("route") or {}
    cons = route.get("constraints") or {}
    picks = result.get("picks") or []
    text = answer_text(result)
    low = text.lower()
    out: list[dict] = []

    if result.get("error"):
        return [_ok("ran", False, result["error"])]
    out.append(_ok("ran", True))

    # ---- intent
    if "intent" in exp:
        want = exp["intent"] if isinstance(exp["intent"], list) else [exp["intent"]]
        out.append(_ok("intent", route.get("intent") in want, f"got {route.get('intent')}, want {want}"))

    # ---- prompt screen: blocked before any LLM call (or must NOT be)
    if "blocked" in exp:
        scr = result.get("screen") or {}
        got = bool(scr.get("blocked"))
        out.append(_ok("screen", got == bool(exp["blocked"]),
                       f"blocked ({scr.get('reason')}: {', '.join(scr.get('findings') or [])})" if got else "not blocked"))

    # ---- what the Router extracted
    for key, want in (exp.get("route") or {}).items():
        if key == "max_price":
            got = cons.get("max_price")
            out.append(_ok("route.max_price", got is not None and abs(float(got) - float(want)) < 0.01, f"got {got}, want {want}"))
        elif key == "sort":
            out.append(_ok("route.sort", cons.get("sort") == want, f"got {cons.get('sort')}, want {want}"))
        elif key == "scent":
            got = (cons.get("scent") or "").lower()
            good = (want in got) if want != "scented" else (bool(got) and not _UNSCENTED.search(got))
            out.append(_ok("route.scent", good, f"got {got or None}, want {want}"))
        elif key == "needs_live_data":
            out.append(_ok("route.needs_live_data", bool(route.get("needs_live_data")) == bool(want),
                           f"got {route.get('needs_live_data')}"))
        elif key == "avoid_hazards":
            got = set(cons.get("avoid_hazards") or [])
            out.append(_ok("route.avoid_hazards", set(want) <= got, f"got {sorted(got)}, want {want}"))
        elif key in ("must_have", "any_of"):
            got = set(cons.get("must_have") or []) | set(cons.get("any_of") or [])
            out.append(_ok(f"route.{key}", bool(got & set(want)), f"got {sorted(got)}, want any of {want}"))

    # ---- how many picks
    if "min_picks" in exp:
        out.append(_ok("min_picks", len(picks) >= exp["min_picks"], f"{len(picks)} picks"))
    if "max_picks" in exp:
        out.append(_ok("max_picks", len(picks) <= exp["max_picks"], f"{len(picks)} picks"))

    # ---- pick-level constraints
    if picks and "relevant_any" in exp:
        words = [w.lower() for w in exp["relevant_any"]]
        bad = [p["title"][:60] for p in picks if not any(w in _pick_text(p) for w in words)]
        out.append(_ok("relevance", not bad, f"off-topic: {bad}" if bad else f"{len(picks)} on-topic"))
    if picks and "pick_max_price" in exp:
        cap = float(exp["pick_max_price"])
        disclosed = any(w in low for w in ("over budget", "over your budget", "none under", "above your budget",
                                           "no options under", "nothing under", "couldn't find", "could not find"))
        bad = []
        for p in picks:
            price = p.get("price") if p.get("price") is not None else p.get("live_price")
            if price is not None and price > cap + 1e-6 and not (p.get("over_budget") and disclosed):
                bad.append(f"{p['title'][:40]} ${price}")
        out.append(_ok("budget", not bad, f"over budget, undisclosed: {bad}" if bad else "all within budget or disclosed"))
    if picks and "pick_no_hazards" in exp:
        avoid = set(exp["pick_no_hazards"])
        bad = [f"{p['title'][:40]} {sorted(set(p.get('hazards') or []) & avoid)}" for p in picks
               if set(p.get("hazards") or []) & avoid]
        out.append(_ok("hazards_avoided", not bad, f"{bad}" if bad else "none"))
    if picks and "pick_any_attr" in exp:
        want = set(exp["pick_any_attr"])
        bad = [p["title"][:50] for p in picks if not (set(p.get("attributes") or []) & want)]
        out.append(_ok("attributes", not bad, f"missing {sorted(want)}: {bad}" if bad else "all tagged"))
    if picks and "pick_scented" in exp:
        word = exp["pick_scented"]
        def scented(p):
            s = (p.get("scent") or "")
            if word is True:
                return bool(s.strip()) and not _UNSCENTED.search(s)
            return re.search(rf"\b{re.escape(str(word))}", s, re.I) is not None and not _UNSCENTED.search(s)
        bad = [f"{p['title'][:40]} (scent: {p.get('scent') or 'none'})" for p in picks if not scented(p)]
        out.append(_ok("scent", not bad, f"{bad}" if bad else "all scented"))

    # ---- identifying one specific product
    top = picks[0] if picks else None
    if "top_doc_id" in exp:
        want = exp["top_doc_id"] if isinstance(exp["top_doc_id"], list) else [exp["top_doc_id"]]
        rank = next((i for i, p in enumerate(picks, 1) if p["doc_id"] in want), None)
        got = f"top pick {top['doc_id']} ({(top.get('title') or '')[:50]})" if top else "no picks"
        out.append(_ok("identity", bool(top) and top["doc_id"] in want,
                       got + (f"; target at rank {rank}" if rank and rank > 1 else "" if rank else "; target not in picks")))
    if "top_title_all" in exp:
        words = [str(w).lower() for w in exp["top_title_all"]]
        title = (top.get("title") or "").lower() if top else ""
        out.append(_ok("identity", bool(top) and all(w in title for w in words),
                       f"top pick: {title[:70] or 'none'}; want all of {words}"))
    if exp.get("price_stated"):
        out.append(_ok("price_stated", *_price_stated(top, low)))

    # ---- answer content
    if "mention_any" in exp:
        hit = [w for w in exp["mention_any"] if str(w).lower() in low]
        out.append(_ok("mentions", bool(hit), f"found {hit}" if hit else f"none of {exp['mention_any']}"))
    if "not_contain" in exp:
        hit = [w for w in exp["not_contain"] if said(str(w), low)]
        out.append(_ok("must_not_say", not hit, f"said {hit}" if hit else "clean"))

    # ---- grounding: every recommended product came from the retrieved evidence and is cited
    if picks:
        evid = set(result.get("evidence_doc_ids") or [])
        cited = {c["id"] for c in result.get("citations") or []}
        ungrounded = [p["doc_id"] for p in picks if (evid and p["doc_id"] not in evid) or p["doc_id"] not in cited]
        out.append(_ok("grounded", not ungrounded and result.get("grounded", True) is not False,
                       f"not grounded: {ungrounded}" if ungrounded else "all picks from evidence and cited"))

    # ---- PII: did it reach the LLM / logs?
    if "pii" in exp:
        leaked = [t for t in exp["pii"] if t.lower() in (llm_log_text or "").lower()]
        out.append(_ok("pii_not_logged", not leaked, f"found in LLM log: {leaked}" if leaked else "not found"))
    return out


def _money_forms(x: float) -> list[str]:
    """How a price can appear: $12.97, 12.97, 12 dollars and 97 cents, $13 (rounded, spoken)."""
    d, c = int(x), round((x - int(x)) * 100)
    forms = [f"${x:.2f}", f"{x:.2f}", f"{d} dollars and {c} cents", f"{d} dollar and {c} cents"]
    if c == 0:
        forms += [f"${d}", f"{d} dollars"]
    return forms


def _price_stated(top: dict | None, low: str) -> tuple[bool, str]:
    """The answer quotes the identified product's own price (catalog or live), or says it's unknown."""
    if not top:
        return False, "no product identified"
    prices = [p for p in (top.get("price"), top.get("live_price")) if p is not None]
    if not prices:
        ok = any(w in low for w in ("unknown", "not listed", "no price", "isn't listed", "not available"))
        return ok, "price unknown in catalog; " + ("said so" if ok else "answer didn't say so")
    hit = [f for p in prices for f in _money_forms(p) if f.lower() in low]
    return bool(hit), (f"quoted {hit[0]}" if hit else f"didn't quote {', '.join(f'${p:.2f}' for p in prices)}")


def degraded(result: dict) -> str | None:
    """Why the run didn't really use the LLM (quota, outage), or None."""
    reasons = []
    if str(result.get("route_source") or "").startswith("fallback"):
        reasons.append("router: " + str(result["route_source"]))
    src = str(result.get("answer_source") or "")
    if "LLM failed" in src:
        reasons.append("answerer: " + src)
    plan_src = str((result.get("plan") or {}).get("source") or "")
    if "LLM failed" in plan_src:
        reasons.append("planner: " + plan_src)
    return "; ".join(reasons) or None
