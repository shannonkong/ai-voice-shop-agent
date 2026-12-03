"""The Critic: rule-based checks on the Answerer's draft against the evidence.

Rules instead of a second LLM: they're exact, free, and testable, and they catch
exactly the failures the brief asks about (invented products or numbers,
unsupported claims, budget violations, unsafe advice, overlong speech).
`blocking` issues send the draft back to the Answerer once with the issue list;
if the retry still fails, the agent falls back to a template answer built
directly from the evidence.
"""
from __future__ import annotations

import re

from ..data.ingest import is_negated
from .safety import unsafe_advice

MAX_SPOKEN_WORDS = 45   # ~15 s at typical TTS speed (the prompt asks for <= 40)

# Phrases that claim a property, and the catalog tag that must back them up.
CLAIMS = {
    r"non[- ]?toxic": "non_toxic",
    r"plant[- ]based": "plant_based",
    r"biodegradable": "biodegradable",
    r"pet[- ](safe|friendly)|safe (for|around) pets": "pet_safe",
    r"(kid|child)[- ](safe|friendly)|safe (for|around) (kids|children)": "kid_safe",
    r"eco[- ]?friendly": "eco_friendly",
    r"fragrance[- ]free|unscented": "fragrance_free",
    r"ammonia[- ]free": "ammonia_free",
    r"bleach[- ]free": "bleach_free",
    r"disinfect": "disinfectant",
    r"cruelty[- ]free": "cruelty_free",
    r"hypoallergenic": "hypoallergenic",
}

_PRICE = re.compile(r"\$\s?(\d{1,5}(?:\.\d{1,2})?)")
_RATING = re.compile(r"(\d(?:\.\d)?)\s*(?:-\s*)?(?:stars?|★)", re.I)
_URL_OR_ID = re.compile(r"https?://|amz2023-|rev-[0-9a-f]{6,}|\[", re.I)
_BUDGET_WORDS = re.compile(r"\b(over|above|exceed\w*|more than|outside|beyond|no (\w+ )?(options?|products?) (under|below|within))\b", re.I)


_RELAX_WORDS = re.compile(r"\b(couldn'?t find|could not find|no exact|closest|not (listed|labeled|marked)|isn'?t (listed|labeled)|"
                          r"doesn'?t (list|mention|say)|don'?t (list|mention|say)|didn'?t find|none (are|is|were) (listed|labeled)|"
                          r"not specifically|broader|other (types|kinds)|multi-purpose instead|relaxed)\b", re.I)
# "None are listed as ammonia-free", "isn't labeled plant-based", "neither is non-toxic" are not claims.
_CLAIM_NEG = re.compile(r"\b(none|not|no|nothing|isn'?t|aren'?t|wasn'?t|weren'?t|neither|nor|never|without|doesn'?t|don'?t|"
                        r"didn'?t|couldn'?t|can'?t|cannot|unable|haven'?t|hasn'?t|lacks?)\b", re.I)
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_COUNT = re.compile(r"\b(one|two|three|four|five|\d)\s+(?:more\s+)?(alternatives?|options?|picks?|products?|other options?)\b", re.I)


def cited_ids(text: str) -> list[str]:
    """IDs inside [...] citations, including grouped ones like [amz2023-X, rev-abc]."""
    out = []
    for group in re.findall(r"\[([^\]]+)\]", text or ""):
        out += [t for t in re.split(r"[,;\s]+", group) if t.startswith(("amz2023-", "rev-"))]
    return out


def _clause_before(sentence: str, pos: int) -> str:
    """Text from the start of the clause containing `pos` up to `pos` ('None of the products
    are listed as ammonia-free' -> the negation is in the same clause, however far back)."""
    head = sentence[:pos]
    cut = max(head.rfind(x) for x in (";", ":", " but ", " however ", " although ", " while "))
    return head[cut + 1:] if cut >= 0 else head


def _sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+", text or "") if x.strip()]


def _products_in(sentence: str, products: dict, picked: list[dict]) -> list[dict]:
    """Which products a sentence talks about: cited [doc_id]s, else picks named by brand,
    else (for a generic sentence like 'All three are plant-based') the picks themselves."""
    ids = [i for i in cited_ids(sentence) if i in products]
    if ids:
        return [products[i] for i in ids]
    low = sentence.lower()
    named = [p for p in picked if (p.get("brand") or "").strip() and (p["brand"].lower() in low)]
    return named or picked


def _issue(code: str, detail: str, blocking: bool = True) -> dict:
    return {"code": code, "detail": detail, "blocking": blocking}


def check(draft: dict, evidence: dict, route: dict) -> dict:
    products = {p["doc_id"]: p for p in evidence.get("candidates", [])}
    picks = draft.get("picks") or []
    spoken = draft.get("spoken_summary") or ""
    text = draft.get("answer_text") or ""
    every_text = " ".join([spoken, text] + [p.get("reason", "") for p in picks])
    cons = (route or {}).get("constraints") or {}
    issues: list[dict] = []
    product_mode = route.get("intent") not in ("safety_question",)

    # 1. Grounding: picks and citations must exist in the evidence.
    if product_mode and products and not picks:
        issues.append(_issue("no_picks", "Evidence has products but the draft picks none."))
    if len(picks) > 3:
        issues.append(_issue("too_many_picks", "Pick at most 3 products."))
    for p in picks:
        prod = products.get(p.get("doc_id"))
        if not prod:
            issues.append(_issue("unknown_doc_id", f"{p.get('doc_id')} is not in the evidence."))
            continue
        own_reviews = {r["review_id"] for r in prod.get("review_snippets", [])}
        for rid in p.get("review_ids") or []:
            if rid not in own_reviews:
                issues.append(_issue("unknown_review_id", f"{rid} is not a review of {p['doc_id']}."))
        # 2. Unsupported property claims in this pick's reason.
        tags = set(prod.get("attributes") or [])
        for pat, tag in CLAIMS.items():
            if re.search(pat, p.get("reason", ""), re.I) and tag not in tags:
                issues.append(_issue("unsupported_claim",
                                     f"Reason for {p['doc_id']} claims '{tag.replace('_', ' ')}' but the listing doesn't."))
    all_reviews = {r["review_id"] for prod in products.values() for r in prod.get("review_snippets") or []}
    for cited in set(cited_ids(text)):
        if (cited.startswith("amz2023-") and cited not in products) or (cited.startswith("rev-") and cited not in all_reviews):
            issues.append(_issue("unknown_citation", f"[{cited}] is not in the evidence."))

    # 2b. Property claims anywhere in the on-screen text or the spoken summary, sentence by
    # sentence, checked against the product(s) that sentence is about.
    picked = [products[p["doc_id"]] for p in picks if p.get("doc_id") in products]
    for where, body in (("answer_text", text), ("spoken_summary", spoken)):
        for sent in _sentences(body):
            about = _products_in(sent, products, picked)
            if not about:
                continue
            for pat, tag in CLAIMS.items():
                for m in re.finditer(pat, sent, re.I):
                    if is_negated(sent, m.start(), m.end()) or _CLAIM_NEG.search(_clause_before(sent, m.start())):
                        continue
                    if not any(tag in (prod.get("attributes") or []) for prod in about):
                        names = ", ".join(prod.get("brand") or prod["doc_id"] for prod in about)
                        issues.append(_issue("unsupported_claim",
                                             f"{where} says '{m.group(0)}' about {names}, but the listing has no '{tag}' tag: "
                                             f"\"{sent[:120]}\""))
                    break

    # 3. Numbers must come from the evidence (or the user's own budget).
    allowed_prices = {round(x, 2) for x in (cons.get("max_price"), cons.get("min_price")) if x is not None}
    allowed_ratings = set()
    for prod in products.values():
        for x in (prod.get("price"), prod.get("price_per_oz"), (prod.get("live") or {}).get("price")):
            if x is not None:
                allowed_prices.add(round(float(x), 2))
        if prod.get("rating") is not None:
            allowed_ratings.add(round(float(prod["rating"]), 1))
    for m in _PRICE.finditer(every_text):
        v = round(float(m.group(1)), 2)
        if not any(abs(v - a) <= 0.011 for a in allowed_prices):
            issues.append(_issue("unsupported_price", f"${m.group(1)} doesn't match any price in the evidence."))
    for m in _RATING.finditer(every_text):
        v = round(float(m.group(1)), 1)
        if 1 <= v <= 5 and v not in allowed_ratings:
            issues.append(_issue("unsupported_rating", f"{m.group(1)} stars doesn't match any rating in the evidence."))

    # 4. Constraints: budget and avoided hazards.
    max_price = cons.get("max_price")
    avoid = set(cons.get("avoid_hazards") or [])
    for p in picks:
        prod = products.get(p.get("doc_id"))
        if not prod:
            continue
        price = prod.get("price") if prod.get("price") is not None else (prod.get("live") or {}).get("price")
        if max_price is not None and price is not None and price > max_price + 0.005 and not evidence.get("budget_relaxed"):
            issues.append(_issue("over_budget", f"{p['doc_id']} costs ${price:.2f}, over the ${max_price:g} budget."))
        bad = avoid & set(prod.get("hazards") or [])
        if bad:
            issues.append(_issue("avoided_hazard", f"{p['doc_id']} has {', '.join(sorted(bad))}, which the user wants to avoid."))
    if evidence.get("budget_relaxed") and picks and not _BUDGET_WORDS.search(spoken + " " + text):
        issues.append(_issue("budget_not_disclosed", "Nothing fit the budget; the answer must say the picks are over budget."))

    # 5. Safety: no affirmative chemical-mixing advice anywhere.
    for frag in unsafe_advice(every_text):
        issues.append(_issue("unsafe_advice", f"Possible chemical-mixing advice: '{frag[:80]}'."))

    # 5b. Relaxed requirements must be disclosed (e.g. "ammonia-free" or the category was dropped).
    disclosable = [r for r in evidence.get("relaxations") or [] if "budget" not in r and "unknown price" not in r]
    if picks and disclosable and not _RELAX_WORDS.search(spoken + " " + text):
        issues.append(_issue("relaxation_not_disclosed",
                             "Filters were relaxed (" + "; ".join(disclosable) + "); the answer must say which "
                             "requirement couldn't be fully met."))

    # 5c. A low-star review can't be cited as support for a pick.
    for p in picks:
        prod = products.get(p.get("doc_id")) or {}
        stars = {r["review_id"]: r.get("stars") for r in prod.get("review_snippets") or []}
        for rid in p.get("review_ids") or []:
            if stars.get(rid) is not None and stars[rid] <= 2:
                issues.append(_issue("negative_review_as_support",
                                     f"{rid} is a {stars[rid]:g}-star review; don't cite it as support for {p['doc_id']}."))

    # 5d. Counts said aloud or on screen must match the number of picks.
    n = len(picks)
    for m in _COUNT.finditer(spoken + " " + text):
        said = _NUM.get(m.group(1).lower(), None) if not m.group(1).isdigit() else int(m.group(1))
        expected = n - 1 if m.group(2).lower().startswith(("alternative", "other")) else n
        if said is not None and n and said != expected:
            issues.append(_issue("count_mismatch", f"Says '{m.group(0)}' but there are {n} pick(s)."))

    # 6. Speech quality.
    words = len(spoken.split())
    if words > MAX_SPOKEN_WORDS:
        issues.append(_issue("spoken_too_long", f"Spoken summary is {words} words; keep it under 40 (~15 s)."))
    if _URL_OR_ID.search(spoken):
        issues.append(_issue("spoken_has_ids", "Spoken summary must not contain URLs, doc_ids, review ids or brackets."))
    if not spoken.strip():
        issues.append(_issue("empty_spoken", "Spoken summary is empty."))

    blocking = [i for i in issues if i["blocking"]]
    return {"passed": not blocking, "issues": issues, "checked": {
        "picks": len(picks), "spoken_words": words, "prices_checked": len(_PRICE.findall(every_text))}}
