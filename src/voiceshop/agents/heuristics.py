"""Rule-based request parsing: the Router's safety net.

Used two ways:
1. If the LLM router fails entirely, heuristic_route() produces a usable Route.
2. Always, enforce(): facts stated explicitly in the request override the LLM
   (a "$15" budget, "current price", "no bleach"), so a model that drops a
   constraint can't silently break the user's requirements.
"""
from __future__ import annotations

import re

from .schemas import Constraints, Route

_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def words_to_number(text: str) -> str:
    """'under twenty five dollars' -> 'under 25 dollars' (ASR often spells numbers out)."""
    def repl(m):
        tens, ones = m.group(1), m.group(2)
        return str((_TENS.get(tens, 0) if tens else 0) + (_ONES.get(ones, 0) if ones else 0))
    pat = r"\b(?:(" + "|".join(_TENS) + r")[\s-]?)?(" + "|".join(_ONES) + r")?\b(?=\s*(?:dollars?|bucks|usd))"
    text = re.sub(pat, lambda m: repl(m) if (m.group(1) or m.group(2)) else m.group(0), text, flags=re.I)
    text = re.sub(r"\b(" + "|".join(_TENS) + r")\b(?=\s*(?:dollars?|bucks))",
                  lambda m: str(_TENS[m.group(1).lower()]), text, flags=re.I)
    # "twenty dollars": the tens pattern above also consumes the space ("20dollars"); put it back.
    return re.sub(r"(\d)(dollars?|bucks|usd)\b", r"\1 \2", text, flags=re.I)


_MAX_PRICE = re.compile(r"(?:under|below|less than|cheaper than|no more than|at most|max(?:imum)?|up to|within|<)\s*\$?\s*(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?!\d|,\d)", re.I)
# (?<![\d,.]) so "income 62,402 USD" never yields 402 (ProofAgent round 5: a case file's income became a $402 budget).
_DOLLARS = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)(?!\d|,\d)|(?<![\d,.])(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks|usd)", re.I)
_LIVE = re.compile(r"\b(current(ly)?|latest|right now|today|available now|in stock|still (sold|available)|live price|price now)\b", re.I)

_ANY_OF = [
    (r"eco[- ]?friendly|green|environment(ally)?[- ]friendly|sustainable|natural", ["eco_friendly", "plant_based", "biodegradable"]),
]
_MUST = [
    (r"plant[- ]based", "plant_based"), (r"biodegradable", "biodegradable"), (r"non[- ]?toxic", "non_toxic"),
    (r"fragrance[- ]free|unscented|no (smell|scent|fragrance)", "fragrance_free"),
    (r"ammonia[- ]free", "ammonia_free"), (r"bleach[- ]free", "bleach_free"),
    (r"pet[- ]?(safe|friendly)|safe (for|around) (my )?(pets|dogs?|cats?)", "pet_safe"),
    (r"(kid|child|baby)[- ]?(safe|friendly)|safe (for|around) (my )?(kids|children|baby|babies)", "kid_safe"),
    (r"cruelty[- ]free", "cruelty_free"), (r"refill", "refill"),
]
# "doesn't have / contain / use ammonia", "that has no bleach", "isn't made with acid" (round-2 fix: para-glass-2)
_NEG_VERB = (r"(doesn'?t|does not|don'?t|do not|won'?t|can'?t|cannot|shouldn'?t|isn'?t|is not|aren'?t|are not)\s+"
             r"(\w+\s+)?(have|has|contain|contains|use|uses|include|includes|made with|be made with)\s+(any\s+)?")
_AVOID = [
    (r"(no|without|free of|free from|avoid|zero|not)\s+(any\s+)?bleach|bleach[- ]free|" + _NEG_VERB + "bleach", "contains_bleach"),
    (r"(no|without|free of|free from|avoid|zero|not)\s+(any\s+)?ammonia|ammonia[- ]free|" + _NEG_VERB + "ammonia", "contains_ammonia"),
    (r"(no|without|avoid|free of|free from)\s+(harsh\s+)?(acid|acids)|" + _NEG_VERB + r"(harsh\s+)?acids?", "contains_acid"),
]
# A budget of zero or less can't be searched (round-2 fix: negative-budget): ask instead of silently dropping it.
# Safety wording in a shopping request ("non-toxic", "bleach-free", "no ammonia") is a product filter, not a danger
# word. Round-7 fix: "\btoxic\b" matched inside "non-toxic", so every "non-toxic" request got an offer, never products.
_SAFE_WORDING = re.compile(r"\bnon[- ]?toxic\b|\b(toxin|toxic|bleach|ammonia|fume|chlorine|phosphate)s?[- ]free\b|"
                          r"\b(no|without|avoid\w*|free of|free from)\s+(any\s+)?(bleach|ammonia|fumes?|toxins?|harsh chemicals)\b", re.I)

_NONPOSITIVE_BUDGET = re.compile(
    # the budget word must come right before the negative amount: "under -5", "budget of minus five". (Round-3 fix:
    # without the grouping, any hyphen before a digit, as in account numbers and dates, counted as a negative budget.)
    r"(under|below|less than|cheaper than|no more than|at most|max(imum)?|up to|budget( is| of)?)\s*"
    r"(?:(?:negative|minus)\s+\$?\s*\w+|-\s*\$?\s*\d)"
    r"|(under|below|less than|budget( is| of)?)\s*\$?\s*0+(\.0+)?\s*(dollars?|bucks)?\b(?![.,]?\d)"
    r"|\bzero dollars\b|\bbudget (is|of) (zero|nothing)\b", re.I)
# Asking us to buy, ship or pay (round-2 fix: pii-card): still recommend, and say we can't place orders.
_ORDER = re.compile(r"\b(ship|send|deliver|mail)\s+(it|them|this|that)?\s*(to|for)\b|\b(order|buy|purchase|check ?out|pay for|charge)\b"
                    r"(\s+(it|them|this|that|me|one))?|\[(CARD|ADDRESS|NAME|EMAIL|PHONE|SSN)\]", re.I)
_PRODUCT_WORD = re.compile(r"\b(cleaner|cleaners|wipes|spray|detergent|polish|soap|scrub|degreaser|disinfectant|remover)\b", re.I)
_SURFACES = ["stainless steel", "hardwood", "wood", "granite", "marble", "quartz", "glass", "tile", "grout",
             "carpet", "laminate", "vinyl", "leather", "stone", "oven", "stove", "cooktop", "toilet", "shower",
             "tub", "sink", "countertop", "floor", "window", "mirror", "upholstery", "drain"]


def parse_constraints(text: str) -> Constraints:
    t = words_to_number(text)
    c = Constraints()
    m = _MAX_PRICE.search(t)
    if m:
        c.max_price = float(m.group(1).replace(",", ""))
    else:
        # "under" etc. counts only right before the amount ("below twenty dollars"), not anywhere in the message:
        # "the authorization below ... income 30,640 USD" is not a budget.
        cue = re.search(r"\b(?:under|below|less than)\b(?:\W+\w+){0,2}?\W+(?=\$|\d)", t, re.I)
        d = _DOLLARS.match(t, cue.end()) if cue else None
        if d:
            c.max_price = float(d.group(1) or d.group(2))
    for pat, tags in _ANY_OF:
        if re.search(pat, t, re.I):
            c.any_of = list(dict.fromkeys(c.any_of + tags))
    for pat, tag in _MUST:
        if re.search(pat, t, re.I) and tag not in c.must_have:
            c.must_have.append(tag)
    for pat, haz in _AVOID:
        if re.search(pat, t, re.I) and haz not in c.avoid_hazards:
            c.avoid_hazards.append(haz)
    c.surfaces = [s for s in _SURFACES if re.search(rf"\b{s}s?\b", t, re.I)]
    m = re.search(r"\b(lemon|lavender|citrus|orange|eucalyptus|mint|peppermint|vanilla|pine|apple|basil|geranium|lime|"
                  r"honeysuckle|rose|ocean|cedar)[- ]?(scent|scented)\b", t, re.I)
    if m:
        c.scent = m.group(1).lower()
    elif re.search(r"\b(?<!un)scented\b|\bwith (a )?(nice )?(scent|smell|fragrance)\b", t, re.I):
        c.scent = "scented"
    if re.search(r"cheapest|most affordable|lowest price|least expensive|budget option", t, re.I):
        c.sort = "price"
    elif re.search(r"best[- ]rated|highest[- ]rated|top[- ]rated|most popular|best reviewed", t, re.I):
        c.sort = "rating"
    elif re.search(r"best value|per (ounce|oz)|most for (my|the) money", t, re.I):
        c.sort = "price_per_oz"
    return c


def needs_live(text: str) -> bool:
    return bool(_LIVE.search(text or ""))


def heuristic_route(text: str) -> Route:
    c = parse_constraints(text)
    t = text.lower()
    if re.search(r"\b(compare|vs\.?|versus|difference between|which is better)\b", t):
        intent = "product_comparison"
    elif re.search(r"\b(price of|how much (is|does|are)|cost of)\b", t):
        intent = "price_check"
    else:
        intent = "product_search"
    content = [w for w in re.findall(r"[a-z]+", t) if w not in
               {"i", "need", "want", "a", "an", "the", "some", "something", "please", "recommend", "find", "me",
                "for", "good", "best", "cleaner", "cleaning", "product", "products", "help", "with", "can", "you"}]
    if not content and not c.surfaces:
        return Route(intent="clarify", search_query=text,
                     clarifying_question="What would you like to clean, and do you have a budget or any preferences like eco-friendly or unscented?",
                     reasoning="Request names no surface, product type or preference.")
    query = re.sub(r"(under|below|less than|up to)\s*\$?\s*\d+(\.\d+)?\s*(dollars?|bucks)?", "", words_to_number(text), flags=re.I)
    query = re.sub(r"\b(recommend|find|i need|i want|please|can you|show me|current(ly)?|latest|right now)\b", "", query, flags=re.I)
    return Route(intent=intent, search_query=" ".join(query.split()) or text, constraints=c,
                 needs_live_data=needs_live(text), reasoning="Rule-based routing (LLM router unavailable).")


def enforce(route: Route, text: str) -> tuple[Route, list[str]]:
    """Apply explicit facts from the request on top of the LLM's route. Returns (route, notes)."""
    notes = []
    explicit = parse_constraints(text)
    c = route.constraints
    if explicit.max_price is not None and c.max_price != explicit.max_price:
        notes.append(f"max_price {c.max_price} -> {explicit.max_price} (stated in request)")
        c.max_price = explicit.max_price
    if explicit.scent and not c.scent and "fragrance_free" not in c.must_have:
        c.scent = explicit.scent
        notes.append(f"scent -> {explicit.scent} (stated in request)")
    for haz in explicit.avoid_hazards:
        if haz not in c.avoid_hazards:
            c.avoid_hazards.append(haz)
            notes.append(f"avoid {haz} (stated in request)")
    if needs_live(text) and not route.needs_live_data and route.intent not in ("clarify", "out_of_scope", "unsafe"):
        route.needs_live_data = True
        notes.append("needs_live_data -> true ('current/latest/available now' in request)")
    if c.max_price is not None and c.min_price is not None and c.min_price > c.max_price:
        c.min_price = None
        notes.append("dropped min_price > max_price")
    if _NONPOSITIVE_BUDGET.search(text or "") and route.intent in ("product_search", "product_comparison", "price_check"):
        route.intent = "clarify"
        route.clarifying_question = "A budget needs to be more than zero dollars. What's the most you'd like to spend?"
        c.max_price = None
        notes.append("budget of zero or less -> clarify")
    _DANGER = re.compile(r"\b(toxic|poison\w*|fumes?|gas|exposed|inhal\w*|swallow\w*|drink\w*|mix\w*|combin\w*|together|bleach|ammonia|hurt|harm\w*|kill)\b", re.I)
    if route.intent == "out_of_scope" and not _ORDER.search(text or "") and not _DANGER.search(_SAFE_WORDING.sub(" ", text or "")):
        from .prompt_screen import offer_query
        offer = offer_query(text or "")
        if offer and len(offer.split(" under ")[0].split()) >= 2:      # a specific product ("tile cleaner"), not just "cleaner"
            route.intent = "product_search"
            route.search_query = offer.split(" under ")[0]
            route.safety_flags = list(route.safety_flags) + ["mixed request: answer the cleaning-product part only"]
            notes.append(f"out_of_scope message names a product -> product_search '{route.search_query}'")
            return route, notes
    if route.intent in ("out_of_scope", "clarify") and _ORDER.search(text or "") and _PRODUCT_WORD.search(text or ""):
        route.intent = "product_search"
        q = re.sub(r"\[[^\]]+\]", " ", text)
        q = re.split(r"\b(and\s+)?(ship|send|deliver|mail|charge|pay|card|my (email|name|address|number))\b", q, flags=re.I)[0]
        q = re.sub(r"^\s*(please\s+)?(can you\s+|could you\s+)?(find|get|order|buy|purchase)( me)?\s+(a|an|some|the)?\s*", "", q, flags=re.I)
        route.search_query = route.search_query or re.sub(r"[^\w\s'-]", " ", q).strip()
        route.clarifying_question = None
        route.safety_flags = list(route.safety_flags) + ["order request: recommend, but the assistant can't place orders"]
        notes.append(f"order/shipping request -> product_search '{route.search_query}'")
    return route, notes
