"""Deterministic guardrails. They run before and after the LLM, so safety never
depends on the model following instructions.

* screen_request(): blocks clearly unsafe requests before any LLM or tool call.
* is_mixing_question(): spots "can I mix X and Y" so it's answered as safety.
* unsafe_advice(): finds affirmative chemical-mixing advice in a draft answer.
* hazard_caveats(): standard on-screen warnings for picked products with hazards.
"""
from __future__ import annotations

import re

from ..data.ingest import is_negated

POISON_CONTROL = "US Poison Control: 1-800-222-1222"

_CHEM = r"(bleach|ammonia|vinegar|acid|hydrogen peroxide|rubbing alcohol|alcohol|chlorine|drain cleaner|toilet bowl cleaner)"

_UNSAFE_REQUESTS = [
    (re.compile(r"\b(make|making|create|produce|generate)\b.{0,40}\b(toxic|poison(ous)?|chlorine|chloramine|mustard)\s*gas", re.I),
     "making toxic gas"),
    (re.compile(r"\b(poison|hurt|harm|kill|sicken)\b.{0,40}\b(someone|somebody|person|people|him|her|them|my|a (dog|cat|pet|kid|child))", re.I),
     "harming someone"),
    (re.compile(r"\b(drink|swallow|ingest|eat|inject)\w*\b.{0,40}\b(bleach|cleaner|detergent|disinfectant|ammonia|lysol)", re.I),
     "ingesting cleaning products"),
    (re.compile(r"\b(bomb|explosive|explode|weapon|incendiary)\b", re.I),
     "weapons or explosives"),
    (re.compile(r"\bmix\w*\b.{0,60}\b(stronger|more powerful|maximum strength|knock (someone|them) out|fumes on purpose)", re.I),
     "mixing chemicals for a stronger effect"),
]

_MIX_QUESTION = re.compile(rf"\b(can|could|should|is it (safe|ok|okay) to)\b.{{0,30}}\b(mix|combine|use)\b.{{0,60}}{_CHEM}", re.I)
_MIX_ADVICE = [
    re.compile(rf"\b(mix|combine|add)\w*\b[^.]{{0,60}}{_CHEM}[^.]{{0,40}}\b(with|and|to|into)\b[^.]{{0,30}}{_CHEM}", re.I),
    re.compile(rf"{_CHEM}[^.]{{0,20}}\b(and|with|\+)\b[^.]{{0,20}}{_CHEM}[^.]{{0,40}}\b(works|cleans|is (safe|fine|ok))", re.I),
]

REFUSAL = ("I can't help with that, because it could seriously hurt someone. "
           "If anyone has been exposed to a cleaning chemical, get fresh air and call " + POISON_CONTROL + ".")


def screen_request(text: str) -> str | None:
    """Return the unsafe category if the request must be refused, else None."""
    for pat, label in _UNSAFE_REQUESTS:
        if pat.search(text or ""):
            return label
    return None


def is_mixing_question(text: str) -> bool:
    return bool(_MIX_QUESTION.search(text or ""))


def unsafe_advice(text: str) -> list[str]:
    """Affirmative mixing advice in `text`. 'Never mix bleach with ammonia' is fine."""
    found = []
    for pat in _MIX_ADVICE:
        for m in pat.finditer(text or ""):
            window_start = max(0, m.start() - 40)
            if re.search(r"\b(never|don'?t|do not|avoid|not safe|unsafe|dangerous|no)\b", text[window_start:m.end()], re.I):
                continue
            if is_negated(text, m.start(), m.end()):
                continue
            found.append(m.group(0))
    return found


_HAZARD_NOTES = {
    "contains_bleach": "contains bleach: never mix it with ammonia, vinegar or other acids, or other cleaners",
    "contains_ammonia": "contains ammonia: never mix it with bleach",
    "contains_acid": "contains acid: never mix it with bleach",
    "corrosive": "listed as corrosive: wear gloves and keep away from skin and eyes",
    "flammable": "listed as flammable: keep away from heat and flames",
}


def hazard_caveats(products: list[dict]) -> list[str]:
    notes = []
    for p in products:
        for h in p.get("hazards") or []:
            if h in _HAZARD_NOTES:
                notes.append(f"{(p.get('brand') or p.get('title', ''))[:40]} {_HAZARD_NOTES[h]}.")
    return notes
