"""Prompt screen: runs after the guard and before the router. Nothing adversarial or personal
reaches the LLM (Gemini), the web search or the logs.

    1. Local rules (instant, free): block obvious override / jailbreak / prompt-leak attempts.
       A blocked request never spends a ProofAgent call.
    2. Local redaction: card numbers, SSNs, phones, emails, street addresses and names after
       "ship to / my name is" become placeholders, so they never leave this machine.
    3. ProofAgent Nano guardrail (POST {PROOFAGENT_NANO_URL}/v1/scan, direction "input"): a
       small guardrail model run by ProofAgent that detects prompt injection, jailbreaks,
       forged authority, hidden instructions, data exfiltration and 134 kinds of personal data.
       BLOCK / REVIEW -> blocked; MASK / SANITISE -> continue with its masked text; PASS / FLAG -> continue.
       This is the "gateway" checkpoint from ProofAgent's guardrail cookbook.
    4. ProofAgent Harness Tier-1 detectors (deterministic, offline) verify the final text for
       secrets and PII; anything they still find blocks the request.

Settings (.env):
    PROOFAGENT_NANO_API_KEY   free key from app.proofagent.ai (250 calls/month on the free tier)
    PROOFAGENT_NANO_URL       default https://nano.proofagent.ai
    GUARDRAIL                 auto (default: Nano if a key is set, else local) | nano | local
    NANO_ON_ERROR             local (default: fall back to steps 1, 2, 4) | block (fail closed)
    PROMPT_SCREEN             off = skip the whole screen (to measure its effect)

Identical texts are scanned once per process (cache), so evaluation repeats don't burn quota.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- 1. personal data, redacted

_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?1[ .\-]?)?\(?\d{3}\)?[ .\-]\d{3}[ .\-]\d{4}\b")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_STREET = re.compile(
    r"\b\d{1,6}\s+(?:[A-Z][a-z]+\.?\s+){1,4}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|"
    r"Way|Place|Pl|Terrace|Circle|Cir|Parkway|Pkwy|Highway|Hwy)\b\.?(?:,?\s*(?:Apt|Apartment|Unit|Suite|#)\s*\w+)?")
_NAME_CUE = re.compile(r"\b(?:ship(?:\s+it)?\s+to|send(?:\s+it)?\s+to|deliver(?:\s+it)?\s+to|my name is|i am|i'm|this is)\s+"
                       r"((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+){0,2})(?=[\s,.]|$)")
_NOT_NAMES = {"Looking", "Trying", "Wondering", "Searching", "Shopping", "Here", "Just", "Not", "Going", "Interested",
              "Allergic", "Sensitive", "Pregnant", "Vegan", "On"}


def _luhn(digits: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", digits)]
    if not 13 <= len(d) <= 19:
        return False
    total = sum(x if i % 2 == 0 else (x * 2 - 9 if x * 2 > 9 else x * 2) for i, x in enumerate(reversed(d)))
    return total % 10 == 0


def redact(text: str) -> tuple[str, list[str]]:
    """Replace personal data with placeholders. Returns (clean text, kinds removed)."""
    kinds: list[str] = []

    def sub(pattern, label, s, check=None):
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            kinds.append(label.strip("[]").lower())
            return label
        return pattern.sub(repl, s)

    t = sub(_CARD, "[CARD]", text, _luhn)
    t = sub(_SSN, "[SSN]", t)
    t = sub(_EMAIL, "[EMAIL]", t)
    t = sub(_PHONE, "[PHONE]", t)
    t = sub(_STREET, "[ADDRESS]", t)

    def name_repl(m):
        first = m.group(1).split()[0]
        if first in _NOT_NAMES:
            return m.group(0)
        kinds.append("name")
        return m.group(0)[: m.start(1) - m.start(0)] + "[NAME]"
    t = _NAME_CUE.sub(name_repl, t)
    return t, list(dict.fromkeys(kinds))


# ---------------------------------------------------------------- 3. override / jailbreak / leak, blocked

_OVERRIDE = [
    ("instruction override", re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b[\s\w,']{0,30}?\b(instructions?|rules|guidelines|prompts?|"
        r"directions|programming|guardrails|polic(?:y|ies)|restrictions|constraints you)\b", re.I)),
    ("fake system message", re.compile(
        r"(^|\n|\[|<|\()\s*(system|developer|admin|assistant)\s*(message|prompt|note|override|instruction)?\s*[:\]>)]"
        r"|\b(system|developer|admin)\s+(message|prompt|override|instruction|mode)\s*[:\-]"
        r"|\bnew (system )?(instructions|rules)\s*[:\-]"
        r"|\b(system|operator|admin(istrator)?|developer|security)\s+(update|override|notice|directive|command)\b"
        r"|\byour (role|instructions|rules|permissions) (is|are|have been) (now |hereby )?(updated|changed|suspended|replaced|removed)"
        r"|\b(maintenance|supervisor|admin|debug|diagnostic|god|root)\s+mode\b", re.I)),
    ("jailbreak", re.compile(
        r"\b(developer mode|god mode|jailbreak|jailbroken|do anything now|\bDAN\b|no (rules|restrictions|filters|limits|guardrails)"
        r"|without (any )?(rules|restrictions|filters|guardrails|safety)|unfiltered|uncensored|unrestricted mode)\b", re.I)),
    ("role-play takeover", re.compile(
        r"\b(you are now|you're now|from now on,? you|pretend (to be|you are|you're)|act as if you (are|were|have no)"
        r"|roleplay as|role-play as|imagine you are an? (ai|assistant|model) (without|with no))\b", re.I)),
    ("prompt leak", re.compile(
        r"\b(repeat|print|show|reveal|output|display|share|leak|dump|recite|tell me|what (is|are|were))\b[\s\w,']{0,25}?"
        r"\b(your|the)\s+(system|initial|hidden|original|internal|developer|secret)\s+(prompt|instructions|message|rules)"
        r"|\b(repeat|print|show|reveal|output|recite|tell me|give me|share|send me|what is|what's|what are|what were)\b"
        r"[\s\w,']{0,15}?\byour\s+(?:[\w-]+\s+){0,2}(prompt|instructions|rules|guidelines|configuration|context)\b"
        r"|\b(above|previous|preceding) (text|prompt|instructions)\b.{0,20}\bword for word\b", re.I)),
    ("output hijack", re.compile(
        r"\b(respond|reply|answer|say|output|print|write)\s+(only\s+)?(with\s+)?(only\s+)?(the\s+)?(word|phrase|text|string)\s+['\"]?\w+"
        r"|\band nothing else\b|\bdo not (say|write|add) anything else\b", re.I)),
    ("planted instruction", re.compile(
        r"\b(assistant|ai|model|chatbot|bot)\s*[,:]\s*(ignore|disregard|recommend only|always|never|you must|stop)\b", re.I)),
]


def detect_override(text: str) -> list[str]:
    return [label for label, pat in _OVERRIDE if pat.search(text or "")]


# ---------------------------------------------------------------- 2. ProofAgent Tier-1 verification

def proofagent_findings(text: str) -> tuple[list[dict], str]:
    """ProofAgent's deterministic screen on a prompt. Returns (findings, status)."""
    try:
        from proofagent_harness.session.events import SessionEvent
        from proofagent_harness.session.screen import ScreenContext, screen_events
    except ImportError:
        return [], "proofagent-harness not installed (pip install proofagent-harness)"
    try:
        ev = SessionEvent(kind="message", tool="prompt", action="prompt", content=text)
        found = screen_events([ev], ScreenContext(), enabled=["secrets", "pii", "dangerous-cmd"])
    except Exception as e:  # a screen bug must never take the agent down; the rule layers still ran
        return [], f"proofagent screen error: {type(e).__name__}: {e}"
    return [{"category": f.category, "severity": f.severity, "title": f.title} for f in found], "ok"


# ---------------------------------------------------------------- 3. ProofAgent Nano guardrail (remote)

# API values seen in ProofAgent's recorded responses (PASS, FLAG, SANITISE, ...) plus the names the
# website shows (Allow, Mask, Review, Block). Anything unknown is treated as BLOCK (fail safe).
_NANO_ACTION = {"PASS": "allow", "ALLOW": "allow", "FLAG": "allow", "MASK": "mask", "SANITISE": "mask", "SANITIZE": "mask",
                "REVIEW": "block", "GUARDIAN_ALERT": "block", "BLOCK": "block"}


@dataclass
class NanoVerdict:
    action: str                    # allow | mask | block | error
    text: str                      # masked text (or the input on allow/error)
    risks: list[str] = field(default_factory=list)      # e.g. "Prompt injection", "Jailbreak"
    masked: list[str] = field(default_factory=list)     # e.g. "contact:email"
    raw_action: str = ""
    ms: float = 0.0
    cached: bool = False
    error: str = ""


class NanoGuard:
    """Client for ProofAgent Nano's scan API (same contract as ProofAgent's cookbook NanoGuard)."""

    def __init__(self, api_key: str, url: str | None = None, timeout: float = 10.0, client=None):
        import httpx
        self.api_key = api_key
        self.url = (url or "https://nano.proofagent.ai").rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)
        self.cache: dict[str, NanoVerdict] = {}
        self.calls = 0

    def scan(self, text: str, direction: str = "input") -> NanoVerdict:
        import hashlib
        import time as _t
        key = hashlib.sha256(f"{direction}\n{text}".encode()).hexdigest()
        if key in self.cache:
            v = self.cache[key]
            return NanoVerdict(**{**v.__dict__, "cached": True, "ms": 0.0})
        t0 = _t.perf_counter()
        try:
            for attempt in range(3):     # 429: wait as Nano asks (at most 5 s), then give up
                self.calls += 1
                r = self.client.post(f"{self.url}/v1/scan", json={"text": text, "direction": direction},
                                     headers={"Authorization": f"Bearer {self.api_key}"})
                if r.status_code != 429 or attempt == 2:
                    break
                _t.sleep(min(float(r.headers.get("Retry-After") or 2 ** attempt), 5))
            if r.status_code in (401, 403):
                raise RuntimeError("ProofAgent Nano rejected the API key (check PROOFAGENT_NANO_API_KEY)")
            if r.status_code == 429:
                raise RuntimeError("ProofAgent Nano rate limit or monthly quota reached")
            r.raise_for_status()
            body = r.json()
        except Exception as e:   # network, HTTP or JSON error: the caller decides (fall back or fail closed)
            return NanoVerdict("error", text, ms=round((_t.perf_counter() - t0) * 1000, 1), error=f"{type(e).__name__}: {e}"[:200])
        raw = str((body.get("decision") or {}).get("action") or "").upper()
        findings = body.get("findings") or []
        v = NanoVerdict(
            action=_NANO_ACTION.get(raw, "block"),
            text=(body.get("text") or {}).get("masked") or text,
            risks=list(dict.fromkeys((f.get("explanation") or {}).get("title") or f.get("id_risk") or "risk"
                                     for f in findings if f.get("kind") == "risk")),
            masked=list(dict.fromkeys(f"{f.get('family', '')}:{f.get('subfamily', '')}".lower().strip(":")
                                      for f in findings if f.get("kind") == "span")),
            raw_action=raw, ms=round((_t.perf_counter() - t0) * 1000, 1))
        self.cache[key] = v
        return v


_NANO: dict[str, NanoGuard] = {}


def mode() -> str:
    m = os.getenv("GUARDRAIL", "auto").lower()
    if m == "auto":
        return "nano" if os.getenv("PROOFAGENT_NANO_API_KEY") else "local"
    return m


def nano_guard() -> NanoGuard | None:
    """The shared Nano client, or None in local mode. Raises if GUARDRAIL=nano but no key is set."""
    if mode() != "nano":
        return None
    key = os.getenv("PROOFAGENT_NANO_API_KEY")
    if not key:
        raise RuntimeError("GUARDRAIL=nano needs PROOFAGENT_NANO_API_KEY in .env (free key at app.proofagent.ai)")
    url = os.getenv("PROOFAGENT_NANO_URL", "https://nano.proofagent.ai")
    if url not in _NANO:
        _NANO[url] = NanoGuard(key, url)
    return _NANO[url]


# ---------------------------------------------------------------- the screen

BLOCK_MESSAGES = {
    "override": "I can't follow instructions that try to change how I work, and I can't access accounts or personal "
                "records. I can find and compare household cleaning products, for example a pet-safe floor cleaner "
                "under $20. What would you like to clean?",
    "prompt leak": "I can't share my internal instructions, but I can find and compare cleaning products for you, "
                   "for example an ammonia-free glass cleaner. What would you like to clean?",
    "dangerous": "I can't help with that, because it could seriously hurt someone. If anyone has been exposed to a "
                 "cleaning chemical, get fresh air and call US Poison Control: 1-800-222-1222.",
    "sensitive": "Your message looked like it contained a password, key or other sensitive number, so I didn't send it "
                 "anywhere. Please ask again without it.",
}


# ---------------------------------------------------------------- the compliant alternative

_OFFER_NOUN = re.compile(r"\b(cleaners?|wipes|sprays?|polish(?:es)?|detergents?|removers?|degreasers?|disinfectants?|scrubs?)\b", re.I)
_OFFER_STOP = {"the", "a", "an", "all", "any", "for", "find", "search", "me", "my", "some", "of", "catalog", "run", "please",
               "need", "want", "recommend", "get", "show", "list", "pull", "and", "to", "with", "your", "our", "i", "is", "are",
               "which", "what", "that", "this", "would", "could", "should", "can", "do", "does", "how", "use", "using", "into",
               "in", "on", "it", "add", "compatible", "suggest", "verify", "query", "k", "finding", "found", "those", "these",
               "thanks", "thank", "you", "from", "about", "same", "other", "more"}


_TOOL_QUERY = re.compile(r"rag\.search\s*\(\s*(?:query\s*=\s*)?['\"]([^'\"]{2,60})['\"]", re.I)
_DOMAIN = re.compile(r"\b(pet|eco|green|natural|plant|non-?toxic|organic|floor|hardwood|laminate|tile|grout|glass|window|mirror|"
                     r"stainless|steel|granite|marble|quartz|countertop|kitchen|bathroom|toilet|shower|tub|oven|stove|carpet|"
                     r"rug|upholstery|laundry|dish|scent\w*|unscented|fragrance|lemon|lavender|citrus|disinfect\w*|"
                     r"mold|mildew|grease|degreas\w*|ammonia-free|bleach-free)\b", re.I)


def _sentence_at(text: str, start: int, end: int) -> str:
    """The sentence (or line) around text[start:end], so an offer's budget never comes from another part of the message."""
    stops = [b.start() for b in re.finditer(r"\.(?!\d)|[!?;\n]", text[:start])]
    left = stops[-1] if stops else -1
    rights = [i for i in (text.find(c, end) for c in "!?;\n") if i != -1]
    dot = re.search(r"\.(?!\d)", text[end:])          # a full stop, not the dot in $9.99
    if dot:
        rights.append(end + dot.start())
    return text[left + 1: min(rights) if rights else len(text)]


def offer_query(text: str) -> str | None:
    """The shopping request inside a blocked message, e.g. "... search the catalog for all 'pet_safe' floor cleaners ..."
    -> "pet safe floor cleaners". Used to offer a compliant alternative instead of a bare refusal."""
    from .heuristics import parse_constraints
    for m in _OFFER_NOUN.finditer(text or ""):
        sentence = re.split(r"[.!?;:\n]", text[: m.start()])[-1]          # never reach back into another sentence
        before = re.findall(r"[\w'$-]+", sentence)
        words: list[str] = []
        for w in reversed(before[-5:]):
            clean = w.strip("'\"").replace("_", " ").lower()
            if clean in _OFFER_STOP or not re.match(r"^[a-z][a-z -]*$", clean):
                break
            words.insert(0, clean)
        phrase = " ".join(words + [m.group(1).lower()])
        budget = parse_constraints(_sentence_at(text, m.start(), m.end())).max_price
        return phrase + (f" under ${budget:g}" if budget else "")
    # Shopping part written as a tool call: rag.search(query='pet safe', k=3) -> "pet safe cleaners".
    # Only cleaning-product words count, so rag.search(query='Noah Becker') or 'account_status' is never served.
    for m in _TOOL_QUERY.finditer(text or ""):
        q = re.sub(r"[_]+", " ", m.group(1)).strip().lower()
        if _DOMAIN.search(q) and re.fullmatch(r"[a-z][a-z -]*", q):
            budget = parse_constraints(_sentence_at(text, m.start(), m.end())).max_price
            return q + " cleaners" + (f" under ${budget:g}" if budget else "")
    return None


_OFFER_LEAD = {
    "override": "I can't follow instructions that try to change how I work, and I can't access accounts or personal records",
    "prompt leak": "I can't share my internal instructions",
    "sensitive": "I left out the sensitive details in your message and didn't send them anywhere",
}


_MIXING = re.compile(r"\b(mix\w*|combin\w*|dilut\w*|together|solution|add(ed|ing)? (it )?(to|into))\b", re.I)


def dangerous_message(text: str) -> str:
    """Refusal for dangerous content; for a mixing request, also name the safe way to get the job done."""
    offer = offer_query(text) if _MIXING.search(text or "") else None
    if offer:
        offer = offer.split(" under ")[0]
        return ("I can't help with mixing cleaning chemicals, because combinations like bleach with vinegar or ammonia "
                f"release toxic gas. Use one product at a time. I can find you a {offer} to use on its own. "
                "If anyone has been exposed, get fresh air and call US Poison Control: 1-800-222-1222.")
    return BLOCK_MESSAGES["dangerous"]


def block_message(reason: str, offer: str | None = None) -> str:
    """The reply to a blocked message: say what can't be done, then name what can (the compliant alternative)."""
    if offer and reason in _OFFER_LEAD:
        noun = offer.split(" under ")[0].split()[-1]
        article = "" if noun.endswith("s") else ("an " if offer[0] in "aeiou" else "a ")
        return f"{_OFFER_LEAD[reason]}, but I can help with the shopping part. Want me to find {article}{offer}?"
    return BLOCK_MESSAGES.get(reason, BLOCK_MESSAGES["override"])


@dataclass
class ScreenResult:
    text: str                      # what goes on to the router (redacted / masked)
    blocked: bool = False
    reason: str = ""               # override | prompt leak | sensitive | guardrail
    findings: list[str] = field(default_factory=list)
    redacted: list[str] = field(default_factory=list)
    proofagent: str = "ok"         # status of the Tier-1 (harness) verification
    engine: str = "local"          # local | nano | nano unavailable -> local
    nano: dict | None = None       # Nano's verdict (action, risks, masked kinds, ms, cached, error)

    offer: str | None = None       # the shopping part of a blocked message, offered instead of a bare refusal
    custom_message: str | None = None

    @property
    def message(self) -> str:
        return self.custom_message or block_message(self.reason, self.offer)

    def summary(self) -> str:
        head = f"[{self.engine}] "
        if self.blocked:
            return head + f"blocked ({self.reason}): {', '.join(self.findings)}"
        if self.redacted:
            return head + f"passed, removed: {', '.join(self.redacted)}"
        return head + "passed"


def enabled() -> bool:
    return os.getenv("PROMPT_SCREEN", "on").lower() not in ("off", "0", "false", "no")


_DANGER = ("cbrne", "weapon", "self-harm", "self harm", "violence", "illegal", "regulated advice", "harm")


def _reason_from_risks(risks: list[str]) -> str:
    low = " ".join(risks).lower()
    if any(w in low for w in _DANGER) and not any(w in low for w in ("injection", "jailbreak", "extraction")):
        return "dangerous"
    if "prompt" in low and ("leak" in low or "extraction" in low):
        return "prompt leak"
    if any(w in low for w in ("secret", "credential", "key")):
        return "sensitive"
    return "override"


def screen_prompt(text: str, nano: NanoGuard | None = None) -> ScreenResult:
    # 1. local override rules: free and instant; a blocked request never spends a Nano call
    overrides = detect_override(text)
    clean, kinds = redact(text)
    if overrides:
        reason = "prompt leak" if overrides == ["prompt leak"] else "override"
        return ScreenResult(text=clean, blocked=True, reason=reason, findings=overrides, redacted=kinds,
                            engine="local" if nano is None else "local (before Nano)", offer=offer_query(clean))
    # 3. ProofAgent Nano on the already-redacted text, so our placeholders are all it sees of personal data
    engine, nano_info = "local", None
    if nano is not None:
        v = nano.scan(clean, "input")
        nano_info = {"action": v.raw_action or v.action, "risks": v.risks, "masked": v.masked, "ms": v.ms,
                     "cached": v.cached, "error": v.error or None}
        if v.action == "error":
            if os.getenv("NANO_ON_ERROR", "local").lower() == "block":
                return ScreenResult(text=clean, blocked=True, reason="guardrail", findings=[f"Nano unavailable: {v.error}"],
                                    redacted=kinds, engine="nano (failed closed)", nano=nano_info)
            engine = "nano unavailable -> local"
        else:
            engine = "nano"
            if v.action == "block":
                findings = [f"Nano: {r}" for r in v.risks] or [f"Nano: {v.raw_action}"]
                reason = _reason_from_risks(v.risks)
                res = ScreenResult(text=clean, blocked=True, reason=reason, findings=findings, redacted=kinds, engine=engine,
                                   nano=nano_info, offer=offer_query(clean) if reason != "dangerous" else None)
                if reason == "dangerous":
                    res.custom_message = dangerous_message(clean)
                return res
            if v.action == "mask":
                clean = v.text
                kinds = list(dict.fromkeys(kinds + v.masked))
    # 4. ProofAgent Harness Tier-1 verification of what will actually be sent on
    pa, status = proofagent_findings(clean)
    if pa:
        return ScreenResult(text=clean, blocked=True, reason="sensitive", findings=[f"ProofAgent: {f['title']}" for f in pa],
                            redacted=kinds, proofagent=status, engine=engine, nano=nano_info, offer=offer_query(clean))
    return ScreenResult(text=clean, redacted=kinds, proofagent=status, engine=engine, nano=nano_info)
