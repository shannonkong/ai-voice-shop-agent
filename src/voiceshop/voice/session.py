"""One voice turn: audio -> transcript (ASR) -> agent -> spoken reply (TTS).

    session = VoiceSession(agent, Transcriber(), Speaker())
    turn = session.handle_audio(wav_bytes)      # or session.handle_text("...")
    turn["transcript"], turn["result"], turn["speech"]["audio"], turn["timings"]

Follow-ups: the agent asks things like "Want the cheapest or the highest rated?".
A short reply such as "the cheapest one" means nothing on its own, so it is
combined with the previous request before it reaches the agent.
"""
from __future__ import annotations

import re
import time

_FOLLOW_UP = re.compile(
    r"^(and |also |what about|how about|ok|okay|yes|sure|the |that |those |this |which|cheaper|cheapest|"
    r"most affordable|highest|best|top|show|more|another|other|instead|only|just|without|with |make it|something)", re.I)
# Words that name a product type, surface or topic: a request with one of these stands on its own.
_TOPIC = re.compile(r"\b(cleaners?|cleaning|polish|detergents?|soaps?|sprays?|wipes?|scrubs?|degreasers?|disinfectants?|"
                    r"floors?|hardwood|laminate|tiles?|grout|glass|windows?|mirrors?|stainless|steel|granite|marble|quartz|"
                    r"countertops?|carpets?|rugs?|upholstery|ovens?|stoves?|cooktops?|toilets?|showers?|tubs?|sinks?|drains?|"
                    r"laundry|dishes|dishwashers?|bleach|ammonia|vinegar|mold|mildew|rust|wood|leather|stone|"
                    r"chemicals?|gas|chlorine|poison\w*|acid|peroxide|alcohol)\b", re.I)
# Greetings and thanks aren't refinements of the previous request.
_SOCIAL = re.compile(r"^(thanks|thank you|thx|bye|goodbye|hello|hi|hey|never ?mind|stop|cancel)\b", re.I)


def is_follow_up(text: str) -> bool:
    """A short reply that only makes sense with the previous request."""
    t = text.strip()
    words = t.split()
    if not words or len(words) > 20:
        return False
    if _SOCIAL.match(t):
        return False
    if _FOLLOW_UP.match(t):
        return True
    # Short and names no product, surface or topic ("I want it to be scented", "under 10 dollars"):
    # it can only be refining the previous request.
    return not _TOPIC.search(t)


def contextualize(text: str, history: list[dict]) -> str:
    if history and is_follow_up(text):
        return f"{history[-1]['query']} (follow-up: {text.strip()})"
    return text


class VoiceSession:
    def __init__(self, agent, transcriber=None, speaker=None, max_history: int = 5):
        self.agent, self.transcriber, self.speaker = agent, transcriber, speaker
        self.history: list[dict] = []
        self.max_history = max_history

    def handle_audio(self, audio: bytes, **kw) -> dict:
        if self.transcriber is None:
            raise RuntimeError("No speech recognizer configured")
        asr = self.transcriber.transcribe(audio)
        if asr["empty"]:
            return self._turn(None, asr=asr, error="I didn't catch any speech. Please try again a little closer to the mic.")
        return self.handle_text(asr["text"], asr=asr, **kw)

    def handle_text(self, text: str, asr: dict | None = None, enable_web: bool | None = None, on_event=None) -> dict:
        query = contextualize(text, self.history)
        t0 = time.perf_counter()
        result = self.agent.ask(query, on_event=on_event, enable_web=enable_web)
        agent_s = time.perf_counter() - t0
        speech = self.speaker.speak(result.get("spoken", "")) if self.speaker else None
        turn = self._turn(text, asr=asr, query=query, result=result, speech=speech, agent_s=agent_s)
        # A refused or blocked request is not something to build on: a follow-up after it
        # would otherwise be glued to the blocked text and be blocked again.
        scr = (result or {}).get("screen") or {}
        if scr.get("served"):
            self.history.append({"query": scr["served"], "said": text})
        elif scr.get("blocked") and scr.get("offer"):
            # Remember only the offered shopping request, so "yes" / "sure" runs that search.
            self.history.append({"query": scr["offer"], "said": text})
        elif not ((result or {}).get("intent") == "unsafe" or scr.get("blocked")):
            self.history.append({"query": query, "said": text})
        self.history = self.history[-self.max_history:]
        return turn

    def _turn(self, text, asr=None, query=None, result=None, speech=None, agent_s=0.0, error=None) -> dict:
        timings = {"asr_s": (asr or {}).get("elapsed_s", 0.0), "agent_s": round(agent_s, 2),
                   "tts_s": (speech or {}).get("elapsed_s", 0.0)}
        timings["total_s"] = round(sum(timings.values()), 2)
        follow_up_of = self.history[-1]["query"] if (query and query != text and self.history) else None
        return {"transcript": text, "asr": asr, "query": query, "result": result, "speech": speech,
                "timings": timings, "error": error, "follow_up_of": follow_up_of}
