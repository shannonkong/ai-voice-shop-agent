"""Stand-ins for the agent, recognizer and voice: UI tests and quota-free UI previews.

    VOICESHOP_FAKE=1 streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import time
import wave

_EVENTS = [("guard", "passed"), ("screen", "passed"), ("router", "product_search: 'eco-friendly stainless steel cleaner', ≤$15"),
           ("planner", "rag.search + web.search (llm)"), ("retriever", "8 candidates from 583 matches; live prices for 2"),
           ("answerer", "attempt 1: 2 picks (llm)"), ("critic", "passed"), ("finalize", "2 rows, 5 citations (llm)")]


def silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


class FakeAgent:
    class _LLM:
        provider, model = "fake", "demo"

    class _Tools:
        def tool_names(self):
            return ["rag.search", "web.search"]

    llm, tools = _LLM(), _Tools()

    def ask(self, query: str, on_event=None, enable_web: bool | None = None) -> dict:
        trace = []
        for node, summary in _EVENTS:
            ev = {"node": node, "ms": 5.0, "summary": summary, "details": {"note": "demo"}}
            trace.append(ev)
            if on_event:
                on_event(ev)
        return {
            "query": query, "intent": "product_search",
            "spoken": "My top pick is Method stainless steel cleaner: listed as plant-based, rated 4.5 stars, $7.99. One other option is on screen.",
            "answer_markdown": "Method Stainless Steel Cleaner [amz2023-B0C4HZPYMG, rev-fae0827eed3d] is listed as plant-based at $7.99. "
                               "Bayes [amz2023-B09V6N9JLJ] is listed as biodegradable at $11.98.",
            "follow_up": "Want the cheapest or the highest rated?",
            "table": [
                {"rank": 1, "product": "Method Stainless Steel Cleaner + Polish", "brand": "Method", "price": "$7.99",
                 "live_price": "$8.49 at Target", "rating": "4.5★ (196)", "ingredients": "plant based, biodegradable",
                 "hazards": "", "source": "Catalog + live web", "citation": "amz2023-B0C4HZPYMG",
                 "url": "https://www.amazon.com/dp/B0C4HZPYMG", "live_url": "https://www.target.com/p/x"},
                {"rank": 2, "product": "Bayes High-Performance Stainless Steel Cleaner", "brand": "Bayes", "price": "$11.98",
                 "live_price": "", "rating": "4.5★ (795)", "ingredients": "biodegradable, non toxic", "hazards": "corrosive",
                 "source": "Catalog", "citation": "amz2023-B09V6N9JLJ", "url": "https://www.amazon.com/dp/B09V6N9JLJ", "live_url": None},
            ],
            "citations": [
                {"id": "amz2023-B0C4HZPYMG", "type": "catalog", "label": "Method Stainless Steel Cleaner + Polish",
                 "url": "https://www.amazon.com/dp/B0C4HZPYMG"},
                {"id": "web:amz2023-B0C4HZPYMG", "type": "web", "label": "Target listing", "url": "https://www.target.com/p/x",
                 "fetched_at": "2026-12-01T20:00:00+00:00"},
                {"id": "amz2023-B09V6N9JLJ", "type": "catalog", "label": "Bayes High-Performance Stainless Steel Cleaner",
                 "url": "https://www.amazon.com/dp/B09V6N9JLJ"},
                {"id": "rev-fae0827eed3d", "type": "review", "of": "amz2023-B0C4HZPYMG", "label": "Works great, no streaks."},
            ],
            "caveats": ["Bayes listed as corrosive: wear gloves and keep away from skin and eyes."],
            "grounded": True, "answer_source": "llm", "route_source": "llm", "model": "fake:demo", "elapsed_s": 0.05,
            "critic": {"passed": True, "issues": []}, "attempts": 1,
            "tool_calls": [{"tool": "rag.search", "args": {"query": "eco stainless steel cleaner", "filters": {"max_price": 15}},
                            "returned": 8, "error": None}],
            "trace": trace, "route": {"intent": "product_search"}, "plan": {"source": "llm"},
        }


class FakeTranscriber:
    model_size = "fake"

    def __init__(self, text: str = "Recommend an eco-friendly stainless steel cleaner under fifteen dollars."):
        self.text = text

    def transcribe(self, audio) -> dict:
        return {"text": self.text, "empty": False, "language": "en", "language_probability": 1.0, "duration_s": 3.2,
                "confidence": 0.93, "low_confidence_words": [], "segments": [{"start": 0.0, "end": 3.2, "text": self.text, "words": []}],
                "model": "fake", "elapsed_s": 0.01}


class FakeSpeaker:
    def describe(self) -> str:
        return "fake"

    def speak(self, text: str) -> dict:
        time.sleep(0)
        return {"audio": silent_wav(0.5), "engine": "fake", "voice": "silent", "text_spoken": text,
                "duration_s": 0.5, "over_15s": False, "elapsed_s": 0.0, "errors": []}
