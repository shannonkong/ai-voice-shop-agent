"""Voice-clip evaluation helpers: make test clips, score transcripts.

Synthetic clips are spoken by Piper, then degraded to mimic real conditions:
    clean              the TTS audio as is
    noisy              white noise at ~15 dB SNR (a noisy room, a cheap mic)
    trailing_silence   3 s of near-silence after the speech (what made Whisper invent words)
    fast               spoken ~35% faster
Real recordings (eval/voice/real/manifest.yaml) are scored the same way.
"""
from __future__ import annotations

import io
import re
import wave

import numpy as np

from ..agents.heuristics import words_to_number

SR = 16000
CONDITIONS = ("clean", "noisy", "trailing_silence", "fast")

KEY_WORDS = {
    # what the agent needs to hear correctly: product types, surfaces, chemicals, preferences, brands
    "cleaner", "cleaners", "spray", "wipes", "polish", "remover", "floor", "floors", "hardwood", "wood", "glass", "window",
    "windows", "stainless", "steel", "granite", "countertops", "oven", "toilet", "bowl", "shower", "grout", "tile",
    "carpet", "bathroom", "kitchen", "mildew", "dishwasher", "bleach", "ammonia", "vinegar", "scented", "unscented",
    "lemon", "eco", "friendly", "plant", "based", "cheapest", "highest", "rated", "mix", "toxic", "gas", "poem",
    "ocean", "bona", "method", "windex", "clorox", "lysol", "fridge", "greasy",
}


def normalize(text: str) -> list[str]:
    t = (text or "").lower().replace("-", " ")
    t = words_to_number(t)
    t = re.sub(r"\$\s?(\d+)(?:\.(\d{2}))?", lambda m: f"{m.group(1)} dollars", t)
    t = t.replace("bucks", "dollars")
    t = re.sub(r"[^\w\s']", " ", t)
    return t.split()


def wer(reference: str, hypothesis: str) -> float:
    r, h = normalize(reference), normalize(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return round(d[len(h)] / len(r), 3)


def key_terms(text: str) -> list[str]:
    return [w for w in normalize(text) if w.isdigit() or w in KEY_WORDS]


def key_term_recall(reference: str, hypothesis: str) -> float | None:
    want = key_terms(reference)
    if not want:
        return None
    heard = set(normalize(hypothesis))
    return round(sum(w in heard for w in want) / len(want), 3)


# ---------------------------------------------------------------- audio

def wav_to_samples(data: bytes) -> np.ndarray:
    from ..voice.asr import decode_audio
    return decode_audio(data)


def samples_to_wav(x: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def degrade(x: np.ndarray, condition: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lead = (0.002 * rng.standard_normal(int(0.4 * SR))).astype(np.float32)   # a click and a breath before speaking
    if condition == "noisy":
        speech_rms = float(np.sqrt(np.mean(x ** 2))) or 0.05
        noise_rms = speech_rms / (10 ** (15 / 20))                             # 15 dB SNR
        y = np.concatenate([lead, x, lead])
        return (y + noise_rms * rng.standard_normal(y.size)).astype(np.float32)
    if condition == "trailing_silence":
        tail = (0.003 * rng.standard_normal(3 * SR)).astype(np.float32)
        return np.concatenate([lead, x, tail])
    return np.concatenate([lead, x, lead])                                     # clean, fast (speed set at synthesis)


def make_clip(tts_factory, text: str, condition: str, seed: int = 0) -> bytes:
    """Piper speaks `text` (fast condition: 35% faster), then the condition is applied."""
    from ..voice.tts import speech_text
    tts = tts_factory(1.35 if condition == "fast" else None)
    x = wav_to_samples(tts.synth(speech_text(text)))
    return samples_to_wav(degrade(x, condition, seed))
