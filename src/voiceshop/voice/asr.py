"""Speech-to-text with faster-whisper (Whisper, run locally on CPU; free).

    ASR_MODEL    = tiny.en | base.en (default) | small.en (fewer mistakes, ~2-3x slower) | medium.en
    ASR_HOTWORDS = false (default) | true   bias Whisper toward brand names (see below)

Fragment-based: one recorded clip in, one transcript out, with segment and word
timestamps and a confidence estimate.

Whisper invents words in silence and noise at the end of a clip ("others.",
"and that's it.", "Bona, Bona, Bona, ..."). Three layers stop that:
1. trim_silence(): cut leading/trailing silence from the audio before Whisper hears it.
2. Whisper's own guards: VAD filter + hallucination_silence_threshold.
3. clean_transcript(): word by word, drop repetition loops, short fragments after
   a pause, known filler phrases, and unsure final words. What was removed is
   returned as `dropped_text`, never silently discarded.

Domain hotwords (brand names) are OFF by default: in real recordings Whisper
repeated them into the silence ("Bona, Bona, Bona"), which hurt more than the
spelling help.
"""
from __future__ import annotations

import io
import math
import os
import re
import time
from pathlib import Path

# Windows + conda: conda's numpy (Intel MKL) and faster-whisper's ctranslate2 each bring
# their own Intel OpenMP runtime (libiomp5md.dll). When the second one loads, Intel's
# runtime aborts the whole process ("OMP: Error #15 ... already initialized"). Allowing
# the duplicate is the standard workaround for this conflict; it must be set before
# faster-whisper is imported. Set KMP_DUPLICATE_LIB_OK=FALSE in .env to opt out.
if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HOTWORDS = ("stainless steel, hardwood, granite, grout, ammonia, bleach, vinegar, plant-based, biodegradable, "
            "Method, Bona, Lysol, Clorox, Windex, Weiman, Bayes, Seventh Generation, Mrs. Meyer's, Zep, Pine-Sol")
SAMPLE_RATE = 16000


# ---------------------------------------------------------------- audio

def decode_audio(audio: bytes | str | Path, sr: int = SAMPLE_RATE):
    """Any WAV/MP3/WebM/OGG/M4A -> mono float32 samples at 16 kHz (what Whisper expects).

    faster-whisper has its own decoder, but it passes `metadata_errors=` to av.open(),
    which PyAV 19 removed ("open() got an unexpected keyword argument 'metadata_errors'").
    Decoding here, with the same PyAV resampling but without that argument, works with
    any PyAV version.
    """
    import av
    import numpy as np

    src = io.BytesIO(audio) if isinstance(audio, (bytes, bytearray)) else str(audio)
    chunks = []
    with av.open(src, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("the file has no audio track")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in container.decode(container.streams.audio[0]):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray())
        for f in resampler.resample(None):   # flush
            chunks.append(f.to_ndarray())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=1).reshape(-1).astype(np.float32) / 32768.0


def trim_silence(samples, sr: int = SAMPLE_RATE, frame_ms: int = 30, pad_s: float = 0.35):
    """Cut leading/trailing stretches quieter than the speech, keeping a small pad.
    Threshold adapts to the clip: 10% of loud-frame energy, but above the noise floor."""
    import numpy as np

    n = int(sr * frame_ms / 1000)
    if samples.size < n * 4:
        return samples, 0.0
    frames = samples[: samples.size // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud, floor = np.percentile(rms, 95), np.percentile(rms, 10)
    # min(..., loud * 0.5): a clip that is loud all the way through (no quiet frames) keeps everything
    thr = max(loud * 0.1, min(floor * 2.5, loud * 0.5), 0.003)
    voiced = np.flatnonzero(rms > thr)
    if voiced.size == 0:
        return samples[:0], samples.size / sr
    pad = int(pad_s * sr)
    start = max(0, voiced[0] * n - pad)
    end = min(samples.size, (voiced[-1] + 1) * n + pad)
    return samples[start:end], (samples.size - (end - start)) / sr


# ---------------------------------------------------------------- transcript cleanup

_FILLER = re.compile(
    r"^(and )?(that'?s it|that'?s all|thank you( (so much|very much))?|thanks( for watching)?|bye( bye)?|"
    r"you|okay|ok|so|um+|uh+|hmm+|others|the other side|see you( next time)?|i'?ll see you)$", re.I)


def _norm(word: str) -> str:
    return re.sub(r"[^\w$']", "", word.lower())


def clean_transcript(segments: list[dict], gap_s: float = 0.8) -> tuple[list[dict], str]:
    """Drop invented words at the end of a clip; returns (segments, dropped_text).

    Works on the flat word list (with timestamps), so it also catches junk inside the
    same segment as real speech:
      1. repetition loop: a word repeated 3+ times in a row -> keep the first, drop the rest
      2. after a pause >= gap_s: a short tail (<= 6 words) or an unsure one (mean p < 0.7)
      3. a known filler phrase at the very end ("and that's it", "thank you", ...)
      4. final words Whisper gave probability < 0.35
    The first word is always kept.
    """
    words = [dict(w, seg=i) for i, s in enumerate(segments) for w in s.get("words") or []]
    if not words:   # no word timings (shouldn't happen with word_timestamps=True): segment-level fallback
        if len(segments) > 1 and _FILLER.match(re.sub(r"[.!?,]", "", segments[-1]["text"]).strip()):
            return segments[:-1], segments[-1]["text"]
        return segments, ""
    keep = len(words)

    # 1. repetition loop
    for i in range(len(words) - 2):
        a = _norm(words[i]["word"])
        if a and a == _norm(words[i + 1]["word"]) == _norm(words[i + 2]["word"]):
            keep = min(keep, i + 1)
            break
    # 2. short or unsure tail after a pause
    for i in range(1, keep):
        if words[i].get("start", 0) - words[i - 1].get("end", 0) >= gap_s:
            tail = words[i:keep]
            mean_p = sum(w["probability"] for w in tail) / len(tail)
            if len(tail) <= 6 or mean_p < 0.7:
                keep = i
                break
    # 3. filler phrase at the end (try the last 1-5 words)
    for k in range(min(5, keep - 1), 0, -1):
        phrase = " ".join(_norm(w["word"]) for w in words[keep - k:keep]).replace("$", "")
        if _FILLER.match(phrase):
            keep -= k
            break
    # 4. unsure final words
    while keep > 1 and words[keep - 1]["probability"] < 0.35:
        keep -= 1

    dropped = " ".join(w["word"].strip() for w in words[keep:]).strip()
    if not dropped:
        return segments, ""
    kept_by_seg: dict[int, list[dict]] = {}
    for w in words[:keep]:
        kept_by_seg.setdefault(w["seg"], []).append({k: v for k, v in w.items() if k != "seg"})
    out = []
    for i, s in enumerate(segments):
        ws = kept_by_seg.get(i)
        if not ws:
            continue
        text = s["text"] if len(ws) == len(s.get("words") or []) else " ".join(w["word"].strip() for w in ws)
        out.append({**s, "words": ws, "text": text.strip(), "end": ws[-1].get("end", s.get("end"))})
    return out, dropped


# Kept for compatibility with earlier code and tests.
def drop_trailing_hallucination(segments: list[dict], gap_s: float = 0.8) -> tuple[list[dict], str]:
    return clean_transcript(segments, gap_s)


# ---------------------------------------------------------------- transcriber

class Transcriber:
    def __init__(self, model_size: str | None = None, device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size or os.getenv("ASR_MODEL", "base.en")
        self.device, self.compute_type = device, compute_type
        self.use_hotwords = os.getenv("ASR_HOTWORDS", "false").lower() in ("1", "true", "yes")
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel   # downloads the model on first use (~150 MB for base.en)
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def _empty(self, t0: float, duration: float, trimmed: float = 0.0) -> dict:
        return {"text": "", "empty": True, "language": None, "language_probability": 0.0,
                "duration_s": round(duration, 2), "trimmed_silence_s": round(trimmed, 2), "confidence": 0.0,
                "low_confidence_words": [], "dropped_text": "", "segments": [],
                "model": f"faster-whisper:{self.model_size}", "elapsed_s": round(time.perf_counter() - t0, 2)}

    def transcribe(self, audio: bytes | str | Path) -> dict:
        """`audio`: WAV/MP3/WebM/OGG bytes or a file path. Returns text, timestamps, confidence."""
        t0 = time.perf_counter()
        raw = decode_audio(audio)
        samples, trimmed = trim_silence(raw)
        if samples.size < SAMPLE_RATE // 4:            # under a quarter second of sound: nothing to hear
            return self._empty(t0, raw.size / SAMPLE_RATE, trimmed)
        lang = "en" if self.model_size.endswith(".en") else None
        segments, info = self.model.transcribe(
            samples, language=lang, beam_size=5, hotwords=HOTWORDS if self.use_hotwords else None,
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            word_timestamps=True, hallucination_silence_threshold=1.0, condition_on_previous_text=False)
        segs = list(segments)   # transcription actually runs while iterating
        out_segments = [{
            "start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
            "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
            "words": [{"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2),
                       "probability": round(w.probability, 3)} for w in (s.words or [])],
        } for s in segs]
        out_segments, dropped = clean_transcript(out_segments)
        text = " ".join(s["text"] for s in out_segments).strip()
        words = [w for s in out_segments for w in s["words"]]
        confidence = (sum(w["probability"] for w in words) / len(words)) if words else \
            (math.exp(sum(s["avg_logprob"] for s in out_segments) / len(out_segments)) if out_segments else 0.0)
        low = [w["word"] for w in words if w["probability"] < 0.5]
        return {
            "text": text, "empty": not text,
            "language": info.language, "language_probability": round(info.language_probability, 3),
            "duration_s": round(raw.size / SAMPLE_RATE, 2), "trimmed_silence_s": round(trimmed, 2),
            "confidence": round(confidence, 3), "low_confidence_words": low, "dropped_text": dropped,
            "segments": out_segments, "model": f"faster-whisper:{self.model_size}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
