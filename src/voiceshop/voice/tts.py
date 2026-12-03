"""Text-to-speech: Piper (local neural voices, free) with fallbacks.

    TTS_PROVIDER = piper (default) | system (Windows/macOS built-in voices via pyttsx3) | none
    TTS_VOICE    = en_US-lessac-medium (default) | en_US-lessac-high | en_US-ryan-high | ...
    TTS_RATE     = speaking-rate multiplier, 1.0 = normal, 1.1 = 10% faster (default 1.05)

If the chosen engine fails, the next one is tried (piper -> system -> none), so a
voice problem never blocks the text answer. Piper voices are downloaded on first
use into models/piper/ (about 60 MB for medium, 110 MB for high quality).

speech_text() rewrites the answer for the ear: no citations or URLs, "$7.99" ->
"7 dollars and 99 cents", "4.5★" -> "4.5 stars", "16 oz" -> "16 ounces".
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MAX_SPOKEN_S = 15.0


def speech_text(text: str) -> str:
    t = re.sub(r"\[[^\]]*\]", "", text or "")                       # [doc_id], [rev-...]
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_#`]", "", t)
    t = t.replace("®", "").replace("™", "").replace("&", " and ").replace("★", " stars")

    def money(m):
        dollars, cents = m.group(1).replace(",", ""), m.group(2)
        d = f"{int(dollars)} dollar{'s' if int(dollars) != 1 else ''}"
        return f"{d} and {int(cents)} cents" if cents and int(cents) else d
    t = re.sub(r"\$\s?(\d[\d,]*)(?:\.(\d{2}))?", money, t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:fl\.?\s*)?oz\b\.?", r"\1 ounces", t, flags=re.I)
    t = re.sub(r"\b(\d+)\s*%", r"\1 percent", t)
    t = re.sub(r"\bw/\s*", "with ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def wav_duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnframes() / float(w.getframerate())


class PiperTTS:
    name = "piper"

    def __init__(self, voice: str | None = None, models_dir: str | Path | None = None, rate: float | None = None):
        self.voice_name = voice or os.getenv("TTS_VOICE", "en_US-lessac-medium")
        self.models_dir = Path(models_dir or os.getenv("PIPER_MODELS_DIR", ROOT / "models" / "piper"))
        self.rate = float(rate if rate is not None else os.getenv("TTS_RATE", "1.05"))
        self._voice = None

    def _model_path(self) -> Path:
        for d in (self.models_dir, ROOT, Path.cwd()):
            p = d / f"{self.voice_name}.onnx"
            if p.exists() and Path(str(p) + ".json").exists():
                return p
        self.models_dir.mkdir(parents=True, exist_ok=True)
        print(f"[tts] downloading Piper voice {self.voice_name} into {self.models_dir} …", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, "-m", "piper.download_voices", self.voice_name,
                        "--download-dir", str(self.models_dir)], check=True)
        return self.models_dir / f"{self.voice_name}.onnx"

    @property
    def voice(self):
        if self._voice is None:
            from piper import PiperVoice
            self._voice = PiperVoice.load(self._model_path())
        return self._voice

    def synth(self, text: str) -> bytes:
        from piper import SynthesisConfig
        voice = self.voice   # load first: a load error raised inside `with wave.open` shows up as "# channels not specified"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            # length_scale < 1 speaks faster: rate 1.05 -> length_scale ~0.95
            voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=1.0 / max(self.rate, 0.5)))
        return buf.getvalue()


class SystemTTS:
    """The operating system's built-in voices (SAPI5 on Windows) through pyttsx3."""
    name = "system"
    voice_name = "default"

    def synth(self, text: str) -> bytes:
        try:   # pyttsx3 on Windows needs COM initialised in the calling thread (Streamlit runs scripts in threads)
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
        import pyttsx3
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.wav")
            engine = pyttsx3.init()
            engine.save_to_file(text, path)
            engine.runAndWait()
            engine.stop()
            return Path(path).read_bytes()


class Speaker:
    """Turn an answer into audio with the configured engine, falling back if it fails."""

    def __init__(self, provider: str | None = None, engines: list | None = None):
        self.provider = (provider or os.getenv("TTS_PROVIDER", "piper")).lower()
        if engines is not None:
            self.engines = engines
        else:
            order = {"piper": ["piper", "system"], "system": ["system"], "none": []}.get(self.provider, ["piper", "system"])
            make = {"piper": PiperTTS, "system": SystemTTS}
            self.engines = [make[n]() for n in order]

    def describe(self) -> str:
        if not self.engines:
            return "off"
        e = self.engines[0]
        return f"{e.name}:{getattr(e, 'voice_name', '')}"

    def speak(self, text: str) -> dict:
        spoken = speech_text(text)
        out = {"audio": None, "engine": None, "voice": None, "text_spoken": spoken, "duration_s": None,
               "over_15s": False, "elapsed_s": 0.0, "errors": []}
        if not spoken:
            return out
        t0 = time.perf_counter()
        for engine in self.engines:
            try:
                audio = engine.synth(spoken)
                dur = wav_duration(audio)
                out.update(audio=audio, engine=engine.name, voice=getattr(engine, "voice_name", None),
                           duration_s=round(dur, 2), over_15s=dur > MAX_SPOKEN_S)
                break
            except Exception as e:  # noqa: BLE001  (try the next engine; the text answer still stands)
                out["errors"].append(f"{engine.name}: {type(e).__name__}: {str(e)[:160]}")
                print(f"[tts] {engine.name} failed ({type(e).__name__}: {str(e)[:120]}); trying the next engine",
                      file=sys.stderr, flush=True)
        out["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return out
