"""Voice layer and Streamlit UI tests with stand-ins (no Whisper/Piper models, no LLM)."""
import io
import wave

import pytest

from voiceshop.voice.fakes import FakeAgent, FakeSpeaker, FakeTranscriber, silent_wav
from voiceshop.voice.session import VoiceSession, contextualize, is_follow_up
from voiceshop.voice.tts import Speaker, speech_text, wav_duration


def test_speech_text_is_ear_friendly():
    s = speech_text("Method [amz2023-B0C4HZPYMG, rev-abc] is $7.99, rated 4.5★, 16 oz & 100% plant-based. https://x.y")
    assert s == "Method is 7 dollars and 99 cents, rated 4.5 stars, 16 ounces and 100 percent plant-based."
    assert speech_text("Under $15.") == "Under 15 dollars."
    assert speech_text("Just $1.00") == "Just 1 dollar"


def test_speaker_falls_back_and_measures_duration():
    class Broken:
        name, voice_name = "piper", "x"

        def synth(self, text):
            raise RuntimeError("voice file missing")

    class Silent:
        name, voice_name = "system", "default"

        def synth(self, text):
            return silent_wav(16.5)

    out = Speaker(engines=[Broken(), Silent()]).speak("Hello there.")
    assert out["engine"] == "system" and out["errors"][0].startswith("piper: RuntimeError")
    assert out["duration_s"] == 16.5 and out["over_15s"] is True
    assert wav_duration(out["audio"]) == 16.5


def test_all_engines_failing_still_returns_text():
    class Broken:
        name = "piper"

        def synth(self, text):
            raise OSError("no audio device")

    out = Speaker(engines=[Broken()]).speak("Hi.")
    assert out["audio"] is None and out["text_spoken"] == "Hi." and out["errors"]


def test_follow_up_detection():
    assert is_follow_up("the cheapest one") and is_follow_up("What about Bona?")
    assert not is_follow_up("Recommend a hardwood floor cleaner that is safe for pets and kids please")
    hist = [{"query": "eco stainless steel cleaner under $15"}]
    assert contextualize("the cheapest", hist) == "eco stainless steel cleaner under $15 (follow-up: the cheapest)"
    assert contextualize("glass cleaner without ammonia", hist) == "glass cleaner without ammonia"


def test_voice_session_end_to_end_with_stand_ins():
    s = VoiceSession(FakeAgent(), FakeTranscriber(), FakeSpeaker())
    events = []
    t1 = s.handle_audio(silent_wav(1), on_event=events.append)
    assert t1["transcript"].startswith("Recommend") and t1["result"]["table"] and t1["speech"]["audio"]
    assert [e["node"] for e in events][0] == "guard" and t1["timings"]["total_s"] >= 0
    t2 = s.handle_text("the cheapest one")
    assert t2["query"].endswith("(follow-up: the cheapest one)") and t2["follow_up_of"]


def test_empty_speech_is_reported():
    class Silence(FakeTranscriber):
        def transcribe(self, audio):
            return {**super().transcribe(audio), "text": "", "empty": True}
    t = VoiceSession(FakeAgent(), Silence(), FakeSpeaker()).handle_audio(silent_wav(1))
    assert t["error"] and t["result"] is None


def test_streamlit_app_renders_a_full_turn(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("VOICESHOP_FAKE", "1")
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert any("Record, upload or type" in i.value for i in at.info)

    at.text_input[0].input("eco-friendly stainless steel cleaner under 15 dollars")
    at.get("form_submit_button")[0].click()
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Method stainless steel cleaner" in text                      # spoken answer shown
    assert "[amz2023-B0C4HZPYMG](https://www.amazon.com/dp/B0C4HZPYMG)" in text   # citations linked
    assert at.dataframe and "Product page" in at.dataframe[0].value.columns
    assert any("corrosive" in w.value for w in at.warning)

    at.sidebar.button[0].click()                                         # an example question
    at.run()
    assert not at.exception and len(at.session_state.turns) == 2


def _tone_wav(seconds=1.0, rate=44100, channels=2):
    import math
    import struct
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) * channels
                          for i in range(int(seconds * rate)))
        w.writeframes(frames)
    return buf.getvalue()


def test_decode_audio_handles_browser_recordings_with_any_pyav():
    """Regression: faster-whisper's own decoder breaks on PyAV 19 ('metadata_errors')."""
    from voiceshop.voice.asr import SAMPLE_RATE, decode_audio
    x = decode_audio(_tone_wav(1.0, rate=44100, channels=2))       # stereo 44.1 kHz, like many recorders
    assert x.dtype.name == "float32" and abs(x.size - SAMPLE_RATE) < 400 and 0.1 < abs(x).max() <= 1.0


def test_transcriber_passes_decoded_samples_and_skips_silence_clips():
    import numpy as np
    from voiceshop.voice.asr import Transcriber

    class Seg:
        start, end, text, avg_logprob, no_speech_prob = 0.0, 1.0, " hardwood floor cleaner", -0.2, 0.01
        words = []

    class Info:
        language, language_probability, duration = "en", 0.99, 1.0

    class Model:
        def transcribe(self, audio, **kw):
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and kw["vad_filter"]
            return iter([Seg()]), Info()

    t = Transcriber("base.en")
    t._model = Model()
    r = t.transcribe(_tone_wav(1.0))
    assert r["text"] == "hardwood floor cleaner" and not r["empty"]
    assert t.transcribe(_tone_wav(0.1))["empty"]                    # a click of the mic, no speech


def test_trailing_hallucination_is_dropped():
    from voiceshop.voice.asr import drop_trailing_hallucination
    w = lambda word, p: {"word": word, "start": 0, "end": 0, "probability": p}
    main = {"text": "I need a hardwood floor cleaner under $20.", "no_speech_prob": 0.01,
            "words": [w(x, 0.95) for x in "I need a hardwood floor cleaner under $20.".split()]}
    tail = {"text": "others.", "no_speech_prob": 0.3, "words": [w("others.", 0.2)]}
    segs, dropped = drop_trailing_hallucination([main, tail])
    assert len(segs) == 1 and dropped == "others."
    # A low-probability last word inside the only segment is trimmed too...
    one = {**main, "text": main["text"] + " others.", "words": main["words"] + [w("others.", 0.1)]}
    segs, dropped = drop_trailing_hallucination([one])
    assert segs[0]["text"].endswith("$20.") and dropped == "others."
    # ...but confident speech is never touched.
    segs, dropped = drop_trailing_hallucination([main, {**tail, "text": "please.", "words": [w("please.", 0.9)], "no_speech_prob": 0.05}])
    assert len(segs) == 2 and dropped == ""


def test_scented_follow_up_keeps_context_and_parses():
    from voiceshop.agents.heuristics import heuristic_route, parse_constraints
    hist = [{"query": "I need a hardwood floor cleaner under $20"}]
    q = contextualize("I want it to be scented", hist)
    assert q == "I need a hardwood floor cleaner under $20 (follow-up: I want it to be scented)"
    r = heuristic_route(q)
    assert r.constraints.max_price == 20 and r.constraints.scent == "scented" and "hardwood" in r.constraints.surfaces
    assert parse_constraints("an unscented floor cleaner").scent is None
    assert parse_constraints("lemon-scented glass cleaner").scent == "lemon"


def _seg(text, start, end, p=0.95, nsp=0.02):
    return {"text": text, "start": start, "end": end, "no_speech_prob": nsp,
            "words": [{"word": w, "start": start, "end": end, "probability": p} for w in text.split()]}


def test_confident_trailing_fragments_after_a_pause_are_dropped():
    """The real case: 'I want it to be scented. and that's it. and the other side.' (likely speaker echo)."""
    from voiceshop.voice.asr import drop_trailing_hallucination
    segs = [_seg("I want it to be scented.", 0.0, 1.6), _seg("and that's it.", 2.9, 3.5, p=0.9),
            _seg("and the other side.", 4.4, 5.2, p=0.88)]
    kept, dropped = drop_trailing_hallucination(segs)
    assert [s["text"] for s in kept] == ["I want it to be scented."]
    assert dropped == "and that's it. and the other side."
    # Real continuous speech right after the request is kept.
    kept, _ = drop_trailing_hallucination([_seg("I need a floor cleaner", 0.0, 1.5), _seg("for my hardwood floors.", 1.6, 2.8)])
    assert len(kept) == 2


def test_follow_up_survives_a_noisy_transcript():
    hist = [{"query": "I need a hardwood floor cleaner under $20"}]
    noisy = "I want it to be scented. and that's it. and the other side."      # 13 words
    assert contextualize(noisy, hist).startswith("I need a hardwood floor cleaner under $20 (follow-up:")


def _words_seg(spec, seg_start=0.0):
    """spec: list of (word, start, end, prob) -> one Whisper-like segment."""
    ws = [{"word": w, "start": s, "end": e, "probability": p} for w, s, e, p in spec]
    return {"text": " ".join(w for w, *_ in spec), "start": spec[0][1], "end": spec[-1][2], "no_speech_prob": 0.02,
            "avg_logprob": -0.2, "words": ws}


def test_repetition_loop_in_the_same_segment_is_cut():
    """The real AirPods case: 'I need a hardwood floor cleaner under $20. $8. and the Bona, Bona, Bona, ...'"""
    from voiceshop.voice.asr import clean_transcript
    real = [("I", 0.0, 0.1, .95), ("need", .1, .3, .95), ("a", .3, .35, .95), ("hardwood", .35, .8, .9), ("floor", .8, 1.0, .95),
            ("cleaner", 1.0, 1.4, .95), ("under", 1.4, 1.6, .95), ("$20.", 1.6, 2.1, .9)]
    junk = [("$8.", 3.2, 3.5, .6), ("and", 3.6, 3.7, .7), ("the", 3.7, 3.8, .7)] + [("Bona,", 3.8 + i * .3, 4.0 + i * .3, .8) for i in range(8)]
    kept, dropped = clean_transcript([_words_seg(real + junk)])
    assert kept[0]["text"] == "I need a hardwood floor cleaner under $20."
    assert dropped.startswith("$8. and the Bona,")


def test_loop_without_a_pause_keeps_the_first_mention():
    from voiceshop.voice.asr import clean_transcript
    spec = [("Something", 0, .3, .9), ("from", .3, .5, .9), ("Bona,", .5, .8, .9), ("Bona,", .8, 1.1, .9), ("Bona,", 1.1, 1.4, .9)]
    kept, dropped = clean_transcript([_words_seg(spec)])
    assert kept[0]["text"] == "Something from Bona," and dropped == "Bona, Bona,"


def test_trim_silence_removes_quiet_tail_but_keeps_speech():
    import numpy as np
    from voiceshop.voice.asr import SAMPLE_RATE, trim_silence
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    noise = (0.002 * np.random.default_rng(0).standard_normal(3 * SAMPLE_RATE)).astype(np.float32)
    trimmed, removed = trim_silence(np.concatenate([noise[:SAMPLE_RATE // 2], speech, noise]))
    assert 2.5 < removed < 3.3 and SAMPLE_RATE <= trimmed.size < 1.8 * SAMPLE_RATE
