"""Voice-to-voice from the command line: audio file in, spoken reply out.

    python scripts/voice_ask.py question.wav                 # transcribe, ask, write reply.wav
    python scripts/voice_ask.py question.mp3 --out answer.wav --no-web
    python scripts/voice_ask.py --say "Testing the voice."   # just text-to-speech (checks Piper)
    python scripts/voice_ask.py --transcribe question.wav    # just speech-to-text (checks Whisper)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import os  # noqa: E402
os.chdir(ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from voiceshop.voice.asr import Transcriber  # noqa: E402
from voiceshop.voice.tts import Speaker  # noqa: E402


def write(out: Path, speech: dict) -> None:
    if speech.get("audio"):
        out.write_bytes(speech["audio"])
        print(f"🔊 {out}  ({speech['engine']} {speech.get('voice') or ''}, {speech['duration_s']:.1f}s"
              + (", over 15 s!" if speech.get("over_15s") else "") + ")")
    else:
        print("No audio produced: " + "; ".join(speech.get("errors") or ["empty text"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reply.wav")
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--say")
    ap.add_argument("--transcribe", type=Path)
    a = ap.parse_args()

    if a.say:
        write(a.out, Speaker().speak(a.say))
        return
    if a.transcribe:
        print(json.dumps({k: v for k, v in Transcriber().transcribe(a.transcribe).items() if k != "segments"}, indent=2))
        return
    if not a.audio:
        ap.error("give an audio file, --say TEXT, or --transcribe FILE")

    from voiceshop.agents.runner import VoiceShopAgent
    from voiceshop.voice.session import VoiceSession
    print("Starting the agent (loads the search index, ~20 s) …", file=sys.stderr, flush=True)
    with VoiceShopAgent.from_env(enable_web=not a.no_web) as agent:
        session = VoiceSession(agent, Transcriber(), Speaker())
        turn = session.handle_audio(a.audio.read_bytes(),
                                    on_event=lambda ev: print(f"  ✓ {ev['node']:<10} {ev['ms'] / 1000:>5.1f}s  {ev['summary'][:80]}",
                                                              file=sys.stderr, flush=True))
    if turn.get("error"):
        print(turn["error"])
        return
    asr, r, t = turn["asr"], turn["result"], turn["timings"]
    print(f"\n🗣  “{turn['transcript']}”  (confidence {asr['confidence']:.0%}, {asr['duration_s']:.1f}s audio)")
    print(f"💬 {r['spoken']}\n")
    for row in r.get("table") or []:
        print(f"   {row['rank']}. {row['product'][:60]:<60} {row['price']:>8} {row['rating']:>13}  {row['citation']}")
    write(a.out, turn["speech"])
    print(f"\nTimings: speech→text {t['asr_s']}s · agent {t['agent_s']}s · text→speech {t['tts_s']}s · total {t['total_s']}s")


if __name__ == "__main__":
    main()
