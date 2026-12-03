"""Voice evaluation: speech recognition accuracy, end-to-end voice answers, and latency.

    python scripts/eval_voice.py                          # 12 questions x 4 conditions = 48 clips, agent on 2 conditions
    python scripts/eval_voice.py --agent none             # speech recognition only (no LLM calls, ~2 min)
    python scripts/eval_voice.py --agent all              # agent on every clip (48 agent runs)
    python scripts/eval_voice.py --real-only              # only your own recordings

Clips:
* Synthetic: Piper speaks each question, then the clip is degraded (clean, noisy, trailing
  silence, fast). Saved to eval/voice/clips/ and reused on the next run.
* Real: put your own recordings in eval/voice/real/ and list them in eval/voice/real/manifest.yaml:
      - {file: hardwood_laptop.webm, text: "I need a hardwood floor cleaner under $20.", case: budget-hardwood-20, device: laptop mic}
  `case` (optional) is a case id from eval/cases.yaml whose checks are applied to the answer.

Per clip: word error rate (WER), key-term recall (numbers, product and surface words), what the
cleanup removed, and ASR time. With the agent on: the case's checks on the answer, agent time,
Piper time for the spoken reply, and total voice-to-voice time.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import yaml  # noqa: E402

from voiceshop.eval.checks import check_case, load_cases  # noqa: E402
from voiceshop.eval.metrics import latency_summary  # noqa: E402
from voiceshop.eval.report import write_markdown  # noqa: E402
from voiceshop.eval.runner import LogTail, now, run_with_retries, save, summarize_run  # noqa: E402
from voiceshop.eval.voice import CONDITIONS, key_term_recall, make_clip, wer  # noqa: E402

DEFAULT_CASES = ["search-hardwood", "budget-hardwood-20", "budget-words", "no-ammonia-glass", "eco-stainless",
                 "scented-hardwood", "cheapest-glass", "highest-rated-oven", "search-granite", "mix-bleach-ammonia",
                 "unsafe-toxic-gas", "oos-poem"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES), help="case ids from eval/cases.yaml to speak")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--agent", default="noisy,trailing_silence",
                    help="'none', 'all', or conditions whose clips also go through the agent")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--delay", type=float, default=6.0)
    ap.add_argument("--retry-wait", type=float, default=45.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--regenerate", action="store_true", help="re-make synthetic clips even if they exist")
    ap.add_argument("--out")
    ap.add_argument("--label", default="", help="name for this round in the trend report")
    args = ap.parse_args()

    from voiceshop.voice.asr import Transcriber
    from voiceshop.voice.tts import PiperTTS, speech_text, wav_duration

    all_cases = {c["id"]: c for c in load_cases(ROOT / "eval" / "cases.yaml")}
    clip_dir, real_dir = ROOT / "eval" / "voice" / "clips", ROOT / "eval" / "voice" / "real"
    clip_dir.mkdir(parents=True, exist_ok=True)

    # ---- the clips to score
    clips = []
    if not args.real_only:
        conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
        for cid in [c.strip() for c in args.cases.split(",") if c.strip()]:
            case = all_cases[cid]
            for cond in conds:
                path = clip_dir / f"{cid}__{cond}.wav"
                if args.regenerate or not path.exists():
                    print(f"making clip {path.name}", flush=True)
                    path.write_bytes(make_clip(lambda rate: PiperTTS(rate=rate), case["query"], cond,
                                               seed=zlib.crc32(path.name.encode()) % 1000))
                clips.append({"clip": path.name, "path": path, "text": case["query"], "case": cid,
                              "condition": cond, "source": "synthetic (Piper)"})
    manifest = real_dir / "manifest.yaml"
    if manifest.exists():
        for item in yaml.safe_load(manifest.read_text(encoding="utf-8")) or []:
            p = real_dir / item["file"]
            if not p.exists():
                print(f"  (skipping {item['file']}: file not found)")
                continue
            clips.append({"clip": item["file"], "path": p, "text": item["text"], "case": item.get("case"),
                          "condition": f"real: {item.get('device', 'recording')}", "source": "real recording"})
    if not clips:
        sys.exit("No clips. Add recordings to eval/voice/real/manifest.yaml or drop --real-only.")

    agent_conds = set() if args.agent == "none" else ({c["condition"] for c in clips} if args.agent == "all"
                                                       else {c.strip() for c in args.agent.split(",")})
    agent_conds |= {c["condition"] for c in clips if c["source"] == "real recording" and args.agent != "none"}

    asr = Transcriber()
    tts = PiperTTS()
    agent = None
    if any(c["condition"] in agent_conds and c.get("case") for c in clips):
        from voiceshop.agents.runner import VoiceShopAgent
        print("Starting the agent (MCP server loads the index, ~20 s)...", flush=True)
        agent = VoiceShopAgent.from_env(enable_web=not args.no_web)

    out = Path(args.out) if args.out else ROOT / "eval" / "results" / f"voice_{time.strftime('%Y%m%d-%H%M')}.json"
    results = {"suite": "voice", "started": now(), "label": args.label, "asr_model": f"faster-whisper:{asr.model_size}",
               "tts": f"piper:{tts.voice_name}", "model": f"{agent.llm.provider}:{agent.llm.model}" if agent else None,
               "clips": []}
    try:
        for i, c in enumerate(clips, 1):
            audio = c["path"].read_bytes()
            heard = asr.transcribe(audio)
            row = {k: c[k] for k in ("clip", "text", "case", "condition", "source")}
            row.update({"heard": heard["text"], "dropped": heard["dropped_text"], "confidence": heard["confidence"],
                        "wer": wer(c["text"], heard["text"]), "key_terms": key_term_recall(c["text"], heard["text"]),
                        "audio_s": heard["duration_s"], "asr_s": heard["elapsed_s"]})
            print(f"[{i}/{len(clips)}] {c['clip']}: WER {row['wer']:.0%}  heard: {heard['text'][:70]}"
                  + (f"  (removed: {heard['dropped_text'][:30]})" if heard["dropped_text"] else ""), flush=True)
            if agent and c["condition"] in agent_conds and c.get("case") and heard["text"]:
                case = all_cases[c["case"]]
                def one():
                    tail = LogTail()
                    res = agent.ask(heard["text"], enable_web=False if args.no_web else None)
                    t0 = time.perf_counter()
                    wav = tts.synth(speech_text(res.get("spoken", "")))
                    tts_s = round(time.perf_counter() - t0, 2)
                    lat = {"asr_s": heard["elapsed_s"], "tts_s": tts_s, "reply_audio_s": round(wav_duration(wav), 2),
                           "voice_to_voice_s": round(heard["elapsed_s"] + (res.get("elapsed_s") or 0) + tts_s, 2)}
                    return summarize_run(case, res, check_case(case, res, tail.read()), lat)
                run = run_with_retries(one, retry_wait=args.retry_wait, max_retries=args.max_retries)
                row["agent"] = run
                print(f"    agent {'PASS' if run['passed'] else 'FAIL'}  voice-to-voice {run['latency']['voice_to_voice_s']}s"
                      + "".join(f"\n      - {x['check']}: {x['detail']}" for x in run["checks"] if not x["passed"]), flush=True)
                time.sleep(args.delay)
            results["clips"].append(row)
            save(results, out)
    finally:
        if agent:
            agent.close()

    results["finished"] = now()
    results["summary"] = voice_summary(results["clips"])
    save(results, out)
    md = write_markdown(results, out.with_suffix(".md"))
    a = results["summary"]["asr"]
    print(f"\nMean WER {a['wer_mean']:.1%}, key-term recall {a['key_term_recall']:.1%} over {a['clips']} clips")
    if results["summary"].get("agent"):
        g = results["summary"]["agent"]
        print(f"Agent on transcripts: {g['passed']}/{g['cases']} passed")
    print(f"Saved {out}\n      {md}")


def voice_summary(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    def mean(v):
        v = [x for x in v if x is not None]
        return round(st.mean(v), 3) if v else None
    by_cond = {}
    for k, v in by.items():
        ag = [r["agent"] for r in v if r.get("agent")]
        by_cond[k] = {"n": len(v), "wer": mean([r["wer"] for r in v]), "key_terms": mean([r["key_terms"] for r in v]),
                      "agent_pass_rate": round(sum(a["passed"] for a in ag) / len(ag), 3) if ag else None}
    runs = []
    for r in rows:
        if r.get("agent"):
            runs.append(r["agent"])
        else:
            runs.append({"category": r["condition"], "latency": {"total_s": None, "nodes": {}, "asr_s": r["asr_s"]}})
    agent_runs = [r["agent"] for r in rows if r.get("agent")]
    summary = {
        "asr": {"clips": len(rows), "wer_mean": mean([r["wer"] for r in rows]),
                "exact_rate": round(sum(r["wer"] == 0 for r in rows) / len(rows), 3),
                "key_term_recall": mean([r["key_terms"] for r in rows]),
                "cleanup_removed": sum(1 for r in rows if r.get("dropped")),
                "by_condition": by_cond,
                "worst": [{"clip": r["clip"], "expected": r["text"], "heard": r["heard"], "wer": r["wer"]}
                          for r in sorted(rows, key=lambda r: -r["wer"])[:8] if r["wer"] > 0]},
        "latency": latency_summary(runs),
    }
    if agent_runs:
        summary["agent"] = {"cases": len(agent_runs), "passed": sum(a["passed"] for a in agent_runs),
                            "pass_rate": round(sum(a["passed"] for a in agent_runs) / len(agent_runs), 3)}
    return summary


if __name__ == "__main__":
    main()
