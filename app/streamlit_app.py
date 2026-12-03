"""Voice Shopping Assistant: Streamlit UI.

    streamlit run app/streamlit_app.py                       # real agent, Whisper, Piper
    VOICESHOP_FAKE=1 streamlit run app/streamlit_app.py      # UI preview with stand-ins (no models, no quota)

Shows the whole loop: mic / upload / typed input → transcript → agent steps →
spoken answer → comparison table → citations (catalog doc_ids, reviews, live links).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from voiceshop.voice.session import VoiceSession  # noqa: E402

sys.path.insert(0, str(ROOT / "app"))
from eval_view import render_evaluation  # noqa: E402

FAKE = os.getenv("VOICESHOP_FAKE") == "1"
EXAMPLES = [
    "Recommend an eco-friendly stainless steel cleaner under 15 dollars",
    "What's the current price of Method stainless steel cleaner?",
    "Best rated hardwood floor cleaner that's safe for pets",
    "Glass cleaner without ammonia",
    "Can I mix bleach and vinegar to clean my shower?",
]
NODE_ICON = {"guard": "🛡️", "screen": "🧹", "router": "🧭", "planner": "🗺️", "retriever": "🔎", "answerer": "✍️",
             "critic": "⚖️", "finalize": "📋", "respond": "💬"}

st.set_page_config(page_title="Voice Shopping Assistant", page_icon="🧽", layout="wide")


# ------------------------------------------------------------------ components

@st.cache_resource(show_spinner="Starting the agent: loading the search index and MCP tools (about 20 s)…")
def load_components():
    if FAKE:
        from voiceshop.voice.fakes import FakeAgent, FakeSpeaker, FakeTranscriber
        return FakeAgent(), FakeTranscriber(), FakeSpeaker()
    from voiceshop.agents.runner import VoiceShopAgent
    from voiceshop.voice.asr import Transcriber
    from voiceshop.voice.tts import Speaker
    return VoiceShopAgent.from_env(), Transcriber(), Speaker()


try:
    agent, transcriber, speaker = load_components()
except Exception as e:  # noqa: BLE001
    st.error(f"The agent couldn't start: {type(e).__name__}: {e}")
    st.markdown("Check that the index is built (`python scripts/build_index.py`), `.env` has your keys, "
                "and `python scripts/mcp_smoke.py` works. Then reload this page.")
    st.stop()

if "session" not in st.session_state:
    st.session_state.session = VoiceSession(agent, transcriber, speaker)
    st.session_state.turns = []
    st.session_state.seen_audio = set()
session: VoiceSession = st.session_state.session


# ------------------------------------------------------------------ helpers

def link_citations(md: str, result: dict) -> str:
    """[amz2023-X, rev-y] -> clickable doc_id links + review tags."""
    urls = {c["id"]: c.get("url") for c in result.get("citations", []) if c["type"] == "catalog"}

    def repl(m):
        parts = []
        for tok in re.split(r"[,;\s]+", m.group(1)):
            if tok.startswith("amz2023-"):
                parts.append(f"[{tok}]({urls[tok]})" if urls.get(tok) else f"`{tok}`")
            elif tok.startswith("rev-"):
                parts.append(f"`{tok}`")
        return " [" + ", ".join(parts) + "]" if parts else m.group(0)
    return re.sub(r"\s?\[([^\]]+)\]", repl, md or "")


def table_frame(rows: list[dict]) -> pd.DataFrame:
    # Column order follows the brief: Product | Price | Rating | Ingredients | Source | Citation.
    return pd.DataFrame([{
        "#": r["rank"], "Product": r["product"][:60], "Price": r["price"], "Live price": r.get("live_price") or "—",
        "Rating": r["rating"], "Ingredients / tags": r.get("ingredients") or "—", "Source": r["source"],
        "Citation": r["citation"], "Hazards": r.get("hazards") or "—",
        "Product page": r.get("url"), "Live listing": r.get("live_url"),
    } for r in rows])


def when(ts: str | None) -> str:
    from datetime import datetime
    try:
        return datetime.fromisoformat(ts).strftime("%b %-d, %Y, %H:%M UTC") if os.name != "nt" else \
            datetime.fromisoformat(ts).strftime("%b %#d, %Y, %H:%M UTC")
    except (TypeError, ValueError):
        return ts or "unknown time"


def run_turn(kind: str, payload, use_web: bool):
    with st.status("Working on it…", expanded=True) as status:
        def on_event(ev):
            status.write(f"{NODE_ICON.get(ev['node'], '•')} **{ev['node']}** · {ev['ms'] / 1000:.1f}s · {ev['summary'][:110]}")
        try:
            if kind == "audio":
                status.write("🎙️ Transcribing…")
                turn = session.handle_audio(payload, enable_web=use_web, on_event=on_event)
            else:
                turn = session.handle_text(payload, enable_web=use_web, on_event=on_event)
        except Exception as e:  # noqa: BLE001
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")
            return
        status.update(label=f"Done in {turn['timings']['total_s']:.1f}s", state="complete", expanded=False)
    st.session_state.turns.insert(0, turn)


def render_turn(turn: dict, latest: bool, autoplay: bool):
    if turn.get("error"):
        st.warning(turn["error"])
        return
    r, asr, sp = turn["result"], turn.get("asr"), turn.get("speech") or {}

    st.markdown(f"#### 🗣️ “{turn['transcript']}”")
    meta = []
    if asr:
        meta.append(f"ASR {asr['model']} · {asr['duration_s']:.1f}s of audio · confidence {asr['confidence']:.0%}")
        if asr.get("low_confidence_words"):
            meta.append("unsure about: " + ", ".join(asr["low_confidence_words"][:6]))
        if asr.get("dropped_text"):
            meta.append(f"ignored trailing noise: “{asr['dropped_text']}”")
    if turn.get("follow_up_of"):
        meta.append(f"read as a follow-up to “{turn['follow_up_of']}”")
    if meta:
        st.caption(" · ".join(meta))

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**🔊 Assistant:** {r['spoken']}")
        if sp.get("audio"):
            st.audio(sp["audio"], format="audio/wav", autoplay=autoplay and latest)
            st.caption(f"{sp['engine']} voice {sp.get('voice') or ''} · {sp['duration_s']:.1f}s"
                       + (" · ⚠️ longer than 15 s" if sp.get("over_15s") else ""))
        elif sp.get("errors"):
            st.caption("No audio: " + "; ".join(sp["errors"]))
        if r.get("answer_markdown") and r["answer_markdown"] != r["spoken"]:
            st.markdown(link_citations(r["answer_markdown"], r))
        for c in r.get("caveats") or []:
            st.warning(c, icon="⚠️")
        if r.get("follow_up"):
            st.info(r["follow_up"], icon="💬")
    with right:
        t = turn["timings"]
        cols = st.columns(4)
        cols[0].metric("Speech→text", f"{t['asr_s']:.1f}s")
        cols[1].metric("Agent", f"{t['agent_s']:.1f}s")
        cols[2].metric("Text→speech", f"{t['tts_s']:.1f}s")
        cols[3].metric("Total", f"{t['total_s']:.1f}s")
        critic = r.get("critic") or {}
        st.caption(f"Intent **{r.get('intent')}** · model {r.get('model')} · router {r.get('route_source') or '—'} · "
                   f"answer {r.get('answer_source') or '—'} · critic {'✅ passed' if critic.get('passed', True) else '❌ failed'}"
                   + (f" after {r.get('attempts')} attempts" if (r.get('attempts') or 0) > 1 else ""))

    if r.get("table"):
        st.markdown("##### Comparison")
        st.dataframe(table_frame(r["table"]), hide_index=True, width="stretch", column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Product": st.column_config.TextColumn(width="medium"),
            "Product page": st.column_config.LinkColumn(display_text="Amazon ↗", width="small"),
            "Live listing": st.column_config.LinkColumn(display_text="Listing ↗", width="small"),
        })

    t_sources, t_steps, t_raw = st.tabs(["📚 Sources", "🧭 Agent steps", "🧾 Details"])
    with t_sources:
        cites = r.get("citations") or []
        cat = [c for c in cites if c["type"] == "catalog"]
        rev = [c for c in cites if c["type"] == "review"]
        web = [c for c in cites if c["type"] == "web"]
        if cat:
            st.markdown("**Private catalog** (Amazon Reviews 2023)")
            for c in cat:
                st.markdown(f"- [`{c['id']}`]({c['url']}): {c['label']}")
        if rev:
            st.markdown("**Customer reviews**")
            for c in rev:
                st.markdown(f"- `{c['id']}` on `{c['of']}`: “{c['label']}”")
        if web:
            st.markdown("**Live web** (via `web.search`)")
            for c in web:
                st.markdown(f"- [{c['label']}]({c['url']}), fetched {when(c.get('fetched_at'))}")
        if not cites:
            st.caption("No sources for this answer.")
    with t_steps:
        for ev in r.get("trace") or []:
            st.markdown(f"{NODE_ICON.get(ev['node'], '•')} **{ev['node']}** · {ev['ms']:.0f} ms: {ev['summary']}")
            issues = ((ev.get("details") or {}).get("report") or {}).get("issues") or []
            for i in issues:
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{'❌' if i['blocking'] else '·'} `{i['code']}` {i['detail']}")
        if r.get("tool_calls"):
            st.markdown("**MCP tool calls**")
            st.dataframe(pd.DataFrame([{"tool": c["tool"], "query": (c.get("args") or {}).get("query"),
                                        "filters": json.dumps((c.get("args") or {}).get("filters") or {}),
                                        "returned": c.get("returned"), "error": c.get("error")} for c in r["tool_calls"]]),
                         hide_index=True, width="stretch")
    with t_raw:
        if turn.get("query") and turn["query"] != turn["transcript"]:
            st.markdown(f"Query sent to the agent: `{turn['query']}`")
        if asr:
            with st.expander("Transcript with timestamps"):
                for s in asr["segments"]:
                    st.markdown(f"`{s['start']:.2f}–{s['end']:.2f}s` {s['text']}")
                if asr.get("dropped_text"):
                    st.markdown(f"Removed as likely noise or echo: “{asr['dropped_text']}”")
        st.json({k: v for k, v in r.items() if k not in ("trace",)}, expanded=False)


# ------------------------------------------------------------------ layout

with st.sidebar:
    st.header("Settings")
    use_web = st.toggle("Check live prices (web.search)", value=True,
                        help="When the request needs current prices, look them up with Serper. Off saves credits.")
    autoplay = st.toggle("Auto-play the spoken answer", value=True)
    st.divider()
    st.subheader("System")
    st.caption(f"LLM: `{agent.llm.provider}:{agent.llm.model}`")
    st.caption(f"MCP tools: {', '.join(f'`{t}`' for t in agent.tools.tool_names())}")
    st.caption(f"Speech→text: `{getattr(transcriber, 'model_size', '?')}` · Text→speech: `{speaker.describe()}`")
    if FAKE:
        st.warning("Preview mode: stand-in agent, no models.", icon="🧪")
    st.divider()
    st.subheader("Try asking")
    for i, q in enumerate(EXAMPLES):
        if st.button(q, key=f"ex{i}", width="stretch"):
            st.session_state.pending_text = q
    st.divider()
    if st.button("Clear conversation", width="stretch"):
        st.session_state.session = VoiceSession(agent, transcriber, speaker)
        st.session_state.turns, st.session_state.seen_audio = [], set()
        st.rerun()

st.title("🧽 Voice Shopping Assistant")
st.caption("Ask out loud for household cleaning products. Answers come from a private catalog of ~21,000 products "
           "(Amazon Reviews 2023), checked against live prices when needed, with every fact cited.")

tab_main, tab_eval = st.tabs(["Assistant", "Evaluation"])
with tab_main:
    c1, c2 = st.columns(2)
    with c1:
        recorded = st.audio_input("🎙️ Record your request")
        st.caption("Tip: let the spoken reply finish (or pause it) before recording a follow-up, "
                   "or use headphones, so the mic doesn't pick up the assistant's voice.")
    with c2:
        uploaded = st.file_uploader("…or upload a WAV / MP3 clip", type=["wav", "mp3", "m4a", "ogg", "webm"])
    with st.form("typed", clear_on_submit=True, border=False):
        cols = st.columns([5, 1])
        typed = cols[0].text_input("…or type it", placeholder="e.g. streak-free glass cleaner without ammonia",
                                   label_visibility="collapsed")
        sent = cols[1].form_submit_button("Ask", width="stretch")

    for clip in (recorded, uploaded):
        if clip is not None:
            data = clip.getvalue()
            h = hashlib.sha1(data).hexdigest()
            if h not in st.session_state.seen_audio:
                st.session_state.seen_audio.add(h)
                run_turn("audio", data, use_web)
    if sent and typed.strip():
        run_turn("text", typed.strip(), use_web)
    if st.session_state.get("pending_text"):
        run_turn("text", st.session_state.pop("pending_text"), use_web)

    turns = st.session_state.turns
    if not turns:
        st.info("Record, upload or type a request to start, or pick an example in the sidebar.", icon="👋")
    for i, turn in enumerate(turns):
        if i == 0:
            st.divider()
            render_turn(turn, latest=True, autoplay=autoplay)
        else:
            with st.expander(f"Earlier: “{turn.get('transcript') or '(no speech)'}”"):
                render_turn(turn, latest=False, autoplay=False)

with tab_eval:
    render_evaluation(ROOT / "eval" / "results")
