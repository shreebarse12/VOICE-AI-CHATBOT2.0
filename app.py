"""
app.py — Voice AI with Streamlit Frontend
==========================================
This is the entire app in one file.

HOW IT WORKS:
  1. User clicks the mic button → browser records audio
  2. Streamlit's st.audio_input() captures the recording as WAV bytes
  3. We pipe those bytes through: STT → RAG → LLM → TTS
  4. The AI response text + audio plays back in the browser

WHY PUSH-TO-TALK (not always-listening):
  Streamlit runs as a Python script that re-executes top-to-bottom
  on every user interaction. It cannot hold a persistent WebSocket
  connection for streaming audio. So we use push-to-talk:
  - User holds mic button while speaking
  - Releases → audio sent to pipeline
  - Response plays back

  This is simpler and works great for demos and assignments.

DEPLOYMENT:
  Push to GitHub → connect to share.streamlit.io → set GROQ_API_KEY secret
  Completely free. No servers, no nginx, no Docker.
"""

import asyncio
import io
import os
import time
import wave

import streamlit as st
from dotenv import load_dotenv

# ── Load env vars ─────────────────────────────────────────────────────────────
load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Voice AI",
    page_icon="🎙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Imports AFTER env load ─────────────────────────────────────────────────────
from stt import STT
from llm import LLM
from tts import TTS
from rag import RAG

# ── CSS styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark theme tweaks */
    .stApp { background-color: #0a0a0f; }

    /* Chat message bubbles */
    .user-bubble {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 12px 12px 4px 12px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #4fc3f7;
        font-size: 0.95rem;
    }
    .ai-bubble {
        background: #12122a;
        border: 1px solid #2a2a4a;
        border-radius: 12px 12px 12px 4px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #e2e2f0;
        font-size: 0.95rem;
    }
    .label {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.3rem;
    }
    .user-label { color: #4fc3f7; }
    .ai-label   { color: #7c6af7; }

    /* Latency badge */
    .latency {
        font-size: 0.68rem;
        color: #6b6b8a;
        margin-top: 0.25rem;
    }

    /* Status pill */
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-family: monospace;
        margin-bottom: 1rem;
    }
    .status-ready      { background: #1a2a1a; color: #4ade80; border: 1px solid #2a4a2a; }
    .status-processing { background: #1a1a2e; color: #7c6af7; border: 1px solid #2a2a4a; }
    .status-error      { background: #2a1a1a; color: #f97373; border: 1px solid #4a2a2a; }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }

    /* Audio recorder button */
    .stAudioInput > div {
        background: #13131a !important;
        border: 1px solid #1e1e2e !important;
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
# Streamlit re-runs top-to-bottom on every interaction.
# st.session_state persists values across re-runs within one session.

if "conversation" not in st.session_state:
    st.session_state.conversation = []          # list of {role, text, latency_ms}

if "stt" not in st.session_state:
    st.session_state.stt = STT()

if "llm" not in st.session_state:
    st.session_state.llm = LLM()

if "tts" not in st.session_state:
    st.session_state.tts = TTS()

if "rag" not in st.session_state:
    st.session_state.rag = RAG()
    # Load knowledge base once at startup
    asyncio.run(st.session_state.rag.load_documents("knowledge_base"))

if "history" not in st.session_state:
    # LLM conversation history (OpenAI format)
    st.session_state.history = [
        {
            "role": "system",
            "content": (
                "You are a helpful, concise voice assistant. "
                "Keep responses to 1-3 sentences since they will be spoken aloud. "
                "Do not use markdown, bullet points, or special characters. "
                "Speak naturally as if in conversation."
            )
        }
    ]

if "processing" not in st.session_state:
    st.session_state.processing = False


# ── Helper: run async from sync Streamlit ────────────────────────────────────
def run_async(coro):
    """
    Streamlit runs synchronously. Our pipeline is async.
    This helper runs an async coroutine from sync context.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Already in an event loop (shouldn't happen in Streamlit but just in case)
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ── Core pipeline ─────────────────────────────────────────────────────────────
async def process_audio(audio_bytes: bytes) -> dict:
    """
    Run the full STT → RAG → LLM → TTS pipeline on recorded audio.

    Returns dict with:
      transcript    : what the user said
      ai_text       : AI's text response
      audio_data    : MP3 bytes to play
      stt_latency   : STT time in ms
      total_latency : total pipeline time in ms
    """
    t0 = time.time()

    stt  = st.session_state.stt
    llm  = st.session_state.llm
    tts  = st.session_state.tts
    rag  = st.session_state.rag

    # ── STT ───────────────────────────────────────────────────────────────────
    # st.audio_input() gives us WAV bytes.
    # Extract raw PCM from the WAV for our STT module.
    pcm_data = extract_pcm_from_wav(audio_bytes)
    if not pcm_data:
        return {"error": "Could not read audio. Please try again."}

    transcript = await stt.transcribe(pcm_data)
    if not transcript:
        return {"error": "Could not understand audio. Please speak clearly and try again."}

    t_stt = time.time()
    stt_latency = int((t_stt - t0) * 1000)

    # ── RAG ───────────────────────────────────────────────────────────────────
    rag_context = await rag.retrieve(transcript)

    # ── LLM ───────────────────────────────────────────────────────────────────
    messages = list(st.session_state.history)
    user_content = transcript
    if rag_context:
        user_content = f"{rag_context}\n\nUser question: {transcript}"

    messages.append({"role": "user", "content": user_content})

    # Collect full response (Streamlit can't stream into a widget mid-render)
    ai_text = ""
    async for sentence in llm.stream_response(messages, max_tokens=300):
        ai_text += sentence + " "
    ai_text = ai_text.strip()

    # Update conversation history
    st.session_state.history.append({"role": "user",      "content": transcript})
    st.session_state.history.append({"role": "assistant", "content": ai_text})

    # Cap history at 20 exchanges to avoid token overflow
    if len(st.session_state.history) > 41:
        st.session_state.history = (
            [st.session_state.history[0]] +
            st.session_state.history[-40:]
        )

    # ── TTS ───────────────────────────────────────────────────────────────────
    audio_chunks = []
    async for chunk in tts.stream_audio(ai_text):
        audio_chunks.append(chunk)
    audio_data = b"".join(audio_chunks)

    total_latency = int((time.time() - t0) * 1000)

    return {
        "transcript":     transcript,
        "ai_text":        ai_text,
        "audio_data":     audio_data,
        "stt_latency":    stt_latency,
        "total_latency":  total_latency,
    }


def extract_pcm_from_wav(wav_bytes: bytes) -> bytes:
    """
    Extract raw PCM samples from WAV file bytes.
    st.audio_input() returns WAV format.
    Our STT module expects raw 16-bit PCM bytes.
    """
    try:
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            # Read all frames as raw PCM bytes
            pcm = wf.readframes(wf.getnframes())
            sample_rate = wf.getframerate()
            channels    = wf.getnchannels()
            sampwidth   = wf.getsampwidth()

        # If stereo, convert to mono by taking left channel only
        if channels == 2 and sampwidth == 2:
            import struct
            samples = struct.unpack(f"<{len(pcm)//2}h", pcm)
            # Take every other sample (left channel)
            mono = struct.pack(f"<{len(samples)//2}h", *samples[::2])
            return mono

        return pcm
    except Exception as e:
        st.error(f"Audio read error: {e}")
        return b""


# ── UI ────────────────────────────────────────────────────────────────────────

# Header
st.markdown("## 🎙 Voice AI")
st.markdown("Powered by **Groq** (Whisper STT + Llama LLM) + **gTTS**", unsafe_allow_html=False)

# API key check
if not os.getenv("GROQ_API_KEY"):
    st.error(
        "⚠️  GROQ_API_KEY not set. "
        "Get a free key at [console.groq.com](https://console.groq.com) "
        "and add it to your `.env` file or Streamlit secrets."
    )

st.divider()

# ── Microphone input ──────────────────────────────────────────────────────────
st.markdown("#### Speak your message")
st.caption("Click the microphone, speak, then click stop. The AI will respond.")

audio_input = st.audio_input(
    label="Record your voice",
    key="audio_recorder",
)

# ── Process when audio is recorded ───────────────────────────────────────────
if audio_input is not None:
    audio_bytes = audio_input.read()

    if audio_bytes and len(audio_bytes) > 1000:  # skip empty recordings
        with st.spinner("Processing..."):
            result = run_async(process_audio(audio_bytes))

        if "error" in result:
            st.error(result["error"])
        else:
            # Add to conversation display
            st.session_state.conversation.append({
                "role":       "user",
                "text":       result["transcript"],
                "latency_ms": result["stt_latency"],
            })
            st.session_state.conversation.append({
                "role":       "ai",
                "text":       result["ai_text"],
                "latency_ms": result["total_latency"],
                "audio":      result["audio_data"],
            })

            # Auto-play the AI response audio
            if result.get("audio_data"):
                st.audio(result["audio_data"], format="audio/mp3", autoplay=True)

st.divider()

# ── Conversation history ──────────────────────────────────────────────────────
if st.session_state.conversation:
    st.markdown("#### Conversation")

    # Show most recent first
    for turn in reversed(st.session_state.conversation):
        if turn["role"] == "user":
            st.markdown(f"""
<div class="user-bubble">
  <div class="label user-label">You</div>
  {turn["text"]}
  <div class="latency">STT: {turn["latency_ms"]}ms</div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="ai-bubble">
  <div class="label ai-label">AI</div>
  {turn["text"]}
  <div class="latency">Total: {turn["latency_ms"]}ms</div>
</div>""", unsafe_allow_html=True)

    # Clear conversation button
    if st.button("🗑 Clear conversation", use_container_width=False):
        st.session_state.conversation = []
        st.session_state.history = [st.session_state.history[0]]  # keep system prompt
        st.rerun()

else:
    st.markdown(
        "<p style='color:#6b6b8a;font-size:0.9rem'>No conversation yet. Record your first message above.</p>",
        unsafe_allow_html=True
    )

# ── Sidebar: settings & info ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Settings")

    # Show which providers are active
    st.markdown("**Active providers:**")
    groq_key = os.getenv("GROQ_API_KEY", "")
    st.markdown(f"- STT: {'Groq Whisper' if groq_key else 'Mock'}")
    st.markdown(f"- LLM: {'Groq Llama 3.3' if groq_key else 'Mock'}")
    st.markdown(f"- TTS: gTTS (Google, free)")

    st.divider()
    st.markdown("### Latency info")
    if st.session_state.conversation:
        ai_turns = [t for t in st.session_state.conversation if t["role"] == "ai"]
        if ai_turns:
            avg = sum(t["latency_ms"] for t in ai_turns) // len(ai_turns)
            st.metric("Avg response time", f"{avg}ms")
            st.metric("Turns", len(ai_turns))

    st.divider()
    st.markdown("### About")
    st.caption(
        "Real-time voice AI built with:\n"
        "- Groq Whisper (STT)\n"
        "- Llama 3.3 70B (LLM)\n"
        "- gTTS (TTS)\n"
        "- Streamlit (UI)"
    )
