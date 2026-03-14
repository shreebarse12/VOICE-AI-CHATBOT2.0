"""
stt.py — Speech-to-Text via Groq Whisper
Reads API key from env vars OR Streamlit secrets automatically.
"""
import asyncio, io, logging, os, wave
from typing import Optional
import openai

logger = logging.getLogger("stt")

def _get_groq_key():
    """Check env vars first, then Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            pass
    return key

def pcm_to_wav_bytes(pcm_data, sample_rate=16000, channels=1, sample_width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    buf.seek(0)
    return buf.read()

class STT:
    GROQ_MODEL = "whisper-large-v3-turbo"

    def __init__(self):
        self.api_key = _get_groq_key()
        if self.api_key:
            self.client = openai.AsyncOpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
            )
            self.model = os.getenv("GROQ_STT_MODEL", self.GROQ_MODEL)
            logger.info("STT: Groq Whisper (%s)", self.model)
        else:
            self.client = None
            logger.warning("STT: No GROQ_API_KEY — mock mode")

    async def transcribe(self, pcm_data: bytes, sample_rate: int = 16000) -> Optional[str]:
        if len(pcm_data) < 3200:
            return None
        if not self.client:
            await asyncio.sleep(0.2)
            return "Mock transcription — add GROQ_API_KEY to .streamlit/secrets.toml"
        try:
            wav_bytes = pcm_to_wav_bytes(pcm_data, sample_rate=sample_rate)
            audio_file = io.BytesIO(wav_bytes)
            audio_file.name = "audio.wav"
            response = await self.client.audio.transcriptions.create(
                model=self.model, file=audio_file,
                language="en", response_format="text",
            )
            text = (response if isinstance(response, str) else response.text).strip()
            if not text:
                return None
            logger.info("STT: '%s'", text[:80])
            return text
        except Exception as e:
            logger.error("STT error: %s", e)
            return None
