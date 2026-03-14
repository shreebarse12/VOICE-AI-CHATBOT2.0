"""
tts.py — Text-to-Speech (gTTS default, free)
"""
import asyncio, logging, io, os
from typing import AsyncGenerator

logger = logging.getLogger("tts")
CHUNK_SIZE = 4096

class TTS:
    def __init__(self):
        provider = os.getenv("TTS_PROVIDER", "gtts").lower()
        self.provider = provider
        try:
            import gtts  # noqa
            logger.info("TTS: gTTS (free)")
        except ImportError:
            logger.warning("TTS: gtts not installed — pip install gtts")
            self.provider = "mock"

    async def stream_audio(self, text: str) -> AsyncGenerator[bytes, None]:
        if not text.strip():
            return
        if self.provider == "mock":
            yield b""
            return
        from gtts import gTTS

        def _gen():
            buf = io.BytesIO()
            gTTS(text=text, lang="en", slow=False).write_to_fp(buf)
            buf.seek(0)
            return buf.read()

        loop = asyncio.get_event_loop()
        mp3 = await loop.run_in_executor(None, _gen)
        for i in range(0, len(mp3), CHUNK_SIZE):
            yield mp3[i:i + CHUNK_SIZE]
            await asyncio.sleep(0)
