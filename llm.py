"""
llm.py — LLM streaming via Groq
Reads API key from env vars OR Streamlit secrets.
"""
import asyncio, logging, os
from typing import AsyncGenerator, List
import openai

logger = logging.getLogger("llm")
SENTENCE_ENDINGS = {'.', '!', '?', ':', ';'}

def _get_groq_key():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            pass
    return key

class LLM:
    def __init__(self):
        self.mock_mode = False
        provider = os.getenv("LLM_PROVIDER", "groq").lower()

        if provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY", "")
            if api_key:
                import anthropic
                self.client = anthropic.AsyncAnthropic(api_key=api_key)
                self.model = os.getenv("LLM_MODEL", "claude-3-haiku-20240307")
                self.provider = "anthropic"
                logger.info("LLM: Anthropic (%s)", self.model)
            else:
                self.mock_mode = True
        else:
            api_key = _get_groq_key()
            if api_key:
                self.client = openai.AsyncOpenAI(
                    api_key=api_key,
                    base_url="https://api.groq.com/openai/v1",
                )
                self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
                self.provider = "groq"
                logger.info("LLM: Groq (%s)", self.model)
            else:
                logger.warning("LLM: No API key — mock mode")
                self.mock_mode = True

    async def stream_response(self, messages: List[dict], max_tokens: int = 300) -> AsyncGenerator[str, None]:
        if self.mock_mode:
            for s in ["Hello! I'm in mock mode.", "Add GROQ_API_KEY to .streamlit/secrets.toml"]:
                await asyncio.sleep(0.3)
                yield s
            return
        if getattr(self, "provider", "") == "anthropic":
            async for s in self._stream_anthropic(messages, max_tokens):
                yield s
        else:
            async for s in self._stream_groq(messages, max_tokens):
                yield s

    async def _stream_groq(self, messages, max_tokens):
        buffer = ""
        try:
            stream = await self.client.chat.completions.create(
                model=self.model, messages=messages,
                max_tokens=max_tokens, stream=True, temperature=0.7,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta is None:
                    continue
                buffer += delta
                sentence, buffer = self._extract(buffer)
                if sentence:
                    yield sentence
            if buffer.strip():
                yield buffer.strip()
        except Exception as e:
            logger.error("LLM error: %s", e)
            yield "Sorry, I ran into an error. Please try again."

    async def _stream_anthropic(self, messages, max_tokens):
        buffer = ""
        system_msg = ""
        filtered = [m for m in messages if m["role"] != "system"]
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
        try:
            async with self.client.messages.stream(
                model=self.model, max_tokens=max_tokens,
                system=system_msg, messages=filtered,
            ) as stream:
                async for text in stream.text_stream:
                    buffer += text
                    sentence, buffer = self._extract(buffer)
                    if sentence:
                        yield sentence
            if buffer.strip():
                yield buffer.strip()
        except Exception as e:
            logger.error("LLM error: %s", e)
            yield "Sorry, I ran into an error."

    @staticmethod
    def _extract(buffer):
        for i, c in enumerate(buffer):
            if c in SENTENCE_ENDINGS and i + 1 < len(buffer) and buffer[i+1] in (' ', '\n'):
                s = buffer[:i+1].strip()
                r = buffer[i+2:].lstrip()
                if s:
                    return s, r
        return "", buffer
