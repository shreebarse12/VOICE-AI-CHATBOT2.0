# Voice AI — Streamlit Version

Real-time voice conversation AI using push-to-talk.
Powered by Groq (free) + gTTS (free). Deployable on Streamlit Cloud for free.

## Run locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your Groq API key (free at console.groq.com)
# Edit .streamlit/secrets.toml:
#   GROQ_API_KEY = "gsk_your_key_here"

# 3. Run
streamlit run app.py
# Opens at http://localhost:8501
```

## Deploy to Streamlit Cloud (free)

1. Push this folder to a GitHub repo
2. Go to share.streamlit.io
3. Click "New app" → select your repo → set main file: `app.py`
4. Click "Advanced settings" → "Secrets" → paste:
   ```
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click Deploy — live in ~2 minutes at `(https://voice-ai-chatbot20.streamlit.app/)`

## How it works

```
User clicks mic → records audio → clicks stop
        ↓
Streamlit sends WAV bytes to pipeline
        ↓
STT (Groq Whisper)  ~150-250ms
        ↓
LLM (Groq Llama 3.3) ~200-400ms
        ↓
TTS (gTTS)           ~200-400ms
        ↓
Audio plays in browser + transcript shown
```

## Files

```
app.py              ← Main Streamlit app (entire UI + pipeline)
stt.py              ← Speech-to-Text (Groq Whisper)
llm.py              ← Language Model (Groq Llama)
tts.py              ← Text-to-Speech (gTTS)
rag.py              ← Retrieval-Augmented Generation (optional)
vad.py              ← Voice Activity Detection (used for audio quality check)
requirements.txt    ← Python dependencies
.streamlit/
  config.toml       ← Dark theme config
  secrets.toml      ← API keys (local only, never commit)
knowledge_base/     ← Documents for RAG (optional)
```

## Trade-offs vs WebSocket version

| Feature | Streamlit | WebSocket |
|---------|-----------|-----------|
| Deployment | Free, 2 min | Needs server setup |
| Latency | ~800-1500ms | ~600-1000ms |
| Audio | Push-to-talk | Always-listening |
| Interruption | Not supported | Supported |
| Scalability | Streamlit limits | Unlimited |
