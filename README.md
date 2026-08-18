# ResumeAI Pro

AI-powered resume ↔ job description analyzer with **Groq API** (primary) and **Ollama** (local fallback).

## Quick Start

### 1. Get a free Groq API key
Go to https://console.groq.com and create a free account.

### 2. Set your key (choose one)

**Option A — environment variable:**
```bash
export GROQ_API_KEY=gsk_your_key_here
```

**Option B — `.env` file in the project root:**
```
GROQ_API_KEY=gsk_your_key_here
```

**Option C — enter it in the sidebar** at runtime (no restart needed).

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run
```bash
streamlit run app.py
```

---

## Without Groq (local-only)

If no `GROQ_API_KEY` is set, the app falls back to **Ollama + Gemma 2B**:

```bash
# Install Ollama → https://ollama.ai/download
ollama pull gemma2:2b
streamlit run app.py
```

---

## Provider Fallback Logic

```
Request
  ↓
Groq API  ──── success ────→  Response
  │
  │ failure (no key / network / rate limit)
  ↓
Ollama (local) ────→  Response
  │
  │ failure (not running)
  ↓
Error shown in UI
```

The sidebar always shows which provider handled the last request.

---

## Features

- 📊 **Resume Analysis** — match score, strengths, gaps, ATS keywords
- 🎤 **Interview Prep** — role-specific technical, behavioral, and HR questions
- 💬 **AI Chat Coach** — conversational Q&A about your resume and fit
- ⚡ **Groq-first** — fast inference via cloud; falls back gracefully to local
- 🖥 **Privacy mode** — run fully offline with Ollama when needed
