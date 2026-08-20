# ResumeAI Pro — Project Overview

> A purely explanatory document. It describes what the project is, what every file
> and folder does, how the pieces interact at runtime, and which issues exist in the
> current code. It intentionally contains **no setup or installation instructions**.

---

## 1. What This Project Does

**ResumeAI Pro** is a Streamlit web application that compares a candidate's **resume**
against a **job description** and produces AI-generated career guidance. From a single
pair of documents it can:

- **Analyze** the resume vs. the job — match score, strengths, missing skills/technologies,
  ATS keyword suggestions, and a hiring recommendation.
- **Generate interview questions** — technical, behavioral, HR/culture-fit, scenario-based,
  and questions the candidate should ask.
- **Generate a tailored CV** — an ATS-optimized rewrite of the resume aligned to the job.
- **Chat** — a conversational AI career coach grounded in the uploaded documents.
- **Export** analysis reports and CVs to PDF.

Under the hood it is a **Retrieval-Augmented Generation (RAG)** system:

- PDF/text is extracted, chunked, embedded locally, and indexed in **FAISS**.
- Relevant chunks are retrieved by semantic similarity and injected into prompts.
- Inference runs on **Groq API** (fast cloud, primary) with automatic fallback to a
  **local Ollama + Gemma 2B** model when Groq is unavailable.

Everything except the Groq call runs locally: embeddings, vector search, and PDF parsing
require no external services.

---

## 2. File & Folder Breakdown

### Root

| Path | Purpose | Connects to |
|---|---|---|
| `app.py` | Application entry point and page router. Configures logging + Streamlit page, builds a cached singleton `RAGPipeline`, initializes session state, renders the sidebar, and dispatches to the selected page. | Imports the whole `backend`, `frontend`, and `utils` surface. |
| `requirements.txt` | Python dependency pins (Streamlit, LangChain stack, Groq, FAISS, sentence-transformers, torch, pdfplumber, reportlab, python-dotenv, etc.). | Declares what every module imports. |
| `README.md` | User-facing quick start, provider fallback explanation, and feature list. | Documents `app.py` usage. |
| `.gitignore` | Excludes `.env`, `__pycache__/`, compiled Python, and the persisted `data/faiss_index/` directory from version control. | Keeps secrets and generated artifacts out of git. |
| `PROJECT_OVERVIEW.md` | This document. | — |

### `backend/` — Core engine (framework-agnostic, no Streamlit)

| Path | Purpose | Connects to |
|---|---|---|
| `backend/__init__.py` | Package marker. **Empty.** | Makes `backend` importable. |
| `backend/rag_pipeline.py` | The orchestrator. `RAGPipeline` wires together the PDF processor, vector store, and LLM engine, and exposes high-level steps: `ingest_*`, `build_index`, `run_analysis`, `generate_interview_questions`, `generate_cv`, `chat`, `reset_chat`, `check_system_health`. Also defines a `SessionState` dataclass. | Constructed once in `app.py`; called by every frontend page. |
| `backend/pdf_processor.py` | `PDFProcessor` — extracts text from PDF bytes via **pdfplumber**, and splits text into overlapping chunks with LangChain's `RecursiveCharacterTextSplitter`. Produces `Document` objects with `{source, type}` metadata. Also counts pages. | Used by `rag_pipeline.py` for ingestion. |
| `backend/vector_store.py` | `VectorStoreManager` — lazily loads the local HuggingFace embedding model (`all-MiniLM-L6-v2`), builds/queries a **FAISS** index, exposes `similarity_search`, `get_retriever`, and save/load persistence, plus an `is_ready` flag. | Used by `rag_pipeline.py` for indexing and retrieval. |
| `backend/llm_engine.py` | `LLMEngine` — holds the prompt templates (analysis, interview, CV, chat) and runs them through **Groq → Ollama fallback** via `_invoke_with_fallback`. Tracks the active provider and last error, parses the numeric match score, and keeps its own short chat memory. | Used by `rag_pipeline.py`; provider status is read by `frontend/sidebar.py`. |

### `frontend/` — Streamlit UI (one module per page)

> Note: there is **no** `frontend/__init__.py`; the package resolves as an implicit
> namespace package on Python 3.

| Path | Purpose | Connects to |
|---|---|---|
| `frontend/styles.py` | Injects global CSS (dark theme, gradients, button/badge styling) and provides small helpers: `score_color`, `score_verdict`, `provider_badge_html`. | Called by `app.py` (`inject_css`) and used by sidebar/analysis pages. |
| `frontend/sidebar.py` | Renders navigation, live **session status** (resume/job/index/analysis/score), the **AI provider** badge, a runtime Groq-key input, last-error display, and a "Reset Session" button. Returns the selected page key. | Reads `pipeline.llm_engine.get_provider_status()`; drives routing in `app.py`. |
| `frontend/upload_page.py` | Document ingestion UI — upload resume PDF, upload **or** paste the job description, then "Analyze My Profile" which builds the FAISS index and runs analysis. | Calls `pipeline.ingest_*`, `pipeline.build_index`, `pipeline.run_analysis`; writes results into `st.session_state`. |
| `frontend/analysis_page.py` | Renders the analysis report — score metric + progress bar, two-column strengths/gaps/ATS breakdown (parsed from the report text via `_section`), final recommendation, raw report, PDF/TXT download, and re-run/navigation actions. | Calls `pipeline.run_analysis`; uses `utils.pdf_export.text_report_to_pdf_bytes`. |
| `frontend/interview_page.py` | Generates and displays interview questions grouped into tabs by category; parses the LLM output with `_parse`. Includes static do/don't tips. | Calls `pipeline.generate_interview_questions`. |
| `frontend/cv_page.py` | Generates a tailored CV, shows preview + raw Markdown tabs, and offers PDF/Markdown download. Builds the index first if needed. | Calls `pipeline.build_index`, `pipeline.generate_cv`; uses `utils.pdf_export.markdown_cv_to_pdf_bytes`. |
| `frontend/chat_page.py` | Conversational coach — native Streamlit chat UI, starter prompts, per-turn history, clear/export controls. | Calls `pipeline.chat` and `pipeline.reset_chat`. |
| `frontend/about_page.py` | Static documentation page — tech-stack table, provider-flow and RAG-flow diagrams, setup tabs, and expandable explainers. | Standalone; imports `pandas` locally for the stack table. |

### `utils/` — Shared helpers

| Path | Purpose | Connects to |
|---|---|---|
| `utils/__init__.py` | Package marker. **Empty.** | Makes `utils` importable. |
| `utils/helpers.py` | General utilities: `configure_logging` (used at startup), plus text cleaning, truncation, word counting, key-phrase extraction, PDF/text validation, session helpers, and file-size formatting. | Only `configure_logging` is currently imported (by `app.py`); the rest are unused (see Issues). |
| `utils/pdf_export.py` | Renders reports and CVs to PDF bytes with **reportlab**: `text_report_to_pdf_bytes` (analysis report) and `markdown_cv_to_pdf_bytes` (Markdown CV). Handles headings, bullets, dividers, and `**bold**`. | Used by `analysis_page.py` and `cv_page.py` download buttons. |

---

## 3. How It Works (End-to-End Flow)

### Startup
1. `app.py` loads `.env` (if `python-dotenv` is present), configures logging via
   `utils.helpers.configure_logging`, and sets the Streamlit page config.
2. `get_pipeline()` builds a **single cached** `RAGPipeline` (`@st.cache_resource`),
   reading `GROQ_API_KEY` from the environment. The pipeline constructs its three
   components: `PDFProcessor`, `VectorStoreManager`, and `LLMEngine`.
3. `init_session_state()` seeds all session keys (texts, docs, report, score, flags).
4. `render_sidebar(pipeline)` draws navigation/status and returns the current page;
   `main()` dispatches to the matching `render_*_page` function.

### Ingestion (Upload page)
5. A resume PDF is read into bytes and passed to `pipeline.ingest_resume_pdf` →
   `PDFProcessor.process_pdf_bytes`: **pdfplumber** extracts text, then the recursive
   splitter produces `Document` chunks tagged `type="resume"`.
6. The job description is ingested the same way from a PDF, or from pasted text via
   `ingest_job_description_text` (tagged `type="job_description"`).
7. Raw text, chunks, filenames, and `is_indexed=False` are stored in `st.session_state`.

### Indexing + Analysis
8. "Analyze My Profile" calls `pipeline.build_index(resume_docs, job_docs)`, which
   resets the vector store and calls `VectorStoreManager.create_vector_store` — the
   HuggingFace model (lazy-loaded on first use) embeds all chunks into 384-dim vectors
   stored in an in-memory **FAISS** index. `is_indexed` becomes `True`.
9. `pipeline.run_analysis` runs a similarity search for skills/requirements to gather
   context chunks, then `LLMEngine.analyze_resume` fills the `ANALYSIS_PROMPT` and calls
   `_invoke_with_fallback`.
10. `_invoke_with_fallback` tries **Groq** first (`langchain_groq.ChatGroq`); on any error
    it falls back to **Ollama** (`langchain_ollama.ChatOllama`, `gemma2:2b`). If both fail
    it raises. The active provider and last error are recorded for the sidebar.
11. `LLMEngine.extract_match_score` regex-parses the percentage from the report. Report +
    score land in `st.session_state`, and the app switches to the Analysis page.

### Other pages
- **Analysis page** parses the stored report into sections for display and offers PDF/TXT
  export via `utils.pdf_export`.
- **Interview / CV pages** call `pipeline.generate_interview_questions` /
  `pipeline.generate_cv`, each retrieving its own context chunks and using its dedicated
  prompt template (CV page builds the index first if needed).
- **Chat page** calls `pipeline.chat`, which requires a ready index: it retrieves source
  documents through the FAISS retriever, adds recent conversation history, and answers via
  the same Groq→Ollama fallback.

### Cross-cutting
- **State** lives in Streamlit's `st.session_state` (a plain dict keyed by strings).
- **The pipeline is a singleton**, so the FAISS index and the `LLMEngine`'s provider
  status/chat memory persist across reruns and across pages within a session.
- **Provider status** flows one way: `LLMEngine` records it during inference; the sidebar
  and page headers read it back to show which provider handled the last request.

---

## 4. Issues Found

These are drawn from reading the code; the application is broadly complete and runnable,
but the following are worth noting.

### Correctness / consistency
- **Misleading privacy caption (chat page).** `frontend/chat_page.py` ends with
  *"All responses generated locally by Gemma 2B. No data is sent externally."* This is
  inaccurate: Groq is the **primary** provider, so when a Groq key is set, chat content
  **is** sent to Groq's cloud servers.
- **Chat can be opened before an index exists.** `chat_page.py` only checks that
  `resume_text` and `job_text` are present, but `pipeline.chat` requires the FAISS index
  (built by "Analyze" or the CV page). If a user uploads documents and goes straight to
  Chat, they get a "please run analysis first" message instead of an answer — a UX gap
  rather than a crash.
- **Stale model references in docs/strings.** `backend/llm_engine.py`'s module docstring
  and class comment mention `llama3-8b-instruct`, but the configured Groq model in `app.py`
  is `openai/gpt-oss-20b`. Cosmetic, but misleading.

### Dead / unused code
- **`SessionState` dataclass** in `backend/rag_pipeline.py` is defined but never used;
  the app stores state in Streamlit's `st.session_state` dict instead.
- **`check_system_health`** in `backend/rag_pipeline.py` is implemented but never called
  from the UI.
- **Most of `utils/helpers.py` is unused.** Only `configure_logging` is imported. The
  text helpers (`clean_text`, `truncate_text`, `count_words`, `extract_key_phrases`),
  validators (`validate_pdf_bytes`, `validate_text_input`), `safe_get`, and
  `format_file_size` are dead code. Notably, `clean_text` and the validators are never
  applied on the ingestion path, so raw extracted text (and unchecked file size/type
  beyond the uploader's `type=["pdf"]`) flows straight into chunking.

### Packaging / structure
- **Missing `frontend/__init__.py`.** `backend/` and `utils/` have package markers but
  `frontend/` does not. It works via Python 3 implicit namespace packages, but it is
  inconsistent with the other packages.
- **`data/faiss_index/` is git-ignored but never written in the normal flow.** The index
  is built in memory; `VectorStoreManager.save_index` / `load_index` exist but are not
  called by any page, so persistence across sessions is currently unused.

### Dependencies / environment (runtime prerequisites, not code bugs)
- **Groq requires a valid `GROQ_API_KEY`**; without it the app silently relies on the
  Ollama fallback.
- **Ollama fallback requires a running Ollama server** with `gemma2:2b` pulled. If Groq
  is unavailable and Ollama is not running, inference raises "All LLM providers failed."
- **Heavy local dependencies.** `sentence-transformers` + `torch` are needed for
  embeddings (a large install and a first-run model download), independent of which LLM
  provider is used.
- **Deprecated import.** `HuggingFaceEmbeddings` is imported from
  `langchain_community.embeddings`; in newer LangChain this has moved to the
  `langchain-huggingface` package and emits a deprecation warning. It still functions with
  the pinned versions.

### Minor
- **Two separate chat histories.** `LLMEngine` keeps its own `_chat_history` (tuples) for
  prompt context, while `chat_page.py` keeps a separate `st.session_state["chat_history"]`
  (dicts) for display. They are kept roughly in sync via `reset_chat`, but they are
  independent stores.
