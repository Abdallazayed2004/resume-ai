"""
ResumeAI Pro — Main Application Entry Point
============================================

Groq-powered (with Ollama fallback) Resume + Job Matching + Interview Assistant.

Usage:
    streamlit run app.py

Environment:
    GROQ_API_KEY=gsk_...   (set in env or .env file, or enter in sidebar at runtime)

Architecture:
    app.py (router/coordinator)
        ├── backend/rag_pipeline.py   ← Orchestrates the full RAG workflow
        │     ├── backend/pdf_processor.py  ← PDF text extraction + chunking
        │     ├── backend/vector_store.py   ← FAISS indexing + retrieval
        │     └── backend/llm_engine.py     ← Groq API → Ollama fallback
        ├── frontend/sidebar.py       ← Navigation + provider status
        ├── frontend/upload_page.py   ← Document ingestion UI
        ├── frontend/analysis_page.py ← Match score + analysis report
        ├── frontend/interview_page.py← Interview question generation
        ├── frontend/chat_page.py     ← Conversational AI coach
        ├── frontend/about_page.py    ← Architecture + docs
        └── utils/helpers.py          ← Shared utilities
"""

import logging
import os

import streamlit as st

# ── Load .env file if present (before any other imports) ──────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; use system env vars

# ── Configure logging ─────────────────────────────────────────────────────
from utils.helpers import configure_logging
configure_logging(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Streamlit page config (MUST be first Streamlit call) ──────────────────
st.set_page_config(
    page_title="ResumeAI Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "ResumeAI Pro · Groq-powered RAG · Ollama fallback",
    },
)

# ── Internal imports (after page config) ──────────────────────────────────
from backend.rag_pipeline import RAGPipeline
from frontend.styles import inject_css
from frontend.sidebar import render_sidebar
from frontend.upload_page import render_upload_page
from frontend.analysis_page import render_analysis_page
from frontend.interview_page import render_interview_page
from frontend.cv_page import render_cv_page
from frontend.chat_page import render_chat_page
from frontend.jobs_page import render_jobs_page
from frontend.about_page import render_about_page


# ---------------------------------------------------------------------------
# Singleton RAG Pipeline
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="⚙️ Initializing AI pipeline…")
def get_pipeline() -> RAGPipeline:
    """
    Create and cache the RAGPipeline singleton.
    Reads GROQ_API_KEY from the environment at startup.
    """
    groq_api_key = os.environ.get("GROQ_API_KEY", "")
    if groq_api_key:
        logger.info("GROQ_API_KEY detected — Groq will be used as primary LLM provider.")
    else:
        logger.info("No GROQ_API_KEY — will fall back to Ollama (gemma2:2b).")

    # Job-search credentials (optional — feature stays disabled without them).
    # JSearch is primary (covers Egypt/MENA); Adzuna is a fallback.
    jsearch_api_key = os.environ.get("JSEARCH_API_KEY", "")
    jsearch_country = os.environ.get("JSEARCH_COUNTRY", "eg")
    adzuna_app_id = os.environ.get("ADZUNA_APP_ID", "")
    adzuna_app_key = os.environ.get("ADZUNA_APP_KEY", "")
    adzuna_country = os.environ.get("ADZUNA_COUNTRY", "gb")

    pipeline = RAGPipeline(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        llm_model="gemma2:2b",
        chunk_size=800,
        chunk_overlap=150,
        retrieval_k=5,
        groq_api_key=groq_api_key,
        groq_model="openai/gpt-oss-20b",
        jsearch_api_key=jsearch_api_key,
        jsearch_country=jsearch_country,
        adzuna_app_id=adzuna_app_id,
        adzuna_app_key=adzuna_app_key,
        adzuna_country=adzuna_country,
    )
    logger.info("RAGPipeline ready.")
    return pipeline


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults = {
        "resume_text":          "",
        "job_text":             "",
        "resume_docs":          [],
        "job_docs":             [],
        "analysis_report":      "",
        "interview_questions":  "",
        "match_score":          None,
        "ats_coverage":         None,
        "is_indexed":           False,
        "resume_filename":      "",
        "job_source":           "",
        "chat_history":         [],
        "generated_cv":         "",
        "job_matches":          [],
        "job_location":         "",
        "job_query":            "",
        "current_page":         "upload",
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    inject_css()
    init_session_state()
    pipeline = get_pipeline()

    selected_page = render_sidebar(pipeline)

    if selected_page == "upload":
        render_upload_page(pipeline)
    elif selected_page == "analysis":
        render_analysis_page(pipeline)
    elif selected_page == "interview":
        render_interview_page(pipeline)
    elif selected_page == "cv":
        render_cv_page(pipeline)
    elif selected_page == "chat":
        render_chat_page(pipeline)
    elif selected_page == "jobs":
        render_jobs_page(pipeline)
    elif selected_page == "about":
        render_about_page()
    else:
        st.error(f"Unknown page: '{selected_page}'.")
        st.session_state["current_page"] = "upload"


if __name__ == "__main__":
    main()
