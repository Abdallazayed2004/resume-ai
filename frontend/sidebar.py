"""Sidebar — navigation, session status, and AI provider info."""

import os
import streamlit as st
from frontend.styles import score_verdict, provider_badge_html


def render_sidebar(pipeline) -> str:
    with st.sidebar:
        # Logo / title
        st.markdown("## 🎯 ResumeAI Pro")
        st.caption("Groq-powered · Local RAG fallback")
        st.divider()

        # Navigation
        if "current_page" not in st.session_state:
            st.session_state.current_page = "upload"

        pages = [
            ("📤 Upload",    "upload"),
            ("📊 Analysis",  "analysis"),
            ("🎤 Interview", "interview"),
            ("📝 Generate CV", "cv"),
            ("💬 Chat",      "chat"),
            ("💼 Jobs",      "jobs"),
            ("ℹ️ About",     "about"),
        ]

        for label, key in pages:
            btn_type = "primary" if st.session_state.current_page == key else "secondary"
            if st.button(label, key=f"nav_{key}", use_container_width=True, type=btn_type):
                st.session_state.current_page = key
                st.rerun()

        st.divider()

        # Session Status
        st.markdown("**Session Status**")
        resume_ok = bool(st.session_state.get("resume_text"))
        job_ok    = bool(st.session_state.get("job_text"))
        indexed   = st.session_state.get("is_indexed", False)
        analysis  = bool(st.session_state.get("analysis_report"))
        score     = st.session_state.get("match_score")

        cols = st.columns(2)
        with cols[0]:
            st.markdown(f"{'✅' if resume_ok else '❌'} Resume")
            st.markdown(f"{'✅' if indexed else '❌'} Index")
        with cols[1]:
            st.markdown(f"{'✅' if job_ok else '❌'} Job Desc")
            st.markdown(f"{'✅' if analysis else '❌'} Analysis")

        if score is not None:
            st.metric("Match Score", f"{score}%", delta=score_verdict(score), delta_color="off")

        st.divider()

        # AI Provider Status
        st.markdown("**AI Provider**")
        provider_status = pipeline.llm_engine.get_provider_status()
        active = provider_status.get("active_provider", "unknown")

        if active != "unknown":
            st.markdown(provider_badge_html(active), unsafe_allow_html=True)

        groq_key_set = provider_status.get("groq_api_key_set", False)
        if groq_key_set:
            st.caption(f"Groq model: `{provider_status.get('groq_model', '')}`")
        else:
            st.caption("⚠ No Groq key — using Ollama locally")
            with st.expander("Set Groq API Key"):
                groq_key_input = st.text_input(
                    "GROQ_API_KEY",
                    type="password",
                    placeholder="gsk_...",
                    key="groq_key_input",
                )
                if st.button("Apply Key", key="apply_groq_key"):
                    if groq_key_input.strip():
                        os.environ["GROQ_API_KEY"] = groq_key_input.strip()
                        pipeline.llm_engine.groq_api_key = groq_key_input.strip()
                        pipeline.llm_engine._groq_llm = None  # reset lazy cache
                        st.success("Groq key set! Will use Groq on next request.")
                    else:
                        st.warning("Please enter a valid key.")

        last_error = provider_status.get("last_error", "")
        if last_error:
            with st.expander("⚠ Last Provider Error"):
                st.error(last_error)

        st.divider()

        if st.button("🔄 Reset Session", key="reset_all", use_container_width=True):
            for k in ["resume_text", "job_text", "resume_docs", "job_docs",
                  "analysis_report", "interview_questions", "match_score",
                  "ats_coverage", "is_indexed", "chat_history", "resume_filename",
                  "job_source", "generated_cv", "job_matches", "job_location",
                  "job_query"]:
                st.session_state.pop(k, None)
            pipeline.vector_store.reset()
            pipeline.reset_chat()
            st.rerun()

    return st.session_state.get("current_page", "upload")
