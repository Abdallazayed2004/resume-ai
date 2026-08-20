"""Upload page — clean light-mode interface."""

import streamlit as st
from backend.rag_pipeline import RAGPipeline


def render_upload_page(pipeline: RAGPipeline) -> None:
    st.markdown("## 📤 Upload Documents")
    st.markdown(
        "Upload your **resume** and **job description** to get started. "
        "Analysis runs in seconds via Groq (or falls back to local Ollama)."
    )
    st.divider()

    col1, col2 = st.columns(2, gap="large")

    # ── Resume ─────────────────────────────────────────────────────────
    with col1:
        st.markdown("### 1. Your Resume")
        st.caption("PDF format — max 10 MB")
        resume_file = st.file_uploader(
            "Drop your resume here or click to browse",
            type=["pdf"],
            key="resume_uploader",
            label_visibility="collapsed",
        )

        if resume_file:
            with st.spinner("Reading resume…"):
                try:
                    pdf_bytes = resume_file.read()
                    raw_text, docs = pipeline.ingest_resume_pdf(pdf_bytes, resume_file.name)
                    st.session_state.update({
                        "resume_text": raw_text,
                        "resume_docs": docs,
                        "resume_filename": resume_file.name,
                        "is_indexed": False,
                    })
                    pages = pipeline.pdf_processor.get_page_count(pdf_bytes)
                    st.success(f"✅ **{resume_file.name}** — {pages} page(s), {len(docs)} chunks")
                except Exception as e:
                    st.error(f"Error reading resume: {e}")
        elif st.session_state.get("resume_text"):
            fname = st.session_state.get("resume_filename", "resume.pdf")
            st.info(f"📄 Loaded: **{fname}**")

    # ── Job Description ────────────────────────────────────────────────
    with col2:
        st.markdown("### 2. Job Description")
        mode = st.radio(
            "Input format",
            ["📄 PDF Document", "✏️ Paste Text"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if mode == "📄 PDF Document":
            jd_file = st.file_uploader(
                "Drop job description PDF here",
                type=["pdf"],
                key="jd_uploader",
                label_visibility="collapsed",
            )
            if jd_file:
                with st.spinner("Reading job description…"):
                    try:
                        pdf_bytes = jd_file.read()
                        raw_text, docs = pipeline.ingest_job_description_pdf(pdf_bytes, jd_file.name)
                        st.session_state.update({
                            "job_text": raw_text,
                            "job_docs": docs,
                            "job_source": jd_file.name,
                            "is_indexed": False,
                        })
                        pages = pipeline.pdf_processor.get_page_count(pdf_bytes)
                        st.success(f"✅ **{jd_file.name}** — {pages} page(s), {len(docs)} chunks")
                    except Exception as e:
                        st.error(f"Error reading job description: {e}")
            elif st.session_state.get("job_text"):
                src = st.session_state.get("job_source", "job_description.pdf")
                st.info(f"💼 Loaded: **{src}**")
        else:
            jd_input = st.text_area(
                "Paste the full job description here",
                height=220,
                placeholder="Requirements:\n- 3+ years Python experience\n- Experience with machine learning…",
            )
            if st.button("Process Text →", key="process_jd", type="primary"):
                if jd_input and len(jd_input.strip()) > 50:
                    with st.spinner("Processing text…"):
                        try:
                            raw_text, docs = pipeline.ingest_job_description_text(jd_input)
                            st.session_state.update({
                                "job_text": raw_text,
                                "job_docs": docs,
                                "job_source": "pasted text",
                                "is_indexed": False,
                            })
                            st.success(f"✅ Processed — {len(docs)} chunks created")
                        except Exception as e:
                            st.error(f"Error: {e}")
                else:
                    st.warning("Please enter at least 50 characters.")

    st.divider()

    # ── Actions ─────────────────────────────────────────────────────────
    has_resume = bool(st.session_state.get("resume_text"))
    has_job    = bool(st.session_state.get("job_text"))

    if has_resume and has_job:
        st.markdown("### 3. Run Analysis")
        col_btn, col_info = st.columns([2, 3], gap="large")
        with col_btn:
            if st.button(
                "🚀 Analyze My Profile",
                key="analyze_btn",
                use_container_width=True,
                type="primary",
            ):
                # Step 1: Build FAISS index
                if not st.session_state.get("is_indexed", False):
                    with st.spinner("Step 1/2 — Building knowledge index…"):
                        try:
                            pipeline.build_index(
                                st.session_state["resume_docs"],
                                st.session_state["job_docs"],
                            )
                            st.session_state["is_indexed"] = True
                        except Exception as e:
                            st.error(f"Index error: {e}")
                            st.stop()

                # Step 2: Run analysis
                with st.spinner("Step 2/2 — Generating AI analysis…"):
                    try:
                        report, score, coverage = pipeline.run_analysis(
                            st.session_state["resume_text"],
                            st.session_state["job_text"],
                        )
                        st.session_state.update({
                            "analysis_report": report,
                            "match_score": score,
                            "ats_coverage": coverage,
                            "current_page": "analysis",
                        })
                        st.rerun()
                    except Exception as e:
                        st.error(f"Analysis error: {e}")
        with col_info:
            provider = pipeline.llm_engine.active_provider
            if provider == "groq":
                st.info("⚡ **Groq API** will be used for fast inference. Fallback to Ollama if unavailable.")
            elif provider == "ollama":
                st.warning("🖥 **Ollama (local)** is the active provider. Set GROQ_API_KEY for faster results.")
            else:
                st.info("🤖 Analysis will use Groq (if key set) → Ollama as fallback.")
    else:
        st.markdown("### 3. Run Analysis")
        missing = []
        if not has_resume:
            missing.append("resume")
        if not has_job:
            missing.append("job description")
        st.info(f"Please upload your {' and '.join(missing)} to unlock analysis.")
