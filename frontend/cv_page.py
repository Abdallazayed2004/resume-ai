"""CV Generation page — generate an ATS-optimised CV tailored to the job description."""

import streamlit as st
from backend.rag_pipeline import RAGPipeline
from utils.pdf_export import markdown_cv_to_pdf_bytes


def render_cv_page(pipeline: RAGPipeline) -> None:
    st.markdown("## 📝 Generate Tailored CV")
    st.markdown(
        "Let AI rewrite and optimise your CV specifically for the target job description. "
        "The output is ATS-friendly and achievement-focused."
    )
    st.divider()

    has_resume = bool(st.session_state.get("resume_text"))
    has_job = bool(st.session_state.get("job_text"))

    if not has_resume or not has_job:
        missing = []
        if not has_resume:
            missing.append("resume")
        if not has_job:
            missing.append("job description")
        st.warning(f"⚠️ Please upload your {' and '.join(missing)} on the Upload page first.")
        if st.button("Go to Upload →", key="cv_goto_upload"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    # ── Controls ──────────────────────────────────────────────────────────
    col_btn, col_info = st.columns([2, 3], gap="large")
    cv_text = st.session_state.get("generated_cv", "")

    with col_btn:
        btn_label = "✨ Regenerate CV" if cv_text else "✨ Generate Tailored CV"
        if st.button(btn_label, key="gen_cv_btn", use_container_width=True, type="primary"):
            # Ensure index is built first
            if not st.session_state.get("is_indexed", False):
                with st.spinner("Building knowledge index first…"):
                    try:
                        pipeline.build_index(
                            st.session_state["resume_docs"],
                            st.session_state["job_docs"],
                        )
                        st.session_state["is_indexed"] = True
                    except Exception as e:
                        st.error(f"Index error: {e}")
                        st.stop()

            with st.spinner("✍️ AI is writing your optimised CV…"):
                try:
                    result = pipeline.generate_cv(
                        st.session_state["resume_text"],
                        st.session_state["job_text"],
                    )
                    st.session_state["generated_cv"] = result
                    st.rerun()
                except Exception as e:
                    st.error(f"Error generating CV: {e}")

    with col_info:
        provider = pipeline.llm_engine.active_provider
        if provider == "groq":
            st.info("⚡ **Groq API** active — generation will be fast.")
        elif provider == "ollama":
            st.warning("🖥 **Ollama (local)** active — generation may take 1–2 minutes.")
        else:
            st.info("🤖 Will use Groq → Ollama fallback.")

    # ── Output ────────────────────────────────────────────────────────────
    if cv_text:
        st.divider()

        tab_preview, tab_raw = st.tabs(["👁 Preview", "📋 Raw Markdown"])

        with tab_preview:
            st.markdown(cv_text)

        with tab_raw:
            st.code(cv_text, language="markdown")
            st.caption("Copy the above Markdown and paste into your favourite editor (Notion, Typora, VS Code, etc.).")

        st.divider()

        # Download — PDF (primary) + Markdown (secondary)
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇ Download CV (PDF)",
                data=markdown_cv_to_pdf_bytes(cv_text),
                file_name="tailored_cv.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "⬇ Download CV (Markdown)",
                data=cv_text,
                file_name="tailored_cv.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.divider()

        # Tips
        col_a, col_b = st.columns(2)
        with col_a:
            st.success(
                "**✅ What to do next**\n"
                "- Review the generated CV carefully\n"
                "- Verify all facts and dates are correct\n"
                "- Add any missing personal details\n"
                "- Export to PDF using your preferred tool"
            )
        with col_b:
            st.info(
                "**💡 Tips for best results**\n"
                "- Paste a detailed job description for more specific output\n"
                "- Run the Analysis first to get a match score\n"
                "- Regenerate if the result feels too generic"
            )