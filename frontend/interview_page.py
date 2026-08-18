"""Interview page — native Streamlit interface."""

import re
from typing import List

import streamlit as st
from backend.rag_pipeline import RAGPipeline

CATEGORIES = [
    ("Technical",        "TECHNICAL QUESTIONS"),
    ("Behavioral",       "BEHAVIORAL QUESTIONS"),
    ("HR / Culture Fit", "HR / CULTURE FIT QUESTIONS"),
    ("Scenario",         "SCENARIO-BASED QUESTIONS"),
    ("Ask Them",         "QUESTIONS CANDIDATE SHOULD ASK"),
]

def _parse(text: str, header: str) -> List[str]:
    lines = text.splitlines()
    in_section = False
    block_lines = []
    
    header_clean = re.sub(r'[^a-zA-Z0-9]', '', header).lower()
    
    for line in lines:
        line_clean = re.sub(r'[^a-zA-Z0-9]', '', line).lower()
        
        if header_clean in line_clean and len(line_clean) <= len(header_clean) + 15:
            in_section = True
            continue
            
        if in_section:
            is_new_header = bool(re.match(r'^[\#\*\s]+[A-Z]', line)) or (line.isupper() and len(line.strip()) > 5)
            if is_new_header and not re.match(r'^[-•*\d.)]\s', line.strip()):
                if ':' in line or '*' in line or '#' in line or (line.strip() and line.strip()[-1].isalnum()):
                    break
            block_lines.append(line)
            
    if not block_lines:
        return []
        
    block = "\n".join(block_lines)
    
    qs = re.findall(r"\d+\.\s+(.+?)(?=\n\s*\d+\.\s|\Z)", block, re.DOTALL)
    if not qs:
        qs = [
            l.strip().lstrip("•-* \t")
            for l in block_lines
            if l.strip() and not l.strip().startswith("(")
        ]
    return [re.sub(r'\s+', ' ', q).strip() for q in qs if q.strip()]

def render_interview_page(pipeline: RAGPipeline) -> None:
    st.header("Interview Preparation")
    st.write("AI-generated questions tailored to your resume and role.")

    if not (st.session_state.get("resume_text") and st.session_state.get("job_text")):
        st.info("Upload your documents first.")
        if st.button("Go to Upload", key="goto_upload_i"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    questions_text = st.session_state.get("interview_questions", "")

    col1, col2 = st.columns([4, 1])
    with col1:
        if not questions_text and st.button("Generate Interview Questions", key="gen_qs", type="primary"):
            with st.spinner("Generating questions…"):
                try:
                    qs = pipeline.generate_interview_questions(
                        st.session_state["resume_text"],
                        st.session_state["job_text"],
                    )
                    st.session_state["interview_questions"] = qs
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    with col2:
        if questions_text and st.button("Regenerate", key="regen_qs"):
            with st.spinner("…"):
                try:
                    qs = pipeline.generate_interview_questions(
                        st.session_state["resume_text"],
                        st.session_state["job_text"],
                    )
                    st.session_state["interview_questions"] = qs
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    if not questions_text:
        st.info("Click Generate to create personalised questions based on your resume and job description.")
        return

    st.divider()

    # Tabs
    tab_labels = [c[0] for c in CATEGORIES]
    tabs = st.tabs(tab_labels)

    for tab, (label, header) in zip(tabs, CATEGORIES):
        with tab:
            questions = _parse(questions_text, header)
            if not questions:
                st.info("No questions parsed for this category.")
            else:
                for i, q in enumerate(questions, 1):
                    st.markdown(f"**Q{i}:** {q}")

    st.divider()

    # Tips
    st.subheader("Quick Tips")
    col_a, col_b = st.columns(2)
    with col_a:
        st.success("**Do**\n- Use STAR method for behavioral questions\n- Quantify achievements\n- Research the company\n- Prepare 2-3 thoughtful questions to ask\n- Practice answers out loud")
    with col_b:
        st.warning("**Don't**\n- Give vague answers\n- Badmouth previous employers\n- Lie about skills\n- Ramble\n- Ignore next-step questions")
