"""Chat page — native Streamlit chat interface."""

import streamlit as st
from backend.rag_pipeline import RAGPipeline

STARTERS = [
    "Am I qualified for this role?",
    "What skills should I improve first?",
    "Why is my match score low?",
    "What projects should I add?",
    "How can I pass the ATS screen?",
    "Generate 3 more technical questions.",
]

def render_chat_page(pipeline: RAGPipeline) -> None:
    st.header("AI Career Coach")
    st.write("Ask anything about your resume, job fit, or interview prep.")

    if not (st.session_state.get("resume_text") and st.session_state.get("job_text")):
        st.info("Upload your documents first, then come back to chat.")
        if st.button("Go to Upload", key="goto_upload_c"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    history = st.session_state["chat_history"]

    # Render history using native Streamlit chat UI
    for turn in history:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.write(turn["bot"])

    # Starters (only when empty)
    if not history:
        st.write("Try asking:")
        cols = st.columns(3)
        for i, q in enumerate(STARTERS):
            with cols[i % 3]:
                if st.button(q, key=f"starter_{i}", use_container_width=True):
                    st.session_state["pending_q"] = q
                    st.rerun()

    # Input using native chat_input
    pending = st.session_state.pop("pending_q", None)
    
    if prompt := st.chat_input("Ask a question about your resume or job fit…") or pending:
        # Display user message instantly
        with st.chat_message("user"):
            st.write(prompt)
            
        # Display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = pipeline.chat(question=prompt.strip())
                    answer = result.get("answer", "No response generated.")
                    st.write(answer)
                    
                    st.session_state["chat_history"].append({
                        "user": prompt.strip(),
                        "bot":  answer,
                    })
                except Exception as e:
                    st.error(str(e))

    # Controls
    if history:
        st.divider()
        col_clr, col_exp = st.columns(2)
        with col_clr:
            if st.button("Clear Chat", key="clear_chat", use_container_width=True):
                st.session_state["chat_history"] = []
                pipeline.reset_chat()
                st.rerun()
        with col_exp:
            chat_text = "\n\n".join(
                f"You: {t['user']}\n\nAI Coach: {t['bot']}" for t in history
            )
            st.download_button(
                "Export Chat",
                data=chat_text,
                file_name="chat_export.txt",
                mime="text/plain",
                use_container_width=True,
                key="export_chat",
            )
        st.caption("All responses generated locally by Gemma 2B. No data is sent externally.")
