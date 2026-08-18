"""About page — architecture reference with Groq integration docs."""

import streamlit as st


def render_about_page() -> None:
    st.markdown("## ℹ️ About & Architecture")
    st.markdown(
        "ResumeAI Pro uses **Groq API** for fast cloud inference with automatic "
        "fallback to a local **Ollama + Gemma 2B** pipeline when Groq is unavailable."
    )

    st.divider()

    st.markdown("### Technology Stack")
    import pandas as pd
    df = pd.DataFrame({
        "Component":   ["LLM (Primary)",  "LLM (Fallback)", "Embeddings",        "Vector DB",    "PDF Parser",  "Orchestration",  "UI"],
        "Technology":  ["Groq API",       "Ollama Gemma 2B", "all-MiniLM-L6-v2", "FAISS (CPU)",  "pdfplumber",  "LangChain LCEL", "Streamlit"],
        "Cloud/Local": ["Cloud ⚡",        "Local 🖥",        "Local",             "Local",        "Local",       "Local",          "Local"],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("### AI Provider Flow")
    st.markdown("""
    ```
    User Query
        ↓
    Groq API  ──── success ────→  Response
        │
        │ failure (no key / timeout / error)
        ↓
    Ollama (Gemma 2B local) ────→  Response
        │
        │ failure (Ollama not running)
        ↓
    Error raised to UI
    ```
    """)

    st.divider()

    st.markdown("### RAG Pipeline Flow")
    st.markdown("""
    1. **Input:** Resume PDF + Job Description
    2. **Extraction:** pdfplumber & LangChain Document Loaders
    3. **Chunking:** RecursiveCharacterTextSplitter (800 chars)
    4. **Embedding:** HuggingFace all-MiniLM-L6-v2 (384-dim, local)
    5. **Indexing:** FAISS Vector Index (CPU, in-memory)
    6. **Retrieval:** Cosine Similarity Search (top-k chunks)
    7. **Prompting:** LangChain ChatPromptTemplates
    8. **Inference:** Groq API → Ollama fallback
    9. **Output:** Analysis Report, Interview Questions, AI Chat
    """)

    st.divider()

    st.markdown("### Setup Guide")

    tab1, tab2 = st.tabs(["With Groq (Recommended)", "Local Only (Ollama)"])

    with tab1:
        st.code("""# 1. Get a free Groq API key
#    → https://console.groq.com

# 2. Set your API key (pick one method):

# Option A: Environment variable (recommended)
export GROQ_API_KEY=gsk_your_key_here

# Option B: .env file in project root
echo "GROQ_API_KEY=gsk_your_key_here" > .env

# Option C: Enter it in the sidebar at runtime

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the app
streamlit run app.py""", language="bash")

    with tab2:
        st.code("""# 1. Install Ollama → https://ollama.ai/download

# 2. Pull the Gemma 2B model
ollama pull gemma2:2b

# 3. Ensure Ollama is running
ollama serve   # (runs in background automatically on most installs)

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start the app (Groq key not required)
streamlit run app.py""", language="bash")

    st.divider()

    with st.expander("How RAG works"):
        st.markdown("""
        **RAG = Retrieval-Augmented Generation**

        Instead of passing the entire resume + JD raw to the LLM, RAG:
        1. Splits both documents into small chunks.
        2. Embeds each chunk into a 384-dimensional vector (MiniLM).
        3. At query time, finds the **most semantically similar chunks** via FAISS.
        4. Sends only those relevant chunks as context to the LLM.

        This improves accuracy and keeps the prompt within the model's context window.
        """)

    with st.expander("Groq API vs Ollama — when to use each"):
        st.markdown("""
        | Feature | Groq API | Ollama (local) |
        |---|---|---|
        | Speed | ⚡ Very fast (~1s) | 🐢 Slower (~10–30s) |
        | Cost | Free tier available | Free (uses your CPU) |
        | Privacy | Data sent to Groq servers | 100% local |
        | Setup | Just an API key | Requires Ollama install |
        | Reliability | Requires internet | Works fully offline |

        **Best practice:** use Groq for speed, rely on Ollama as a privacy-preserving offline fallback.
        """)
