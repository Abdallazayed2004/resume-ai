"""
Basic Styles & Helpers
======================
Relies on Streamlit's native theme for a simple, clean UI.
"""

import streamlit as st

def inject_css() -> None:
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

    /* Global Typography and Background */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }
    
    .stApp {
        background-color: #0d1117;
        background-image: radial-gradient(circle at top right, rgba(56, 189, 248, 0.1), transparent 400px),
                          radial-gradient(circle at bottom left, rgba(168, 85, 247, 0.1), transparent 400px);
        color: #e2e8f0;
    }



    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    /* Primary Button Styling (The "Analyze" Button) */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 1.5rem !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4) !important;
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(0);
    }

    /* Secondary Buttons */
    div.stButton > button[kind="secondary"] {
        background: rgba(255, 255, 255, 0.05) !important;
        color: #cbd5e1 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(255, 255, 255, 0.2) !important;
        color: white !important;
    }

    /* Glassmorphic Containers */
    .stTextArea textarea, .stFileUploader > div {
        background: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        backdrop-filter: blur(10px);
        transition: border-color 0.3s ease;
    }
    .stTextArea textarea:focus, .stFileUploader > div:hover {
        border-color: #8b5cf6 !important;
        box-shadow: 0 0 0 1px #8b5cf6 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
    }

    /* Alerts */
    div.stAlert {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        background-color: rgba(30, 41, 59, 0.8) !important;
    }

    /* Horizontal Dividers */
    hr {
        border-color: rgba(255, 255, 255, 0.05) !important;
        margin: 2rem 0 !important;
    }

    /* Provider badges */
    .provider-badge-groq {
        display: inline-block;
        background: linear-gradient(135deg, #f97316, #fb923c);
        color: white;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 20px;
        letter-spacing: 0.03em;
        box-shadow: 0 2px 8px rgba(249, 115, 22, 0.4);
    }
    .provider-badge-ollama {
        display: inline-block;
        background: linear-gradient(135deg, #4ade80, #22c55e);
        color: #0f172a;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 20px;
        letter-spacing: 0.03em;
        box-shadow: 0 2px 8px rgba(74, 222, 128, 0.35);
    }
    .provider-badge-none {
        display: inline-block;
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 4px 12px;
        border-radius: 20px;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    </style>
    """, unsafe_allow_html=True)


def score_color(score: int) -> str:
    if score >= 70:
        return "normal"
    if score >= 45:
        return "off"
    return "inverse"


def score_verdict(score: int) -> str:
    if score >= 75:
        return "Strong Match ✅"
    if score >= 55:
        return "Moderate Match 🟡"
    if score >= 35:
        return "Partial Match 🟠"
    return "Weak Match ❌"


def provider_badge_html(provider: str) -> str:
    """Return an HTML badge for the active LLM provider."""
    if provider == "groq":
        return '<span class="provider-badge-groq">⚡ Groq API</span>'
    elif provider == "ollama":
        return '<span class="provider-badge-ollama">🖥 Ollama (fallback)</span>'
    return '<span class="provider-badge-none">⚠ No Provider</span>'
