"""
Utilities Module
================
General-purpose helpers:
- Text cleaning and normalization
- Session state management helpers
- Logging configuration
- File validation
"""

import logging
import re
import sys
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure application-wide logging.

    Log format: [TIME] LEVEL module: message
    Only app modules are logged at INFO; third-party libraries at WARNING.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # Suppress noisy third-party loggers
    for noisy_lib in ("httpx", "httpcore", "urllib3", "transformers", "torch"):
        logging.getLogger(noisy_lib).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Text Utilities
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Clean extracted PDF text for better LLM processing.

    Steps:
    1. Normalize multiple whitespace/newlines
    2. Remove null bytes and control characters
    3. Strip leading/trailing whitespace
    """
    if not text:
        return ""

    # Remove null bytes
    text = text.replace("\x00", "")

    # Remove non-printable control characters (keep newlines and tabs)
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces/tabs (but not newlines)
    text = re.sub(r"[^\S\n]+", " ", text)

    return text.strip()


def truncate_text(text: str, max_chars: int = 3000, suffix: str = "…") -> str:
    """Truncate text to max_chars, adding suffix if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


def count_words(text: str) -> int:
    """Count words in a text string."""
    return len(text.split()) if text else 0


def extract_key_phrases(text: str, max_phrases: int = 20) -> list:
    """
    Simple heuristic extraction of key phrases (capitalized noun groups).
    Not NLP-based — used for quick keyword display only.
    """
    # Find sequences of capitalized words (proper nouns, tech terms)
    pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b"
    phrases  = re.findall(pattern, text)

    # Also capture common all-caps acronyms like SQL, AWS, API
    acronyms = re.findall(r"\b([A-Z]{2,6})\b", text)

    combined = list(dict.fromkeys(phrases + acronyms))  # Deduplicate, preserve order
    return combined[:max_phrases]


# ---------------------------------------------------------------------------
# File Validation
# ---------------------------------------------------------------------------

def validate_pdf_bytes(data: bytes, max_size_mb: int = 10) -> tuple[bool, str]:
    """
    Validate that uploaded bytes represent a valid PDF within size limits.

    Returns:
        (is_valid, error_message)
    """
    if not data:
        return False, "File is empty."

    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_size_mb:
        return False, f"File too large ({size_mb:.1f} MB). Maximum: {max_size_mb} MB."

    # Check PDF magic bytes
    if not data[:5] == b"%PDF-":
        return False, "File does not appear to be a valid PDF (missing PDF header)."

    return True, ""


def validate_text_input(text: str, min_chars: int = 50, max_chars: int = 50_000) -> tuple[bool, str]:
    """
    Validate pasted text input.

    Returns:
        (is_valid, error_message)
    """
    if not text or not text.strip():
        return False, "Text is empty."

    length = len(text.strip())
    if length < min_chars:
        return False, f"Text too short ({length} chars). Minimum: {min_chars} chars."
    if length > max_chars:
        return False, f"Text too long ({length:,} chars). Maximum: {max_chars:,} chars."

    return True, ""


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------

def safe_get(key: str, default: Any = None) -> Any:
    """
    Safely retrieve a value from Streamlit session_state.
    Returns default if key doesn't exist or import fails.
    """
    try:
        import streamlit as st
        return st.session_state.get(key, default)
    except Exception:
        return default


def format_file_size(size_bytes: int) -> str:
    """Format byte count as human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
