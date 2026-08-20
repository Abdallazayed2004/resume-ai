"""
PDF Export Utilities
=====================
Converts the plain-text Analysis Report and the Markdown-formatted CV
into downloadable PDF bytes using reportlab (no external binaries needed).

Add to requirements.txt:
    reportlab>=4.0.0
"""

import re
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable, ListFlowable, ListItem,
)

_STYLES = getSampleStyleSheet()

_BASE = ParagraphStyle(
    "Base", parent=_STYLES["Normal"], fontName="Helvetica",
    fontSize=10.5, leading=15, spaceAfter=6, alignment=TA_LEFT,
)
_H1 = ParagraphStyle(
    "H1", parent=_STYLES["Heading1"], fontName="Helvetica-Bold",
    fontSize=18, leading=22, spaceAfter=10, spaceBefore=4,
)
_H2 = ParagraphStyle(
    "H2", parent=_STYLES["Heading2"], fontName="Helvetica-Bold",
    fontSize=13, leading=17, spaceAfter=6, spaceBefore=12,
    textColor="#1e293b",
)
_BULLET = ParagraphStyle(
    "Bullet", parent=_BASE, leftIndent=14, spaceAfter=3,
)
_META = ParagraphStyle(
    "Meta", parent=_BASE, textColor="#475569", fontSize=9.5, spaceAfter=14,
)


def _escape(text: str) -> str:
    """Escape XML-sensitive characters for reportlab Paragraph markup."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
    )


def _inline_bold(text: str) -> str:
    """Convert **bold** markdown to reportlab <b> tags (after escaping)."""
    text = _escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


# Matches leftover template placeholders like [email], [phone], [Company Name],
# [Dates], [LinkedIn or city]. Length-bounded so real bracketed content in a
# sentence is unlikely to be caught.
_PLACEHOLDER_RE = re.compile(r"\[[^\]\n]{0,60}\]")

# A line that, after placeholder removal, is only separators/whitespace.
_SEPARATORS_ONLY_RE = re.compile(r"^[\s,·|—–\-*]*$")


def _strip_placeholders(text: str) -> str:
    """
    Guarantee no square-bracket placeholder ever survives into the output PDF.

    Removes ``[...]`` tokens, then drops any line that has collapsed to nothing
    but separators/punctuation (e.g. a contact line that was ``[email] | [phone]``
    and is now just ``| ``). This is a defensive backstop on top of the prompt
    rule that forbids placeholders in the first place.
    """
    cleaned_lines = []
    for raw in text.splitlines():
        line = _PLACEHOLDER_RE.sub("", raw)
        # Collapse separator debris left behind (e.g. ", ," or " | ")
        line = re.sub(r"\s*[,|]\s*(?=[,|]|$)", "", line).rstrip()
        # Keep markdown structural lines (---, ##, ###) even if "separator-like"
        stripped = line.strip()
        if stripped.startswith("#") or stripped == "---":
            cleaned_lines.append(line)
            continue
        if _SEPARATORS_ONLY_RE.match(line):
            # Line became empty/meaningless after stripping -> drop it
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


# ---------------------------------------------------------------------------
# Plain-text report (Analysis Report) → PDF
# ---------------------------------------------------------------------------

def text_report_to_pdf_bytes(report_text: str, title: str = "Resume Analysis Report") -> bytes:
    """
    Render a plain-text / lightly-markdown-formatted report (the analysis
    report produced by the LLM) into a clean PDF.

    Handles:
      - Lines starting with '=== ... ===' as top-level headings
      - Lines starting with '**LABEL:**' as section headings
      - Lines starting with '-', '•', '*' as bullet points
      - **bold** inline spans
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=2 * cm, bottomMargin=2 * cm,
        leftMargin=2 * cm, rightMargin=2 * cm,
        title=title,
    )

    story = [Paragraph(_escape(title), _H1), HRFlowable(width="100%", color="#cbd5e1"), Spacer(1, 10)]

    bullet_buffer = []

    def flush_bullets():
        if bullet_buffer:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_inline_bold(b), _BASE)) for b in bullet_buffer],
                    bulletType="bullet", leftIndent=14,
                )
            )
            bullet_buffer.clear()

    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Top-level heading: === SOMETHING ===
        heading_match = re.match(r"^=+\s*(.+?)\s*=+$", line)
        if heading_match:
            flush_bullets()
            story.append(Paragraph(_escape(heading_match.group(1)), _H1))
            continue

        # Section heading: **LABEL:** or **LABEL**
        section_match = re.match(r"^\*\*(.+?)\*\*:?\s*$", line)
        if section_match:
            flush_bullets()
            story.append(Paragraph(_escape(section_match.group(1)), _H2))
            continue

        # Bullet point
        bullet_match = re.match(r"^[-•*]\s+(.*)", line)
        if bullet_match:
            bullet_buffer.append(bullet_match.group(1))
            continue

        # Plain paragraph
        flush_bullets()
        story.append(Paragraph(_inline_bold(line), _BASE))

    flush_bullets()
    doc.build(story)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Markdown CV → PDF
# ---------------------------------------------------------------------------

def markdown_cv_to_pdf_bytes(cv_markdown: str) -> bytes:
    """
    Render the Markdown CV produced by the LLM (# / ## headings, --- dividers,
    - bullets, **bold**) into a polished single-column PDF.

    Defensive: strips any residual ``[placeholder]`` tokens first, so unfilled
    template fields can never appear in the exported CV (an ATS reads those as
    garbage and penalises them).
    """
    cv_markdown = _strip_placeholders(cv_markdown)
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        leftMargin=2 * cm, rightMargin=2 * cm,
        title="CV",
    )

    story = []
    bullet_buffer = []

    def flush_bullets():
        if bullet_buffer:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_inline_bold(b), _BASE)) for b in bullet_buffer],
                    bulletType="bullet", leftIndent=14,
                )
            )
            bullet_buffer.clear()

    for raw_line in cv_markdown.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            continue

        if stripped == "---":
            flush_bullets()
            story.append(HRFlowable(width="100%", color="#cbd5e1", spaceBefore=4, spaceAfter=8))
            continue

        h1 = re.match(r"^#\s+(.*)", stripped)
        if h1:
            flush_bullets()
            story.append(Paragraph(_escape(h1.group(1)), _H1))
            continue

        h2 = re.match(r"^##\s+(.*)", stripped)
        if h2:
            flush_bullets()
            story.append(Paragraph(_escape(h2.group(1)), _H2))
            continue

        h3 = re.match(r"^###\s+(.*)", stripped)
        if h3:
            flush_bullets()
            story.append(Paragraph(f"<b>{_inline_bold(h3.group(1))}</b>", _BASE))
            continue

        bullet = re.match(r"^[-*]\s+(.*)", stripped)
        if bullet:
            bullet_buffer.append(bullet.group(1))
            continue

        # Contact line right under the name (email | phone | ...)
        flush_bullets()
        story.append(Paragraph(_inline_bold(stripped), _META if "|" in stripped else _BASE))

    flush_bullets()
    doc.build(story)
    return buffer.getvalue()