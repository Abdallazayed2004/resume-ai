"""
ATS Keyword-Coverage Scoring
============================
A *transparent, local, explainable* replacement for the previous LLM-invented
"match score". Instead of asking the model to guess a percentage, we:

    1. Extract meaningful keywords from the job description.
    2. Check which of them actually appear in the resume/CV text.
    3. Score = (matched keywords / total job keywords) * 100.

This mirrors how real keyword-based ATS systems work far more closely than a
hallucinated number, and — crucially — it is inspectable: callers get back the
exact matched and missing keyword lists, not just a score.

Nothing here calls an LLM or the network; it is pure string processing.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

# ---------------------------------------------------------------------------
# Stopwords — generic English + resume/JD filler that should never count as a
# "skill keyword". Kept deliberately explicit so the scoring stays auditable.
# ---------------------------------------------------------------------------

_STOPWORDS = {
    # articles / conjunctions / prepositions / pronouns
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "of",
    "to", "in", "on", "at", "by", "with", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "we", "our", "you", "your", "they", "their", "he", "she", "his",
    "her", "i", "me", "my", "us", "them", "who", "whom", "which", "what",
    "will", "would", "can", "could", "should", "shall", "may", "might", "must",
    "do", "does", "did", "done", "have", "has", "had", "not", "no", "yes",
    "so", "than", "too", "very", "just", "also", "into", "over", "under",
    "about", "up", "down", "out", "off", "per", "via", "etc",
    # generic JD / resume filler that is not a skill
    "experience", "experiences", "experienced", "work", "working", "works",
    "worked", "role", "roles", "team", "teams", "ability", "able", "strong",
    "years", "year", "including", "include", "includes", "required", "require",
    "requirements", "requirement", "responsibilities", "responsibility",
    "responsible", "candidate", "candidates", "position", "positions", "job",
    "jobs", "company", "companies", "organization", "organizations", "looking",
    "join", "help", "support", "ensure", "provide", "using", "use", "used",
    "knowledge", "skills", "skill", "proficient", "proficiency", "familiar",
    "familiarity", "understanding", "good", "great", "excellent", "plus",
    "preferred", "must", "well", "new", "high", "highly", "across", "within",
    "day", "days", "based", "environment", "opportunity", "opportunities",
    "career", "growth", "part", "full", "time", "date", "dates", "degree",
    "field", "related", "relevant", "world", "best", "like", "such", "one",
    "two", "three", "more", "most", "many", "some", "all", "any", "other",
    "need", "needs", "needed", "want", "wants", "seeking", "seek", "seeks",
    "looking", "hiring", "hire", "apply", "applicant", "applicants", "we're",
    "you'll", "we", "you", "who", "we'll",
}

# Tokens: letters/digits plus the punctuation that is *part of* real tech names
# (c++, c#, node.js, ci/cd, .net, asp.net). We keep those internal characters.
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#./&-]*[A-Za-z0-9+#]|[A-Za-z]")

# Multi-word capitalized phrases (e.g. "Machine Learning", "Project Management")
_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b")

# All-caps acronyms (SQL, AWS, API, ETL, REST)
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})\b")


def _normalize(token: str) -> str:
    """Lowercase and trim stray trailing punctuation that is not meaningful."""
    return token.strip().strip(".,").lower()


def extract_keywords(text: str, max_keywords: int = 60) -> List[str]:
    """
    Extract candidate skill keywords from a block of text.

    Combines: filtered single tokens, all-caps acronyms, and capitalized
    multi-word phrases. Ordered by frequency (most frequent first),
    deduplicated, and capped at ``max_keywords``.
    """
    if not text or not text.strip():
        return []

    # Single tokens
    raw = [_normalize(t) for t in _TOKEN_RE.findall(text)]
    tokens = [
        t for t in raw
        if len(t) >= 2 and t not in _STOPWORDS and not t.isdigit()
    ]

    # Acronyms (kept lowercase for matching, but only if not stopwords)
    acronyms = [a.lower() for a in _ACRONYM_RE.findall(text) if a.lower() not in _STOPWORDS]

    # Capitalized multi-word phrases
    phrases = [p.lower() for p in _PHRASE_RE.findall(text)]

    counts = Counter(tokens) + Counter(acronyms) + Counter(phrases)

    # Frequency-ranked, stable dedupe
    ordered = [kw for kw, _ in counts.most_common()]

    # Drop bare sub-parts of a compound tech token so "CI/CD" isn't also counted
    # as separate "ci" and "cd" (and "node.js" doesn't spawn "node"/"js").
    compound_parts = set()
    for kw in ordered:
        if "/" in kw or "." in kw:
            for part in re.split(r"[/.]", kw):
                if part:
                    compound_parts.add(part)
    ordered = [kw for kw in ordered if kw not in compound_parts]

    return ordered[:max_keywords]


def _contains(haystack_lower: str, keyword: str) -> bool:
    """
    Whole-token containment check that tolerates tech punctuation.
    Uses boundaries that treat +, #, ., / as part of the token.
    """
    kw = re.escape(keyword)
    pattern = rf"(?<![A-Za-z0-9+#./]){kw}(?![A-Za-z0-9+#./])"
    return re.search(pattern, haystack_lower) is not None


def keyword_coverage(job_text: str, resume_text: str, max_keywords: int = 60) -> Dict:
    """
    Compute keyword-coverage of ``resume_text`` against ``job_text``.

    Returns a dict:
        {
          "score":   int (0-100),
          "matched": [keywords present in the resume],
          "missing": [job keywords absent from the resume],
          "total":   number of job keywords considered,
        }

    Score is the percentage of job-description keywords that appear in the
    resume. Fully transparent — callers can display matched/missing.
    """
    job_keywords = extract_keywords(job_text, max_keywords=max_keywords)
    if not job_keywords:
        return {"score": 0, "matched": [], "missing": [], "total": 0}

    resume_lower = (resume_text or "").lower()

    matched, missing = [], []
    for kw in job_keywords:
        if _contains(resume_lower, kw):
            matched.append(kw)
        else:
            missing.append(kw)

    score = round(100 * len(matched) / len(job_keywords))
    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "total": len(job_keywords),
    }
