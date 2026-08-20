"""
LLM Engine Module
=================
Wraps Groq API (primary) with automatic fallback to Ollama + Gemma 2B.

Architecture:
    User Query
        ↓
    Groq API (llama3-8b-instruct) ← Primary, fast cloud inference
        ↓ (on failure)
    Ollama / Gemma 2B             ← Local fallback, no API required
        ↓
    Structured AI Response

Set GROQ_API_KEY in your environment or .env file to enable Groq.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Input size guards
# ---------------------------------------------------------------------------
# Previously the resume/job text was hard-truncated to ~2-3k chars before the
# LLM ever saw it, which silently dropped the tail of most resumes (skills,
# certifications, later experience) and directly cost real ATS keyword matches.
# We now pass the FULL text, keeping only a generous ceiling so a pathologically
# large upload can't blow the model's context window. A normal 1-2 page resume
# (~4-8k chars) is well under these limits, i.e. effectively untruncated.
MAX_RESUME_CHARS = 18000
MAX_JOB_CHARS = 12000

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert HR consultant, ATS specialist, and technical recruiter with 15+ years of experience.
Your task is to perform a comprehensive analysis comparing a candidate's resume against a job description.

CONTEXT FROM DOCUMENTS:
{context}

Provide a structured, detailed analysis in the following exact format:

=== RESUME ANALYSIS REPORT ===

**MATCH SCORE: [X]%**
(Calculate based on skills overlap, experience relevance, and qualification match)

**CANDIDATE STRENGTHS:**
- [List 4-6 specific strengths found in the resume that align with the job]

**MISSING SKILLS:**
- [List specific technical/soft skills required by the job but absent in resume]

**MISSING TECHNOLOGIES:**
- [List specific tools, frameworks, or technologies required but not mentioned]

**RESUME WEAKNESSES:**
- [List 3-5 areas where the resume falls short]

**ATS OPTIMIZATION SUGGESTIONS:**
- [List 4-6 specific keywords and phrases from the JD to add to resume]

**RECOMMENDED IMPROVEMENTS:**
- [List 5-7 actionable steps to improve the resume for this role]

**FINAL HIRING RECOMMENDATION:**
[Write 2-3 sentences: RECOMMENDED / CONDITIONALLY RECOMMENDED / NOT RECOMMENDED, with clear reasoning]

Be specific, actionable, and base all analysis on the actual content provided.""",
    ),
    ("human", "Analyze the resume against the job description:\n\nResume:\n{resume_text}\n\nJob Description:\n{job_text}"),
])

INTERVIEW_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a senior technical interviewer preparing comprehensive interview questions.
Based on the resume and job description provided, generate targeted interview questions.

CONTEXT:
{context}

Generate exactly the following structure:

=== INTERVIEW PREPARATION GUIDE ===

**TECHNICAL QUESTIONS (6-8 questions):**
1. [Question testing core technical skill from JD]
2. [Question about a technology mentioned in JD]
3. [Question about a concept gap identified]
4. [Continue with specific technical questions...]

**BEHAVIORAL QUESTIONS (4-5 questions):**
1. [STAR-format question about past experience]
2. [Team collaboration scenario]
3. [Problem-solving behavior question]
4. [Continue...]

**HR / CULTURE FIT QUESTIONS (3-4 questions):**
1. [Motivation and career goals question]
2. [Company/role fit question]
3. [Continue...]

**SCENARIO-BASED QUESTIONS (3-4 questions):**
1. [Real-world problem scenario relevant to the role]
2. [System design or architecture scenario if applicable]
3. [Continue...]

**QUESTIONS CANDIDATE SHOULD ASK (3 questions):**
1. [Smart question about the team/role]
2. [Question about growth opportunities]
3. [Question about technical challenges]

Make all questions highly specific to the actual resume content and job requirements.""",
    ),
    ("human", "Generate interview questions for:\n\nRole Context: {job_text}\n\nCandidate Background: {resume_text}"),
])


CV_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional resume writer and career coach with 15+ years of experience.
Your task is to write a polished, ATS-optimised CV tailored specifically to the provided job description.

STRICT RULES (these directly affect ATS parseability — follow them exactly):
1. Base everything on the candidate's existing resume. Do NOT invent experience, employers,
   job titles, dates, degrees, or skills that are not present in the source resume.
2. PRESERVE the candidate's exact technical terms, tool names, and keywords verbatim.
   Write "JavaScript", "PostgreSQL", "CI/CD", "Kubernetes" exactly as-is — never abbreviate,
   translate, expand, or paraphrase a technology name. Exact spelling is what ATS systems match.
3. Do NOT drop skills or details in the name of being concise. Preserve ALL of the candidate's
   real skills and experience, and maximise coverage of the target keywords below where the
   candidate's background genuinely supports them.
4. TARGET KEYWORDS to weave in wherever they are genuinely supported by the resume (use each
   keyword's exact spelling; do not force unsupported ones):
   {keywords}
5. NEVER output placeholder text in square brackets. If a piece of information (phone, LinkedIn,
   a date) is not present in the resume, simply OMIT that line or detail entirely. Under no
   circumstances write "[email]", "[phone]", "[Company Name]", "[Dates]" or any bracketed text.

CONTEXT FROM DOCUMENTS:
{context}

Output the CV in this exact Markdown structure. Use STANDARD section headings verbatim
(these are the headings real ATS parsers expect). Omit any whole section you have no data for:

# Full Name
email, phone, location   ← include ONLY the contact details that actually exist, comma-separated

## Professional Summary
3-4 impactful sentences tailored to the target role.

## Skills
Comma-separated list of concrete skills and technologies, exact spelling, on one or more lines.

## Work Experience
### Job Title, Company Name
Start Date to End Date
- Achievement-focused bullet with metrics where available
- Another strong bullet

## Education
### Degree, Institution
Year

## Certifications
- Certification or tool name, exact spelling

Use professional, action-verb-driven language. Standard headings, plain commas, no pipes,
no special separator characters.""",
    ),
    ("human", "Write an optimised CV for this candidate:\n\nExisting Resume:\n{resume_text}\n\nTarget Job Description:\n{job_text}"),
])


# ---------------------------------------------------------------------------
# LLM Engine
# ---------------------------------------------------------------------------

class LLMEngine:
    """
    Core AI engine with Groq as primary provider and Ollama as fallback.

    Priority:
      1. Groq API (requires GROQ_API_KEY env var) — fast, cloud-based
      2. Ollama local (Gemma 2B) — fallback if Groq fails or key missing

    All public methods automatically handle the failover transparently.
    """

    def __init__(
        self,
        model_name: str = "gemma2:2b",
        temperature: float = 0.1,
        base_url: str = "http://localhost:11434",
        context_window: int = 4096,
        groq_model: str = "openai/gpt-oss-20b",
        groq_api_key: Optional[str] = None,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.base_url = base_url
        self.context_window = context_window
        self.groq_model = groq_model
        self.groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY", "")

        self._groq_llm = None
        self._ollama_llm = None
        self._chat_history: List[tuple] = []

        # Track which provider is active (for UI feedback)
        self.active_provider: str = "unknown"
        self.last_error: str = ""

    # ------------------------------------------------------------------
    # Provider initialization (lazy)
    # ------------------------------------------------------------------

    def _get_groq_llm(self):
        """Lazy-load the Groq LLM. Returns None if not available."""
        if self._groq_llm is not None:
            return self._groq_llm
        if not self.groq_api_key:
            logger.info("No GROQ_API_KEY found — Groq disabled.")
            return None
        try:
            from langchain_groq import ChatGroq
            self._groq_llm = ChatGroq(
                model=self.groq_model,
                temperature=self.temperature,
                api_key=self.groq_api_key,
            )
            logger.info("Groq LLM initialized with model '%s'.", self.groq_model)
            return self._groq_llm
        except ImportError:
            logger.warning("langchain_groq not installed. Run: pip install langchain-groq")
            return None
        except Exception as exc:
            logger.error("Groq initialization failed: %s", exc)
            return None

    def _get_ollama_llm(self):
        """Lazy-load the Ollama LLM."""
        if self._ollama_llm is None:
            from langchain_ollama import ChatOllama
            logger.info("Connecting to Ollama at %s with model '%s'…", self.base_url, self.model_name)
            self._ollama_llm = ChatOllama(
                model=self.model_name,
                temperature=self.temperature,
                base_url=self.base_url,
                num_ctx=self.context_window,
            )
            logger.info("Ollama LLM initialized.")
        return self._ollama_llm

    def _invoke_with_fallback(self, chain_template, inputs: dict) -> str:
        """
        Attempt to run a chain with Groq first; fall back to Ollama on any error.

        Args:
            chain_template: A ChatPromptTemplate to bind to an LLM.
            inputs:         Dict of template variables.

        Returns:
            The model's string response.
        """
        # --- Try Groq first ---
        groq_llm = self._get_groq_llm()
        if groq_llm is not None:
            try:
                chain = chain_template | groq_llm | StrOutputParser()
                result = chain.invoke(inputs)
                self.active_provider = "groq"
                self.last_error = ""
                logger.info("Response generated via Groq (%s).", self.groq_model)
                return result
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("Groq failed (%s) — falling back to Ollama.", exc)

        # --- Fall back to Ollama ---
        try:
            ollama_llm = self._get_ollama_llm()
            chain = chain_template | ollama_llm | StrOutputParser()
            result = chain.invoke(inputs)
            self.active_provider = "ollama"
            logger.info("Response generated via Ollama (fallback).")
            return result
        except Exception as exc:
            self.active_provider = "none"
            logger.error("Both Groq and Ollama failed. Ollama error: %s", exc)
            raise RuntimeError(
                f"All LLM providers failed.\n"
                f"Groq error: {self.last_error or 'N/A'}\n"
                f"Ollama error: {exc}"
            )

    # ------------------------------------------------------------------
    # Health checks
    # ------------------------------------------------------------------

    def check_groq_connection(self) -> bool:
        """Verify Groq API is reachable and key is valid."""
        groq_llm = self._get_groq_llm()
        if groq_llm is None:
            return False
        try:
            from langchain_core.messages import HumanMessage
            groq_llm.invoke([HumanMessage(content="Reply with OK")])
            return True
        except Exception as exc:
            logger.error("Groq health check failed: %s", exc)
            return False

    def check_ollama_connection(self) -> bool:
        """Verify that Ollama is running and the model is available."""
        try:
            ollama_llm = self._get_ollama_llm()
            ollama_llm.invoke("Say 'OK' in one word.")
            return True
        except Exception as exc:
            logger.error("Ollama connection check failed: %s", exc)
            return False

    def get_provider_status(self) -> Dict[str, Any]:
        """Return current provider availability status."""
        groq_available = bool(self.groq_api_key) and self._get_groq_llm() is not None
        return {
            "groq_api_key_set": bool(self.groq_api_key),
            "groq_available": groq_available,
            "groq_model": self.groq_model,
            "ollama_url": self.base_url,
            "ollama_model": self.model_name,
            "active_provider": self.active_provider,
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------
    # Context formatting
    # ------------------------------------------------------------------

    def _format_context(self, documents: List[Document], max_chars: int = 3000) -> str:
        """Format retrieved document chunks into a context string."""
        parts = []
        total_chars = 0
        for i, doc in enumerate(documents):
            chunk = f"[Chunk {i+1} | Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            if total_chars + len(chunk) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 100:
                    parts.append(chunk[:remaining] + "…")
                break
            parts.append(chunk)
            total_chars += len(chunk)
        return "\n\n---\n\n".join(parts)

    # ------------------------------------------------------------------
    # Core analysis methods
    # ------------------------------------------------------------------

    def analyze_resume(
        self,
        resume_text: str,
        job_text: str,
        context_documents: Optional[List[Document]] = None,
    ) -> str:
        context = self._format_context(context_documents) if context_documents else ""
        logger.info("Generating resume analysis…")
        return self._invoke_with_fallback(ANALYSIS_PROMPT, {
            "context": context,
            "resume_text": resume_text[:MAX_RESUME_CHARS],
            "job_text": job_text[:MAX_JOB_CHARS],
        })

    def generate_interview_questions(
        self,
        resume_text: str,
        job_text: str,
        context_documents: Optional[List[Document]] = None,
    ) -> str:
        context = self._format_context(context_documents) if context_documents else ""
        logger.info("Generating interview questions…")
        return self._invoke_with_fallback(INTERVIEW_PROMPT, {
            "context": context,
            "resume_text": resume_text[:MAX_RESUME_CHARS],
            "job_text": job_text[:MAX_JOB_CHARS],
        })

    def generate_cv(
        self,
        resume_text: str,
        job_text: str,
        context_documents: Optional[List[Document]] = None,
        keywords: Optional[List[str]] = None,
    ) -> str:
        """
        Generate an optimised, ATS-ready CV tailored to the job description.

        Args:
            resume_text:       Full resume text (no longer truncated).
            job_text:          Full job description text.
            context_documents: Retrieved chunks for extra grounding.
            keywords:          Target keywords (typically the ATS keywords the
                               analysis step found missing) to weave in verbatim
                               where the candidate's background supports them.
        """
        context = self._format_context(context_documents) if context_documents else ""
        if keywords:
            keywords_str = ", ".join(keywords)
        else:
            keywords_str = "(no specific target keywords supplied — preserve the candidate's own terms)"
        logger.info("Generating tailored CV… (%d target keywords)", len(keywords or []))
        return self._invoke_with_fallback(CV_GENERATION_PROMPT, {
            "context": context,
            "keywords": keywords_str,
            "resume_text": resume_text[:MAX_RESUME_CHARS],
            "job_text": job_text[:MAX_JOB_CHARS],
        })

    # ------------------------------------------------------------------
    # Job-search profile extraction (for Job Recommendations feature)
    # ------------------------------------------------------------------

    def extract_job_search_profile(
        self,
        resume_text: str,
        job_text: str = "",
    ) -> Dict[str, Any]:
        """
        Distill the CV (+ optional target job) into a structured search profile
        usable by a jobs API: a primary job title, top skill keywords, seniority,
        and any location hint.

        Returns a dict: {"job_title", "keywords" (list), "seniority", "location"}.
        Falls back to a purely local heuristic if the LLM is unavailable or the
        response can't be parsed, so this never hard-fails the feature.
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             """You extract a concise job-search profile from a candidate's resume.
Respond with ONLY a JSON object, no prose, in exactly this shape:
{{"job_title": "string - the single best-fit job title to search for",
  "keywords": ["5-8 core skill keywords, exact spelling"],
  "seniority": "junior|mid|senior|lead or empty string",
  "location": "city or country if clearly present in the resume, else empty string"}}"""),
            ("human", "Resume:\n{resume_text}\n\nTarget role (optional):\n{job_text}"),
        ])

        # Local fallback built from transparent keyword extraction
        def _fallback() -> Dict[str, Any]:
            try:
                from utils.ats_score import extract_keywords
                kws = extract_keywords(job_text or resume_text, max_keywords=8)
            except Exception:
                kws = []
            return {
                "job_title": (kws[0] if kws else "").title(),
                "keywords": kws,
                "seniority": "",
                "location": "",
            }

        try:
            raw = self._invoke_with_fallback(prompt, {
                "resume_text": resume_text[:MAX_RESUME_CHARS],
                "job_text": job_text[:MAX_JOB_CHARS],
            })
        except Exception as exc:
            logger.warning("Job-search profile LLM call failed: %s", exc)
            return _fallback()

        # Tolerant JSON extraction: grab the first {...} block
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            logger.warning("No JSON found in profile response; using fallback.")
            return _fallback()
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            logger.warning("Profile JSON parse failed; using fallback.")
            return _fallback()

        # Normalize shape
        return {
            "job_title": str(data.get("job_title", "")).strip(),
            "keywords": [str(k).strip() for k in data.get("keywords", []) if str(k).strip()],
            "seniority": str(data.get("seniority", "")).strip(),
            "location": str(data.get("location", "")).strip(),
        }

    # ------------------------------------------------------------------
    # Conversational Q&A
    # ------------------------------------------------------------------

    def chat(self, question: str, retriever) -> Dict[str, Any]:
        """Process a conversational turn with Groq→Ollama fallback."""
        logger.info("Chat query: '%s…'", question[:60])

        try:
            source_docs = retriever.invoke(question)
        except Exception:
            source_docs = []

        context = self._format_context(source_docs)

        recent_history = self._chat_history[-6:]
        history_text = ""
        for human, ai in recent_history:
            history_text += f"Human: {human}\nAssistant: {ai}\n\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             """You are an AI career counselor with expertise in resume optimization,
job matching, and interview preparation. You have full context of the candidate's
resume and the target job description. Be conversational, encouraging, and specific.

Relevant context from documents:
{context}

Conversation history:
{chat_history}"""),
            ("human", "{question}"),
        ])

        answer = self._invoke_with_fallback(prompt, {
            "context": context,
            "chat_history": history_text,
            "question": question,
        })

        self._chat_history.append((question, answer))
        return {"answer": answer, "source_documents": source_docs}

    def reset_memory(self) -> None:
        """Clear conversation history."""
        self._chat_history = []
        logger.info("Conversation memory cleared.")

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def extract_match_score(analysis_text: str) -> Optional[int]:
        """Parse the numeric match percentage from the analysis report."""
        patterns = [
            r"MATCH SCORE[:\s]*(\d+)%",
            r"match[:\s]+(\d+)%",
            r"(\d+)%\s*match",
            r"score[:\s]*(\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, analysis_text, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                return min(max(score, 0), 100)
        return None
