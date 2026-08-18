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

import logging
import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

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

IMPORTANT: Base the CV on the candidate's existing resume content. Rewrite, reorganise, and enhance
it to maximise alignment with the job description. Do NOT invent experience that is not present.

CONTEXT FROM DOCUMENTS:
{context}

Output the CV in the following Markdown format:

# [Candidate Full Name]
[email] | [phone] | [LinkedIn or city, if available]

---

## Professional Summary
[3-4 impactful sentences tailored to the target role]

## Core Skills
- [Skill 1] · [Skill 2] · [Skill 3] · [Skill 4]
- [Skill 5] · [Skill 6] · [Skill 7] · [Skill 8]

## Professional Experience
### [Job Title] — [Company Name] | [Dates]
- [Achievement-focused bullet with metrics if possible]
- [Another strong bullet]

## Education
### [Degree] — [Institution] | [Year]

## Certifications & Tools
- [Tool / cert 1], [Tool / cert 2], ...

Keep the language professional, concise, and action-verb driven.""",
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
        groq_model: str = "llama-3.1-8b-instant",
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
            "resume_text": resume_text[:2500],
            "job_text": job_text[:2000],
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
            "resume_text": resume_text[:2000],
            "job_text": job_text[:2000],
        })

    def generate_cv(
        self,
        resume_text: str,
        job_text: str,
        context_documents: Optional[List[Document]] = None,
    ) -> str:
        """Generate an optimised, ATS-ready CV tailored to the job description."""
        context = self._format_context(context_documents) if context_documents else ""
        logger.info("Generating tailored CV…")
        return self._invoke_with_fallback(CV_GENERATION_PROMPT, {
            "context": context,
            "resume_text": resume_text[:3000],
            "job_text": job_text[:2000],
        })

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
