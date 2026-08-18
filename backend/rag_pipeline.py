"""
RAG Pipeline Module
===================
Orchestrates the full Retrieval-Augmented Generation workflow:

Resume PDF ──┐
             ├─→ PDF Loader → Text Splitter → Embeddings → FAISS Index
Job Desc  ──┘                                                    │
                                                                 ↓
                                              User Query → Retriever → Top-k Chunks
                                                                             │
                                                                             ↓
                                                             Prompt + Ollama (Gemma 2B)
                                                                             │
                                                                             ↓
                                                           AI Analysis / Interview Qs / Chat
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from backend.llm_engine import LLMEngine
from backend.pdf_processor import PDFProcessor
from backend.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


@dataclass
class SessionState:
    """
    Holds all processed data for the current user session.
    Passed through Streamlit's session_state for persistence.
    """
    resume_text: str = ""
    job_text: str = ""
    resume_docs: List[Document] = field(default_factory=list)
    job_docs: List[Document] = field(default_factory=list)
    analysis_report: str = ""
    interview_questions: str = ""
    match_score: Optional[int] = None
    is_indexed: bool = False
    resume_filename: str = ""
    job_source: str = ""
    chat_history: List[Dict[str, str]] = field(default_factory=list)


class RAGPipeline:
    """
    Top-level orchestrator that coordinates PDF processing,
    vector indexing, and LLM inference.

    Design:
    - Stateless: each method receives/returns explicit data
    - Composable: each step can be used independently
    - Fault-tolerant: errors are logged and surfaced cleanly
    """

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "gemma2:2b",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        retrieval_k: int = 5,
        groq_api_key: str = "",
        groq_model: str = "openai/gpt-oss-20b",
    ):
        """
        Args:
            embedding_model: HuggingFace model for local embeddings.
            llm_model:       Ollama model name (fallback).
            chunk_size:      Characters per text chunk.
            chunk_overlap:   Overlap between consecutive chunks.
            retrieval_k:     Number of chunks to retrieve per query.
            groq_api_key:    Groq API key (primary provider).
            groq_model:      Groq model to use.
        """
        self.retrieval_k = retrieval_k

        # Initialize the three core components
        self.pdf_processor = PDFProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.vector_store = VectorStoreManager(
            model_name=embedding_model,
        )
        self.llm_engine = LLMEngine(
            model_name=llm_model,
            groq_api_key=groq_api_key,
            groq_model=groq_model,
        )

        logger.info(
            "RAGPipeline initialized | embed=%s | llm=%s | k=%d",
            embedding_model,
            llm_model,
            retrieval_k,
        )

    # ------------------------------------------------------------------
    # Step 1: Document Ingestion
    # ------------------------------------------------------------------

    def ingest_resume_pdf(self, pdf_bytes: bytes, filename: str) -> Tuple[str, List[Document]]:
        """
        Load and chunk a resume PDF.

        Args:
            pdf_bytes: Raw PDF bytes from Streamlit uploader.
            filename:  Original filename for metadata.

        Returns:
            (raw_text, document_chunks)
        """
        logger.info("Ingesting resume PDF: %s", filename)
        raw_text, docs = self.pdf_processor.process_pdf_bytes(
            pdf_bytes=pdf_bytes,
            source_name=filename,
            doc_type="resume",
        )
        logger.info("Resume: %d chars, %d chunks.", len(raw_text), len(docs))
        return raw_text, docs

    def ingest_job_description_pdf(
        self, pdf_bytes: bytes, filename: str
    ) -> Tuple[str, List[Document]]:
        """Load and chunk a job description PDF."""
        logger.info("Ingesting job description PDF: %s", filename)
        raw_text, docs = self.pdf_processor.process_pdf_bytes(
            pdf_bytes=pdf_bytes,
            source_name=filename,
            doc_type="job_description",
        )
        logger.info("Job Description: %d chars, %d chunks.", len(raw_text), len(docs))
        return raw_text, docs

    def ingest_job_description_text(self, text: str) -> Tuple[str, List[Document]]:
        """Chunk a pasted job description string."""
        logger.info("Ingesting job description from text input.")
        raw_text, docs = self.pdf_processor.process_plain_text(
            text=text,
            source_name="pasted_job_description",
            doc_type="job_description",
        )
        logger.info("Job Description: %d chars, %d chunks.", len(raw_text), len(docs))
        return raw_text, docs

    # ------------------------------------------------------------------
    # Step 2: Indexing
    # ------------------------------------------------------------------

    def build_index(
        self,
        resume_docs: List[Document],
        job_docs: List[Document],
    ) -> bool:
        """
        Embed all document chunks and build the FAISS index.

        Combines resume + job description chunks into a single index
        so cross-document retrieval is possible.

        Args:
            resume_docs: Chunks from the resume.
            job_docs:    Chunks from the job description.

        Returns:
            True on success.
        """
        all_docs = resume_docs + job_docs
        if not all_docs:
            raise ValueError("No documents to index.")

        logger.info("Building FAISS index from %d total chunks…", len(all_docs))
        self.vector_store.reset()
        self.vector_store.create_vector_store(all_docs)
        logger.info("Index built successfully.")
        return True

    # ------------------------------------------------------------------
    # Step 3: Analysis
    # ------------------------------------------------------------------

    def run_analysis(
        self,
        resume_text: str,
        job_text: str,
    ) -> Tuple[str, Optional[int]]:
        """
        Full RAG analysis pipeline:
          1. Retrieve relevant chunks using semantic search
          2. Send to Gemma 2B for structured analysis

        Args:
            resume_text: Full resume text.
            job_text:    Full job description text.

        Returns:
            (analysis_report, match_score_int)
        """
        # Retrieve most relevant chunks to enrich the prompt
        context_docs: List[Document] = []
        if self.vector_store.is_ready:
            try:
                context_docs = self.vector_store.similarity_search(
                    query="key skills requirements qualifications experience",
                    k=self.retrieval_k,
                )
                logger.info("Retrieved %d context chunks for analysis.", len(context_docs))
            except Exception as exc:
                logger.warning("Context retrieval failed, proceeding without: %s", exc)

        # Generate structured analysis
        report = self.llm_engine.analyze_resume(
            resume_text=resume_text,
            job_text=job_text,
            context_documents=context_docs,
        )

        # Extract numeric score
        score = self.llm_engine.extract_match_score(report)
        logger.info("Analysis complete. Score: %s%%", score)

        return report, score

    # ------------------------------------------------------------------
    # Step 4: Interview Questions
    # ------------------------------------------------------------------

    def generate_interview_questions(
        self,
        resume_text: str,
        job_text: str,
    ) -> str:
        """
        Generate role-specific interview questions via RAG.

        Uses semantic search to find skill-gap information from the index,
        then passes it to the LLM for targeted question generation.
        """
        context_docs: List[Document] = []
        if self.vector_store.is_ready:
            try:
                context_docs = self.vector_store.similarity_search(
                    query="technical skills tools technologies programming languages frameworks",
                    k=self.retrieval_k,
                )
            except Exception as exc:
                logger.warning("Context retrieval for interview Qs failed: %s", exc)

        questions = self.llm_engine.generate_interview_questions(
            resume_text=resume_text,
            job_text=job_text,
            context_documents=context_docs,
        )
        logger.info("Interview questions generated.")
        return questions

    # ------------------------------------------------------------------
    # Step 5: Generate Tailored CV
    # ------------------------------------------------------------------

    def generate_cv(
        self,
        resume_text: str,
        job_text: str,
    ) -> str:
        """
        Generate an ATS-optimised CV tailored to the job description.
        Uses semantic retrieval to pull the most relevant resume chunks
        before generating the new CV with the LLM.
        """
        context_docs: List[Document] = []
        if self.vector_store.is_ready:
            try:
                context_docs = self.vector_store.similarity_search(
                    query="experience education skills achievements certifications",
                    k=self.retrieval_k,
                )
            except Exception as exc:
                logger.warning("Context retrieval for CV generation failed: %s", exc)

        cv_text = self.llm_engine.generate_cv(
            resume_text=resume_text,
            job_text=job_text,
            context_documents=context_docs,
        )
        logger.info("CV generated.")
        return cv_text

    # ------------------------------------------------------------------
    # Step 6: Chat
    # ------------------------------------------------------------------

    def chat(self, question: str) -> Dict[str, Any]:
        """
        Process a conversational question using the retrieval chain.

        Args:
            question: User's natural language question.

        Returns:
            Dict with 'answer' (str) and 'source_documents' (list).
        """
        if not self.vector_store.is_ready:
            return {
                "answer": (
                    "⚠️ Please upload your resume and job description first, "
                    "then click 'Run Analysis' to index the documents before chatting."
                ),
                "source_documents": [],
            }

        retriever = self.vector_store.get_retriever(k=self.retrieval_k)
        result = self.llm_engine.chat(question=question, retriever=retriever)
        return result

    def reset_chat(self) -> None:
        """Reset conversation memory for a fresh chat session."""
        self.llm_engine.reset_memory()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def check_system_health(self) -> Dict[str, bool]:
        """
        Check that all components are operational.

        Returns:
            Dict with component names and their status booleans.
        """
        status = {
            "ollama_connection": False,
            "embeddings_loaded": False,
            "vector_store_ready": self.vector_store.is_ready,
        }

        try:
            status["ollama_connection"] = self.llm_engine.check_ollama_connection()
        except Exception:
            pass

        try:
            _ = self.vector_store.embeddings  # Trigger lazy load
            status["embeddings_loaded"] = True
        except Exception:
            pass

        return status
