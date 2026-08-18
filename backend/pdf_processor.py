"""
PDF Processor Module
====================
Handles PDF loading, text extraction, and chunking using LangChain.
Supports both PyPDF and pdfplumber for robust extraction.
"""

import io
import logging
from typing import List, Optional, Tuple

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Handles all PDF-related operations:
    - Loading PDFs from file paths or uploaded bytes
    - Extracting raw text using pdfplumber (more accurate than PyPDF)
    - Splitting text into overlapping chunks for RAG retrieval
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Optional[List[str]] = None,
    ):
        """
        Args:
            chunk_size:    Maximum characters per chunk.
            chunk_overlap: Characters shared between consecutive chunks
                           so context is not lost at boundaries.
            separators:    Priority order of split characters.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

        # LangChain recursive splitter — tries each separator in order
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_text_from_bytes(self, pdf_bytes: bytes, source_name: str = "uploaded_pdf") -> str:
        """
        Extract raw text from an in-memory PDF (Streamlit uploaded file).

        Uses pdfplumber which handles complex layouts, tables, and multi-column
        documents much better than basic PDF parsers.

        Args:
            pdf_bytes:   Raw bytes of the PDF file.
            source_name: Label used in logging / metadata.

        Returns:
            Concatenated text of all pages.
        """
        text_pages: List[str] = []

        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text()
                    if page_text:
                        text_pages.append(page_text)
                    else:
                        logger.warning(
                            "Page %d of '%s' returned no text (possibly scanned).",
                            page_num,
                            source_name,
                        )

            full_text = "\n\n".join(text_pages)
            logger.info(
                "Extracted %d characters from %d pages of '%s'.",
                len(full_text),
                len(text_pages),
                source_name,
            )
            return full_text

        except Exception as exc:
            logger.error("Failed to extract PDF text from '%s': %s", source_name, exc)
            raise RuntimeError(f"PDF extraction failed: {exc}") from exc

    def create_documents_from_text(
        self, text: str, metadata: Optional[dict] = None
    ) -> List[Document]:
        """
        Split plain text into LangChain Document objects with metadata.

        Each chunk becomes a Document that can be embedded and stored in the
        vector database independently, enabling precise semantic retrieval.

        Args:
            text:     Full text to split.
            metadata: Key-value pairs attached to every chunk (e.g. source, type).

        Returns:
            List of Document objects ready for embedding.
        """
        if not text or not text.strip():
            logger.warning("create_documents_from_text called with empty text.")
            return []

        metadata = metadata or {}
        docs = self.text_splitter.create_documents(
            texts=[text],
            metadatas=[metadata],
        )
        logger.info("Created %d document chunks from text.", len(docs))
        return docs

    def process_pdf_bytes(
        self, pdf_bytes: bytes, source_name: str, doc_type: str = "general"
    ) -> Tuple[str, List[Document]]:
        """
        Full pipeline: bytes → raw text → Document chunks.

        Args:
            pdf_bytes:   Raw PDF bytes.
            source_name: Filename or label for logging / metadata.
            doc_type:    Semantic label stored in metadata ('resume' | 'job_description').

        Returns:
            Tuple of (raw_text, list_of_document_chunks).
        """
        raw_text = self.extract_text_from_bytes(pdf_bytes, source_name)
        metadata = {"source": source_name, "type": doc_type}
        documents = self.create_documents_from_text(raw_text, metadata)
        return raw_text, documents

    def process_plain_text(
        self, text: str, source_name: str = "pasted_text", doc_type: str = "job_description"
    ) -> Tuple[str, List[Document]]:
        """
        Pipeline for raw text input (e.g. job description pasted by user).

        Args:
            text:        Raw text string.
            source_name: Label for metadata.
            doc_type:    Semantic label for metadata.

        Returns:
            Tuple of (cleaned_text, list_of_document_chunks).
        """
        cleaned = text.strip()
        metadata = {"source": source_name, "type": doc_type}
        documents = self.create_documents_from_text(cleaned, metadata)
        return cleaned, documents

    def get_page_count(self, pdf_bytes: bytes) -> int:
        """Return number of pages in a PDF without fully extracting text."""
        try:
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                return len(pdf.pages)
        except Exception:
            return 0
