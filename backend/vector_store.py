"""
Vector Store Module
===================
Manages local embeddings (HuggingFace) and FAISS vector database operations.

Architecture:
    Text chunks → HuggingFace all-MiniLM-L6-v2 → 384-dim vectors → FAISS index
                                                                          ↓
                                                              Semantic similarity search
"""

import logging
import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Default model — lightweight (80 MB), fast, and high quality for semantic search
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Persistent storage path for FAISS index files
DEFAULT_INDEX_DIR = Path("./data/faiss_index")


class VectorStoreManager:
    """
    Manages the full embedding and retrieval lifecycle:

    1. Load HuggingFace embedding model locally (no API calls)
    2. Embed document chunks → dense vectors
    3. Store vectors in FAISS (Facebook AI Similarity Search) index
    4. Retrieve top-k most similar chunks for a query

    Why FAISS?
    - Runs entirely on CPU (no GPU required)
    - Extremely fast approximate nearest-neighbor search
    - Handles millions of vectors efficiently
    - No server required — pure in-process library
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        index_dir: Path = DEFAULT_INDEX_DIR,
        device: str = "cpu",
    ):
        """
        Args:
            model_name: HuggingFace model ID for sentence embeddings.
            index_dir:  Directory to persist/load FAISS indexes.
            device:     'cpu' or 'cuda' for GPU acceleration.
        """
        self.model_name = model_name
        self.index_dir = Path(index_dir)
        self.device = device

        # Will be populated lazily on first use
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._vector_store: Optional[FAISS] = None

        self.index_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Embedding model (lazy initialization)
    # ------------------------------------------------------------------

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """
        Lazy-load the HuggingFace embedding model.

        The model is downloaded once and cached locally by sentence-transformers.
        Subsequent runs load from cache — no internet required after first load.
        """
        if self._embeddings is None:
            logger.info("Loading embedding model: %s on %s", self.model_name, self.device)
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": self.device},
                encode_kwargs={
                    "normalize_embeddings": True,   # Cosine similarity via dot product
                    "batch_size": 32,
                },
            )
            logger.info("Embedding model loaded successfully.")
        return self._embeddings

    # ------------------------------------------------------------------
    # Vector store operations
    # ------------------------------------------------------------------

    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """
        Embed all documents and create a new FAISS index from scratch.

        This replaces any previously loaded vector store in memory.

        Args:
            documents: List of LangChain Document objects to embed.

        Returns:
            The newly created FAISS vector store.
        """
        if not documents:
            raise ValueError("Cannot create a vector store with zero documents.")

        logger.info("Embedding %d documents…", len(documents))
        self._vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )
        logger.info("FAISS index created with %d vectors.", len(documents))
        return self._vector_store

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new documents to an existing FAISS index.

        Useful for combining resume + job description chunks into
        a single searchable index.

        Args:
            documents: New chunks to add to the current index.
        """
        if self._vector_store is None:
            self.create_vector_store(documents)
            return

        logger.info("Adding %d more documents to existing index…", len(documents))
        self._vector_store.add_documents(documents)

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[dict] = None,
    ) -> List[Document]:
        """
        Retrieve the top-k most semantically similar chunks for a query.

        Steps:
          1. Embed the query string → query vector
          2. Compute cosine similarity against all indexed vectors
          3. Return k nearest neighbors (most relevant chunks)

        Args:
            query:           Natural language question or search string.
            k:               Number of results to return.
            filter_metadata: Optional metadata filter (e.g. {"type": "resume"}).

        Returns:
            List of Document objects ordered by relevance (most relevant first).
        """
        if self._vector_store is None:
            raise RuntimeError("Vector store not initialized. Call create_vector_store first.")

        results = self._vector_store.similarity_search(query, k=k)

        # Client-side metadata filtering (FAISS doesn't support server-side filters)
        if filter_metadata:
            results = [
                doc for doc in results
                if all(doc.metadata.get(k) == v for k, v in filter_metadata.items())
            ]

        logger.info(
            "Similarity search for '%s…' returned %d results.", query[:50], len(results)
        )
        return results

    def similarity_search_with_scores(
        self, query: str, k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Same as similarity_search but also returns relevance scores.

        Score is cosine similarity in [0, 1] — higher = more relevant.
        """
        if self._vector_store is None:
            raise RuntimeError("Vector store not initialized.")

        return self._vector_store.similarity_search_with_relevance_scores(query, k=k)

    def get_retriever(self, k: int = 5):
        """
        Return a LangChain-compatible BaseRetriever for use in chains.

        This is the bridge between FAISS and LangChain's retrieval pipeline.
        """
        if self._vector_store is None:
            raise RuntimeError("Vector store not initialized.")

        return self._vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_index(self, name: str = "main_index") -> Path:
        """
        Persist the FAISS index to disk for reuse across sessions.

        Args:
            name: Subdirectory name for this index.

        Returns:
            Path where the index was saved.
        """
        if self._vector_store is None:
            raise RuntimeError("No vector store to save.")

        save_path = self.index_dir / name
        self._vector_store.save_local(str(save_path))
        logger.info("FAISS index saved to %s", save_path)
        return save_path

    def load_index(self, name: str = "main_index") -> bool:
        """
        Load a previously saved FAISS index from disk.

        Args:
            name: Subdirectory name for the index to load.

        Returns:
            True if loaded successfully, False if index not found.
        """
        load_path = self.index_dir / name
        if not (load_path / "index.faiss").exists():
            logger.warning("No saved index found at %s", load_path)
            return False

        self._vector_store = FAISS.load_local(
            str(load_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded from %s", load_path)
        return True

    @property
    def is_ready(self) -> bool:
        """True if the vector store has been initialized and is searchable."""
        return self._vector_store is not None

    def reset(self) -> None:
        """Clear the in-memory vector store (documents remain unembedded)."""
        self._vector_store = None
        logger.info("Vector store reset.")
