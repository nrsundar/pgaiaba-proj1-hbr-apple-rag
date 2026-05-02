"""PDF ingestion: load → chunk → embed → persist to Chroma.

Each user-uploaded PDF gets its own Chroma collection so multiple documents can
coexist without collisions. The collection name is derived from a hash of the
file content so re-uploading the same PDF doesn't trigger re-embedding.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List, Tuple

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from . import config


# --------------------------------------------------------------------------
# Embedding model — loaded once and reused across uploads
# --------------------------------------------------------------------------
_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Lazy-load the sentence-transformers MiniLM embedder."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},  # cosine becomes dot product
        )
    return _embedding_model


# --------------------------------------------------------------------------
# Hash a PDF to derive a stable collection name (so re-uploads don't re-embed).
# --------------------------------------------------------------------------
def _content_hash(pdf_path: Path) -> str:
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _collection_name(pdf_path: Path) -> str:
    # Chroma collection names must be alphanumeric + underscore.
    safe_stem = re.sub(r"[^a-zA-Z0-9_]+", "_", pdf_path.stem)
    return f"doc_{safe_stem}_{_content_hash(pdf_path)}"


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def load_pdf_pages(pdf_path: Path) -> List[Document]:
    """Load a PDF as one LangChain Document per page (with page metadata)."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyMuPDFLoader(str(pdf_path))
    pages = loader.load()
    for d in pages:
        # 1-indexed for human-friendly citations
        d.metadata["page_number"] = int(d.metadata.get("page", 0)) + 1
        d.metadata["source_file"] = pdf_path.name
    return pages


def chunk_pages(pages: List[Document]) -> List[Document]:
    """Split page Documents into overlapping retrieval-friendly chunks."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=config.TIKTOKEN_ENCODING,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def build_or_load_vectorstore(pdf_path: Path) -> Tuple[Chroma, int]:
    """Build a Chroma collection from a PDF, or reload it if already built.

    Returns the Chroma store and the number of chunks it contains.
    """
    pdf_path = Path(pdf_path)
    collection = _collection_name(pdf_path)
    persist_dir = config.VECTOR_DB_DIR / collection

    embedding = get_embedding_model()

    # If we have a persisted collection on disk, just reload it (cheap).
    if persist_dir.exists() and any(persist_dir.iterdir()):
        store = Chroma(
            collection_name=collection,
            persist_directory=str(persist_dir),
            embedding_function=embedding,
        )
        try:
            count = store._collection.count()  # type: ignore[attr-defined]
        except Exception:
            count = 0
        if count > 0:
            return store, count

    # Otherwise: load → chunk → embed → persist.
    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(pages)
    persist_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        collection_name=collection,
        persist_directory=str(persist_dir),
    )
    return store, len(chunks)
