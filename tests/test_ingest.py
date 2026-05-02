"""Tests for the ingestion pipeline.

These tests do NOT call the LLM — they only validate the deterministic parts
of the pipeline (PDF parsing, chunking, metadata preservation, retrieval).
This keeps CI fast and avoids needing the GGUF in test environments.
"""
from __future__ import annotations

import pytest

from src.rag import ingest, retrieve


def test_load_pdf_pages_returns_one_doc_per_page(synthetic_pdf):
    pages = ingest.load_pdf_pages(synthetic_pdf)
    assert len(pages) == 2
    assert all(d.metadata.get("page_number") in (1, 2) for d in pages)
    assert all(d.metadata["source_file"] == synthetic_pdf.name for d in pages)


def test_chunk_pages_preserves_page_metadata(synthetic_pdf):
    pages = ingest.load_pdf_pages(synthetic_pdf)
    chunks = ingest.chunk_pages(pages)
    assert len(chunks) >= 1
    # Every chunk must carry forward the originating page number and a chunk_id.
    for c in chunks:
        assert "page_number" in c.metadata
        assert "chunk_id" in c.metadata


def test_build_or_load_vectorstore_idempotent(synthetic_pdf):
    """Re-running on the same PDF should reuse the persisted collection."""
    store1, n1 = ingest.build_or_load_vectorstore(synthetic_pdf)
    store2, n2 = ingest.build_or_load_vectorstore(synthetic_pdf)
    assert n1 == n2 and n1 > 0


def test_retriever_finds_marker_phrases(synthetic_pdf):
    """The retriever should pull the right page when asked about its marker."""
    store, _ = ingest.build_or_load_vectorstore(synthetic_pdf)
    r = retrieve.make_retriever(store, search_type="similarity", k=2)

    docs = retrieve.retrieve(r, "What is the marker phrase for page one?")
    pages = [d.metadata.get("page_number") for d in docs]
    assert 1 in pages, f"expected page 1 in retrieved pages, got {pages}"

    docs = retrieve.retrieve(r, "What is the marker phrase for page two?")
    pages = [d.metadata.get("page_number") for d in docs]
    assert 2 in pages, f"expected page 2 in retrieved pages, got {pages}"


@pytest.mark.parametrize("search_type", ["similarity", "mmr"])
def test_make_retriever_supports_both_search_types(synthetic_pdf, search_type):
    store, _ = ingest.build_or_load_vectorstore(synthetic_pdf)
    r = retrieve.make_retriever(store, search_type=search_type, k=2)
    docs = retrieve.retrieve(r, "marker phrase")
    assert len(docs) == 2


def test_make_retriever_rejects_invalid_search_type(synthetic_pdf):
    store, _ = ingest.build_or_load_vectorstore(synthetic_pdf)
    with pytest.raises(ValueError, match="search_type"):
        retrieve.make_retriever(store, search_type="bogus")
