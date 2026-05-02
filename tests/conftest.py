"""Shared pytest fixtures.

We generate a tiny synthetic PDF on the fly so tests don't depend on any
particular copyrighted document. The synthetic PDF has a known structure
(two pages, a known phrase per page) which lets us assert retrieval works.
"""
from __future__ import annotations

import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def synthetic_pdf(tmp_path_factory) -> Path:
    """Create a 2-page PDF with known content for ingestion tests."""
    fitz = pytest.importorskip("fitz")  # pymupdf
    out = tmp_path_factory.mktemp("data") / "synthetic.pdf"

    doc = fitz.open()

    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "The marker phrase for page one is BLUE_HORSE_42.\n"
        "This document is used purely for unit-testing the ingestion pipeline.\n"
        "It contains no real information.",
        fontsize=11,
    )

    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "The marker phrase for page two is GREEN_TIGER_99.\n"
        "Page two has its own distinctive content so the retriever must learn\n"
        "to distinguish between page one and page two.",
        fontsize=11,
    )

    doc.save(out)
    doc.close()
    return out
