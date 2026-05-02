"""Retriever wrapper.

Builds a LangChain retriever from a Chroma vectorstore. Exposes both 'similarity'
and 'mmr' search types — the UI lets users toggle between them.
"""
from __future__ import annotations

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from . import config


def make_retriever(
    vectorstore: Chroma,
    *,
    search_type: str = config.DEFAULT_SEARCH_TYPE,
    k: int = config.RETRIEVER_K,
    fetch_k: int = config.RETRIEVER_FETCH_K,
    lambda_mult: float = config.RETRIEVER_LAMBDA,
) -> VectorStoreRetriever:
    """Build a retriever with similarity or MMR search.

    Args:
        vectorstore: A Chroma store built by `ingest.build_or_load_vectorstore`.
        search_type: "similarity" (plain top-k cosine) or "mmr" (diversity-aware).
        k: Number of chunks to return.
        fetch_k: Pool size MMR re-ranks from. Ignored for plain similarity.
        lambda_mult: MMR balance — 1.0 = pure relevance, 0.0 = pure diversity.

    Returns:
        A LangChain VectorStoreRetriever ready for `.invoke(query)`.
    """
    if search_type not in ("similarity", "mmr"):
        raise ValueError(f"search_type must be 'similarity' or 'mmr', got {search_type!r}")

    kwargs: dict = {"k": k}
    if search_type == "mmr":
        kwargs["fetch_k"] = fetch_k
        kwargs["lambda_mult"] = lambda_mult

    return vectorstore.as_retriever(search_type=search_type, search_kwargs=kwargs)


def retrieve(retriever: VectorStoreRetriever, query: str) -> list[Document]:
    """Run a query through the retriever. Thin wrapper for testability."""
    return retriever.invoke(query)
