"""LLM answer generation using a local Mistral-7B GGUF via llama-cpp-python.

The Mistral GGUF is downloaded once from the HuggingFace Hub (cached in
~/.cache/huggingface/hub/) and loaded into memory for all subsequent calls.
"""
from __future__ import annotations

import re
from typing import List, Tuple

import pandas as pd
from huggingface_hub import hf_hub_download
from langchain_core.documents import Document
from llama_cpp import Llama

from . import config
from .prompts import QNA_SYSTEM_MESSAGE, QNA_USER_TEMPLATE


# --------------------------------------------------------------------------
# Lazy LLM singleton — load weights once, reuse for every request.
# --------------------------------------------------------------------------
_llm: Llama | None = None


def get_llm() -> Llama:
    """Download (if needed) and load the Mistral GGUF model.

    Returns:
        A llama-cpp-python `Llama` instance ready for `create_chat_completion`.
    """
    global _llm
    if _llm is not None:
        return _llm

    model_path = hf_hub_download(
        repo_id=config.LLM_MODEL_REPO,
        filename=config.LLM_MODEL_FILE,
        cache_dir=None,                         # default HF cache dir
    )
    _llm = Llama(
        model_path=model_path,
        n_ctx=config.LLM_CONTEXT_LENGTH,
        n_threads=config.LLM_N_THREADS,
        n_batch=config.LLM_N_BATCH,
        verbose=False,
        chat_format="mistral-instruct",         # built-in template handler for Mistral
    )
    return _llm


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _format_context(docs: List[Document]) -> str:
    """Inline page numbers into the context string so the LLM can cite them."""
    parts = []
    for d in docs:
        page = d.metadata.get("page_number", "?")
        excerpt = re.sub(r"\s+", " ", d.page_content).strip()
        parts.append(f"(page {page}) {excerpt}")
    return "\n\n".join(parts)


def _sources_dataframe(docs: List[Document]) -> pd.DataFrame:
    """Pretty-print the retrieved chunks as a DataFrame for analyst audit."""
    rows = []
    for i, d in enumerate(docs):
        rows.append({
            "rank": i + 1,
            "page": d.metadata.get("page_number", "?"),
            "chunk_id": d.metadata.get("chunk_id", "?"),
            "source": d.metadata.get("source_file", "?"),
            "excerpt": re.sub(r"\s+", " ", d.page_content).strip()[:450],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def answer_with_rag(
    question: str,
    retrieved_docs: List[Document],
    *,
    max_tokens: int = config.DEFAULT_MAX_TOKENS,
    temperature: float = config.DEFAULT_TEMPERATURE,
    top_p: float = config.DEFAULT_TOP_P,
) -> Tuple[str, pd.DataFrame]:
    """Answer a question grounded in retrieved chunks.

    Args:
        question: The user's natural-language question.
        retrieved_docs: Output of `retrieve.retrieve(retriever, question)`.
        max_tokens: Hard cap on the response length.
        temperature: Decoding temperature; 0.0 for grounded, deterministic answers.
        top_p: Nucleus sampling threshold.

    Returns:
        (answer_text, sources_dataframe). The sources DataFrame surfaces the
        retrieved chunks so the analyst can audit each claim against the source.
    """
    llm = get_llm()
    context = _format_context(retrieved_docs)
    user_message = QNA_USER_TEMPLATE.format(context=context, question=question)

    completion = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": QNA_SYSTEM_MESSAGE},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    answer = completion["choices"][0]["message"]["content"].strip()
    return answer, _sources_dataframe(retrieved_docs)
