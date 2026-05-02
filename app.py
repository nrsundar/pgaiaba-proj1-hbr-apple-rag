"""Gradio app — open-model RAG over a user-uploaded PDF.

Layout:
- Left column: PDF upload + retrieval / generation controls.
- Right column: question input, model answer, retrieved-chunks audit table.

Pipeline (per user click of "Ask"):
    PDF → ingest.build_or_load_vectorstore → retrieve.retrieve → answer.answer_with_rag
"""
from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr
import pandas as pd

from src.rag import answer, config, ingest, retrieve

# --------------------------------------------------------------------------
# State per Gradio session — held in a `gr.State` so concurrent users don't collide
# --------------------------------------------------------------------------
def _empty_state() -> dict:
    return {"vectorstore": None, "filename": None, "n_chunks": 0}


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------
def on_upload(file_obj, state: dict):
    """User uploaded a PDF — build (or reload) the vector store."""
    if file_obj is None:
        return state, "_No file uploaded yet._"

    src = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    if not src.exists():
        return state, f"_Could not find uploaded file at {src}._"

    # Copy into ./data/ so we have a stable path (Gradio's tmp dir gets cleaned).
    dest = config.DATA_DIR / src.name
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)

    vectorstore, n_chunks = ingest.build_or_load_vectorstore(dest)
    state["vectorstore"] = vectorstore
    state["filename"] = dest.name
    state["n_chunks"] = n_chunks

    return state, (
        f"**Indexed:** `{dest.name}`  \n"
        f"**Chunks:** {n_chunks}  \n"
        f"**Embedding model:** `{config.EMBEDDING_MODEL}`  \n"
        f"_Ready to answer questions._"
    )


def on_ask(question: str, search_type: str, k: int, max_tokens: int, temperature: float, state: dict):
    """User clicked Ask — run retrieval, build prompt, generate answer."""
    if not state.get("vectorstore"):
        return "_Upload a PDF first._", pd.DataFrame()

    if not question.strip():
        return "_Type a question first._", pd.DataFrame()

    retriever = retrieve.make_retriever(
        state["vectorstore"],
        search_type=search_type,
        k=int(k),
    )
    docs = retrieve.retrieve(retriever, question)

    answer_text, sources_df = answer.answer_with_rag(
        question,
        docs,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
    )
    return answer_text, sources_df


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
INTRO_MARKDOWN = """\
# Document RAG — open-model edition
Upload a PDF and ask natural-language questions. Answers are grounded in the document
with **page-level citations**, and the retrieved source chunks are shown below each answer
so you can audit every claim.

Powered by **Mistral-7B-Instruct-v0.2** (4-bit GGUF) and **MiniLM** sentence embeddings.
No data leaves the host — both models run locally.
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PDF RAG (open models)", theme=gr.themes.Soft()) as app:
        state = gr.State(_empty_state())
        gr.Markdown(INTRO_MARKDOWN)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload a PDF")
                file_in = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
                index_status = gr.Markdown("_No file uploaded yet._")

                gr.Markdown("### 2. Tune retrieval & generation")
                with gr.Row():
                    search_type = gr.Radio(
                        ["mmr", "similarity"], value=config.DEFAULT_SEARCH_TYPE,
                        label="Retrieval", info="MMR = diverse top-k; similarity = plain cosine."
                    )
                with gr.Row():
                    k = gr.Slider(1, 8, value=config.RETRIEVER_K, step=1, label="Chunks retrieved (k)")
                with gr.Row():
                    max_tokens = gr.Slider(
                        100, 1200, value=config.DEFAULT_MAX_TOKENS, step=50,
                        label="Max answer tokens"
                    )
                    temperature = gr.Slider(
                        0.0, 1.0, value=config.DEFAULT_TEMPERATURE, step=0.05,
                        label="Temperature"
                    )

            with gr.Column(scale=2):
                gr.Markdown("### 3. Ask a question")
                question = gr.Textbox(
                    label="Question",
                    placeholder="e.g. What are the three leadership characteristics?",
                    lines=2,
                )
                ask_btn = gr.Button("Ask", variant="primary")

                gr.Markdown("### Answer")
                answer_md = gr.Markdown("_The model's answer will appear here._")

                gr.Markdown("### Retrieved source chunks (analyst audit)")
                sources_df = gr.Dataframe(
                    headers=["rank", "page", "chunk_id", "source", "excerpt"],
                    interactive=False,
                    wrap=True,
                )

        # Wire callbacks
        file_in.change(on_upload, inputs=[file_in, state], outputs=[state, index_status])
        ask_btn.click(
            on_ask,
            inputs=[question, search_type, k, max_tokens, temperature, state],
            outputs=[answer_md, sources_df],
        )
    return app


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860)
