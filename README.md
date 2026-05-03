---
title: PDF RAG (Mistral)
emoji: 📄
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.31.0
app_file: app.py
pinned: false
license: mit
tags:
  - pgaiaba
  - rag
  - llm
  - mistral
  - langchain
  - gradio
---

# RAG over a PDF — open-model edition

Ask natural-language questions of any PDF document and get answers grounded in the source, with page-level citations. Runs entirely on open-source models — no OpenAI key, no API calls leaving the host.

> **Try it live:** _add your HuggingFace Space URL here once deployed_
>
> **Built with:** Mistral-7B-Instruct-v0.2 (GGUF, 4-bit) · sentence-transformers MiniLM · ChromaDB · LangChain · Gradio

## What it does

Upload a PDF → ask a question → see (a) the model's answer with `(page N)` citations and (b) the actual chunks the retriever pulled from your document. The retrieved-chunks panel makes every answer auditable.

## Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[PyMuPDF<br/>page-level extract]
    B --> C[Recursive splitter<br/>token-based, 512/80]
    C --> D[MiniLM embeddings<br/>384-dim]
    D --> E[(ChromaDB<br/>persistent)]
    F[User question] --> G[Embed query]
    G --> E
    E --> H[Top-k chunks<br/>+ page metadata]
    H --> I[Prompt template]
    F --> I
    I --> J[Mistral-7B-Instruct<br/>GGUF Q4_K_M]
    J --> K[Answer with<br/>page citations]
    H --> L[Source-chunk panel]
```

## Quick start (local)

```bash
git clone https://github.com/<you>/hbr-rag-app.git
cd hbr-rag-app
python -m venv .venv && source .venv/bin/activate     # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860.

The first launch downloads the Mistral GGUF weights (~4.4 GB) into `~/.cache/huggingface/hub/` and the MiniLM embedding model (~80 MB). Subsequent launches start in seconds.

## Deploy to HuggingFace Spaces

1. Create a new Space at https://huggingface.co/new-space.
2. Pick **SDK = Gradio**, **Hardware = CPU basic (free)**.
3. Add this repo as the Space's git remote and push:
   ```bash
   git remote add space https://huggingface.co/spaces/<you>/<space-name>
   git push space main
   ```
4. The Space auto-builds. First build pulls the GGUF weights (~10 min). Subsequent restarts use the cached model in the Space's persistent storage.

That's it — your live URL is `https://huggingface.co/spaces/<you>/<space-name>`.

### Why Spaces over Streamlit Cloud / Render
Free Spaces give 16 GB RAM and 50 GB disk — enough for Mistral 7B at 4-bit. Streamlit Cloud's 1 GB tier and Render's 512 MB tier can't fit the model.

## Project structure

```
hbr-rag-app/
├── app.py                  # Gradio UI — main entry point for HF Spaces
├── requirements.txt        # pip deps (CPU-only, no CUDA needed)
├── packages.txt            # Debian packages for HF Spaces (build-essential for llama-cpp)
├── src/rag/
│   ├── config.py           # All tunable constants (chunk size, k, model paths)
│   ├── ingest.py           # PDF → chunks → embeddings → Chroma persist
│   ├── retrieve.py         # MMR / similarity retriever wrapper
│   ├── answer.py           # Build prompt → run local LLM → return answer + sources
│   └── prompts.py          # System + user message templates
├── tests/
│   ├── conftest.py         # pytest fixtures
│   └── test_ingest.py      # chunk count, metadata preservation
├── .github/workflows/ci.yml  # pytest + ruff on every push
├── .gitignore              # excludes .venv/, *.gguf, vector_db/, __pycache__/
└── README.md
```

## Configuration

All knobs live in `src/rag/config.py`. The defaults are tuned for the HBR Apple article (an 11-page report) but generalise well to similar lengths:

| Setting | Default | Why |
| --- | --- | --- |
| `CHUNK_SIZE` (tokens) | 512 | Big enough to keep one section of a report intact; small enough that 4-chunk retrieval fits CPU context budget. |
| `CHUNK_OVERLAP` (tokens) | 80 | ~16% overlap so paragraph-spanning definitions stay whole. |
| `RETRIEVER_K` | 4 | 4 chunks of context — sweet spot between coverage and distraction. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, CPU-instant, license-clean. |
| `LLM_MODEL_REPO` | `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` | Apache 2.0 source, GGUF quantizations available. |
| `LLM_MODEL_FILE` | `mistral-7b-instruct-v0.2.Q4_K_M.gguf` | 4-bit quant — best quality-per-byte for CPU inference. |
| `MAX_TOKENS` | 600 | Cap on answer length; widen for example-heavy queries. |
| `TEMPERATURE` | 0.0 | RAG answers should be deterministic given the same context. |

## Design decisions

**Why a token-based splitter?** Token counts (not character counts) drive context-budget cost. Using `cl100k_base` makes chunk size predictable in tokens and tokenizer-agnostic.

**Why MiniLM over OpenAI embeddings?** MiniLM is 384-dim, runs in milliseconds on CPU, and is good enough for retrieval at this document scale. OpenAI embeddings would be marginally better but require a paid API.

**Why Mistral 7B over a smaller model?** On a CPU-only Space, smaller models (Phi-3-mini, SmolLM2) are faster but their answer quality on multi-section synthesis (Q3-style "summarize the examples") degrades noticeably. Mistral 7B at 4-bit is the sweet spot — ~5 tok/s on a free CPU Space, materially better answers.

**Why MMR retrieval option?** Pure cosine similarity over-concentrates retrieval on a single passage, which hurts multi-section questions. MMR re-ranks for diversity. The app exposes this as a UI toggle.

**Why show the source chunks?** RAG answers without citations are just LLM output dressed up. Surfacing the retrieved chunks alongside the answer lets the user audit each claim back to a specific page.

## License

Code: MIT. Model weights are governed by their respective upstream licenses (Mistral-7B-Instruct-v0.2 is Apache 2.0; sentence-transformers MiniLM is Apache 2.0).

Do not commit copyrighted PDFs to the repo — `data/` is gitignored. Users supply their own documents at runtime.

## Acknowledgements

Inspired by a learner project on RAG over the HBR article *"How Apple Is Organized for Innovation"* (Podolny & Hansen, Nov–Dec 2020). The exploration notebook (`notebooks/exploration.ipynb`) documents the design decisions made during prototyping.
