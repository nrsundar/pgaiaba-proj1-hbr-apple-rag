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

# Document RAG — ask any PDF, get cited answers

> **Live demo:** https://huggingface.co/spaces/rsundar19/pdf-rag-mistral
>
> A working, deployed retrieval-augmented chat interface over user-supplied PDFs. Upload a document, ask natural-language questions, get answers grounded in the source with **page-level citations** and the **exact chunks** the model used. Runs entirely on open-source models — no proprietary API key, no data leaving the host.

---

## The problem

Knowledge workers — VC analysts, lawyers reviewing depositions, consultants wading through research reports, product managers scanning 10-Ks — spend a disproportionate share of their time on what reduces to *"is this in the document, and if so, where?"*

A 30-page strategy memo, a 200-page contract, a 100-page earnings transcript: each is more often *consulted* than *read end-to-end*. Yet the standard tooling is still:

- **Keyword search**: finds string matches but not meaning. Misses paraphrases, synonyms, and questions phrased differently from the document's own wording.
- **General LLMs**: sound authoritative but cannot prove their answers came from the document in front of you. They confidently fabricate, and the cost of an unverified hallucination in a memo / brief / investment thesis is high.

**Retrieval-Augmented Generation (RAG)** closes this gap. The model searches the document semantically, retrieves the passages that actually contain the answer, and generates a response grounded in those passages — with citations the user can verify in seconds.

This project is an **end-to-end RAG application**, deployed and live, built to demonstrate the engineering judgement that matters in production: choosing embeddings, sizing chunks, surfacing evidence behind every answer, running it on open infrastructure, and making the trade-offs explicit.

## What you can try right now

Open the [live demo](https://huggingface.co/spaces/rsundar19/pdf-rag-mistral), upload any PDF, and ask questions in plain English. Some examples to try:

| Question | Behaviour you'll see |
| --- | --- |
| *"Who wrote this and where was it published?"* | Returns the byline + publisher with `(page N)` citations to the first 1–3 pages. |
| *"Summarize the key argument in three bullets."* | Generation grounded in chunks pulled from the body, not from training-data lore. |
| *"What specific examples are given for [topic]?"* | Multi-section retrieval; cites every page the retriever pulled from. |

Every answer ships with a **source-chunk panel** below it — `rank`, `page`, `chunk_id`, `excerpt` — so the user can audit each claim against the document. Hallucinations become catchable in seconds, not after-the-fact.

> **First-time delay:** the live demo runs on HuggingFace's free CPU tier. Mistral's 4.4 GB weights download lazily on the first question (~3–5 min one-time). Subsequent answers come in ~5–15 sec.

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

Reading the flow left-to-right: a PDF gets parsed into pages, split into overlapping token-bounded chunks, each chunk gets a 384-dim embedding vector, and the vectors plus their page metadata land in a persistent Chroma index. At query time, the user's question is embedded with the same model, the top-k chunks are retrieved (MMR by default, configurable), the chunks plus the question are wrapped in a strict grounded-answering prompt, and Mistral generates a response with inline `(page N)` citations. The retrieved chunks are *also* surfaced separately to the user for audit.

## Engineering decisions worth defending

Each row below is a place I had to choose between a few reasonable options. The reasoning matters more than the specific final choice — for any one of these, the alternative is plausible too.

| Decision | Why |
| --- | --- |
| **Token-based chunking** (`tiktoken cl100k_base`, size 512, overlap 80) | Token counts — not character counts — drive the LLM's context budget. 512 tokens (~380 words) keeps a typical paragraph plus its surrounding context intact. 16 % overlap means a definition that straddles a chunk boundary appears in both, so retrieval doesn't lose it. With `k=4` chunks per query, the context budget is ~2 k tokens — half of Mistral's 4 k window, leaving plenty for the prompt + answer. |
| **`sentence-transformers/all-MiniLM-L6-v2` for embeddings** | 384-dim, runs in single-digit ms on CPU, Apache-2.0. Strong enough for retrieval at this document scale; ~5× cheaper than OpenAI's `text-embedding-3-small` and license-clean for redistribution. |
| **Mistral-7B-Instruct-v0.2 (4-bit GGUF) via `llama-cpp-python`** | Best open-source instruction-following model in the ~5 GB RAM footprint that HF Spaces' free CPU tier allows. Q4_K_M quantization halves memory at near-imperceptible quality loss; `llama-cpp-python` gives ~5 tok/s on CPU vs ~1 tok/s for full-precision Transformers. |
| **MMR retrieval as the default**, similarity as toggle | Pure cosine similarity tends to return *redundant* chunks (the same paragraph, two ways). MMR re-ranks the top fetch_k for diversity, which matters on multi-section questions. The UI exposes the toggle so a reviewer can see the trade-off live. |
| **Citations as a first-class output** | The model is *told* to cite `(page N)` and refuse if the context is insufficient. The UI shows the retrieved chunks below every answer. An LLM that "confidently summarises" without sources is unsafe for analyst work — this design makes that failure mode visible instead of hidden. |
| **Content-hashed Chroma collections** | The same PDF gets the same SHA-derived collection name → re-uploading is a no-op (no re-embedding). Different PDF → separate collection. Persists to disk so a Space restart doesn't lose the index. |
| **Lazy model loading** | The 4.4 GB Mistral GGUF downloads on the *first chat completion*, not at app start. The Space boots fast; only users who actually ask a question pay the cold-start cost, and only once per Space lifetime. |
| **Separation of UI and logic** | `app.py` is ~150 lines of Gradio. The real work lives in `src/rag/{ingest,retrieve,answer,prompts}.py`. Swap Gradio for FastAPI later without touching the RAG pipeline. |

## Stack

| Layer | Choice | Why this over the obvious alternative |
| --- | --- | --- |
| LLM | Mistral-7B-Instruct-v0.2 (4-bit GGUF) | Apache 2.0, no API key, runs on free CPU. Trade-off: not GPT-4-level on complex synthesis. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Open-source, CPU-instant. ~5× cheaper than OpenAI embeddings. |
| Vector DB | ChromaDB (persistent on disk) | Embedded, no separate service. Right-sized for single-document RAG; would swap to pgvector or Pinecone for million-doc scale. |
| PDF parsing | PyMuPDF | Fast, preserves page metadata for citations. |
| Inference engine | `llama-cpp-python` (GGUF) | CPU-optimised; no GPU required. |
| UI | Gradio | Native to HF Spaces, fewer moving parts than Streamlit for this use case. |
| Host | HuggingFace Spaces (free CPU tier) | 16 GB RAM, persists model weights between restarts, $0/mo. |

The entire deployment runs for **$0/month** on free infrastructure — a deliberate constraint to demonstrate that production-style RAG doesn't require managed-service spend.

## Quick start (local)

```bash
git clone https://github.com/nrsundar/pgaiaba-proj1-hbr-apple-rag.git
cd pgaiaba-proj1-hbr-apple-rag

python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python app.py
```

Open <http://localhost:7860>. First launch downloads the Mistral GGUF (~4.4 GB) into `~/.cache/huggingface/`; subsequent launches start in seconds.

## Repository layout

```
pgaiaba-proj1-hbr-apple-rag/
├── app.py                       Gradio UI; the only file that knows about the user-facing layer
├── requirements.txt             Pinned dependencies for reproducibility
├── packages.txt                 HF Spaces system packages (build-essential, cmake for llama-cpp)
├── src/rag/
│   ├── config.py                All tunable constants in one place (chunk size, k, model names)
│   ├── ingest.py                PDF → chunks → embeddings → persisted Chroma collection
│   ├── retrieve.py              Wraps Chroma in a LangChain retriever; similarity or MMR
│   ├── answer.py                Loads the local LLM, builds the prompt, returns answer + sources
│   └── prompts.py               System and user message templates
├── tests/test_ingest.py         Six pytest cases over a synthetic 2-page PDF; no LLM required
├── .github/workflows/ci.yml     ruff + pytest on every push
├── pyproject.toml               ruff + pytest configuration
└── README.md                    this file
```

The split between `app.py` and `src/rag/` is deliberate. A reader who only cares about the RAG pipeline can read four small files in `src/rag/` and ignore the UI entirely. A reader who wants to swap Gradio for FastAPI / Streamlit / a CLI changes one file (`app.py`) without touching the pipeline.

## Tests and CI

- **Six pytest cases** over a synthetic two-page PDF generated on the fly in a fixture (`tests/conftest.py`). No copyrighted documents needed in CI, no LLM weights downloaded.
- **GitHub Actions** runs `ruff check src tests` and `pytest -q` on every push, so a broken commit is caught at PR time, not at HF deploy time.
- Tests deliberately *do not* exercise the LLM call (it would require downloading 4 GB of weights in CI) — the LLM is the only un-tested layer, and its output quality is evaluated qualitatively in the live demo.

## Limitations (honest)

- **Free CPU inference is slow.** ~5–15 seconds per answer on the deployed Space. Fine for a demo; a production deployment would use GPU (Spaces GPU upgrade, AWS Bedrock, Lambda + SageMaker) — same pipeline, different inference layer.
- **Mistral 7B at 4-bit is not GPT-4-level.** On multi-section synthesis questions ("compare X across the whole document"), it occasionally summarises only the highest-ranked chunk and ignores the others, even when the retriever pulled all the relevant evidence. The retrieval step is the *strong* guarantee; the generation step still chooses what to summarise. A larger model or a fusion approach (RAG-Fusion / HyDE) would mitigate this.
- **Cold start.** First question after a 48-hour-idle Space takes ~3 min (HF sleep policy + lazy model download). Subsequent users within a session are unaffected.
- **English-only.** Embeddings and LLM are both English-tuned. Non-English PDFs work for keyword-ish retrieval, but answer quality degrades.
- **Single-document RAG.** Each upload creates its own Chroma collection. A cross-document corpus (e.g., "search across my entire deal flow") would need a different design — shared collection with document-ID filtering, or a hierarchical retriever.

## Scaling this to a real product

A working RAG demo is one thing; a multi-tenant production system over millions of documents is another. The current architecture is right-sized for a single document at a time — every component below would change at enterprise scale, and the choice at each axis is a real trade-off rather than a strictly-better swap.

| Axis | Current (this repo) | At enterprise scale | Trade-off being made |
| --- | --- | --- | --- |
| **Vector store** | Chroma persistent on local disk | pgvector (PostgreSQL) → Pinecone / Qdrant / Weaviate (managed) | Ops simplicity vs. vendor lock-in. pgvector keeps the data inside your existing DB so you can JOIN against application tables; managed stores give sub-second latency at millions of docs but tie you to a vendor. |
| **LLM** | Mistral-7B GGUF on free CPU | AWS Bedrock (Claude / Llama) or OpenAI/Anthropic API; self-hosted vLLM on GPU for cost-controlled volume | Cost vs. control. APIs are zero-ops, per-token pricing; self-hosted vLLM is cheaper at high QPS but you own the SREs. |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` on CPU | Bedrock Titan / OpenAI `text-embedding-3-large` (batch); or hosted sentence-transformers on GPU workers | Speed/quality vs. open-source story. APIs are faster and ~30 % better on retrieval benchmarks; self-hosted keeps data on-prem. |
| **Retrieval** | MMR over dense embeddings, `k=4` | Hybrid: BM25 + dense + **reciprocal rank fusion** + a **cross-encoder reranker** on the top-20 | +30 % retrieval precision on hard queries (specific entities, numeric references) for ~2× compute cost per query. |
| **Ingestion pipeline** | Synchronous on user upload | Async: S3 → SQS → Lambda workers → vector store; webhook user when ready | Latency vs. UX. Async lets you handle 1000-page reports without blocking the UI; adds queue/worker infrastructure. |
| **Document lifecycle** | Re-upload triggers re-ingest | Versioning, partial re-embedding on edits, soft-delete with tombstones, source-of-truth links | Critical when answers need to reflect "as of yesterday" — naïve re-ingest can't say which version was cited. |
| **Multi-tenancy** | Single user per session | Per-tenant collections/namespaces + per-vector `owner_id` filter on every query | Tenant data leakage is a P0 incident in healthcare/legal/finance — this is the most under-engineered part of most demo RAGs. |
| **Observability** | `print()` to stdout | Structured logs (structlog), traces (OpenTelemetry), RAG-specific tracing (Langfuse / Phoenix / Helicone) | Dev velocity vs. silent quality regression. Without tracing, a chunk-size change that quietly degrades retrieval is invisible until users complain. |
| **Evaluation** | Manual: try a few questions and eyeball | **Ragas** / **TruLens** computing retrieval precision, faithfulness, answer relevance on a fixed eval set; runs in CI | Catches "the new model is more confident but less accurate" regressions automatically. |
| **Safety / guardrails** | Strict system prompt | **Bedrock Guardrails** / **Llama Guard** / **Lakera Guard** for denied topics, PII, jailbreaks; contextual-grounding checks before returning the answer | Quality bar + audit trail. Managed services trade ~50–100 ms latency for compliance-grade refusal behaviour and a defensible audit log. |
| **Caching** | None | Three layers: embedding cache (per chunk), retrieval cache (per query hash), answer cache (per query + document version) | At scale, ~30–50 % of queries are repeats. Caching shifts the cost curve dramatically. |
| **Model selection** | One model handles everything | **Tiered routing**: small/cheap model for lookups, large/expensive model only when the small one signals low confidence | 5–10× cost reduction at production volume with no quality hit on simple queries. |
| **CI/CD** | GitHub Actions runs ruff + pytest on every push | Staging vector store with smoke tests; canary deploys; tagged release rollback; integration tests that retrieve known queries and assert expected pages | A bad chunk-size commit shouldn't be discoverable only by a confused end user. |

### Three trade-offs worth a closer look

**Vector store: when does Chroma stop being enough?** Practically, around the time you have to share a corpus across processes (multiple worker instances, async ingestion) or care about durability of writes. pgvector is the lowest-friction next step — you almost certainly already run Postgres, and `CREATE EXTENSION vector` is one command. Managed vector DBs are a real step beyond that in cost and lock-in, but pay off when latency requirements get serious (P99 < 100 ms) or when filtered retrieval over high-cardinality metadata is needed.

**Hybrid retrieval is the highest-ROI quality lever.** Pure dense embeddings systematically miss queries that hinge on specific tokens — names, identifiers, dates, code references. Adding BM25 (a 1990s sparse retrieval algorithm) and fusing the rankings recovers most of that. A reranker on top is a separate concern: it dramatically improves precision on the top-5 but doesn't change recall. They're complementary; do BM25 fusion first because it's cheaper.

**Safety is product surface, not a feature flag.** A managed guardrail (Bedrock Guardrails, Llama Guard) is significantly better than a hand-written system prompt — not because the prompt rules are wrong, but because the managed service gives you a versioned, auditable, testable policy artefact and a refusal-rate metric. *"Did the system refuse correctly on these 500 adversarial prompts?"* is a question you can answer with a managed guardrail and not with a prompt.

## Roadmap (this codebase, next iterations)

In rough order of impact:

1. **Multi-document mode** — cross-document search with document-id metadata on every chunk, so an analyst can ask one question across an entire deal-flow folder.
2. **Conversation memory** — multi-turn chat where prior questions inform retrieval (currently every query is independent).
3. **Inline page links** — replace `(page 6)` text with anchors that scroll the source PDF to the cited spot in a side panel.
4. **AWS Bedrock variant** — same architecture, Bedrock Knowledge Bases for retrieval, Bedrock Claude for generation, **Bedrock Guardrails** for compliance-flavoured deployments (healthcare, finance, legal). Documented as a separate branch so reviewers can compare the open-source and managed paths side by side.
5. **Safety evaluation suite** — adversarial probing notebook (jailbreaks, prompt injection, claims-vs-context grounding) with measurable pass/fail rates running in CI.

## License

Code: MIT. Model weights are governed by their respective upstream licences: Mistral-7B-Instruct-v0.2 (Apache 2.0), `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0). PDFs supplied by users at runtime are not stored beyond the Space's session; the repo does not commit any copyrighted documents.

## Acknowledgements

Built as Project 1 of the PGAIABA program (Post Graduate Program in AI/ML & Business Analytics). The original exploration notebook — documenting the EDA, retrieval-parameter tuning, and design rationale — was submitted as the course deliverable; this repository is the productionised, deployable version of the same idea.

The application was originally demonstrated against Joel M. Podolny & Morten T. Hansen's *"How Apple Is Organized for Innovation"* (Harvard Business Review, November–December 2020), a dense organisational-design article that served as a realistic stand-in for the kind of strategic reading an analyst encounters weekly. Any PDF works, but that's the article the design choices were tuned on.
