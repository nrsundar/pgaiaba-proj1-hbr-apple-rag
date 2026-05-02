"""Centralised configuration for the RAG pipeline.

Everything that might reasonably be tuned lives here. Each constant is annotated
with the rationale and the trade-off so reviewers can see why each value was chosen.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Storage paths (auto-created on first run; gitignored)
# --------------------------------------------------------------------------
ROOT_DIR       = Path(__file__).resolve().parent.parent.parent   # repo root
DATA_DIR       = ROOT_DIR / "data"                               # user-uploaded PDFs (runtime)
VECTOR_DB_DIR  = ROOT_DIR / "vector_db"                          # persisted Chroma DB

DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# Chunking parameters
# --------------------------------------------------------------------------
# Why a token-based splitter? Token counts (not characters) drive context-budget cost.
# Why these specific values?
#   - 512 tokens (~380 words) keeps a typical report section intact in one chunk.
#   - 80-token overlap (~16%) gives the retriever fault tolerance when a definition
#     crosses a chunk boundary.
CHUNK_SIZE     = 512
CHUNK_OVERLAP  = 80
TIKTOKEN_ENCODING = "cl100k_base"   # Same tokenizer family as most modern chat models

# --------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------
# Why k=4? 4 chunks * ~512 tokens ≈ 2,000 tokens of context — well under any model's
# context window, wide enough to cover multi-section answers, tight enough that the
# LLM isn't distracted.
# search_type can be "similarity" (plain cosine) or "mmr" (Maximal Marginal Relevance —
# diversity-aware re-ranking). MMR is preferred for multi-section questions.
RETRIEVER_K        = 4
RETRIEVER_FETCH_K  = 10
RETRIEVER_LAMBDA   = 0.6
DEFAULT_SEARCH_TYPE = "mmr"        # one of: "similarity", "mmr"

# --------------------------------------------------------------------------
# Embedding model (open-source, runs on CPU)
# --------------------------------------------------------------------------
# sentence-transformers/all-MiniLM-L6-v2:
#   - 384-dim, ~80MB on disk
#   - Apache 2.0
#   - Inference cost on CPU is single-digit milliseconds per query
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# LLM (open-source GGUF, runs on CPU via llama-cpp-python)
# --------------------------------------------------------------------------
# Mistral-7B-Instruct-v0.2:
#   - Apache 2.0 source weights
#   - Q4_K_M quantization: ~4.4GB on disk, ~5GB RAM, ~5 tok/s on a free CPU Space
#   - TheBloke's GGUF builds are mature and widely used
LLM_MODEL_REPO = "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
LLM_MODEL_FILE = "mistral-7b-instruct-v0.2.Q4_K_M.gguf"

# llama-cpp-python parameters
LLM_CONTEXT_LENGTH = 4096          # Mistral v0.2 native context is 32k; 4k is plenty for RAG
LLM_N_THREADS      = 4             # 4 CPU threads is a sane default on free Spaces
LLM_N_BATCH        = 256           # Prompt eval batch size; 256 is balanced on CPU

# --------------------------------------------------------------------------
# Generation parameters (defaults; UI lets users override)
# --------------------------------------------------------------------------
# RAG answers should be deterministic given the same context — temperature 0.0
# unless the user explicitly wants more variety.
DEFAULT_MAX_TOKENS  = 600
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P       = 0.95
