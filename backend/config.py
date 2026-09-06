"""
Central configuration — all paths, model names, and retrieval parameters.
Mirrors the exact settings from the Kaggle notebook (retriever_config.json).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Enforce PyTorch backend for Hugging Face Transformers & suppress TF
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ── Directory Layout ──────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent          # backend/
PROJECT_DIR = BASE_DIR.parent                       # GenAI/
FAISS_DIR = PROJECT_DIR / "faiss_indexes"
EMBEDDINGS_DIR = PROJECT_DIR / "embeddings"
PROCESSED_DIR = PROJECT_DIR / "processed_dataset"

# Load environment variables
load_dotenv(BASE_DIR / ".env")
load_dotenv(PROJECT_DIR / ".env")

# ── Embedding Model ──────────────────────────────────────────
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

# ── Cross-Encoder Re-ranker ──────────────────────────────────
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── FAISS Index Files ────────────────────────────────────────
FAISS_INDEXES = {
    "main": "main.index",
    "policy": "policy.index",
    "complaints": "complaints.index",
}
CHUNK_FILES = {
    "main": "chunks_main.json",
    "policy": "chunks_policy.json",
    "complaints": "chunks_complaints.json",
}

# ── Retrieval Parameters ─────────────────────────────────────
DEFAULT_K = 5
MIN_SCORE = 0.25
DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4

# ── LLM (Groq) ──────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 600

# ── Conversation Memory ─────────────────────────────────────
MEMORY_MAX_TURNS = 5
