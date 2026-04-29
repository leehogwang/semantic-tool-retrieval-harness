from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = ROOT_DIR / "cache"
CHROMA_DIR = ROOT_DIR / "chroma_db"
RESULTS_DIR = ROOT_DIR / "results"

PROCESSED_DATASET = PROCESSED_DIR / "tool_tasks.csv"
MCP_CATALOG = PROCESSED_DIR / "mcp_tool_catalog.json"
SIMPLE_CACHE = CACHE_DIR / "embeddings_simple.pkl"
ENRICHED_CACHE = CACHE_DIR / "embeddings_enriched.pkl"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gpt-4.1-mini")


def load_environment() -> None:
    """Load .env values without overriding exported shell variables."""

    load_dotenv(ROOT_DIR / ".env", override=False)


def ensure_directories() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, CACHE_DIR, CHROMA_DIR, RESULTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def resolve_embedding_provider(provider: str = "auto") -> str:
    """Resolve the embedding provider.

    The assignment requires OpenAI Embeddings API usage, so `auto` and `openai`
    both require OPENAI_API_KEY to be configured.
    """

    load_environment()
    provider = provider.lower()
    if provider != "auto":
        if provider != "openai":
            raise ValueError("provider must be one of: auto, openai")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required. Create .env from .env.example before running.")
    return "openai"
