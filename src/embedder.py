from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Iterable

from .config import EMBEDDING_MODEL, load_environment, resolve_embedding_provider


class EmbeddingClient:
    """OpenAI embedding wrapper for `text-embedding-3-small`."""

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        provider: str = "auto",
        batch_size: int = 64,
    ) -> None:
        load_environment()
        self.model = model
        self.provider = resolve_embedding_provider(provider)
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_openai(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        from openai import OpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for provider='openai'.")
        client = OpenAI()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = client.embeddings.create(model=self.model, input=batch)
            vectors.extend([item.embedding for item in response.data])
        return vectors


def cache_key(texts: Iterable[str], model: str, provider: str) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(provider.encode("utf-8"))
    for text in texts:
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def load_cached_embeddings(cache_path: Path) -> dict | None:
    if not cache_path.exists():
        return None
    with cache_path.open("rb") as handle:
        return pickle.load(handle)


def save_cached_embeddings(cache_path: Path, payload: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle)


def get_or_create_embeddings(
    texts: list[str],
    cache_path: Path,
    model: str = EMBEDDING_MODEL,
    provider: str = "auto",
    force: bool = False,
) -> dict:
    resolved_provider = resolve_embedding_provider(provider)
    key = cache_key(texts, model, resolved_provider)
    if not force:
        cached = load_cached_embeddings(cache_path)
        if cached and cached.get("cache_key") == key:
            cached["cache_hit"] = True
            return cached

    client = EmbeddingClient(model=model, provider=resolved_provider)
    embeddings = client.embed_texts(texts)
    payload = {
        "model": model,
        "provider": resolved_provider,
        "cache_key": key,
        "texts": texts,
        "embeddings": embeddings,
        "dimension": len(embeddings[0]) if embeddings else 0,
        "cache_hit": False,
    }
    save_cached_embeddings(cache_path, payload)
    return payload
