from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any

import pandas as pd

from .chroma_store import ChromaToolStore
from .embedder import EmbeddingClient
from .cosine import cosine_similarity_manual


def parse_candidate_tools(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = json.loads(str(value))
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    except json.JSONDecodeError:
        pass
    return [item.strip() for item in str(value).split(";") if item.strip()]


def aggregate_tools(results: list[dict], top_k: int = 5) -> list[dict]:
    scores: dict[str, float] = defaultdict(float)
    descriptions: dict[str, str] = {}
    for item in results:
        similarity = float(item.get("similarity", 1.0 - float(item.get("distance", 1.0))))
        tools = [str(item.get("tool_name", ""))] + parse_candidate_tools(item.get("candidate_tools", "[]"))
        for tool in tools:
            if not tool:
                continue
            scores[tool] = max(scores[tool], similarity)
            descriptions.setdefault(tool, str(item.get("tool_description", "")))
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        {"rank": rank, "tool_name": tool, "score": score, "tool_description": descriptions.get(tool, "")}
        for rank, (tool, score) in enumerate(ranked, start=1)
    ]


class ChromaRetriever:
    def __init__(
        self,
        store: ChromaToolStore,
        collection_name: str,
        embedder: EmbeddingClient,
    ) -> None:
        self.store = store
        self.collection_name = collection_name
        self.embedder = embedder

    def search(self, query: str, top_k: int = 5) -> dict:
        if not query.strip():
            raise ValueError("query must not be empty")
        query_embedding = self.embedder.embed_query(query)
        start = time.perf_counter()
        examples = self.store.query(self.collection_name, query_embedding, top_k=top_k)
        latency_ms = (time.perf_counter() - start) * 1000
        tools = aggregate_tools(examples, top_k=top_k)
        return {
            "query": query,
            "query_embedding": query_embedding,
            "examples": examples,
            "tools": tools,
            "latency_ms": latency_ms,
        }


def recommend_tools_from_results(results: list[dict], top_k: int = 5) -> list[dict]:
    return aggregate_tools(results, top_k=top_k)


def _embed_with_any(embedder: object, text: str) -> list[float]:
    for name in ["embed_query", "embed", "encode"]:
        method = getattr(embedder, name, None)
        if callable(method):
            return list(method(text))
    if callable(embedder):
        return list(embedder(text))
    raise TypeError("embedder must expose embed_query, embed, encode, or be callable")


class SemanticRetriever:
    """Small in-memory retriever used for tests and exact baseline demos."""

    def __init__(self, tools: list[dict], embedder: object | None = None) -> None:
        if embedder is None:
            raise ValueError("SemanticRetriever requires an explicit embedder.")
        self.tools = tools
        self.embedder = embedder
        self._embeddings = [
            _embed_with_any(self.embedder, f"{tool.get('name', tool.get('tool_name', ''))} {tool.get('description', tool.get('tool_description', ''))}")
            for tool in tools
        ]

    def retrieve(self, query: str, top_k: int = 5, k: int | None = None) -> list[dict]:
        top_k = k or top_k
        query_embedding = _embed_with_any(self.embedder, query)
        scored = []
        for idx, embedding in enumerate(self._embeddings):
            scored.append((idx, cosine_similarity_manual(query_embedding, embedding)))
        scored.sort(key=lambda item: item[1], reverse=True)
        output = []
        for rank, (idx, score) in enumerate(scored[:top_k], start=1):
            tool = self.tools[idx]
            name = str(tool.get("name") or tool.get("tool_name") or "")
            description = str(tool.get("description") or tool.get("tool_description") or "")
            output.append(
                {
                    "rank": rank,
                    "name": name,
                    "text": f"{name}: {description}",
                    "description": description,
                    "score": score,
                }
            )
        return output

    search = retrieve
    query = retrieve


Retriever = SemanticRetriever
