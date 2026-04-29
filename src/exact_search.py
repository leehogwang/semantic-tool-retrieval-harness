from __future__ import annotations

import time

import pandas as pd

from .cosine import cosine_similarity_manual


class ExactCosineSearch:
    def __init__(self, df: pd.DataFrame, embeddings: list[list[float]]) -> None:
        self.df = df.reset_index(drop=True)
        self.embeddings = embeddings

    def search(self, query_embedding: list[float], top_k: int = 5) -> tuple[list[dict], float]:
        start = time.perf_counter()
        scored = []
        for idx, embedding in enumerate(self.embeddings):
            similarity = cosine_similarity_manual(query_embedding, embedding)
            scored.append((idx, similarity))
        scored.sort(key=lambda item: item[1], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000
        results: list[dict] = []
        for rank, (idx, similarity) in enumerate(scored[:top_k], start=1):
            row = self.df.iloc[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "id": str(row["id"]),
                    "similarity": float(similarity),
                    "distance": float(1.0 - similarity),
                    "matched_query": row["query"],
                    "tool_name": row["tool_name"],
                    "candidate_tools": row["candidate_tools"],
                    "category": row["category"],
                }
            )
        return results, elapsed_ms

