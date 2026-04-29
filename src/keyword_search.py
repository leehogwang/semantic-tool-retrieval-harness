from __future__ import annotations

from dataclasses import dataclass
import math
import re
from collections import Counter

import pandas as pd


@dataclass
class KeywordSearchResult:
    rank: int
    score: float
    matched_query: str
    tool_name: str
    category: str


class KeywordSearchEngine:
    def __init__(self, df: pd.DataFrame | list[dict], text_column: str = "query") -> None:
        if isinstance(df, list):
            df = pd.DataFrame(df)
        if text_column not in df.columns and "text" in df.columns:
            text_column = "text"
        if "query" not in df.columns and text_column in df.columns:
            df = df.copy()
            df["query"] = df[text_column]
        if "tool_name" not in df.columns:
            df = df.copy()
            df["tool_name"] = df.get("id", df.get("name", "unknown"))
        if "category" not in df.columns:
            df = df.copy()
            df["category"] = df["tool_name"]
        self.df = df.reset_index(drop=True)
        self.texts = self.df[text_column].astype(str).tolist()
        self.doc_tokens = [_tokens(text) for text in self.texts]
        self.doc_freq = Counter()
        for tokens in self.doc_tokens:
            self.doc_freq.update(set(tokens))
        self.n_docs = max(1, len(self.doc_tokens))

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query.strip():
            raise ValueError("query must not be empty")
        query_tokens = _tokens(query)
        scores = [_tfidf_cosine(query_tokens, doc, self.doc_freq, self.n_docs) for doc in self.doc_tokens]
        order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]
        results: list[dict] = []
        for rank, idx in enumerate(order, start=1):
            row = self.df.iloc[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "score": float(scores[idx]),
                    "text": row["query"],
                    "matched_query": row["query"],
                    "tool_name": row["tool_name"],
                    "name": row["tool_name"],
                    "category": row["category"],
                }
            )
        return results


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9가-힣]+", text.lower())
    chars = []
    padded = f" {text.lower()} "
    for n in range(2, 4):
        chars.extend(padded[i : i + n] for i in range(max(0, len(padded) - n + 1)))
    return words + chars


def _tfidf_vector(tokens: list[str], doc_freq: Counter, n_docs: int) -> dict[str, float]:
    counts = Counter(tokens)
    weights = {}
    for token, count in counts.items():
        idf = math.log((1 + n_docs) / (1 + doc_freq.get(token, 0))) + 1.0
        weights[token] = count * idf
    return weights


def _tfidf_cosine(query_tokens: list[str], doc_tokens: list[str], doc_freq: Counter, n_docs: int) -> float:
    qv = _tfidf_vector(query_tokens, doc_freq, n_docs)
    dv = _tfidf_vector(doc_tokens, doc_freq, n_docs)
    if not qv or not dv:
        return 0.0
    overlap = set(qv) & set(dv)
    dot = sum(qv[token] * dv[token] for token in overlap)
    q_norm = math.sqrt(sum(value * value for value in qv.values()))
    d_norm = math.sqrt(sum(value * value for value in dv.values()))
    return dot / (q_norm * d_norm) if q_norm and d_norm else 0.0


def keyword_search(
    df: pd.DataFrame | list[dict] | None = None,
    query: str = "",
    top_k: int = 5,
    documents: list[dict] | None = None,
    docs: list[dict] | None = None,
    **_: object,
) -> list[dict]:
    corpus = df if df is not None else documents if documents is not None else docs
    if corpus is None:
        raise ValueError("documents or df is required")
    return KeywordSearchEngine(corpus).search(query, top_k=top_k)


KeywordSearch = KeywordSearchEngine
