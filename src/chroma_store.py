from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CHROMA_DIR
from .enriched_embedding import build_enriched_text, build_simple_text


def _metadata_value(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def row_metadata(row: pd.Series | dict) -> dict[str, str | int | float | bool]:
    return {
        "tool_name": _metadata_value(row.get("tool_name", "")),
        "candidate_tools": _metadata_value(row.get("candidate_tools", "[]")),
        "tool_parameters": _metadata_value(row.get("tool_parameters", "{}")),
        "tool_description": _metadata_value(row.get("tool_description", "")),
        "category": _metadata_value(row.get("category", "")),
        "source": _metadata_value(row.get("source", "sample")),
    }


class ChromaToolStore:
    def __init__(self, persist_dir: Path = CHROMA_DIR) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed. Run: pip install -r requirements.txt") from exc
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    def get_or_create_collection(self, name: str, reset: bool = False):
        if reset:
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        try:
            return self.client.get_collection(name)
        except Exception:
            pass
        try:
            return self.client.create_collection(
                name=name,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except TypeError:
            return self.client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
        except Exception:
            return self.client.create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def rebuild_collection(
        self,
        name: str,
        df: pd.DataFrame,
        embeddings: list[list[float]],
        mode: str = "simple",
        reset: bool = True,
    ):
        collection = self.get_or_create_collection(name, reset=reset)
        ids = df["id"].astype(str).tolist()
        documents = [
            build_simple_text(row) if mode == "simple" else build_enriched_text(row)
            for _, row in df.iterrows()
        ]
        metadatas = [row_metadata(row) for _, row in df.iterrows()]
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
        return collection

    def count(self, name: str) -> int:
        return int(self.client.get_collection(name).count())

    def query(self, name: str, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        collection = self.client.get_collection(name)
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        results: list[dict] = []
        for i, doc_id in enumerate(raw.get("ids", [[]])[0]):
            distance = float(raw.get("distances", [[]])[0][i])
            metadata = raw.get("metadatas", [[]])[0][i] or {}
            results.append(
                {
                    "rank": i + 1,
                    "id": doc_id,
                    "distance": distance,
                    "similarity": 1.0 - distance,
                    "matched_query": raw.get("documents", [[]])[0][i],
                    **metadata,
                }
            )
        return results


def reset_chroma_dir(path: Path = CHROMA_DIR) -> None:
    if path.exists():
        shutil.rmtree(path)

