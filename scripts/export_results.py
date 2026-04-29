from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chroma_store import ChromaToolStore
from src.config import ENRICHED_CACHE, RESULTS_DIR, SIMPLE_CACHE
from src.cosine import write_validation_report
from src.data_loader import load_processed_dataset
from src.embedder import EmbeddingClient, load_cached_embeddings
from src.exact_search import ExactCosineSearch
from src.keyword_search import KeywordSearchEngine
from src.planner import generate_plan
from src.retriever import aggregate_tools
from src.token_counter import calculate_token_reduction
from src.visualization import create_tsne_plot


DEMO_QUERIES = [
    "Create a temporary inbox address for testing signups.",
    "Find online clips about vlogging advice with captions.",
    "Change this orange RGB value into another color format.",
    "Find a site result for non-PDF NDA documents updated recently.",
    "Find creators with a similar sound for a collaboration.",
]


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["auto", "openai"], default="openai")
    parser.add_argument("--tsne", action="store_true")
    args = parser.parse_args()

    ensure_results_dir()
    df = load_processed_dataset()
    simple_payload = load_cached_embeddings(SIMPLE_CACHE)
    enriched_payload = load_cached_embeddings(ENRICHED_CACHE)
    if not simple_payload or not enriched_payload:
        raise FileNotFoundError("Embedding caches are missing. Run scripts/build_embeddings.py first.")

    pd.DataFrame({"query": DEMO_QUERIES}).to_csv(RESULTS_DIR / "demo_queries.csv", index=False)
    write_validation_report(np.asarray(simple_payload["embeddings"][:8]), RESULTS_DIR / "cosine_validation.txt")

    embedder = EmbeddingClient(provider=args.provider)
    store = ChromaToolStore()
    exact = ExactCosineSearch(df, simple_payload["embeddings"])
    keyword = KeywordSearchEngine(df)

    ann_rows: list[dict] = []
    exact_rows: list[dict] = []
    comparison_rows: list[dict] = []
    search_rows: list[dict] = []
    enriched_rows: list[dict] = []
    token_rows: list[dict] = []

    for query in DEMO_QUERIES:
        q_emb = embedder.embed_query(query)
        start = time.perf_counter()
        ann_results = store.query("tool_use_simple", q_emb, top_k=5)
        ann_latency = (time.perf_counter() - start) * 1000
        tools = aggregate_tools(ann_results, top_k=5)

        exact_results, exact_latency = exact.search(q_emb, top_k=5)
        keyword_results = keyword.search(query, top_k=5)
        enriched_q_emb = embedder.embed_query(query)
        enriched_results = store.query("tool_use_enriched", enriched_q_emb, top_k=5)

        token_info = calculate_token_reduction(df, [tool["tool_name"] for tool in tools])
        token_info["query"] = query
        token_rows.append(token_info)

        for item in ann_results:
            ann_rows.append({"query": query, "ann_latency_ms": ann_latency, **item})
        for item in exact_results:
            exact_rows.append({"query": query, "exact_latency_ms": exact_latency, **item})
        for item in keyword_results:
            search_rows.append(
                {
                    "query": query,
                    "engine": "keyword",
                    "rank": item["rank"],
                    "tool_name": item["tool_name"],
                    "score": item["score"],
                    "matched_query": item["matched_query"],
                }
            )
        for item in ann_results:
            search_rows.append(
                {
                    "query": query,
                    "engine": "chroma_ann",
                    "rank": item["rank"],
                    "tool_name": item["tool_name"],
                    "score": item["similarity"],
                    "matched_query": item["matched_query"],
                }
            )
        for item in enriched_results:
            enriched_rows.append(
                {
                    "query": query,
                    "mode": "enriched",
                    "rank": item["rank"],
                    "tool_name": item["tool_name"],
                    "distance": item["distance"],
                    "similarity": item["similarity"],
                    "matched_query": item["matched_query"],
                }
            )
        for item in ann_results:
            enriched_rows.append(
                {
                    "query": query,
                    "mode": "simple",
                    "rank": item["rank"],
                    "tool_name": item["tool_name"],
                    "distance": item["distance"],
                    "similarity": item["similarity"],
                    "matched_query": item["matched_query"],
                }
            )

        comparison_rows.append(
            {
                "query": query,
                "ann_top_tool": ann_results[0]["tool_name"],
                "exact_top_tool": exact_results[0]["tool_name"],
                "keyword_top_tool": keyword_results[0]["tool_name"],
                "ann_distance": ann_results[0]["distance"],
                "exact_similarity": exact_results[0]["similarity"],
                "ann_latency_ms": ann_latency,
                "exact_latency_ms": exact_latency,
                "match": ann_results[0]["tool_name"] == exact_results[0]["tool_name"],
                "analysis_note": "소규모 샘플에서는 ANN과 exact 결과가 대체로 유사하며, keyword는 표현 차이에 취약할 수 있다.",
            }
        )

    pd.DataFrame(ann_rows).to_csv(RESULTS_DIR / "chroma_ann_results.csv", index=False)
    pd.DataFrame(exact_rows).to_csv(RESULTS_DIR / "exact_cosine_results.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(RESULTS_DIR / "ann_vs_exact_comparison.csv", index=False)
    pd.DataFrame(search_rows).to_csv(RESULTS_DIR / "search_comparison.csv", index=False)
    pd.DataFrame(enriched_rows).to_csv(RESULTS_DIR / "enriched_embedding_comparison.csv", index=False)
    pd.DataFrame(token_rows).to_csv(RESULTS_DIR / "token_reduction_examples.csv", index=False)

    plan_text = generate_plan(DEMO_QUERIES[1], aggregate_tools(store.query("tool_use_simple", embedder.embed_query(DEMO_QUERIES[1]), 5), 5))
    (RESULTS_DIR / "planner_example.txt").write_text(plan_text, encoding="utf-8")

    if args.tsne:
        create_tsne_plot(df, simple_payload["embeddings"], RESULTS_DIR / "tsne_plot.png")

    print(f"Exported result files to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
