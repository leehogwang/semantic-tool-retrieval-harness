from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ENRICHED_CACHE, EMBEDDING_MODEL, SIMPLE_CACHE
from src.data_loader import load_processed_dataset
from src.embedder import get_or_create_embeddings
from src.enriched_embedding import build_texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["auto", "openai"], default="openai")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    df = load_processed_dataset()
    for mode, cache_path in [("simple", SIMPLE_CACHE), ("enriched", ENRICHED_CACHE)]:
        texts = build_texts(df, mode)
        payload = get_or_create_embeddings(
            texts,
            cache_path=cache_path,
            model=EMBEDDING_MODEL,
            provider=args.provider,
            force=args.force,
        )
        status = "cache hit" if payload.get("cache_hit") else "created"
        print(
            f"{mode}: {status}, rows={len(payload['embeddings'])}, dim={payload['dimension']}, "
            f"provider={payload['provider']}, cache={cache_path}"
        )


if __name__ == "__main__":
    main()
