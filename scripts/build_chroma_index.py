from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chroma_store import ChromaToolStore
from src.config import ENRICHED_CACHE, SIMPLE_CACHE
from src.data_loader import load_processed_dataset
from src.embedder import load_cached_embeddings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()

    df = load_processed_dataset()
    store = ChromaToolStore()
    for mode, name, cache_path in [
        ("simple", "tool_use_simple", SIMPLE_CACHE),
        ("enriched", "tool_use_enriched", ENRICHED_CACHE),
    ]:
        payload = load_cached_embeddings(cache_path)
        if not payload:
            raise FileNotFoundError(f"Missing embedding cache: {cache_path}. Run scripts/build_embeddings.py first.")
        collection = store.rebuild_collection(
            name=name,
            df=df,
            embeddings=payload["embeddings"],
            mode=mode,
            reset=not args.no_reset,
        )
        print(f"{name}: count={collection.count()}, mode={mode}, cache_provider={payload.get('provider')}")


if __name__ == "__main__":
    main()

