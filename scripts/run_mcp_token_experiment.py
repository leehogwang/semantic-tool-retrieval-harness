from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MCP_CATALOG, RESULTS_DIR
from src.mcp_catalog import MCPToolCatalog, write_mcp_catalog
from src.mcp_token_experiment import run_mcp_token_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["auto", "openai"], default="openai")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--force-catalog", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.force_catalog or not MCP_CATALOG.exists():
        catalog_data = write_mcp_catalog(MCP_CATALOG)
        print(f"Created MCP mock catalog: {MCP_CATALOG} ({len(catalog_data)} tools)")
    catalog = MCPToolCatalog.from_path(MCP_CATALOG)
    token_df, routing_df = run_mcp_token_experiment(
        top_k=args.top_k,
        provider=args.provider,
        catalog=catalog,
    )

    token_path = RESULTS_DIR / "mcp_token_reduction.csv"
    routing_path = RESULTS_DIR / "mcp_routing_examples.csv"
    token_df.to_csv(token_path, index=False)
    routing_df.to_csv(routing_path, index=False)

    router_rows = token_df[token_df["mode"] == "C. ChromaDB MCP Router"]
    card_rows = token_df[token_df["mode"] == "D. Compressed MCP Card"]
    full_tokens = int(token_df[token_df["mode"] == "B. Full MCP Tool Exposure"]["tool_schema_tokens"].iloc[0])
    print(f"Full MCP catalog tools: {len(catalog.tools)}")
    print(f"Full MCP schema tokens: {full_tokens}")
    print(
        "Router avg reduction: "
        f"{router_rows['token_reduction_rate_vs_full_mcp'].mean() * 100:.1f}%"
    )
    print(
        "Compressed card avg reduction: "
        f"{card_rows['token_reduction_rate_vs_full_mcp'].mean() * 100:.1f}%"
    )
    print(f"Saved: {token_path}")
    print(f"Saved: {routing_path}")


if __name__ == "__main__":
    main()
