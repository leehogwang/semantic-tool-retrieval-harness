from __future__ import annotations

from src.mcp_catalog import MCPToolCatalog, build_catalog_from_tool_tasks
from src.mcp_router import route_mcp_tools_from_results
from src.mcp_token_experiment import build_mcp_experiment_rows


def test_mcp_token_experiment_reduction_math(sample_tool_tasks_df):
    catalog = MCPToolCatalog(build_catalog_from_tool_tasks(sample_tool_tasks_df, min_tools=50))
    ann_results = [
        {
            "tool_name": "rapid.email.validator",
            "candidate_tools": '["email.search", "summarizer.summarize"]',
            "tool_description": "Search and validate mail.",
            "category": "email",
            "distance": 0.1,
            "similarity": 0.9,
        }
    ]
    route = route_mcp_tools_from_results("메일에서 시험 범위를 찾아줘", ann_results, catalog, top_k=3)
    rows = build_mcp_experiment_rows("메일에서 시험 범위를 찾아줘", "email.search", catalog, route)
    by_mode = {row["mode"]: row for row in rows}

    full = by_mode["B. Full MCP Tool Exposure"]
    router = by_mode["C. ChromaDB MCP Router"]
    card = by_mode["D. Compressed MCP Card"]

    assert full["tool_schema_tokens"] > router["tool_schema_tokens"]
    assert router["tool_schema_tokens"] > card["tool_schema_tokens"]
    assert router["token_reduction_rate_vs_full_mcp"] > 0
    assert card["token_reduction_rate_vs_full_mcp"] > router["token_reduction_rate_vs_full_mcp"]
    assert router["is_correct"] is True
