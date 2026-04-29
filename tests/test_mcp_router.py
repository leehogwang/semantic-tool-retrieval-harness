from __future__ import annotations

from src.mcp_catalog import MCPToolCatalog, build_catalog_from_tool_tasks
from src.mcp_router import route_mcp_tools_from_results


def test_mcp_router_maps_ann_results_to_mcp_tools(sample_tool_tasks_df):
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

    result = route_mcp_tools_from_results(
        "교수님이 보낸 메일에서 시험 범위를 찾아서 정리해줘",
        ann_results,
        catalog,
        top_k=3,
    )

    selected = result["selected_tool_names"]
    assert "email.search" in selected
    assert len(selected) <= 3
    assert "Tool: email.search" in result["full_schema_text"]
    assert "params:" in result["compressed_card_text"]


def test_mcp_router_category_fallback_can_expose_missing_expected_tool(sample_tool_tasks_df):
    catalog = MCPToolCatalog(build_catalog_from_tool_tasks(sample_tool_tasks_df, min_tools=50))
    ann_results = [
        {
            "tool_name": "rapid.unrelated.search",
            "candidate_tools": "[]",
            "tool_description": "A generic web result.",
            "category": "Data",
            "distance": 0.4,
            "similarity": 0.6,
        }
    ]

    result = route_mcp_tools_from_results("내일 우산 챙겨야 하는지 알려줘", ann_results, catalog, top_k=2)

    assert "weather.forecast" in result["selected_tool_names"]
    assert result["selected_tools"][0]["category"] == "weather"
