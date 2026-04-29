from __future__ import annotations

from src.mcp_catalog import MCPToolCatalog, build_catalog_from_tool_tasks


def test_mcp_catalog_builds_full_schema_and_compressed_card(sample_tool_tasks_df):
    catalog = MCPToolCatalog(build_catalog_from_tool_tasks(sample_tool_tasks_df, min_tools=50))

    assert len(catalog.tools) >= 50
    assert catalog.get("email.search") is not None

    full_schema = catalog.full_schema_string("email.search")
    compressed_card = catalog.compressed_card_string("email.search")

    assert "Tool: email.search" in full_schema
    assert "Input Schema:" in full_schema
    assert "query" in full_schema
    assert "email.search |" in compressed_card
    assert "params:" in compressed_card
    assert len(compressed_card) < len(full_schema)


def test_mcp_catalog_returns_top_k_schema_text(sample_tool_tasks_df):
    catalog = MCPToolCatalog(build_catalog_from_tool_tasks(sample_tool_tasks_df, min_tools=50))

    schema_text = catalog.top_k_schema_text(["email.search", "weather.forecast", "missing.tool"], top_k=2)
    card_text = catalog.top_k_compressed_card_text(["email.search", "weather.forecast"], top_k=2)

    assert schema_text.count("Tool:") == 2
    assert "email.search" in schema_text
    assert "weather.forecast" in schema_text
    assert "params:" in card_text
