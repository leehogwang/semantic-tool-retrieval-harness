from __future__ import annotations

from typing import Any

import pandas as pd

from .mcp_catalog import MCPToolCatalog
from .mcp_router import MCPToolRouter
from .token_counter import count_tokens


DEFAULT_MCP_DEMO_QUERIES: list[dict[str, str]] = [
    {
        "query": "교수님이 보낸 메일에서 시험 범위를 찾아서 정리해줘",
        "expected_tool": "email.search",
    },
    {
        "query": "내일 우산 챙겨야 하는지 알려줘",
        "expected_tool": "weather.forecast",
    },
    {
        "query": "다음 주 월요일 오후 3시에 회의 잡아줘",
        "expected_tool": "calendar.create_event",
    },
    {
        "query": "이 PDF에서 중요한 내용만 요약해줘",
        "expected_tool": "document.read",
    },
    {
        "query": "표 데이터에서 평균과 최댓값을 계산해줘",
        "expected_tool": "data_analysis.run_python",
    },
]


def _prompt_tokens(query: str, schema_text: str) -> int:
    prompt = f"User request:\n{query}\n\nAvailable MCP tools:\n{schema_text}".strip()
    return count_tokens(prompt)


def _selected_tool(selected_names: list[str], expected_tool: str) -> str:
    if expected_tool and expected_tool in selected_names:
        return expected_tool
    return selected_names[0] if selected_names else ""


def _mode_row(
    query: str,
    mode: str,
    number_of_tools_exposed: int,
    prompt_tokens_estimated: int,
    tool_schema_tokens: int,
    selected_tool: str,
    expected_tool: str,
    is_correct: bool,
    full_mcp_tokens: int,
    notes: str,
) -> dict[str, Any]:
    reduction = 1.0 - (tool_schema_tokens / full_mcp_tokens) if full_mcp_tokens else 0.0
    return {
        "query": query,
        "mode": mode,
        "number_of_tools_exposed": number_of_tools_exposed,
        "prompt_tokens_estimated": prompt_tokens_estimated,
        "tool_schema_tokens": tool_schema_tokens,
        "selected_tool": selected_tool,
        "expected_tool": expected_tool,
        "is_correct": bool(is_correct),
        "token_reduction_rate_vs_full_mcp": reduction,
        "notes": notes,
    }


def build_mcp_experiment_rows(
    query: str,
    expected_tool: str,
    catalog: MCPToolCatalog,
    route_result: dict[str, Any],
) -> list[dict[str, Any]]:
    full_catalog_text = catalog.full_catalog_schema_text()
    full_mcp_tokens = count_tokens(full_catalog_text)

    selected_tools = route_result.get("selected_tools", [])
    selected_names = [str(tool["name"]) for tool in selected_tools]
    router_schema_text = str(route_result.get("full_schema_text", ""))
    compressed_card_text = str(route_result.get("compressed_card_text", ""))
    router_tokens = count_tokens(router_schema_text)
    card_tokens = count_tokens(compressed_card_text)
    expected_available = bool(expected_tool and expected_tool in catalog.by_name)
    router_correct = bool(expected_tool and expected_tool in selected_names)

    return [
        _mode_row(
            query=query,
            mode="A. No Tool Prompt",
            number_of_tools_exposed=0,
            prompt_tokens_estimated=count_tokens(query),
            tool_schema_tokens=0,
            selected_tool="",
            expected_tool=expected_tool,
            is_correct=False,
            full_mcp_tokens=full_mcp_tokens,
            notes="MCP tool schema를 제공하지 않는 최소 입력 baseline이다. 토큰은 가장 적지만 tool 선택은 불가능하거나 불안정하다.",
        ),
        _mode_row(
            query=query,
            mode="B. Full MCP Tool Exposure",
            number_of_tools_exposed=len(catalog.tools),
            prompt_tokens_estimated=_prompt_tokens(query, full_catalog_text),
            tool_schema_tokens=full_mcp_tokens,
            selected_tool=expected_tool if expected_available else "",
            expected_tool=expected_tool,
            is_correct=expected_available,
            full_mcp_tokens=full_mcp_tokens,
            notes="전체 MCP catalog의 full schema를 모두 LLM에게 노출하는 naive agent baseline이다.",
        ),
        _mode_row(
            query=query,
            mode="C. ChromaDB MCP Router",
            number_of_tools_exposed=len(selected_tools),
            prompt_tokens_estimated=_prompt_tokens(query, router_schema_text),
            tool_schema_tokens=router_tokens,
            selected_tool=_selected_tool(selected_names, expected_tool),
            expected_tool=expected_tool,
            is_correct=router_correct,
            full_mcp_tokens=full_mcp_tokens,
            notes="ChromaDB ANN tool-use retrieval 결과로 관련 Top-k MCP full schema만 노출한다.",
        ),
        _mode_row(
            query=query,
            mode="D. Compressed MCP Card",
            number_of_tools_exposed=len(selected_tools),
            prompt_tokens_estimated=_prompt_tokens(query, compressed_card_text),
            tool_schema_tokens=card_tokens,
            selected_tool=_selected_tool(selected_names, expected_tool),
            expected_tool=expected_tool,
            is_correct=router_correct,
            full_mcp_tokens=full_mcp_tokens,
            notes="Top-k MCP tool을 name/function/core params 카드로 압축한 최대 감량 가능성 실험이다. 실제 호출 전 full inputSchema 재확인이 필요할 수 있다.",
        ),
    ]


def run_mcp_token_experiment(
    queries: list[dict[str, str]] | None = None,
    top_k: int = 5,
    provider: str = "openai",
    catalog: MCPToolCatalog | None = None,
    router: MCPToolRouter | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalog = catalog or MCPToolCatalog.ensure()
    router = router or MCPToolRouter(catalog=catalog, provider=provider)
    experiment_queries = queries or DEFAULT_MCP_DEMO_QUERIES

    token_rows: list[dict[str, Any]] = []
    routing_rows: list[dict[str, Any]] = []
    for item in experiment_queries:
        query = item["query"]
        expected_tool = item.get("expected_tool", "")
        route_result = router.route(query, top_k=top_k)
        token_rows.extend(build_mcp_experiment_rows(query, expected_tool, catalog, route_result))
        selected_names = route_result.get("selected_tool_names", [])
        full_mcp_tokens = count_tokens(catalog.full_catalog_schema_text())
        router_tokens = count_tokens(str(route_result.get("full_schema_text", "")))
        card_tokens = count_tokens(str(route_result.get("compressed_card_text", "")))
        routing_rows.append(
            {
                "query": query,
                "expected_tool": expected_tool,
                "ann_top_tool": route_result.get("top_ann_tool", ""),
                "selected_tools": "; ".join(selected_names),
                "selected_categories": "; ".join(map(str, route_result.get("selected_categories", []))),
                "query_categories": "; ".join(route_result.get("query_categories", [])),
                "number_of_tools_exposed": len(selected_names),
                "full_mcp_schema_tokens": full_mcp_tokens,
                "router_schema_tokens": router_tokens,
                "compressed_card_tokens": card_tokens,
                "router_reduction_rate": 1.0 - (router_tokens / full_mcp_tokens) if full_mcp_tokens else 0.0,
                "compressed_card_reduction_rate": 1.0 - (card_tokens / full_mcp_tokens) if full_mcp_tokens else 0.0,
                "is_expected_tool_exposed": bool(expected_tool and expected_tool in selected_names),
            }
        )

    return pd.DataFrame(token_rows), pd.DataFrame(routing_rows)
