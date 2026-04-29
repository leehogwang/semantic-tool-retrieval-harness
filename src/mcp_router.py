from __future__ import annotations

import time
from typing import Any

from .chroma_store import ChromaToolStore
from .config import MCP_CATALOG
from .embedder import EmbeddingClient
from .mcp_catalog import MCPToolCatalog, infer_category
from .retriever import aggregate_tools, parse_candidate_tools


QUERY_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("email", ("email", "mail", "inbox", "메일", "교수", "받은", "보낸")),
    ("weather", ("weather", "rain", "umbrella", "forecast", "날씨", "비", "우산", "기온")),
    ("calendar", ("calendar", "meeting", "schedule", "회의", "일정", "예약", "월요일", "오후")),
    ("document", ("pdf", "document", "file", "문서", "파일", "자료", "첨부")),
    ("summarization", ("summary", "summarize", "extract", "요약", "정리", "뽑아", "중요한")),
    ("data_analysis", ("table", "csv", "average", "maximum", "mean", "표", "평균", "최댓값", "계산", "데이터")),
    ("web_search", ("web", "search", "internet", "site", "검색", "인터넷", "사이트", "최신")),
    ("image", ("image", "photo", "picture", "이미지", "사진", "그림")),
]


def infer_query_categories(query: str) -> list[str]:
    text = query.lower()
    categories: list[str] = []
    for category, keywords in QUERY_CATEGORY_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            categories.append(category)
    return categories


def extract_tool_names_from_results(results: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for item in results:
        for name in [item.get("tool_name", ""), *parse_candidate_tools(item.get("candidate_tools", "[]"))]:
            name = str(name).strip()
            if name and name not in seen:
                names.append(name)
                seen.add(name)
    return names


def extract_categories_from_results(results: list[dict[str, Any]]) -> list[str]:
    categories: list[str] = []
    seen: set[str] = set()
    for item in results:
        category = str(item.get("category") or infer_category(str(item.get("tool_name", ""))))
        if category and category.lower() not in seen:
            categories.append(category)
            seen.add(category.lower())
    return categories


def _merge_tools(primary: list[dict[str, Any]], fallback: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in [*primary, *fallback]:
        name = str(tool["name"])
        if name in seen:
            continue
        merged.append(tool)
        seen.add(name)
        if len(merged) >= top_k:
            break
    return merged


def route_mcp_tools_from_results(
    user_query: str,
    ann_results: list[dict[str, Any]],
    catalog: MCPToolCatalog,
    top_k: int = 5,
) -> dict[str, Any]:
    candidate_names = extract_tool_names_from_results(ann_results)
    direct_tools = catalog.lookup_many(candidate_names, top_k=top_k)

    # Query/category fallback handles the gap between RapidTools-style names and
    # a real MCP server catalog, whose tool names are often shorter and app-like.
    query_categories = infer_query_categories(user_query)
    result_categories = extract_categories_from_results(ann_results)
    selected_categories = {str(tool.get("category", "")).lower() for tool in direct_tools}
    category_fallback: list[dict[str, Any]] = []
    for category in [*query_categories, *result_categories]:
        if (
            category not in query_categories
            and category.lower() in selected_categories
            and len(direct_tools) >= top_k
        ):
            continue
        category_fallback.extend(
            catalog.fallback_by_category(
                [category],
                already_selected=[tool["name"] for tool in category_fallback],
                limit=max(1, top_k),
            )
        )

    # Fallback tools are placed first only when they cover an explicit query
    # intent category absent from the direct Chroma result names.
    intent_fallback = [
        tool
        for tool in category_fallback
        if str(tool.get("category", "")).lower() in {category.lower() for category in query_categories}
    ]
    selected_tools = _merge_tools(intent_fallback, direct_tools, top_k)
    if len(selected_tools) < top_k:
        selected_tools = _merge_tools(selected_tools, category_fallback, top_k)

    selected_names = [tool["name"] for tool in selected_tools]
    full_schema_text = "\n\n---\n\n".join(catalog.full_schema_string(tool) for tool in selected_tools)
    compressed_card_text = "\n".join(catalog.compressed_card_string(tool) for tool in selected_tools)
    recommended_from_ann = aggregate_tools(ann_results, top_k=top_k)

    return {
        "query": user_query,
        "ann_results": ann_results,
        "ann_recommended_tools": recommended_from_ann,
        "candidate_tool_names": candidate_names,
        "selected_tools": selected_tools,
        "selected_tool_names": selected_names,
        "selected_categories": [tool.get("category", "general") for tool in selected_tools],
        "full_schema_text": full_schema_text,
        "compressed_card_text": compressed_card_text,
        "full_catalog_schema_text": catalog.full_catalog_schema_text(),
        "top_ann_tool": ann_results[0].get("tool_name", "") if ann_results else "",
        "query_categories": query_categories,
        "result_categories": result_categories,
    }


class MCPToolRouter:
    def __init__(
        self,
        catalog: MCPToolCatalog | None = None,
        store: ChromaToolStore | None = None,
        collection_name: str = "tool_use_simple",
        provider: str = "openai",
    ) -> None:
        self.catalog = catalog or MCPToolCatalog.from_path(MCP_CATALOG)
        self.store = store or ChromaToolStore()
        self.collection_name = collection_name
        self.embedder = EmbeddingClient(provider=provider)

    def route(self, user_query: str, top_k: int = 5) -> dict[str, Any]:
        if not user_query.strip():
            raise ValueError("user_query must not be empty")
        query_embedding = self.embedder.embed_query(user_query)
        start = time.perf_counter()
        ann_results = self.store.query(self.collection_name, query_embedding, top_k=max(top_k, 5))
        latency_ms = (time.perf_counter() - start) * 1000
        route = route_mcp_tools_from_results(user_query, ann_results, self.catalog, top_k=top_k)
        route["router_latency_ms"] = latency_ms
        return route
