from __future__ import annotations

import json
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import MCP_CATALOG, PROCESSED_DATASET
from .data_loader import load_processed_dataset
from .retriever import parse_candidate_tools
from .token_counter import count_tokens


SUPPLEMENTAL_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "email.search",
        "description": "Search emails by sender, subject, date, keyword, attachment status, or mailbox label.",
        "category": "email",
    },
    {
        "name": "email.send",
        "description": "Send an email message to one or more recipients with subject, body, and optional attachments.",
        "category": "email",
    },
    {
        "name": "summarizer.summarize",
        "description": "Summarize long text, documents, emails, or extracted passages into concise Korean or English notes.",
        "category": "summarization",
    },
    {
        "name": "information.extract",
        "description": "Extract requested facts, dates, requirements, or key spans from a text source.",
        "category": "summarization",
    },
    {
        "name": "weather.forecast",
        "description": "Get weather forecast information for a location and date, including rain probability and alerts.",
        "category": "weather",
    },
    {
        "name": "weather.current",
        "description": "Get current weather conditions for a city or geographic location.",
        "category": "weather",
    },
    {
        "name": "calendar.create_event",
        "description": "Create a calendar event with title, date, time, attendees, and meeting location.",
        "category": "calendar",
    },
    {
        "name": "calendar.find_availability",
        "description": "Find available meeting times across calendars for a date range and participant list.",
        "category": "calendar",
    },
    {
        "name": "document.read",
        "description": "Read text from a local document, PDF, or uploaded file for downstream extraction or summarization.",
        "category": "document",
    },
    {
        "name": "pdf.extract_text",
        "description": "Extract text, page ranges, tables, and metadata from PDF files.",
        "category": "document",
    },
    {
        "name": "data_analysis.run_python",
        "description": "Run Python analysis on tabular data to calculate statistics, aggregates, charts, or transformations.",
        "category": "data_analysis",
    },
    {
        "name": "web_search.search",
        "description": "Search the web for current information, ranked pages, snippets, and source URLs.",
        "category": "web_search",
    },
    {
        "name": "image.generate",
        "description": "Generate an image from a natural language prompt and style constraints.",
        "category": "image",
    },
    {
        "name": "file.list_dir",
        "description": "List files and folders under a directory with optional filtering and recursion.",
        "category": "dir_file",
    },
    {
        "name": "file.read",
        "description": "Read the contents of a text file or structured data file from a path.",
        "category": "dir_file",
    },
]
CANONICAL_TOOL_PRIORITY = {
    "email.search": 0,
    "email.send": 1,
    "weather.forecast": 0,
    "weather.current": 1,
    "calendar.create_event": 0,
    "calendar.find_availability": 1,
    "document.read": 0,
    "pdf.extract_text": 1,
    "data_analysis.run_python": 0,
    "web_search.search": 0,
    "image.generate": 0,
    "summarizer.summarize": 0,
    "information.extract": 1,
    "file.list_dir": 0,
    "file.read": 1,
}


def infer_category(tool_name: str, fallback: str = "general") -> str:
    text = tool_name.lower()
    if "email" in text or "mail" in text:
        return "email"
    if "weather" in text:
        return "weather"
    if "calendar" in text or "meeting" in text:
        return "calendar"
    if "pdf" in text or "document" in text or "file" in text:
        return "document"
    if "image" in text or "video" in text or "photo" in text:
        return "image"
    if "search" in text or "web" in text or "youtube" in text:
        return "web_search"
    if "finance" in text or "stock" in text or "market" in text:
        return "finance"
    if "map" in text or "location" in text or "travel" in text:
        return "location"
    if "summary" in text or "summar" in text or "extract" in text:
        return "summarization"
    if "data" in text or "python" in text or "table" in text:
        return "data_analysis"
    return str(fallback or "general")


def _schema_property(param_type: str, description: str) -> dict[str, str]:
    return {"type": param_type, "description": description}


def build_input_schema(tool_name: str, category: str) -> dict[str, Any]:
    """Create MCP-like inputSchema fields for prompt-cost experiments.

    The mock schema is intentionally realistic enough to consume context
    tokens, but it is not used to call a real external tool in this project.
    """

    normalized = infer_category(tool_name, category).lower()
    if normalized == "email":
        properties = OrderedDict(
            [
                ("query", _schema_property("string", "Search keyword or natural language query")),
                ("sender", _schema_property("string", "Email sender address or display name")),
                ("date_range", _schema_property("string", "Date range such as yesterday, last week, or 2026-04-01")),
                ("has_attachment", _schema_property("boolean", "Whether matching emails should have attachments")),
                ("mailbox", _schema_property("string", "Mailbox or label such as inbox, sent, or archive")),
            ]
        )
    elif normalized == "weather":
        properties = OrderedDict(
            [
                ("location", _schema_property("string", "City, country, or geographic coordinates")),
                ("date", _schema_property("string", "Forecast date such as tomorrow or 2026-04-30")),
                ("units", _schema_property("string", "Temperature units: metric or imperial")),
                ("include_alerts", _schema_property("boolean", "Whether to include severe weather alerts")),
            ]
        )
    elif normalized == "calendar":
        properties = OrderedDict(
            [
                ("title", _schema_property("string", "Calendar event title")),
                ("start_time", _schema_property("string", "Event start date and time")),
                ("end_time", _schema_property("string", "Event end date and time")),
                ("participants", _schema_property("array", "List of attendee names or email addresses")),
                ("location", _schema_property("string", "Meeting room, address, or video call location")),
            ]
        )
    elif normalized in {"document", "dir_file"}:
        properties = OrderedDict(
            [
                ("file_path", _schema_property("string", "Path or identifier of the document or file")),
                ("query", _schema_property("string", "Information to find or summarize from the file")),
                ("page_range", _schema_property("string", "Optional page range for PDF or document input")),
                ("include_tables", _schema_property("boolean", "Whether tables should be extracted")),
                ("output_format", _schema_property("string", "Desired output format such as bullets, JSON, or markdown")),
            ]
        )
    elif normalized == "data_analysis":
        properties = OrderedDict(
            [
                ("dataset_path", _schema_property("string", "CSV, JSON, spreadsheet, or table file path")),
                ("operation", _schema_property("string", "Analysis operation such as mean, max, groupby, or plot")),
                ("column", _schema_property("string", "Target column name")),
                ("group_by", _schema_property("string", "Optional grouping column")),
                ("output_format", _schema_property("string", "Text, table, chart, or JSON")),
            ]
        )
    elif normalized == "image":
        properties = OrderedDict(
            [
                ("prompt", _schema_property("string", "Image generation, search, or edit prompt")),
                ("image_url", _schema_property("string", "Optional source image URL")),
                ("style", _schema_property("string", "Visual style or rendering constraints")),
                ("width", _schema_property("integer", "Requested image width")),
                ("height", _schema_property("integer", "Requested image height")),
            ]
        )
    elif normalized in {"web_search", "data"}:
        properties = OrderedDict(
            [
                ("query", _schema_property("string", "Search query or topic")),
                ("site", _schema_property("string", "Optional site or domain filter")),
                ("date_range", _schema_property("string", "Freshness or date range constraint")),
                ("language", _schema_property("string", "Preferred result language")),
                ("limit", _schema_property("integer", "Maximum number of results")),
            ]
        )
    elif normalized == "finance":
        properties = OrderedDict(
            [
                ("symbol", _schema_property("string", "Ticker, currency pair, or instrument symbol")),
                ("market", _schema_property("string", "Market, exchange, or region")),
                ("date_range", _schema_property("string", "Historical or forecast date range")),
                ("interval", _schema_property("string", "Time interval such as daily or hourly")),
                ("currency", _schema_property("string", "Output currency")),
            ]
        )
    else:
        properties = OrderedDict(
            [
                ("query", _schema_property("string", "Natural language query or request")),
                ("resource_id", _schema_property("string", "Optional resource identifier")),
                ("filters", _schema_property("object", "Structured filters for narrowing results")),
                ("limit", _schema_property("integer", "Maximum number of returned items")),
            ]
        )

    required = [next(iter(properties))]
    return {"type": "object", "properties": dict(properties), "required": required}


def _clean_description(value: Any, tool_name: str) -> str:
    description = " ".join(str(value or "").split())
    if description:
        return description
    return f"MCP-style mock schema for {tool_name}, generated from RapidTools tool-use metadata."


def build_catalog_from_tool_tasks(df: pd.DataFrame, min_tools: int = 50) -> list[dict[str, Any]]:
    catalog: OrderedDict[str, dict[str, Any]] = OrderedDict()
    descriptions: dict[str, str] = {}
    categories: dict[str, str] = {}

    for _, row in df.iterrows():
        tool_name = str(row.get("tool_name", "")).strip()
        if not tool_name:
            continue
        description = _clean_description(row.get("tool_description", ""), tool_name)
        category = str(row.get("category") or infer_category(tool_name))
        if len(description) > len(descriptions.get(tool_name, "")):
            descriptions[tool_name] = description
        categories.setdefault(tool_name, category)

    for _, row in df.iterrows():
        primary_tool = str(row.get("tool_name", "")).strip()
        fallback_category = categories.get(primary_tool, str(row.get("category") or "general"))
        fallback_description = descriptions.get(primary_tool, "")
        for tool_name in [primary_tool, *parse_candidate_tools(row.get("candidate_tools", "[]"))]:
            tool_name = str(tool_name).strip()
            if not tool_name:
                continue
            category = categories.get(tool_name) or infer_category(tool_name, fallback_category)
            description = descriptions.get(tool_name)
            if not description:
                description = (
                    f"{tool_name} was observed as a candidate tool in a RapidTools tool-use example. "
                    f"Related context: {fallback_description[:220]}"
                ).strip()
            catalog[tool_name] = {
                "name": tool_name,
                "description": _clean_description(description, tool_name),
                "inputSchema": build_input_schema(tool_name, category),
                "category": category,
                "source": "rapidtools_tool_task",
            }

    for tool in SUPPLEMENTAL_MCP_TOOLS:
        name = tool["name"]
        if name not in catalog:
            category = str(tool["category"])
            catalog[name] = {
                "name": name,
                "description": str(tool["description"]),
                "inputSchema": build_input_schema(name, category),
                "category": category,
                "source": "supplemental_mock_mcp",
            }

    while len(catalog) < min_tools:
        index = len(catalog) + 1
        name = f"mock.utility_{index:03d}"
        catalog[name] = {
            "name": name,
            "description": "Generic utility tool added only to satisfy minimum mock MCP catalog size.",
            "inputSchema": build_input_schema(name, "general"),
            "category": "general",
            "source": "minimum_size_fallback",
        }

    return list(catalog.values())


def write_mcp_catalog(
    output_path: Path = MCP_CATALOG,
    dataset_path: Path = PROCESSED_DATASET,
    min_tools: int = 50,
) -> list[dict[str, Any]]:
    df = load_processed_dataset(dataset_path)
    catalog = build_catalog_from_tool_tasks(df, min_tools=min_tools)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    return catalog


def load_mcp_catalog(path: Path = MCP_CATALOG) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"MCP catalog not found: {path}. Run scripts/run_mcp_token_experiment.py first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("MCP catalog must be a JSON list.")
    required = {"name", "description", "inputSchema", "category"}
    for index, item in enumerate(data):
        missing = required - set(item)
        if missing:
            raise ValueError(f"MCP catalog item {index} is missing required keys: {sorted(missing)}")
    return data


def ensure_mcp_catalog(path: Path = MCP_CATALOG, force: bool = False) -> list[dict[str, Any]]:
    if force or not path.exists():
        return write_mcp_catalog(path)
    return load_mcp_catalog(path)


class MCPToolCatalog:
    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self.tools = tools
        self.by_name = {str(tool["name"]): tool for tool in tools}
        self.by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tool in tools:
            self.by_category[str(tool.get("category", "general")).lower()].append(tool)
        for category, category_tools in self.by_category.items():
            self.by_category[category] = sorted(
                category_tools,
                key=lambda tool: (
                    CANONICAL_TOOL_PRIORITY.get(str(tool.get("name", "")), 99),
                    0 if str(tool.get("source")) == "supplemental_mock_mcp" else 1,
                    str(tool.get("name", "")).count("."),
                    str(tool.get("name", "")),
                ),
            )

    @classmethod
    def from_path(cls, path: Path = MCP_CATALOG) -> "MCPToolCatalog":
        return cls(load_mcp_catalog(path))

    @classmethod
    def ensure(cls, path: Path = MCP_CATALOG, force: bool = False) -> "MCPToolCatalog":
        return cls(ensure_mcp_catalog(path, force=force))

    def get(self, tool_name: str) -> dict[str, Any] | None:
        return self.by_name.get(str(tool_name))

    def lookup_many(self, tool_names: Iterable[str], top_k: int | None = None) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for name in tool_names:
            tool = self.get(str(name).strip())
            if not tool or tool["name"] in seen:
                continue
            selected.append(tool)
            seen.add(tool["name"])
            if top_k is not None and len(selected) >= top_k:
                break
        return selected

    def fallback_by_category(
        self,
        categories: Iterable[str],
        already_selected: Iterable[str] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        seen = set(already_selected or [])
        fallback: list[dict[str, Any]] = []
        for category in categories:
            for tool in self.by_category.get(str(category).lower(), []):
                if tool["name"] in seen:
                    continue
                fallback.append(tool)
                seen.add(tool["name"])
                if len(fallback) >= limit:
                    return fallback
        return fallback

    def full_schema_string(self, tool_or_name: dict[str, Any] | str) -> str:
        tool = self.get(tool_or_name) if isinstance(tool_or_name, str) else tool_or_name
        if tool is None:
            raise KeyError(f"Unknown MCP tool: {tool_or_name}")
        return (
            f"Tool: {tool['name']}\n"
            f"Category: {tool.get('category', 'general')}\n"
            f"Description: {tool.get('description', '')}\n"
            "Input Schema:\n"
            f"{json.dumps(tool.get('inputSchema', {}), ensure_ascii=False, indent=2, sort_keys=True)}"
        )

    def compressed_card_string(self, tool_or_name: dict[str, Any] | str) -> str:
        tool = self.get(tool_or_name) if isinstance(tool_or_name, str) else tool_or_name
        if tool is None:
            raise KeyError(f"Unknown MCP tool: {tool_or_name}")
        params = ", ".join((tool.get("inputSchema", {}).get("properties") or {}).keys())
        description = " ".join(str(tool.get("description", "")).split())[:96]
        return f"{tool['name']} | {description} | params: {params}"

    def full_catalog_schema_text(self) -> str:
        return "\n\n---\n\n".join(self.full_schema_string(tool) for tool in self.tools)

    def top_k_schema_text(self, tool_names: Iterable[str], top_k: int = 5) -> str:
        return "\n\n---\n\n".join(self.full_schema_string(tool) for tool in self.lookup_many(tool_names, top_k))

    def top_k_compressed_card_text(self, tool_names: Iterable[str], top_k: int = 5) -> str:
        return "\n".join(self.compressed_card_string(tool) for tool in self.lookup_many(tool_names, top_k))

    def token_count_for_tools(self, tool_names: Iterable[str] | None = None, compressed: bool = False) -> int:
        if tool_names is None:
            text = "\n".join(
                self.compressed_card_string(tool) if compressed else self.full_schema_string(tool)
                for tool in self.tools
            )
            return count_tokens(text)
        names = list(tool_names)
        text = (
            self.top_k_compressed_card_text(names, top_k=len(names))
            if compressed
            else self.top_k_schema_text(names, top_k=len(names))
        )
        return count_tokens(text)
