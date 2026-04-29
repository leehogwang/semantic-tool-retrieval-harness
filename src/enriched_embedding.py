from __future__ import annotations

import json
from typing import Any

import pandas as pd


def parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value is None:
        return []
    text = str(value)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except json.JSONDecodeError:
        pass
    return [item.strip() for item in text.split(";") if item.strip()]


def build_simple_text(row: dict[str, Any] | pd.Series) -> str:
    return str(row["query"]).strip()


def build_enriched_text(row: dict[str, Any] | pd.Series) -> str:
    candidate_tools = ", ".join(parse_json_list(row.get("candidate_tools", [])))
    return "\n".join(
        [
            f"User query: {str(row.get('query', '')).strip()}",
            f"Tool name: {str(row.get('tool_name', '')).strip()}",
            f"Candidate tools: {candidate_tools}",
            f"Tool description: {str(row.get('tool_description', '')).strip()}",
            f"Category: {str(row.get('category', '')).strip()}",
        ]
    )


def build_texts(df: pd.DataFrame, mode: str = "simple") -> list[str]:
    mode = mode.lower()
    if mode == "simple":
        return [build_simple_text(row) for _, row in df.iterrows()]
    if mode == "enriched":
        return [build_enriched_text(row) for _, row in df.iterrows()]
    raise ValueError("mode must be 'simple' or 'enriched'")


def reduce_text(tool: dict[str, Any] | None = None, item: dict[str, Any] | None = None, text: str = "") -> str:
    """Create a compact embedding string for a tool description.

    This helper is intentionally simple and deterministic. It keeps the tool
    name, short description, and parameter names while dropping verbose
    parameter explanations.
    """

    source = tool or item or {}
    if source:
        name = str(source.get("name") or source.get("tool_name") or "")
        description = str(source.get("description") or source.get("tool_description") or "")
        params = source.get("parameters") or source.get("tool_parameters") or {}
        if isinstance(params, dict):
            param_text = " ".join(params.keys())
        else:
            param_text = str(params)
        return " ".join(part for part in [name, description, param_text] if part).strip()
    return " ".join(str(text).split())


build_reduced_text = reduce_text
