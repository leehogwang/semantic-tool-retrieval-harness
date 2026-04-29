from __future__ import annotations

import json
from typing import Iterable

import pandas as pd


def count_tokens(text: str) -> int:
    try:
        import tiktoken

        encoder = tiktoken.get_encoding("cl100k_base")
        return len(encoder.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def tool_schema_string(row: pd.Series | dict) -> str:
    return json.dumps(
        {
            "name": str(row["tool_name"]),
            "description": str(row.get("tool_description", "")),
            "parameters": str(row.get("tool_parameters", "{}")),
            "category": str(row.get("category", "")),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def unique_tool_schemas(df: pd.DataFrame, tool_names: Iterable[str] | None = None) -> list[str]:
    selected = df
    if tool_names is not None:
        wanted = set(tool_names)
        selected = df[df["tool_name"].isin(wanted)]
    rows = selected.drop_duplicates("tool_name")
    return [tool_schema_string(row) for _, row in rows.iterrows()]


def calculate_token_reduction(df: pd.DataFrame, selected_tools: list[str]) -> dict:
    all_schemas = "\n".join(unique_tool_schemas(df))
    selected_schemas = "\n".join(unique_tool_schemas(df, selected_tools))
    full_tokens = count_tokens(all_schemas)
    selected_tokens = count_tokens(selected_schemas)
    reduction = 1.0 - (selected_tokens / full_tokens) if full_tokens else 0.0
    return {
        "total_tools": int(df["tool_name"].nunique()),
        "selected_tools": len(set(selected_tools)),
        "full_schema_tokens": full_tokens,
        "selected_schema_tokens": selected_tokens,
        "reduction_rate": reduction,
    }


def calculate_text_reduction(full_text: str, selected_text: str) -> dict:
    """Compare two prompt/schema strings with the same token counter.

    MCP experiments need to compare arbitrary schema prompt blocks, not only
    rows from `tool_tasks.csv`.  The formula is the same as the existing
    tool reduction metric:

        reduction = 1 - selected_schema_tokens / full_schema_tokens
    """

    full_tokens = count_tokens(full_text)
    selected_tokens = count_tokens(selected_text)
    reduction = 1.0 - (selected_tokens / full_tokens) if full_tokens else 0.0
    return {
        "full_schema_tokens": full_tokens,
        "selected_schema_tokens": selected_tokens,
        "reduction_rate": reduction,
    }
