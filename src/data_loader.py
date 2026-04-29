from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import PROCESSED_DATASET, RAW_DIR, ensure_directories


REQUIRED_COLUMNS = [
    "id",
    "query",
    "tool_name",
    "candidate_tools",
    "tool_parameters",
    "tool_description",
    "category",
    "source",
]


@dataclass(frozen=True)
class ToolTask:
    id: str
    query: str
    tool_name: str
    candidate_tools: list[str]
    tool_parameters: dict[str, Any]
    tool_description: str
    category: str
    source: str = "sample"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_sample_data(path: Path) -> list[dict[str, Any]]:
    """Load a small JSON sample file used by tests or quick demos."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Sample data file must contain a JSON list.")
    return data


def _json_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _parse_maybe_json(value: Any, default: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            if ";" in value:
                return [item.strip() for item in value.split(";") if item.strip()]
            return value
    return value


def normalize_task_row(row: dict[str, Any]) -> dict[str, str]:
    candidate_tools = _parse_maybe_json(row.get("candidate_tools"), [])
    if isinstance(candidate_tools, str):
        candidate_tools = [candidate_tools]
    tool_parameters = _parse_maybe_json(row.get("tool_parameters"), {})
    if not isinstance(tool_parameters, dict):
        tool_parameters = {"value": tool_parameters}
    tool_name = str(row.get("tool_name", "")).strip()
    category = str(row.get("category") or tool_name.split(".")[0] or "general")
    return {
        "id": str(row.get("id") or row.get("_id") or ""),
        "query": str(row.get("query", "")).strip(),
        "tool_name": tool_name,
        "candidate_tools": _json_string(candidate_tools),
        "tool_parameters": _json_string(tool_parameters),
        "tool_description": str(row.get("tool_description") or row.get("description") or ""),
        "category": category,
        "source": str(row.get("source") or "rapidtools_sample"),
    }


def load_processed_dataset(path: Path = PROCESSED_DATASET) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}. Run scripts/create_sample_dataset.py and scripts/prepare_data.py first."
        )
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def load_tool_tasks(path: Path = PROCESSED_DATASET) -> list[ToolTask]:
    df = load_processed_dataset(path)
    tasks: list[ToolTask] = []
    for _, row in df.iterrows():
        candidate_tools = _parse_maybe_json(row["candidate_tools"], [])
        tool_parameters = _parse_maybe_json(row["tool_parameters"], {})
        tasks.append(
            ToolTask(
                id=str(row["id"]),
                query=str(row["query"]),
                tool_name=str(row["tool_name"]),
                candidate_tools=list(candidate_tools),
                tool_parameters=dict(tool_parameters),
                tool_description=str(row["tool_description"]),
                category=str(row["category"]),
                source=str(row.get("source", "sample")),
            )
        )
    return tasks


def prepare_dataset(
    data_path: Path = RAW_DIR / "data_with_response_sample.jsonl",
    tools_path: Path = RAW_DIR / "tools_description_sample.jsonl",
    output_path: Path = PROCESSED_DATASET,
    min_rows: int = 100,
) -> pd.DataFrame:
    """Build the normalized CSV used by the embedding pipeline."""

    ensure_directories()
    data_rows = read_jsonl(data_path)
    tool_rows = read_jsonl(tools_path)
    descriptions = {
        row.get("name"): " ".join(
            str(part)
            for part in [row.get("package_description", ""), row.get("tool_description", "")]
            if part
        ).strip()
        for row in tool_rows
    }

    normalized: list[dict[str, str]] = []
    seen_queries: set[str] = set()
    for index, raw in enumerate(data_rows, start=1):
        if raw.get("check_response_code", 0) not in [0, "0", None]:
            continue
        tool_name = str(raw.get("tool_name", "")).strip()
        raw["tool_description"] = raw.get("tool_description") or descriptions.get(tool_name, "")
        raw["id"] = raw.get("id") or raw.get("_id") or f"task_{index:04d}"
        row = normalize_task_row(raw)
        if not row["query"] or row["query"] in seen_queries:
            continue
        seen_queries.add(row["query"])
        normalized.append(row)

    if len(normalized) < min_rows:
        raise ValueError(
            f"Only {len(normalized)} rows prepared. Need at least {min_rows}; run create_sample_dataset.py or add RapidTools sample files."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(normalized)
    return pd.DataFrame(normalized)
