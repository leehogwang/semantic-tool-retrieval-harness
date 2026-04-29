from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import hf_hub_download, hf_hub_url


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATASET_ID = "WillQvQ/RapidTools"

TARGET_DOMAINS: dict[str, tuple[str, ...]] = {
    "email": (
        r"\bemail\b",
        r"\bmail\b",
        r"\bsmtp\b",
        r"\binbox\b",
        r"\bnotification\b",
    ),
    "image": (
        r"\bimage\b",
        r"\bimages\b",
        r"\bphoto\b",
        r"\bpicture\b",
        r"\bscreenshot\b",
        r"\bthumbnail\b",
        r"\bocr\b",
        r"\bqr code\b",
        r"\bcolor\b",
    ),
    "dir_file": (
        r"\bdirectory\b",
        r"\bfolder\b",
        r"\bfile\b",
        r"\bfiles\b",
        r"\bdocument\b",
        r"\bpdf\b",
        r"\bstorage\b",
        r"\bupload\b",
        r"\bdownload\b",
        r"\bconverter\b",
    ),
    "web_search": (
        r"\bweb[_ -]?search\b",
        r"\bsearch engine\b",
        r"\bgoogle\b",
        r"\bserp\b",
        r"\binternet search\b",
        r"\bwebsite\b",
        r"\bwebpage\b",
        r"\burl\b",
        r"\bsearch\b",
    ),
}

TARGET_DOMAIN_REGEX = {
    name: re.compile("|".join(patterns), re.IGNORECASE)
    for name, patterns in TARGET_DOMAINS.items()
}


def decode_line(line: str | bytes) -> str:
    if isinstance(line, bytes):
        return line.decode("utf-8")
    return line


def category_of(tool_name: str) -> str:
    return tool_name.split(".", 1)[0] if "." in tool_name else "general"


def normalize_source_row(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["id"] = row.get("id") or row.get("_id")
    row["source"] = "WillQvQ/RapidTools"
    return row


def parse_unified_toolhub_row(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    roles = {item.get("role"): item.get("content") for item in items}
    raw_id = str(roles.get("id", "")).replace("RapidTools_", "")
    query = str(roles.get("user", "")).strip()
    tool_calls = roles.get("tool_call") or []
    candidate_tools = roles.get("candidate_tools") or []
    if not query or not tool_calls:
        return None

    selected_call = tool_calls[0]
    tool_name = str(selected_call.get("name", "")).strip()
    if not tool_name:
        return None

    selected_description = ""
    candidate_names: list[str] = []
    for tool in candidate_tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name", "")).strip()
        if name:
            candidate_names.append(name)
        if name == tool_name:
            selected_description = str(tool.get("description", "")).strip()

    return {
        "_id": raw_id,
        "id": raw_id,
        "query": query,
        "check_response_code": 0,
        "candidate_tools": candidate_names,
        "tool_name": tool_name,
        "tool_parameters": selected_call.get("parameters", {}),
        "tool_description": selected_description,
        "source": "WillQvQ/RapidTools",
    }


def load_tool_description_map(path: Path) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    if not path.exists():
        return descriptions
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = str(row.get("name", "")).strip()
            if not name:
                continue
            descriptions[name] = " ".join(
                str(part)
                for part in [row.get("package_description", ""), row.get("tool_description", "")]
                if part
            ).strip()
    return descriptions


def classify_target_domain(row: dict[str, Any], descriptions: dict[str, str]) -> str | None:
    tool_name = str(row.get("tool_name", ""))
    query = str(row.get("query", ""))
    description = descriptions.get(tool_name, "")
    candidates = json.dumps(row.get("candidate_tools", []), ensure_ascii=False)
    primary_text = " ".join([query, tool_name, candidates])
    tool_text = " ".join([tool_name, description, str(row.get("tool_description", ""))])
    full_text = " ".join([primary_text, tool_text])

    # Email-related descriptions often contain only a support contact address.
    # Give priority to tool/query/candidate names so hotel or finance APIs with
    # "contact us by email" text are not pulled into the email slice.
    if (
        tool_name.lower().startswith("email.")
        or re.search(r"\b(email|mail|smtp|inbox|notification|tmail)\b", tool_name, re.IGNORECASE)
        or re.search(
            r"\bsend email\b|\bemail notification\b|\bemail verification\b|\bvalidate email\b|\btemporary email\b",
            tool_text,
            re.IGNORECASE,
        )
    ):
        return "email"

    if TARGET_DOMAIN_REGEX["image"].search(full_text):
        return "image"

    dir_tool_match = re.search(
        r"\b(file|files|folder|directory|document|pdf|storage|upload|download|converter|capture)\b|listfiles|web_capture",
        tool_name,
        re.IGNORECASE,
    )
    dir_query_match = re.search(
        r"\bfiletype\b|\bpdf\b|\bdocument\b|\bfolder\b|\bdirectory\b|\bupload\b|\bdownload\b",
        query,
        re.IGNORECASE,
    )
    if dir_tool_match or dir_query_match:
        return "dir_file"

    if TARGET_DOMAIN_REGEX["web_search"].search(full_text):
        return "web_search"
    return None


def stream_rapidtools_rows(
    target_rows: int,
    scan_limit: int,
    max_per_category: int,
    max_per_tool: int,
    descriptions: dict[str, str],
    target_per_domain: int,
) -> list[dict[str, Any]]:
    """Stream a target-aware subset from the official RapidTools JSONL file.

    `data_for_UnifiedToolHub.jsonl` is still official RapidTools data, but is
    much smaller than the 7.7GB response file and includes enough email/search/
    image/file examples for the assignment demo.
    """

    url = hf_hub_url(DATASET_ID, "data_for_UnifiedToolHub.jsonl", repo_type="dataset")
    target_buckets: dict[str, list[dict[str, Any]]] = {domain: [] for domain in TARGET_DOMAINS}
    background: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    seen_queries: set[str] = set()

    def can_take(row: dict[str, Any]) -> bool:
        query = str(row.get("query", "")).strip()
        tool_name = str(row.get("tool_name", "")).strip()
        if not query or not tool_name or query in seen_queries:
            return False
        if tool_counts[tool_name] >= max_per_tool:
            return False
        return True

    def take(row: dict[str, Any], domain: str | None) -> None:
        query = str(row.get("query", "")).strip()
        tool_name = str(row.get("tool_name", "")).strip()
        category = category_of(tool_name)
        normalized = normalize_source_row(row)
        if domain:
            target_buckets[domain].append(normalized)
            domain_counts[domain] += 1
        else:
            background.append(normalized)
        seen_queries.add(query)
        category_counts[category] += 1
        tool_counts[tool_name] += 1

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        for line_index, line in enumerate(response.iter_lines(decode_unicode=False), start=1):
            if line_index > scan_limit:
                break
            if not line:
                continue
            row = parse_unified_toolhub_row(json.loads(decode_line(line)))
            if not row:
                continue
            if not can_take(row):
                continue

            target_domain = classify_target_domain(row, descriptions)
            if target_domain and len(target_buckets[target_domain]) < target_per_domain:
                take(row, target_domain)
            elif category_counts[category_of(row["tool_name"])] < max_per_category:
                take(row, None)
            else:
                continue

            target_total = sum(len(rows) for rows in target_buckets.values())
            if (
                all(len(rows) >= target_per_domain for rows in target_buckets.values())
                and target_total + len(background) >= target_rows
            ):
                break

    selected: list[dict[str, Any]] = []
    for domain in TARGET_DOMAINS:
        selected.extend(target_buckets[domain][:target_per_domain])
    for row in background:
        if len(selected) >= target_rows:
            break
        selected.append(row)

    if len(selected) < target_rows:
        raise RuntimeError(
            f"Only collected {len(selected)} RapidTools rows. Increase --scan-limit or caps."
        )
    return selected[:target_rows]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_tools_description(output_path: Path) -> None:
    cached = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename="tools_description.jsonl",
    )
    output_path.write_text(Path(cached).read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an assignment-sized subset from the official RapidTools dataset."
    )
    parser.add_argument("--target-rows", type=int, default=120)
    parser.add_argument("--scan-limit", type=int, default=20000)
    parser.add_argument("--max-per-category", type=int, default=10)
    parser.add_argument("--max-per-tool", type=int, default=3)
    parser.add_argument(
        "--target-per-domain",
        type=int,
        default=20,
        help="Preferred minimum rows for each target domain: email, web_search, image, dir_file.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tools_path = RAW_DIR / "tools_description_sample.jsonl"
    download_tools_description(tools_path)
    descriptions = load_tool_description_map(tools_path)
    rows = stream_rapidtools_rows(
        target_rows=args.target_rows,
        scan_limit=args.scan_limit,
        max_per_category=args.max_per_category,
        max_per_tool=args.max_per_tool,
        descriptions=descriptions,
        target_per_domain=args.target_per_domain,
    )

    data_path = RAW_DIR / "data_with_response_sample.jsonl"
    write_jsonl(data_path, rows)

    category_counts = Counter(category_of(row["tool_name"]) for row in rows)
    tool_counts = Counter(row["tool_name"] for row in rows)
    domain_counts = Counter(
        domain
        for row in rows
        if (domain := classify_target_domain(row, descriptions))
    )
    print(f"Wrote {len(rows)} official RapidTools rows to {data_path}")
    print(f"Wrote official RapidTools tool descriptions to {tools_path}")
    print(f"Categories: {len(category_counts)}, unique tools: {len(tool_counts)}")
    print("Target domains:", dict(domain_counts))
    print("Top categories:", dict(category_counts.most_common(10)))


if __name__ == "__main__":
    main()
