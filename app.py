from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.chroma_store import ChromaToolStore
from src.config import ENRICHED_CACHE, MCP_CATALOG, PROCESSED_DATASET, SIMPLE_CACHE
from src.cosine import write_validation_report
from src.data_loader import load_processed_dataset
from src.embedder import EmbeddingClient, load_cached_embeddings
from src.exact_search import ExactCosineSearch
from src.keyword_search import KeywordSearchEngine
from src.mcp_catalog import MCPToolCatalog, ensure_mcp_catalog
from src.mcp_router import route_mcp_tools_from_results
from src.mcp_token_experiment import DEFAULT_MCP_DEMO_QUERIES, build_mcp_experiment_rows
from src.planner import generate_plan
from src.retriever import aggregate_tools
from src.token_counter import calculate_token_reduction


st.set_page_config(page_title="Semantic Tool Retrieval Harness", layout="wide")


SAMPLE_QUERIES = [
    "Create a temporary inbox address for testing signups.",
    "Find online clips about vlogging advice with captions.",
    "Change this orange RGB value into another color format.",
    "Find a site result for non-PDF NDA documents updated recently.",
    "Find creators with a similar sound for a collaboration.",
    "교수님이 보낸 메일에서 시험 범위를 찾아서 정리해줘",
    "내일 우산 챙겨야 하는지 알려줘",
    "다음 주 월요일 오후 3시에 회의 잡아줘",
    "이 PDF에서 중요한 내용만 요약해줘",
    "표 데이터에서 평균과 최댓값을 계산해줘",
]
EXPECTED_TOOL_BY_QUERY = {item["query"]: item["expected_tool"] for item in DEFAULT_MCP_DEMO_QUERIES}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return load_processed_dataset(PROCESSED_DATASET)


@st.cache_resource(show_spinner=False)
def load_store() -> ChromaToolStore:
    return ChromaToolStore()


@st.cache_resource(show_spinner=False)
def load_mcp_catalog_resource() -> MCPToolCatalog:
    ensure_mcp_catalog(MCP_CATALOG)
    return MCPToolCatalog.from_path(MCP_CATALOG)


def require_pipeline_files() -> bool:
    missing = [path for path in [PROCESSED_DATASET, SIMPLE_CACHE, ENRICHED_CACHE] if not path.exists()]
    if missing:
        st.error("필수 파일이 아직 없습니다. 아래 명령을 먼저 실행하세요.")
        st.code(
            "python scripts/create_sample_dataset.py\n"
            "python scripts/prepare_data.py\n"
            "python scripts/build_embeddings.py\n"
            "python scripts/build_chroma_index.py",
            language="bash",
        )
        st.write("누락 파일:", [str(path) for path in missing])
        return False
    return True


st.title("임베딩 기반 시맨틱 Tool 검색 및 추천 시스템")
st.caption("ChromaDB ANN 검색을 활용한 저사양 AI 에이전트용 토큰 효율적 Tool Retrieval Layer")

st.write(
    "사용자 요청을 임베딩하고 ChromaDB에 저장된 tool-use 사례와 비교해 관련 tool 후보만 선별합니다. "
    "LLM은 전체 tool schema가 아니라 Top-k 후보만 보고 실행 계획을 작성합니다."
)

if not require_pipeline_files():
    st.stop()

df = load_data()
simple_payload = load_cached_embeddings(SIMPLE_CACHE)
enriched_payload = load_cached_embeddings(ENRICHED_CACHE)
store = load_store()

with st.sidebar:
    st.header("검색 설정")
    selected_sample = st.selectbox("샘플 query", SAMPLE_QUERIES, index=1)
    query = st.text_area("사용자 query", value=selected_sample, height=90)
    top_k = st.slider("Top-k", 1, 10, 5)
    embedding_mode = st.radio("Embedding mode", ["simple", "enriched"], horizontal=True)
    engines = st.multiselect(
        "비교할 검색 엔진",
        ["ChromaDB ANN Search", "Manual Exact Cosine Search", "Keyword Search"],
        default=["ChromaDB ANN Search", "Manual Exact Cosine Search", "Keyword Search"],
    )
    run_planner = st.checkbox("gpt-4.1-mini 실행 계획 생성", value=True)
    mcp_expected_tool = st.text_input(
        "MCP expected tool(optional)",
        value=EXPECTED_TOOL_BY_QUERY.get(selected_sample, ""),
    )

collection_name = "tool_use_simple" if embedding_mode == "simple" else "tool_use_enriched"
payload = simple_payload if embedding_mode == "simple" else enriched_payload
provider = payload.get("provider", "auto") if payload else "auto"
embeddings = payload["embeddings"] if payload else []

metric_cols = st.columns(4)
metric_cols[0].metric("Dataset rows", len(df))
metric_cols[1].metric("Unique tools", df["tool_name"].nunique())
try:
    metric_cols[2].metric("Chroma count", store.count(collection_name))
except Exception as exc:
    metric_cols[2].metric("Chroma count", "error")
    st.warning(f"ChromaDB collection을 읽지 못했습니다: {exc}")
metric_cols[3].metric("Embedding provider", provider)

if st.button("검색 실행", type="primary"):
    if not query.strip():
        st.error("query를 입력하세요.")
        st.stop()

    embedder = EmbeddingClient(provider=provider)
    query_embedding = embedder.embed_query(query)

    ann_results: list[dict] = []
    exact_results: list[dict] = []
    keyword_results: list[dict] = []
    recommended_tools: list[dict] = []

    if "ChromaDB ANN Search" in engines:
        start = time.perf_counter()
        ann_results = store.query(collection_name, query_embedding, top_k=top_k)
        ann_latency = (time.perf_counter() - start) * 1000
        recommended_tools = aggregate_tools(ann_results, top_k=top_k)
        st.subheader("ChromaDB ANN 기반 유사 tool-use 사례")
        st.caption(f"collection={collection_name}, latency={ann_latency:.2f}ms")
        st.dataframe(pd.DataFrame(ann_results), use_container_width=True)

        st.subheader("추천 tool Top-k")
        st.dataframe(pd.DataFrame(recommended_tools), use_container_width=True)

    if "Manual Exact Cosine Search" in engines:
        exact = ExactCosineSearch(df, embeddings)
        exact_results, exact_latency = exact.search(query_embedding, top_k=top_k)
        st.subheader("Manual Exact Cosine Search")
        st.caption(f"모든 캐시 임베딩과 직접 코사인 유사도 계산, latency={exact_latency:.2f}ms")
        st.dataframe(pd.DataFrame(exact_results), use_container_width=True)

    if "Keyword Search" in engines:
        keyword = KeywordSearchEngine(df)
        start = time.perf_counter()
        keyword_results = keyword.search(query, top_k=top_k)
        keyword_latency = (time.perf_counter() - start) * 1000
        st.subheader("Keyword Search")
        st.caption(f"TF-IDF 유사 방식의 키워드 baseline, latency={keyword_latency:.2f}ms")
        st.dataframe(pd.DataFrame(keyword_results), use_container_width=True)

    if ann_results and exact_results:
        st.subheader("ANN vs Exact 비교")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ann_top_tool": ann_results[0]["tool_name"],
                        "exact_top_tool": exact_results[0]["tool_name"],
                        "ann_distance": ann_results[0]["distance"],
                        "exact_similarity": exact_results[0]["similarity"],
                        "top1_match": ann_results[0]["tool_name"] == exact_results[0]["tool_name"],
                    }
                ]
            ),
            use_container_width=True,
        )

    if ann_results and keyword_results:
        st.subheader("키워드 검색 vs 시맨틱 검색 비교")
        comparison = pd.DataFrame(
            [
                {
                    "engine": "ChromaDB ANN",
                    "top_tool": ann_results[0]["tool_name"],
                    "score_or_distance": ann_results[0]["distance"],
                    "matched_query": ann_results[0]["matched_query"],
                },
                {
                    "engine": "Keyword",
                    "top_tool": keyword_results[0]["tool_name"],
                    "score_or_distance": keyword_results[0]["score"],
                    "matched_query": keyword_results[0]["matched_query"],
                },
            ]
        )
        st.dataframe(comparison, use_container_width=True)

    if recommended_tools:
        selected_tools = [tool["tool_name"] for tool in recommended_tools]
        token_info = calculate_token_reduction(df, selected_tools)
        st.subheader("토큰 절감률")
        c1, c2, c3 = st.columns(3)
        c1.metric("전체 schema tokens", token_info["full_schema_tokens"])
        c2.metric("Top-k schema tokens", token_info["selected_schema_tokens"])
        c3.metric("Reduction", f"{token_info['reduction_rate'] * 100:.1f}%")

        if run_planner:
            st.subheader("gpt-4.1-mini 실행 계획")
            st.write(generate_plan(query, recommended_tools))

    if ann_results:
        st.subheader("MCP Token Reduction Experiment")
        st.caption(
            "mock MCP tool catalog의 전체 full schema 노출 방식과 ChromaDB ANN 기반 Top-k schema routing, "
            "그리고 compressed card 모드를 비교합니다."
        )
        mcp_catalog = load_mcp_catalog_resource()
        mcp_route = route_mcp_tools_from_results(query, ann_results, mcp_catalog, top_k=top_k)
        expected_tool = mcp_expected_tool or EXPECTED_TOOL_BY_QUERY.get(query, "")
        mcp_rows = build_mcp_experiment_rows(query, expected_tool, mcp_catalog, mcp_route)
        mcp_df = pd.DataFrame(mcp_rows)
        by_mode = {row["mode"]: row for row in mcp_rows}
        full_row = by_mode["B. Full MCP Tool Exposure"]
        router_row = by_mode["C. ChromaDB MCP Router"]
        card_row = by_mode["D. Compressed MCP Card"]

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Full MCP Tool Exposure",
            f"{full_row['number_of_tools_exposed']} tools",
            f"{full_row['tool_schema_tokens']} schema tokens",
        )
        m2.metric(
            "ChromaDB MCP Router",
            f"{router_row['number_of_tools_exposed']} tools",
            f"-{router_row['token_reduction_rate_vs_full_mcp'] * 100:.1f}% tokens",
        )
        m3.metric(
            "Compressed MCP Card",
            f"{card_row['tool_schema_tokens']} tokens",
            f"-{card_row['token_reduction_rate_vs_full_mcp'] * 100:.1f}% tokens",
        )

        st.write("선택된 MCP tool 목록")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "rank": idx + 1,
                        "name": tool["name"],
                        "category": tool.get("category", ""),
                        "source": tool.get("source", ""),
                        "description": tool.get("description", ""),
                    }
                    for idx, tool in enumerate(mcp_route["selected_tools"])
                ]
            ),
            use_container_width=True,
        )
        display_columns = [
            "mode",
            "number_of_tools_exposed",
            "tool_schema_tokens",
            "token_reduction_rate_vs_full_mcp",
            "selected_tool",
            "expected_tool",
            "is_correct",
            "notes",
        ]
        st.dataframe(mcp_df[display_columns], use_container_width=True)
        st.download_button(
            "현재 query MCP 실험 CSV 다운로드",
            data=mcp_df.to_csv(index=False).encode("utf-8"),
            file_name="mcp_token_reduction_current_query.csv",
            mime="text/csv",
        )

        mcp_result_path = Path("results/mcp_token_reduction.csv")
        if mcp_result_path.exists():
            st.write("저장된 query별 MCP 실험 결과")
            st.dataframe(pd.read_csv(mcp_result_path), use_container_width=True)

    st.subheader("코사인 유사도 검증")
    validation = write_validation_report(np.asarray(embeddings[:8]), Path("results/cosine_validation.txt"))
    st.write(f"sklearn 검증 통과: {validation['passed']}, max_abs_diff={validation['max_abs_diff']:.10f}")
