# 임베딩 기반 시맨틱 Tool 검색을 활용한 AI Agent 토큰 감량 하네스

**English title:** Embedding-Based Semantic Tool Retrieval Harness for Token-Efficient AI Agents  
**Subtitle:** ChromaDB ANN 검색을 활용한 저사양 AI 에이전트용 토큰 효율적 Tool Retrieval Layer

이 프로젝트는 인공지능기초 개인과제 제출용 임베딩 기반 AI 애플리케이션이다. 사용자 자연어 query를 OpenAI Embeddings API로 임베딩하고, 공식 RapidTools tool-use query 사례를 ChromaDB collection에 저장한 뒤, cosine 기반 ANN 검색으로 의미적으로 가까운 사례를 찾는다. 검색된 사례의 `tool_name`과 `candidate_tools`를 집계하여 Top-k tool 후보를 추천하고, `gpt-4.1-mini`가 추천 tool만 보고 실행 계획을 작성한다.

추가로 MCP Tool Catalog 기반 토큰 감량 실험을 포함한다. 기존 tool-use retrieval은 사용자 요청과 적합한 도구 선택 사례를 찾는 데이터/검색 계층이고, MCP catalog는 실제 agent 환경에서 LLM에게 노출될 수 있는 `tool name`, `description`, `inputSchema` 구조를 모방한 적용 계층이다.

## 핵심 아이디어

일반적인 tool-calling 구조는 모든 tool schema를 LLM prompt에 넣는 경우가 많다. tool 수가 늘어나면 입력 토큰, 비용, 응답 지연, 작은 모델의 선택 부담이 함께 증가한다. 이 프로젝트는 LLM의 tool 선택 능력을 대체하지 않고, LLM 앞단에서 ChromaDB 기반 retrieval layer로 관련 tool 후보를 먼저 줄인다.

수업 내용과의 연결은 다음과 같다.

1. tool-use query와 tool metadata를 같은 embedding model로 벡터화한다.
2. embedding, document, metadata를 ChromaDB collection에 저장한다.
3. 사용자 query도 같은 embedding model로 벡터화하고, ChromaDB ANN 검색으로 가까운 이웃을 찾는다.
4. 직접 구현한 cosine similarity 기반 exact search와 ChromaDB 결과를 비교한다.

## 구현된 요구사항

| 과제 요구사항 | 구현 |
|---|---|
| OpenAI Embeddings API | `text-embedding-3-small` 지원, `.env`에서 API key 로드 |
| 50개 이상 데이터 | 공식 RapidTools subset 120개 사용, email/web search/image/dir-file 계열 우선 포함 |
| 임베딩 캐싱 | `cache/embeddings_simple.pkl`, `cache/embeddings_enriched.pkl` |
| 핵심 기능 | ChromaDB ANN 기반 시맨틱 tool 검색 및 추천 |
| 직접 cosine 구현 | [src/cosine.py](/home/students/cs/202421012/ai_0429/src/cosine.py) |
| sklearn 검증 | `results/cosine_validation.txt`, `tests/` |
| gpt-4.1-mini 사용 | [src/planner.py](/home/students/cs/202421012/ai_0429/src/planner.py) |
| 확장 기능 | Streamlit UI, keyword 비교, enriched embedding 비교 |
| 추가 기능 | ANN vs exact 비교, MCP token reduction, t-SNE 시각화 |

이 프로젝트는 과제 요구사항에 맞춰 OpenAI Embeddings API를 필수로 사용한다. `.env`에 `OPENAI_API_KEY`가 없으면 임베딩 생성과 planner 실행은 중단된다.

## 디렉터리 구조

```text
.
├── app.py
├── src/
├── scripts/
├── tests/
├── data/
├── cache/
├── chroma_db/
├── results/
├── report/
├── presentation/
└── docs/
```

## 설치

```bash
pip install -r requirements.txt
cp .env.example .env
```

`.env`에 OpenAI API key를 입력한다.

```text
OPENAI_API_KEY=...
EMBEDDING_MODEL=text-embedding-3-small
PLANNER_MODEL=gpt-4.1-mini
```

## 실행 방법

RapidTools subset 생성:

```bash
python scripts/create_sample_dataset.py
python scripts/prepare_data.py
```

기본 샘플러는 공식 `WillQvQ/RapidTools`의 `data_for_UnifiedToolHub.jsonl`과 `tools_description.jsonl`을 스트리밍으로 읽고, `email`, `web_search`, `image`, `dir_file` 계열을 각각 20개씩 우선 포함한 뒤 나머지를 일반 RapidTools 사례로 채운다. 최종 행 수는 120개로 고정된다.

OpenAI 임베딩 생성 및 캐싱:

```bash
python scripts/build_embeddings.py --provider openai --force
```

ChromaDB index 생성:

```bash
python scripts/build_chroma_index.py
```

결과 CSV 생성:

```bash
python scripts/export_results.py --provider openai --tsne
```

MCP Tool Catalog 토큰 감량 실험:

```bash
python scripts/run_mcp_token_experiment.py --provider openai --force-catalog
```

전체 예시 파이프라인:

```bash
python scripts/run_examples.py
```

Streamlit UI 실행:

```bash
streamlit run app.py
```

## 데모 query

- `Convert RGB color code 255, 128, 0 to HSL.`
- `Create a temporary inbox address for testing signups.`
- `Find online clips about vlogging advice with captions.`
- `Find a site result for non-PDF NDA documents updated recently.`
- `Find creators with a similar sound for a collaboration.`

## 결과 파일

`scripts/export_results.py`와 `scripts/run_mcp_token_experiment.py` 실행 후 다음 파일이 생성된다.

- `results/demo_queries.csv`
- `results/chroma_ann_results.csv`
- `results/exact_cosine_results.csv`
- `results/ann_vs_exact_comparison.csv`
- `results/search_comparison.csv`
- `results/enriched_embedding_comparison.csv`
- `results/token_reduction_examples.csv`
- `results/mcp_token_reduction.csv`
- `results/mcp_routing_examples.csv`
- `results/cosine_validation.txt`
- `results/tsne_plot.png`

## ChromaDB 사용 이유

강의에서는 임베딩 검색을 매번 모든 벡터와 비교하면 메모리와 계산 효율 문제가 생긴다고 설명했다. ChromaDB는 embedding, document, metadata를 collection 단위로 저장하고, cosine distance 기반 ANN 검색을 수행할 수 있으므로 과제의 Vector Database 실습 목표와 잘 맞는다.

이 프로젝트에서는 직접 cosine similarity를 구현하되, 실제 검색 경로는 ChromaDB를 사용한다. 직접 구현 검색은 원리 검증과 exact baseline 비교에 사용한다.

## MCP Token Reduction Experiment

이 실험은 실제 MCP 서버를 실행하지 않고, mock MCP tool catalog를 사용한다. `data/processed/mcp_tool_catalog.json`은 MCP tool의 `name`, `description`, `inputSchema`, `category` 구조를 모방한다. catalog는 기존 `data/processed/tool_tasks.csv`의 `tool_name`, `candidate_tools`, `tool_description`, `category`를 기반으로 만들며, candidate tool도 catalog에 포함한다. 실제 agent 환경에서는 이 JSON 파일을 MCP server의 `tools/list` 결과로 대체할 수 있다.

비교 모드는 네 가지다.

| Mode | 의미 |
|---|---|
| A. No Tool Prompt | 사용자 요청만 제공한다. schema token은 0이지만 tool 선택은 불가능하거나 불안정하다. |
| B. Full MCP Tool Exposure | 전체 MCP tool schema를 모두 LLM에게 제공하는 naive baseline이다. |
| C. ChromaDB MCP Router | ChromaDB ANN tool-use retrieval 결과로 관련 Top-k MCP full schema만 제공한다. |
| D. Compressed MCP Card | Top-k tool을 `name`, 기능 요약, 핵심 parameter만 담은 card로 더 압축한다. 최대 감량 가능성 확인용 실험이며 실제 호출 전 full `inputSchema` 재확인이 필요할 수 있다. |

현재 mock MCP catalog는 310개 tool schema로 구성된다. `results/mcp_token_reduction.csv` 기준 Full MCP schema는 약 70,084 tokens이고, ChromaDB MCP Router는 Top-5 schema만 노출해 query별 약 98.2%~98.5%를 줄였다. Compressed MCP Card는 약 99.7%까지 줄어든다.

## 캐싱 전략

임베딩 API 반복 호출을 피하기 위해 텍스트 목록, model, provider를 해시한 cache key를 저장한다. 동일한 데이터와 model이면 재실행 시 `.pkl` 캐시를 사용한다. 데이터나 model이 바뀌면 `--force`로 재생성한다.

## API key 보안

API key는 코드에 하드코딩하지 않는다. `.env`에서 읽으며 `.gitignore`에 `.env`, `cache/`, `chroma_db/`를 등록했다.

## AI 도구 활용 내역

ChatGPT/Codex를 활용해 프로젝트 구조 설계, 코드 초안, README/보고서/PPT 초안 작성을 보조받았다. 핵심 요구사항 충족 여부, 실행 결과, 수식 구현, 캐시 및 API key 처리 방식은 작성자가 검토하였다.

## 참고 자료

- OpenAI Embeddings documentation: https://platform.openai.com/docs/guides/embeddings
- OpenAI model docs: https://platform.openai.com/docs/models
- RapidTools dataset: https://huggingface.co/datasets/WillQvQ/RapidTools
- Chroma documentation: https://docs.trychroma.com
- scikit-learn cosine similarity: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
- Streamlit documentation: https://docs.streamlit.io
- 인공지능기초 10주차 강의 전사본: [lecture.txt](/home/students/cs/202421012/ai_0429/lecture.txt)
