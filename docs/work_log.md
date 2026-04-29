# 작업 기록

작성일: 2026-04-29

## 요구사항 분석

- 과제 요구사항: OpenAI Embeddings API, 50개 이상 텍스트, 캐싱, 시맨틱 검색/추천/분류 중 1개 이상, 직접 cosine 구현, sklearn 검증, 확장 기능 2개 이상, `gpt-4.1-mini` 사용.
- 선택 주제: 임베딩 기반 시맨틱 Tool 검색 및 추천 시스템.
- 핵심 기능: ChromaDB ANN 기반 tool-use 사례 검색과 tool 후보 추천.
- 확장 기능: Streamlit UI, keyword 검색 비교, enriched embedding 비교.
- 추가 기능: ANN vs exact cosine 비교, token reduction, t-SNE.

## 구현 기록

1. `src/` 모듈 구현
   - `embedder.py`: OpenAI embedding wrapper와 cache 저장/로드.
   - `cosine.py`: 수식 기반 cosine similarity/distance 직접 구현, sklearn 검증 함수.
   - `chroma_store.py`: ChromaDB PersistentClient, cosine collection, embedding/document/metadata 저장.
   - `retriever.py`: ChromaDB 결과 기반 tool score aggregation.
   - `exact_search.py`: manual exact cosine brute-force baseline.
   - `keyword_search.py`: 키워드 baseline.
   - `planner.py`: `gpt-4.1-mini` 실행 계획 생성.
   - `visualization.py`: t-SNE 시각화.

2. `scripts/` 구현
   - 공식 RapidTools 데이터셋에서 target domain을 우선 포함한 subset 120개 추출.
   - 데이터 정제 CSV 생성.
   - simple/enriched embedding 캐시 생성.
   - ChromaDB `tool_use_simple`, `tool_use_enriched` collection 생성.
   - 결과 CSV와 t-SNE 이미지 export.

3. UI 및 문서
   - `app.py`: Streamlit UI.
   - `README.md`: 설치, 실행, 데이터, 캐싱, 보안, 참고 자료.
   - `report/`, `presentation/`, `docs/`: 보고서, 발표 자료, 데모 시나리오.

## 실행 결과

- `python scripts/run_examples.py` 실행 중 t-SNE 입력 타입 오류 발견.
- `src/visualization.py`에서 list를 NumPy array로 변환하도록 수정.
- `python scripts/export_results.py --provider openai --tsne` 성공.
- 결과 파일은 `results/`에 생성됨.
- `OPENAI_API_KEY`를 설정한 뒤 OpenAI `text-embedding-3-small` 기준으로 simple/enriched embedding cache를 재생성함.

## 테스트 기록

- `python -m pytest -q`
- 결과: 7 passed.
- 테스트 범위: cosine 구현, keyword search, token counter, enriched text helper, data loader, fake embedding 기반 retriever.

## 2026-04-29 데이터 재구성 기록

- 사용자 요청: RapidTools 데이터 안에서 `email`, `web_search`, `image`, `dir/file` 계열 데이터를 찾아 기존 120개 샘플에 반영하되, 총 row 수는 120개로 유지.
- 변경 파일: `scripts/create_sample_dataset.py`
  - 공식 `WillQvQ/RapidTools`의 `data_for_UnifiedToolHub.jsonl`과 `tools_description.jsonl`을 스트리밍으로 읽도록 조정.
  - `email`, `web_search`, `image`, `dir_file` target domain classifier 추가.
  - 각 target domain을 20개씩 우선 포함하고, 나머지 40개는 일반 RapidTools 사례로 채우도록 변경.
  - 최종 row의 `source`는 모두 `WillQvQ/RapidTools`로 유지.
- 재생성 결과:
  - `data/processed/tool_tasks.csv`: 120 rows.
  - target domain counts: `email=20`, `web_search=20`, `image=20`, `dir_file=20`, `other=40`.
  - unique tools: 53.
  - categories: 16.
  - embedding cache: OpenAI `text-embedding-3-small`, simple/enriched 각각 120개, dimension 1536.
  - ChromaDB collection: `tool_use_simple=120`, `tool_use_enriched=120`.
- 결과 파일 갱신:
  - `results/demo_queries.csv`
  - `results/chroma_ann_results.csv`
  - `results/exact_cosine_results.csv`
  - `results/ann_vs_exact_comparison.csv`
  - `results/search_comparison.csv`
  - `results/enriched_embedding_comparison.csv`
  - `results/token_reduction_examples.csv`
  - `results/cosine_validation.txt`
  - `results/tsne_plot.png`
- 문서 갱신:
  - `README.md`
  - `report/Tool_Retrieval_Harness_Report.md`
  - `report/Tool_Retrieval_Harness_Report.docx`
  - `report/Tool_Retrieval_Harness_Report.pdf`
  - `presentation/Tool_Retrieval_Harness.pptx`
  - `presentation/speaker_script.md`
  - `presentation/speaker_script.docx`
  - `docs/demo_video_scenario.md`
- 검증:
  - `pytest -q`: 7 passed.
  - `tests/conftest.py`를 추가하여 제출 환경에서도 `src` package import가 안정적으로 되도록 함.

## 2026-04-29 MCP Tool Catalog 토큰 감량 실험 추가 기록

- 사용자 요청: 기존 ChromaDB ANN tool-use 검색 및 추천 구현은 유지하고, MCP 환경의 tool schema 노출 문제와 연결하는 mock MCP Tool Catalog 기반 토큰 감량 실험을 추가.
- 추가 파일:
  - `data/processed/mcp_tool_catalog.json`
  - `src/mcp_catalog.py`
  - `src/mcp_router.py`
  - `src/mcp_token_experiment.py`
  - `scripts/run_mcp_token_experiment.py`
  - `tests/test_mcp_catalog.py`
  - `tests/test_mcp_router.py`
  - `tests/test_mcp_token_experiment.py`
  - `results/mcp_token_reduction.csv`
  - `results/mcp_routing_examples.csv`
- 구현 내용:
  - `tool_tasks.csv`의 `tool_name`, `candidate_tools`, `tool_description`, `category`를 이용해 MCP-style mock catalog 생성.
  - 각 catalog item은 `name`, `description`, `inputSchema`, `category`, `source`를 포함.
  - 실제 MCP 서버 실행 대신 mock catalog를 사용하며, 실제 환경에서는 MCP server의 `tools/list` 결과로 대체 가능하도록 문서화.
  - ChromaDB ANN 검색 결과에서 candidate tool names를 추출하고 MCP catalog에서 Top-k full schema와 compressed card를 구성.
  - Mode A No Tool Prompt, Mode B Full MCP Tool Exposure, Mode C ChromaDB MCP Router, Mode D Compressed MCP Card를 비교.
- 실행 결과:
  - `data/processed/mcp_tool_catalog.json`: 310 MCP-style tool schemas.
  - Full MCP schema tokens: 70,084.
  - ChromaDB MCP Router Top-5 schema tokens: 1,062~1,238.
  - Router token reduction: 약 98.2%~98.5%.
  - Compressed MCP Card tokens: 194~219.
  - Compressed Card token reduction: 약 99.7%.
  - 한국어 demo query 5개에서 expected tool이 Top-k Router 결과에 포함됨.
- UI 및 문서 갱신:
  - `app.py`에 “MCP Token Reduction Experiment” 섹션 추가.
  - `README.md`, 보고서 MD/DOCX/PDF, PPTX, 발표 대본에 MCP Tool Router 설명 추가.
- 검증:
  - `python -m py_compile app.py src/*.py scripts/*.py tests/*.py`: 통과.
  - `python -m pytest -q`: 12 passed.

## 2026-04-30 보고서/PPTX 과제 요구사항 정렬 기록

- 사용자 요청: Word 보고서와 PPTX에서 MCP token reduction이 핵심 주제처럼 보이지 않도록 낮추고, 과제 중심인 OpenAI Embeddings API 기반 시맨틱 검색/추천 시스템을 명확히 강조.
- imagegen 스킬 사용:
  - `presentation/generated_images/chromadb_ann_tool_retrieval_flow.png`
  - `presentation/generated_images/token_diet_diagram.png`
  - `presentation/generated_images/vector_space_search.png`
- 보고서 수정:
  - 구조를 과제 요구 섹션 1~8번으로 유지.
  - `text-embedding-3-small`, RapidTools 120개 subset, embedding cache, ChromaDB ANN 검색, TF-IDF baseline, cosine 직접 구현 코드, sklearn 검증 결과를 명시.
  - `공식 확장 기능 대응표` 추가.
  - MCP는 `추가 실험: MCP Tool Schema Token Reduction`으로 결과 섹션 마지막에 짧게 배치.
  - `Tool_Retrieval_Harness_Report.docx`와 PDF를 재생성.
  - PDF 렌더링 확인: 5 pages.
- PPTX 수정:
  - 10장 구성으로 압축.
  - Slide 6에 imagegen 생성 ChromaDB ANN Tool Retrieval Flow 이미지 삽입.
  - Slide 7에 `cosine_similarity_manual()`, sklearn 검증, `max_abs_diff = 0.0000000000` 명시.
  - Slide 9에 공식 확장 기능 3개(Keyword vs Semantic, Streamlit UI, Enriched Embedding) 명시.
  - Slide 10은 `추가 실험: MCP Tool Schema Token Reduction`으로 제목 변경.
  - PDF로 렌더링하여 10 pages 확인.
- 발표 대본:
  - 3~5분 기준으로 `presentation/speaker_script.md` 갱신.
- 검증:
  - `python -m py_compile app.py src/*.py scripts/*.py tests/*.py`: 통과.
  - `python -m pytest -q`: 12 passed.

## 2026-04-30 결과 점수 표기 보완 기록

- 사용자 요청: 과제 요구사항의 “주요 시나리오별 동작 결과(유사도 점수 포함)”을 명확히 만족하도록 Word 보고서와 PPTX에 실제 ANN distance/similarity 점수 추가.
- 사용한 결과 파일: `results/ann_vs_exact_comparison.csv`.
- 보고서 수정:
  - 5장 결과 표 컬럼을 `Demo query`, `ChromaDB ANN Top Tool`, `ANN distance`, `Similarity`, `Keyword Top Tool`, `분석`으로 변경.
  - 5개 demo query 모두에 실제 `ann_distance`와 `similarity = 1 - cosine_distance` 값을 반영.
  - ChromaDB distance는 낮을수록 유사하다는 설명 추가.
  - `ann_vs_exact_comparison.csv` 기준으로 ANN과 exact 점수 비교를 했다는 문장 추가.
  - DOCX 후처리로 A4 여백, 표 글자 크기, 열 폭을 조정해 PDF 3 pages로 렌더링 확인.
- PPTX 수정:
  - Slide 8 `Demo Result`에 대표 score callout 추가.
  - 예시: non-PDF NDA query의 ANN distance = 0.271, similarity = 0.729.
  - 발표 대본에 distance/similarity 설명 2문장 추가.
  - PPTX PDF 렌더링 확인: 10 pages.
