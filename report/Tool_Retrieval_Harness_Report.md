# 임베딩 기반 시맨틱 Tool 검색을 활용한 AI Agent 토큰 감량 하네스 보고서

**영문명:** Embedding-Based Semantic Tool Retrieval Harness for Token-Efficient AI Agents  
**부제:** ChromaDB ANN 검색을 활용한 저사양 AI 에이전트용 토큰 효율적 Tool Retrieval Layer  
**작성일:** 2026-04-30

## 1. 서론

LLM 기반 AI 에이전트는 이메일 검색, 문서 요약, 웹 검색, 이미지 처리, 데이터 분석처럼 다양한 tool을 사용할 수 있다. 일반적인 tool-calling 구조는 사용 가능한 모든 tool 이름, 설명, parameter schema를 LLM 입력에 넣고 모델이 적절한 tool을 고르게 한다. 그러나 tool 수가 늘어나면 입력 토큰 수와 비용이 증가하고, 작은 모델은 너무 많은 후보 중에서 선택해야 한다.

본 프로젝트는 LLM의 tool 선택 능력을 대체하는 것이 아니라, LLM이 보기 전에 사용자 요청과 관련 있는 tool 후보를 ChromaDB ANN 검색으로 줄이는 retrieval layer를 구현한다. 사용자 query와 WillQvQ/RapidTools 데이터셋에서 추출한 과제용 120개 subset의 tool-use query를 OpenAI Embeddings API `text-embedding-3-small`로 임베딩하고, ChromaDB에서 의미적으로 가까운 tool-use 사례를 찾는다. 이후 `tool_name`과 `candidate_tools`를 집계해 Top-k tool 후보를 추천하고, `gpt-4.1-mini`가 추천된 후보만 보고 실행 계획을 작성한다.

## 2. 배경 지식

임베딩은 텍스트를 실수 벡터로 바꾼 표현이다. 비슷한 의미의 문장은 벡터 공간에서 가까운 위치에 놓이므로, 검색과 추천을 “가까운 이웃 찾기” 문제로 바꿀 수 있다. 시맨틱 검색은 단어가 직접 겹치지 않아도 의미가 가까운 항목을 찾는 방식이다.

코사인 유사도는 두 벡터의 방향이 얼마나 비슷한지 측정한다. `cosine_similarity(A, B) = (A · B) / (||A|| ||B||)`이고, 코사인 거리는 `1 - cosine_similarity`로 계산한다. ChromaDB는 embedding, document, metadata를 collection에 저장하고, HNSW 기반 ANN(Approximate Nearest Neighbor) 검색으로 가까운 벡터를 빠르게 찾는다. 본 프로젝트에서는 실제 검색 경로는 ChromaDB ANN을 사용하고, 직접 구현 cosine search는 원리 검증과 exact baseline으로 사용한다.

## 3. 시스템 설계

![System Architecture](presentation/generated_images/chromadb_ann_tool_retrieval_flow.png){width=4.6in}

3단계 프로세스는 명확하다. 1단계에서는 RapidTools tool-use query와 metadata를 OpenAI `text-embedding-3-small`로 임베딩하고 캐시에 저장한다. 2단계에서는 사용자 query를 같은 모델로 임베딩해 ChromaDB `tool_use_simple` 또는 `tool_use_enriched` collection에서 ANN Top-k 검색을 수행한다. 3단계에서는 검색된 사례의 tool 후보를 집계하고 Top-k tool schema만 `gpt-4.1-mini` planner에 전달한다. 임베딩은 `cache/embeddings_simple.pkl`, `cache/embeddings_enriched.pkl`에 캐싱하여 반복 API 호출을 피한다.

## 4. 구현 상세

데이터셋은 WillQvQ/RapidTools 데이터셋에서 추출한 과제용 120개 subset이다. `data/processed/tool_tasks.csv`는 120개 query, 53개 unique tool, 16개 category를 포함한다. Simple Embedding은 `query`만 임베딩하고, Enriched Embedding은 `query + tool_name + candidate_tools + tool_description + category`를 합친 텍스트를 임베딩한다. 두 cache와 ChromaDB collection은 simple/enriched로 분리했다.

코사인 유사도는 다음처럼 직접 구현했다.

```python
def cosine_similarity_manual(a, b):
    # A · B: 두 벡터의 내적
    dot = sum(x * y for x, y in zip(a, b))

    # ||A||, ||B||: 각 벡터의 크기
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        raise ValueError("zero vector has no direction")

    # cosine_similarity(A, B) = (A · B) / (||A|| ||B||)
    return dot / (norm_a * norm_b)
```

`sklearn.metrics.pairwise.cosine_similarity`와 비교한 결과 `max_abs_diff = 0.0000000000`으로 일치했다.

**공식 확장 기능 대응표**

| 확장 기능 | 구현 내용 |
|---|---|
| 키워드 검색 대비 비교 분석 | TF-IDF baseline과 ChromaDB ANN semantic search 비교 |
| UI 구현 | Streamlit UI 제공 |
| 풍부한 임베딩 | query only vs query + tool_name + candidate_tools + description + category 비교 |

추가 차별화 기능으로 ChromaDB ANN vs Manual Exact Cosine Search 비교, token reduction 계산, MCP Tool Schema Routing 실험을 구현했다.

## 5. 결과 및 분석

**키워드가 직접 일치하지 않아도 의미 기반 검색이 적절한 tool을 찾은 사례**

| Demo query | ChromaDB ANN Top Tool | ANN distance | Similarity | Keyword Top Tool | 분석 |
|---|---|---:|---:|---|---|
| Create a temporary inbox address for testing signups. | Tools.temporary_email.domains_list | 0.492 | 0.508 | Email.email_existence_validator.check_for_disposable_emails | temporary inbox 의도를 찾음 |
| Find online clips about vlogging advice with captions. | Data.youtube_v3_alternative.search | 0.420 | 0.580 | Database.airplanesdb.all_airplanes | keyword는 표면 단어에 끌림 |
| Change this orange RGB value into another color format. | Tools.convexity.rgb_to_hsl | 0.472 | 0.528 | Tools.convexity.rgb_to_hsl | 색상 변환 의도가 명확해 두 방식 모두 성공했다. |
| Find a site result for non-PDF NDA documents updated recently. | Data.real_time_web_search.search | 0.271 | 0.729 | Data.real_time_web_search.search | 웹 검색과 file 조건을 반영한 tool을 찾았다. |
| Find creators with a similar sound for a collaboration. | Music.musiclinkssapi.search_by_query | 0.359 | 0.641 | Music.musiclinkssapi.search_by_query | 음악/creator 검색 의도를 적절히 찾았다. |

ChromaDB ANN distance는 낮을수록 더 유사하며, Similarity는 `1 - cosine_distance` 방식으로 계산했다.

5개 demo query에서 ChromaDB ANN Top-1과 Manual Exact Cosine Top-1은 모두 일치했다. 점수 비교는 `results/ann_vs_exact_comparison.csv`의 `ann_distance`와 `exact_similarity`를 기준으로 했다. 직접 exact search는 모든 캐시 임베딩과 비교하므로 원리 검증에는 좋지만, 데이터가 커질수록 비용이 증가한다. ChromaDB ANN은 근사 검색이므로 항상 exact와 같다고 보장할 수는 없지만, 본 실험에서는 같은 tool을 반환했다.

기존 tool schema 기준 token reduction도 확인했다. 전체 53개 unique tool schema는 5,412 tokens였고, Top-k schema만 전달하면 query별 89~191 tokens로 줄었다. 감소율은 약 96.5%~98.4%였다.

**추가 실험: MCP Tool Schema Token Reduction**

MCP token reduction은 핵심 기능이 아니라 token diet 주장을 강화하기 위한 추가 실험이다. 실제 MCP 서버를 실행하지 않고, MCP `tools/list` 결과를 모방한 mock catalog를 만들었다. catalog는 310개 MCP-style tool schema를 포함하고, Full MCP schema는 70,084 tokens였다. ChromaDB MCP Router는 Top-5 full schema만 노출하여 1,062~1,238 tokens로 줄였고, Compressed MCP Card는 194~219 tokens까지 줄였다. 즉 Router는 약 98.2%~98.5%, compressed card는 약 99.7%의 schema token 감소를 보였다.

## 6. 고찰

이번 프로젝트를 통해 검색과 추천은 모두 벡터 공간에서 가까운 이웃을 찾는 문제로 볼 수 있음을 확인했다. 특히 keyword baseline이 표현 차이에 취약한 사례에서 semantic search의 장점이 드러났다. Enriched Embedding은 tool metadata가 중요한 경우 더 안정적인 후보를 줄 수 있지만, query 자체가 명확하면 Simple Embedding도 충분했다.

한계도 있다. 첫째, RapidTools 전체가 아니라 과제용 120개 subset을 사용했으므로 실제 agent 환경의 모든 tool 다양성을 반영하지 않는다. 둘째, ANN 검색은 근사 검색이므로 대규모 데이터에서는 exact top-1과 달라질 수 있다. 셋째, 실제 tool execution은 수행하지 않고 planner 단계까지만 구현했다. MCP 실험도 mock catalog 기반이므로 실제 MCP server의 `tools/list` 결과로 교체해 검증할 필요가 있다.

향후에는 RapidTools 샘플 확대, category filter와 reranker 추가, 실제 MCP server 연결, planner가 추천 후보 밖의 tool을 만들지 않는지 자동 검사하는 후처리를 추가할 수 있다.

## 7. 참고문헌

- OpenAI API Documentation, Embeddings
- OpenAI API Documentation, Models
- ChromaDB Documentation
- scikit-learn cosine similarity documentation
- Streamlit Documentation
- Model Context Protocol documentation
- WillQvQ/RapidTools dataset
- 인공지능기초 10주차 강의 전사본 `lecture.txt`
- 과제 안내문 “의미의 지도 만들기: 임베딩 기반 AI 애플리케이션 구축”

## 8. AI 도구 활용 내역

본 프로젝트에서는 ChatGPT/Codex를 활용하여 초기 코드 구조 설계, 모듈 초안 작성, README 초안, 보고서 문장 다듬기, 발표자료 초안 생성을 보조받았다. 단, 핵심 코드의 동작 원리, API key 보안 처리, 임베딩 캐싱, 코사인 유사도 수식 구현, 결과 파일 생성 여부는 작성자가 직접 검토하였다.
