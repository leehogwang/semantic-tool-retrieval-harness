# 데모 영상 시나리오

**프로젝트:** 임베딩 기반 시맨틱 Tool 검색 및 추천 시스템  
**권장 길이:** 3-5분  
**데모 방식:** Streamlit UI 화면 녹화 + 짧은 음성 설명  
**작성일:** 2026-04-29

---

## 0. 준비 화면

- Streamlit 앱 실행 화면을 연다.
- 브라우저에는 다음 영역이 보이도록 한다.
  - Query 입력창
  - 검색 설정 패널
  - semantic/keyword 비교 결과 영역
  - 추천 도구 및 plan 출력 영역

멘트:

> 지금부터 임베딩 기반 시맨틱 Tool 검색 및 추천 시스템을 시연하겠습니다. 이 시스템은 사용자 요청을 embedding으로 변환하고, ChromaDB에서 유사한 tool-use example을 검색한 뒤, 적절한 도구와 실행 계획을 추천합니다.

---

## 1. 기본 Semantic Search 시연

입력 query:

```text
Create a temporary inbox address for testing signups.
```

작업:

1. 검색 엔진에서 `ChromaDB ANN Search`, `Manual Exact Cosine Search`, `Keyword Search`를 모두 선택한다.
2. Top-k를 5로 설정한다.
3. `Search` 버튼을 누른다.

보여줄 포인트:

- `Tools.temporary_email.domains_list`가 추천되는지 확인한다.
- Top-k example의 similarity 또는 distance를 보여준다.
- 추천 이유가 임시 이메일/inbox 생성 의도와 연결되는지 확인한다.

멘트:

> 이 예시는 임시 이메일 inbox 요청을 ChromaDB가 과거 RapidTools tool-use example과 비교해서 찾는 장면입니다. 시스템은 temporary email과 inbox 생성 의도를 기준으로 적절한 tool을 추천합니다.

---

## 2. Keyword vs Semantic 비교

같은 query를 유지한다.

작업:

1. 같은 query로 `키워드 검색 vs 시맨틱 검색 비교` 표를 보여준다.
2. 비교 table을 보여준다.
3. keyword 결과와 semantic 결과의 Top-1 또는 Top-3 차이를 설명한다.

보여줄 포인트:

- keyword baseline은 겹치는 단어가 적으면 관련 없는 결과를 낼 수 있다.
- semantic search는 표현이 완전히 같지 않아도 임시 inbox 생성 의도를 관련 tool-use 사례와 연결할 수 있다.

멘트:

> 키워드 방식은 단어 겹침에 의존하기 때문에 빠르지만 취약합니다. 반면 semantic search는 같은 단어가 없어도 문장의 의도를 기준으로 가까운 예시를 찾습니다.

---

## 3. Simple vs Enriched Embedding 비교

입력 query:

```text
Find online clips about vlogging advice with captions.
```

작업:

1. embedding mode를 `Simple`로 선택하고 검색한다.
2. 결과를 확인한다.
3. embedding mode를 `Enriched`로 바꾸고 다시 검색한다.
4. 두 결과의 추천 tool 차이를 비교한다.

보여줄 포인트:

- Simple은 query 문장 중심으로 검색한다.
- Enriched는 tool name, category, candidate tools, description을 포함한 예시를 검색하므로 video search 도구처럼 전문적인 tool 의도를 더 잘 드러낼 수 있다.

멘트:

> enriched embedding은 입력 토큰은 늘어나지만, 도구 선택에 필요한 구조적 정보를 더 많이 담습니다. 그래서 단순 문장 유사도보다 tool recommendation 관점에서 더 안정적인 결과를 기대할 수 있습니다.

---

## 4. Manual Cosine Baseline 검증

작업:

1. 같은 검색 실행 결과에서 `Manual Exact Cosine Search` 표를 보여준다.
2. ChromaDB ANN Top-k와 manual cosine Top-k를 나란히 보여준다.
3. Top-1 tool 일치 여부를 강조한다.

보여줄 포인트:

- ChromaDB HNSW는 approximate search이므로 exact cosine과 완전히 같지 않을 수 있다.
- 추천 tool이 같거나 Top-k overlap이 높으면 실용적으로 사용할 수 있다.

멘트:

> HNSW는 빠른 근사 검색입니다. 그래서 정확한 전체 스캔 결과와 비교해 신뢰성을 확인합니다. 개인 과제에서는 Top-k overlap과 최종 추천 tool 일치 여부를 주요 기준으로 봅니다.

---

## 5. Plan Generation 및 Token Reduction

입력 query:

```text
Find a site result for non-PDF NDA documents updated recently.
```

작업:

1. semantic search를 실행한다.
2. 추천 tool 목록을 확인한다.
3. `gpt-4.1-mini 실행 계획 생성` 옵션을 켜고 검색을 실행한다.
4. plan JSON 또는 Markdown을 보여준다.
5. token reduction 로그를 보여준다.

보여줄 포인트:

- 추천 tool 예: `Data.real_time_web_search.search`
- plan에는 단계, tool, reason, arguments가 포함된다.
- raw context token과 reduced context token 차이를 보여준다.

멘트:

> 계획 생성 단계에서는 검색 결과 전체를 그대로 LLM에 넘기지 않습니다. 중복 도구를 제거하고 핵심 metadata만 남겨 비용과 지연 시간을 줄입니다. 그래도 plan에는 필요한 도구와 인자가 유지되어야 합니다.

---

## 5-1. MCP Token Reduction Experiment

작업:

1. Streamlit의 `MCP Token Reduction Experiment` 섹션으로 이동한다.
2. Full MCP Tool Exposure, ChromaDB MCP Router, Compressed MCP Card의 token 수를 비교한다.
3. 선택된 MCP tool 목록과 expected tool 포함 여부를 보여준다.
4. `results/mcp_token_reduction.csv`의 query별 결과 표를 보여준다.

보여줄 포인트:

- Full MCP schema: 310 tools, 70,084 tokens.
- ChromaDB MCP Router: Top-5 full schema, 약 1,062~1,238 tokens.
- Compressed MCP Card: 약 194~219 tokens.
- 실제 MCP 서버가 아니라 MCP `tools/list` 구조를 모방한 mock catalog를 사용했다.

멘트:

> 여기서는 기존 tool-use 검색 결과를 MCP 환경의 tool schema 노출 문제와 연결했습니다. Full MCP 방식은 전체 schema를 모두 보여주지만, ChromaDB Router는 관련 Top-5 schema만 보여줘 약 98% 이상을 줄입니다. Compressed Card는 최대 감량 가능성을 보는 실험으로, 실제 호출 전에는 full inputSchema 확인이 필요합니다.

---

## 6. 마무리

멘트:

> 정리하면, 이 프로젝트는 vector database 수업에서 배운 embedding, cosine similarity, ANN 검색을 AI Agent의 tool retrieval 문제에 적용한 실험입니다. Streamlit UI를 통해 semantic search, keyword baseline, enriched embedding, exact cosine baseline, MCP token reduction을 한 화면에서 비교할 수 있습니다.

---

## 체크리스트

- [ ] Streamlit 앱 실행 화면이 선명하게 녹화되었는가?
- [ ] semantic search와 keyword baseline 차이를 보여주었는가?
- [ ] simple/enriched embedding 비교를 보여주었는가?
- [ ] manual cosine baseline과 HNSW 검색 비교를 보여주었는가?
- [ ] planner 결과와 token reduction 로그를 보여주었는가?
- [ ] MCP Token Reduction Experiment를 보여주었는가?
- [ ] AI 도구 사용 사실을 발표 또는 보고서에 명시했는가?
