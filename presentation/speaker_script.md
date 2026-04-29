# Tool Retrieval Harness 발표 대본 (3~5분)

## Slide 1. Title

안녕하세요. 제 프로젝트는 “임베딩 기반 시맨틱 Tool 검색을 활용한 AI Agent 토큰 감량 하네스”입니다. 핵심 메시지는 모든 tool을 LLM에게 보여주기 전에, 관련 Top-k tool만 먼저 고른다는 것입니다. OpenAI Embeddings API로 tool-use query를 벡터화하고, ChromaDB ANN 검색으로 의미적으로 가까운 사례를 찾은 뒤, `gpt-4.1-mini`가 추천 tool 후보만 보고 실행 계획을 작성합니다.

## Slide 2. Problem

AI 에이전트는 이메일 검색, 문서 요약, 웹 검색, 이미지 처리, 데이터 분석처럼 다양한 tool을 사용할 수 있습니다. 그런데 tool 수가 많아질수록 tool name, description, parameter schema가 입력 context를 많이 차지합니다. 이 프로젝트는 LLM의 tool 선택 능력을 대체하는 것이 아니라, LLM 앞단에서 관련 후보를 줄이는 retrieval layer를 구현합니다.

## Slide 3. Course Connection

수업에서는 텍스트를 같은 embedding model로 벡터화하고, 코사인 거리로 가까운 이웃을 찾는 구조를 배웠습니다. 저는 이 개념을 tool retrieval에 적용했습니다. 사용자 query와 tool-use query가 같은 벡터 공간에 놓이면, 단어가 정확히 일치하지 않아도 의미적으로 가까운 tool-use 사례를 찾을 수 있습니다.

## Slide 4. Project Idea

데이터는 WillQvQ/RapidTools 데이터셋에서 추출한 과제용 120개 tool-use query subset을 사용했습니다. 각 query와 tool metadata를 `text-embedding-3-small`로 임베딩하고 ChromaDB collection에 저장합니다. 검색 시 사용자 query도 같은 모델로 임베딩한 뒤 ChromaDB ANN 검색을 수행하고, 검색된 사례에서 tool 후보를 집계합니다. 마지막으로 `gpt-4.1-mini`가 Top-k 후보만 보고 실행 계획을 작성합니다.

## Slide 5. Dataset

최종 데이터는 120개 query, 53개 unique tool, 16개 category로 구성됩니다. 임베딩 캐시는 `cache/embeddings_simple.pkl`과 `cache/embeddings_enriched.pkl`에 저장했습니다. Simple Embedding은 query만 사용하고, Enriched Embedding은 query에 tool_name, candidate_tools, tool_description, category를 함께 붙여 임베딩합니다.

## Slide 6. System Architecture

전체 흐름은 User Query, OpenAI Embedding, ChromaDB ANN Search, Top-k Tool-use Examples, Tool Aggregation, Top-k Tool Schemas, 그리고 gpt-4.1-mini Planner입니다. 중요한 점은 ChromaDB가 실제 검색 경로이고, 직접 구현 cosine search는 exact baseline과 원리 검증에 사용된다는 점입니다.

## Slide 7. Cosine Similarity & ANN

코사인 유사도는 두 벡터의 내적을 두 벡터 크기의 곱으로 나눈 값입니다. 저는 `cosine_similarity_manual()` 함수를 직접 구현했고, 0벡터 예외 처리도 넣었습니다. sklearn의 `cosine_similarity`와 비교한 결과 `max_abs_diff = 0.0000000000`으로 일치했습니다. 이 검증을 통해 직접 구현한 거리 계산이 올바르게 동작함을 확인했습니다.

## Slide 8. Demo Result

대표 사례는 “Find online clips about vlogging advice with captions.”입니다. 키워드 검색은 표면 단어에 끌려 `Database.airplanesdb.all_airplanes`를 반환했지만, ChromaDB semantic search는 영상 검색 의도를 보고 `Data.youtube_v3_alternative.search`를 찾았습니다. 점수 예시로 non-PDF NDA 검색 query는 ChromaDB ANN distance가 0.271이고, similarity는 `1 - distance`로 계산해 0.729입니다. ChromaDB distance는 낮을수록 더 유사합니다. 또한 5개 demo query에서 ChromaDB ANN Top-1과 Manual Exact Cosine Top-1은 모두 일치했습니다.

## Slide 9. Required Extensions

과제 공식 확장 기능은 세 가지를 구현했습니다. 첫째, TF-IDF keyword baseline과 ChromaDB ANN semantic search를 비교했습니다. 둘째, Streamlit UI를 만들어 검색 모드, Top-k, 결과 표, planner 결과를 시연할 수 있게 했습니다. 셋째, Simple Embedding과 Enriched Embedding을 비교했습니다. 명확한 query에서는 simple도 충분하지만, tool metadata가 중요한 경우 enriched embedding이 더 안정적인 후보를 줄 수 있습니다.

## Slide 10. 추가 실험: MCP Tool Schema Token Reduction

마지막은 추가 실험입니다. MCP token reduction은 핵심 기능이 아니라 token diet 주장을 강화하기 위한 실험입니다. mock MCP catalog는 310개 tool schema를 포함하고, Full MCP schema는 70,084 tokens였습니다. ChromaDB MCP Router는 Top-5 schema만 노출해 1,062에서 1,238 tokens로 줄였고, compressed card는 194에서 219 tokens까지 줄였습니다. 정리하면, 임베딩 기반 retrieval layer는 의미 기반 tool 검색뿐 아니라 LLM에게 보여줄 context를 줄이는 데도 유용했습니다.
