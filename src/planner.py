from __future__ import annotations

import os

from .config import PLANNER_MODEL, load_environment


def build_planner_prompt(user_query: str, retrieved_tools: list[dict]) -> str:
    tools_text = "\n".join(
        f"- {tool['tool_name']}: score={tool.get('score', 0):.3f}, description={tool.get('tool_description', '')}"
        for tool in retrieved_tools
    )
    return f"""너는 AI agent planner다.
아래 사용자 요청과 추천 tool 후보를 보고, 실제 tool을 호출하지 말고 실행 계획만 작성하라.

사용자 요청:
{user_query}

추천 tool 후보:
{tools_text}

제약:
- 추천 tool 후보에 없는 tool을 새로 만들지 마라.
- 실제 외부 API를 호출하지 마라.
- 실행 계획만 작성하라.
- 한국어로 답하라.

출력 형식:
1. 선택할 tool 순서
2. 각 tool을 선택한 이유
3. 예상 실행 흐름
4. 주의할 점
"""


def generate_plan(user_query: str, retrieved_tools: list[dict], model: str = PLANNER_MODEL) -> str:
    load_environment()
    prompt = build_planner_prompt(user_query, retrieved_tools)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for gpt-4.1-mini planner generation.")

    from openai import OpenAI

    client = OpenAI()
    try:
        response = client.responses.create(model=model, input=prompt)
        return response.output_text
    except Exception:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content or ""
