from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_tool_tasks_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": "1",
                "query": "Search my professor email about the exam scope.",
                "tool_name": "rapid.email.validator",
                "candidate_tools": '["email.search", "summarizer.summarize"]',
                "tool_parameters": "{}",
                "tool_description": "Email-related tool-use example.",
                "category": "email",
                "source": "test",
            },
            {
                "id": "2",
                "query": "Check whether I need an umbrella tomorrow.",
                "tool_name": "rapid.weather.lookup",
                "candidate_tools": '["weather.forecast", "weather.current"]',
                "tool_parameters": "{}",
                "tool_description": "Weather-related tool-use example.",
                "category": "weather",
                "source": "test",
            },
            {
                "id": "3",
                "query": "Schedule a meeting next Monday at 3pm.",
                "tool_name": "rapid.calendar.create",
                "candidate_tools": '["calendar.create_event", "calendar.find_availability"]',
                "tool_parameters": "{}",
                "tool_description": "Calendar scheduling example.",
                "category": "calendar",
                "source": "test",
            },
        ]
    )
