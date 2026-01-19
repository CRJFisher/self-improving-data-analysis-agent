from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.agent.state import AgentState, AgentResponse, ToolResult
from src.memory.store import Helper, Improvements


def test_agent_state_is_frozen() -> None:
    """AgentState should be immutable."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    client = MagicMock()

    state = AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=(),
        client=client,
        model="test-model",
    )

    with pytest.raises(FrozenInstanceError):
        state.model = "different-model"  # type: ignore


def test_agent_state_creation() -> None:
    """AgentState should be created with required fields."""
    df = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})
    client = MagicMock()
    helper = Helper(
        name="test_helper",
        category="discovery",
        code="def test_helper(df): pass",
        description="test",
        triggered_by="test",
    )
    improvements = Improvements(helpers=(helper,))

    state = AgentState(
        df=df,
        improvements=improvements,
        knowledge=(),
        client=client,
        model="claude-sonnet-4-5",
    )

    assert len(state.df) == 2
    assert len(state.improvements.helpers) == 1
    assert state.model == "claude-sonnet-4-5"
    assert state.knowledge == ()


def test_agent_state_with_knowledge() -> None:
    """AgentState should be created with knowledge entries."""
    from src.memory.store import KnowledgeEntry

    df = pd.DataFrame({"col1": [1, 2]})
    client = MagicMock()
    knowledge = (
        KnowledgeEntry(key="test_key", value="test_value", context="test"),
    )

    state = AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=knowledge,
        client=client,
        model="test-model",
    )

    assert len(state.knowledge) == 1
    assert state.knowledge[0].key == "test_key"


def test_tool_result_defaults() -> None:
    """ToolResult should have sensible defaults."""
    result = ToolResult(tool_use_id="123", content="test result")

    assert result.tool_use_id == "123"
    assert result.content == "test result"
    assert result.is_error is False


def test_tool_result_with_error() -> None:
    """ToolResult should track errors."""
    result = ToolResult(tool_use_id="456", content="error message", is_error=True)

    assert result.is_error is True


def test_agent_response_defaults() -> None:
    """AgentResponse should have sensible defaults."""
    response = AgentResponse(answer="The answer is 42")

    assert response.answer == "The answer is 42"
    assert response.tool_calls == ()
    assert response.error is None


def test_agent_response_with_tool_calls() -> None:
    """AgentResponse should track tool calls made."""
    tool_calls = (
        {"name": "get_schema", "input": {}},
        {"name": "analyze_data", "input": {"question": "test"}},
    )
    response = AgentResponse(answer="Result", tool_calls=tool_calls)

    assert len(response.tool_calls) == 2
    assert response.tool_calls[0]["name"] == "get_schema"


def test_agent_response_with_error() -> None:
    """AgentResponse should track errors."""
    response = AgentResponse(answer="", error="Max turns exceeded")

    assert response.error == "Max turns exceeded"
