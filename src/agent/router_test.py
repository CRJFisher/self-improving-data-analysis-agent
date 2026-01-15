from unittest.mock import MagicMock

import pandas as pd

from src.agent.router import process_tool_call
from src.agent.state import AgentState


def create_test_state() -> AgentState:
    """Create a test AgentState with sample data."""
    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Revenue": [100, 200, 300],
    })
    return AgentState(
        df=df,
        improvements=({"type": "helper", "content": "revenue calculation"},),
        client=MagicMock(),
        model="test-model",
    )


def test_routes_to_get_schema() -> None:
    """Should route get_schema to handler and return schema info."""
    state = create_test_state()

    result = process_tool_call(state, "tool-123", "get_schema", {})

    assert result.tool_use_id == "tool-123"
    assert result.is_error is False
    assert "Product" in result.content
    assert "Revenue" in result.content


def test_routes_to_analyze_data() -> None:
    """Should route analyze_data to handler."""
    state = create_test_state()

    result = process_tool_call(
        state,
        "tool-456",
        "analyze_data",
        {"question": "What is total revenue?", "approach": "Sum all values"},
    )

    assert result.tool_use_id == "tool-456"
    assert result.is_error is False
    assert "STUB" in result.content
    assert "What is total revenue?" in result.content


def test_routes_to_validate_result() -> None:
    """Should route validate_result to handler."""
    state = create_test_state()

    result = process_tool_call(
        state,
        "tool-789",
        "validate_result",
        {"result": "600", "question": "Total revenue?"},
    )

    assert result.tool_use_id == "tool-789"
    assert result.is_error is False
    assert "STUB" in result.content


def test_routes_to_search_improvements() -> None:
    """Should route search_improvements to handler."""
    state = create_test_state()

    result = process_tool_call(
        state,
        "tool-abc",
        "search_improvements",
        {"query": "revenue"},
    )

    assert result.tool_use_id == "tool-abc"
    assert result.is_error is False
    assert "Found 1 improvements" in result.content


def test_unknown_tool_returns_error() -> None:
    """Should return error for unknown tool."""
    state = create_test_state()

    result = process_tool_call(
        state,
        "tool-err",
        "unknown_tool",
        {},
    )

    assert result.tool_use_id == "tool-err"
    assert result.is_error is True
    assert "Unknown tool" in result.content


def test_handler_exception_returns_error() -> None:
    """Should return error if handler raises exception."""
    state = create_test_state()

    # Pass invalid input that will cause an error in the handler
    # We need to mock a handler to raise an exception
    from unittest.mock import patch

    def raise_error(state, tool_input):
        raise ValueError("Test error")

    with patch("src.agent.router.handlers.handle_get_schema", raise_error):
        result = process_tool_call(state, "tool-exc", "get_schema", {})

    assert result.tool_use_id == "tool-exc"
    assert result.is_error is True
    assert "Error executing get_schema" in result.content
