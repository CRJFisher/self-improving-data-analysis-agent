from pathlib import Path
import tempfile
from unittest.mock import MagicMock

import pandas as pd

from src.agent.router import process_tool_call
from src.agent.state import AgentState
from src.memory.store import Improvements


def create_test_state() -> AgentState:
    """Create a test AgentState with sample data."""
    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Amount": [100.0, 200.0, 300.0],
    })
    return AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        improvements_path=Path(tempfile.gettempdir()) / "test_improvements",
        client=MagicMock(),
        model="test-model",
    )


def test_routes_to_execute_code() -> None:
    """Should route execute_code to handler and execute code."""
    state = create_test_state()

    code = """
def analyze(df):
    return df['Amount'].sum()
"""
    result = process_tool_call(state, "tool-123", "execute_code", {"code": code})

    assert result.tool_use_id == "tool-123"
    assert result.is_error is False
    assert "600" in result.content


def test_execute_code_with_filtering() -> None:
    """Should execute code that filters the dataframe."""
    state = create_test_state()

    code = """
def analyze(df):
    filtered = df[df['Product'] == 'A']
    return filtered['Amount'].sum()
"""
    result = process_tool_call(state, "tool-456", "execute_code", {"code": code})

    assert result.tool_use_id == "tool-456"
    assert result.is_error is False
    assert "100" in result.content


def test_execute_code_returns_error_for_invalid_code() -> None:
    """Should return error for code with syntax errors."""
    state = create_test_state()

    code = """
def analyze(df)
    return df['Amount'].sum()
"""
    result = process_tool_call(state, "tool-789", "execute_code", {"code": code})

    assert result.tool_use_id == "tool-789"
    assert result.is_error is False  # Error is in content, not is_error
    assert "Error" in result.content


def test_execute_code_groupby() -> None:
    """Should execute code with pandas groupby operations."""
    state = create_test_state()

    code = """
def analyze(df):
    return df.groupby('Product')['Amount'].sum().to_dict()
"""
    result = process_tool_call(state, "tool-abc", "execute_code", {"code": code})

    assert result.is_error is False
    # All products should be present
    assert "A" in result.content
    assert "B" in result.content
    assert "C" in result.content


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

    from unittest.mock import patch

    def raise_error(state, tool_input):
        raise ValueError("Test error")

    with patch("src.agent.router.handlers.handle_execute_code", raise_error):
        result = process_tool_call(state, "tool-exc", "execute_code", {"code": "test"})

    assert result.tool_use_id == "tool-exc"
    assert result.is_error is True
    assert "Error executing execute_code" in result.content


def test_empty_code_returns_error() -> None:
    """Should return error for empty code."""
    state = create_test_state()

    result = process_tool_call(state, "tool-empty", "execute_code", {"code": ""})

    assert result.is_error is False  # Error is in content
    assert "Error" in result.content
