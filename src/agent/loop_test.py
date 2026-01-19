from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.agent.loop import run_agent_with_trajectory, create_agent
from src.agent.state import AgentState
from src.memory.store import Improvements, KnowledgeEntry


def create_test_state(mock_client: MagicMock) -> AgentState:
    """Create a test AgentState with sample data."""
    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Revenue": [100, 200, 300],
    })
    return AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=(),
        client=mock_client,
        model="test-model",
    )


def create_mock_text_response(text: str) -> MagicMock:
    """Create a mock response with just text (end_turn)."""
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = text

    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [text_block]
    return response


def create_mock_tool_use_response(tool_name: str, tool_input: dict) -> MagicMock:
    """Create a mock response with a tool use."""
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.id = f"tool-{tool_name}"
    tool_block.name = tool_name
    tool_block.input = tool_input

    response = MagicMock()
    response.stop_reason = "tool_use"
    response.content = [tool_block]
    return response


def test_run_agent_simple_response() -> None:
    """Agent should return text response directly."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response(
        "The answer is 42."
    )
    state = create_test_state(mock_client)

    response, _ = run_agent_with_trajectory(state, "What is the meaning of life?")

    assert response.answer == "The answer is 42."
    assert response.error is None
    assert response.tool_calls == ()


def test_run_agent_with_tool_call() -> None:
    """Agent should process tool calls and return final answer."""
    mock_client = MagicMock()

    # First call returns tool use, second returns text
    mock_client.messages.create.side_effect = [
        create_mock_tool_use_response("get_schema", {}),
        create_mock_text_response("Based on the schema, the answer is X."),
    ]
    state = create_test_state(mock_client)

    response, _ = run_agent_with_trajectory(state, "Tell me about the data.")

    assert response.answer == "Based on the schema, the answer is X."
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0]["name"] == "get_schema"


def test_run_agent_max_turns_exceeded() -> None:
    """Agent should return error if max turns exceeded."""
    mock_client = MagicMock()

    # Always return tool use, never end
    mock_client.messages.create.return_value = create_mock_tool_use_response(
        "get_schema", {}
    )
    state = create_test_state(mock_client)

    response, _ = run_agent_with_trajectory(state, "Question?", max_turns=3)

    assert response.error == "Max turns exceeded without final response"
    assert response.answer == ""


def test_run_agent_multiple_tool_calls() -> None:
    """Agent should handle multiple tool calls in sequence."""
    mock_client = MagicMock()

    mock_client.messages.create.side_effect = [
        create_mock_tool_use_response("get_schema", {}),
        create_mock_tool_use_response("analyze_data", {"question": "Q", "approach": "A"}),
        create_mock_text_response("Final answer."),
    ]
    state = create_test_state(mock_client)

    response, _ = run_agent_with_trajectory(state, "Complex question")

    assert response.answer == "Final answer."
    assert len(response.tool_calls) == 2
    assert response.tool_calls[0]["name"] == "get_schema"
    assert response.tool_calls[1]["name"] == "analyze_data"


def test_create_agent_loads_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_agent should load CSV and create client."""
    from src.config import Config

    # Create a temporary CSV file
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("col1,col2\n1,a\n2,b\n")
        temp_path = f.name

    try:
        config = Config(
            data_path=temp_path,
            _env_file=None,  # pyright: ignore[reportCallIssue]
        )

        with patch("src.agent.loop.anthropic.Anthropic") as mock_anthropic:
            mock_anthropic.return_value = MagicMock()
            state = create_agent(config)

        assert len(state.df) == 2
        assert list(state.df.columns) == ["col1", "col2"]
        assert state.model == "claude-haiku-4-5"
        assert state.knowledge == ()  # Starts empty
        assert state.improvements.helpers == ()  # Starts empty
    finally:
        os.unlink(temp_path)


# =============================================================================
# Learning mode tests
# =============================================================================


def create_test_state_with_helpers(mock_client: MagicMock) -> AgentState:
    """Create a test AgentState with sample data and helpers."""
    from src.memory.store import Helper

    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Revenue": [100, 200, 300],
    })
    helper = Helper(
        name="get_products",
        category="discovery",
        code='def get_products(df):\n    """Get all products."""\n    return df["Product"].unique().tolist()',
        description="Get all product names",
        triggered_by="test",
    )
    return AgentState(
        df=df,
        improvements=Improvements(helpers=(helper,)),
        knowledge=(),
        client=mock_client,
        model="test-model",
    )


def test_learning_mode_false_uses_standard_tools() -> None:
    """With learning_mode=False, only standard tools should be available."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")
    state = create_test_state_with_helpers(mock_client)

    run_agent_with_trajectory(state, "Question?", learning_mode=False)

    # Check that the API was called with only standard tools
    call_args = mock_client.messages.create.call_args
    tools = call_args.kwargs["tools"]
    tool_names = [t["name"] for t in tools]
    assert "execute_code" in tool_names
    assert "get_products" not in tool_names  # Helper not included in vanilla mode


def test_learning_mode_true_includes_helper_tools() -> None:
    """With learning_mode=True, helper tools should be included."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")
    state = create_test_state_with_helpers(mock_client)

    run_agent_with_trajectory(state, "Question?", learning_mode=True)

    # Check that the API was called with helper tools
    call_args = mock_client.messages.create.call_args
    tools = call_args.kwargs["tools"]
    tool_names = [t["name"] for t in tools]
    assert "execute_code" in tool_names
    assert "get_products" in tool_names  # Helper name used directly (no prefix)


def test_learning_mode_true_no_helpers_works() -> None:
    """With learning_mode=True but no helpers, should work with standard tools."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")
    state = create_test_state(mock_client)  # No helpers

    run_agent_with_trajectory(state, "Question?", learning_mode=True)

    # Check that the API was called with only standard tools
    call_args = mock_client.messages.create.call_args
    tools = call_args.kwargs["tools"]
    tool_names = [t["name"] for t in tools]
    assert "execute_code" in tool_names
    # Only execute_code should be present (no helpers defined)
    assert len(tool_names) == 1


# =============================================================================
# System prompt tests - knowledge leakage prevention
# =============================================================================


def create_test_state_with_knowledge(mock_client: MagicMock) -> AgentState:
    """Create a test AgentState with knowledge entries."""
    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Revenue": [100, 200, 300],
    })

    # Create knowledge entry directly in state (in-memory)
    knowledge = (
        KnowledgeEntry(key="secret_knowledge", value="secret_value", context="test"),
    )

    return AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=knowledge,
        client=mock_client,
        model="test-model",
    )


def test_learning_mode_false_excludes_knowledge_from_prompt() -> None:
    """With learning_mode=False, knowledge should NOT appear in system prompt."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")
    state = create_test_state_with_knowledge(mock_client)

    run_agent_with_trajectory(state, "Question?", learning_mode=False)

    # Check that the system prompt does NOT contain knowledge
    call_args = mock_client.messages.create.call_args
    system_prompt = call_args.kwargs["system"]
    assert "secret_knowledge" not in system_prompt
    assert "secret_value" not in system_prompt
    assert "Known Domain Knowledge" not in system_prompt


def test_learning_mode_true_includes_knowledge_in_prompt() -> None:
    """With learning_mode=True, knowledge should appear in system prompt."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")
    state = create_test_state_with_knowledge(mock_client)

    run_agent_with_trajectory(state, "Question?", learning_mode=True)

    # Check that the system prompt contains knowledge
    call_args = mock_client.messages.create.call_args
    system_prompt = call_args.kwargs["system"]
    assert "secret_knowledge" in system_prompt
    assert "secret_value" in system_prompt
    assert "Known Domain Knowledge" in system_prompt


def test_empty_knowledge_excludes_section_from_prompt() -> None:
    """With empty knowledge, the knowledge section should NOT appear in prompt."""
    mock_client = MagicMock()
    mock_client.messages.create.return_value = create_mock_text_response("Answer")

    df = pd.DataFrame({
        "Product": ["A", "B"],
        "Revenue": [100, 200],
    })
    state = AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=(),  # Empty knowledge
        client=mock_client,
        model="test-model",
    )

    run_agent_with_trajectory(state, "Question?", learning_mode=True)

    # Check that the system prompt does NOT contain knowledge section
    call_args = mock_client.messages.create.call_args
    system_prompt = call_args.kwargs["system"]
    assert "Known Domain Knowledge" not in system_prompt
