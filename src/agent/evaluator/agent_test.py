"""Tests for the Evaluator Agent."""

from typing import Literal
from unittest.mock import MagicMock, Mock

from src.agent.evaluator.agent import (
    EvaluatorResponse,
    run_evaluator,
)
from src.agent.trajectory import AgentOutput, ToolCall, Trajectory, UserInput
from src.memory.store import Helper, PendingHelper, PendingImprovements


def make_trajectory(
    question: str = "test question",
    final_answer: str = "test answer",
    code_executed: str = "",
) -> Trajectory:
    """Create a Trajectory for testing using the message list format."""
    messages: list[UserInput | ToolCall | AgentOutput] = [UserInput(content=question)]

    if code_executed:
        messages.append(
            ToolCall(
                name="execute_code",
                input={"code": code_executed},
                result="Result: test result",
            )
        )

    messages.append(AgentOutput(content=final_answer))

    return Trajectory(messages=tuple(messages))


def make_pending_improvements(
    helpers_created: tuple[str, ...] = (),
    helpers_updated: tuple[str, ...] = (),
) -> PendingImprovements:
    """Create PendingImprovements for testing."""
    pending_helpers = []
    for name in helpers_created:
        helper = Helper(
            name=name,
            category="processing",
            code=f"def {name}(): pass",
            description=f"Test helper {name}",
            triggered_by="test",
        )
        pending_helpers.append(PendingHelper(helper=helper, is_update=False))
    for name in helpers_updated:
        helper = Helper(
            name=name,
            category="processing",
            code=f"def {name}(): pass",
            description=f"Test helper {name}",
            triggered_by="test",
        )
        pending_helpers.append(PendingHelper(helper=helper, is_update=True))
    return PendingImprovements(pending_helpers=tuple(pending_helpers))


def make_mock_client(
    decision: Literal["PERSIST_AND_STOP", "RERUN_TOOL_EDITOR"],
    reason: str,
    suggestion_for_improvement: str | None = None,
) -> MagicMock:
    """Create a mock Anthropic client that returns the given decision."""
    client = MagicMock()
    mock_response = Mock()
    mock_response.parsed_output = EvaluatorResponse(
        decision=decision,
        reason=reason,
        suggestion_for_improvement=suggestion_for_improvement,
    )
    client.beta.messages.parse.return_value = mock_response
    return client


def test_run_evaluator_returns_persist_and_stop_when_max_iterations_reached() -> None:
    """Should return PERSIST_AND_STOP without calling LLM when at max iterations."""
    client = MagicMock()
    original = make_trajectory()
    retry = make_trajectory(final_answer="improved answer")
    pending = make_pending_improvements(helpers_created=("helper1",))

    result = run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=3,
        max_iterations=3,
    )

    assert result.decision == "PERSIST_AND_STOP"
    assert "Maximum iterations" in result.reason
    client.beta.messages.parse.assert_not_called()


def test_run_evaluator_calls_llm_when_helpers_created() -> None:
    """Should call LLM when helpers were created."""
    client = make_mock_client("PERSIST_AND_STOP", "Retry shows improvement")
    original = make_trajectory()
    retry = make_trajectory(final_answer="improved answer")
    pending = make_pending_improvements(helpers_created=("calculate_total",))

    result = run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    assert result.decision == "PERSIST_AND_STOP"
    assert result.reason == "Retry shows improvement"
    client.beta.messages.parse.assert_called_once()


def test_run_evaluator_calls_llm_when_helpers_updated() -> None:
    """Should call LLM when helpers were updated."""
    client = make_mock_client("RERUN_TOOL_EDITOR", "Helper not used", "Rename helper to match use case")
    original = make_trajectory()
    retry = make_trajectory(final_answer="same answer")
    pending = make_pending_improvements(helpers_updated=("existing_helper",))

    result = run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    assert result.decision == "RERUN_TOOL_EDITOR"
    assert result.reason == "Helper not used"
    assert result.suggestion_for_improvement == "Rename helper to match use case"
    client.beta.messages.parse.assert_called_once()


def test_run_evaluator_uses_structured_outputs_beta() -> None:
    """Should use the structured outputs beta feature."""
    client = make_mock_client("PERSIST_AND_STOP", "Done")
    original = make_trajectory()
    retry = make_trajectory()
    pending = make_pending_improvements(helpers_created=("helper",))

    run_evaluator(
        client=client,
        model="claude-sonnet-4-5",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    call_kwargs = client.beta.messages.parse.call_args.kwargs
    assert call_kwargs["model"] == "claude-sonnet-4-5"
    assert "structured-outputs-2025-11-13" in call_kwargs["betas"]
    assert call_kwargs["output_format"] == EvaluatorResponse


def test_run_evaluator_handles_none_parsed_output() -> None:
    """Should return PERSIST_AND_STOP when parsed_output is None (e.g., refusal)."""
    client = MagicMock()
    mock_response = Mock()
    mock_response.parsed_output = None
    client.beta.messages.parse.return_value = mock_response

    original = make_trajectory()
    retry = make_trajectory()
    pending = make_pending_improvements(helpers_created=("helper",))

    result = run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    assert result.decision == "PERSIST_AND_STOP"
    assert "Could not parse" in result.reason


def test_run_evaluator_includes_both_trajectories_in_context() -> None:
    """Should include both original and retry trajectories in the LLM context."""
    client = make_mock_client("PERSIST_AND_STOP", "Done")
    original = make_trajectory(question="original question", final_answer="original answer")
    retry = make_trajectory(question="original question", final_answer="improved answer")
    pending = make_pending_improvements(helpers_created=("helper",))

    run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    call_kwargs = client.beta.messages.parse.call_args.kwargs
    context = call_kwargs["messages"][0]["content"]
    assert "ORIGINAL TRAJECTORY" in context
    assert "RETRY TRAJECTORY" in context
    assert "original answer" in context
    assert "improved answer" in context


def test_run_evaluator_includes_pending_helpers_in_context() -> None:
    """Should include pending helpers in the LLM context."""
    client = make_mock_client("PERSIST_AND_STOP", "Done")
    original = make_trajectory()
    retry = make_trajectory()
    pending = make_pending_improvements(helpers_created=("my_helper",))

    run_evaluator(
        client=client,
        model="test-model",
        original_trajectory=original,
        retry_trajectory=retry,
        pending_improvements=pending,
        iteration=1,
        max_iterations=3,
    )

    call_kwargs = client.beta.messages.parse.call_args.kwargs
    context = call_kwargs["messages"][0]["content"]
    assert "my_helper" in context
    assert "Pending Helpers" in context


def test_evaluator_prompt_recognizes_inline_logic_as_success() -> None:
    """The evaluator prompt should recognize inline logic as success."""
    from src.agent.evaluator.agent import EVALUATOR_SYSTEM_PROMPT

    # Check that the prompt explicitly states helper calls are not required
    assert "does NOT require calling the helper" in EVALUATOR_SYSTEM_PROMPT
    # Check that inline implementation is mentioned
    assert "inline" in EVALUATOR_SYSTEM_PROMPT.lower()
    # Check focus on outcomes not mechanics
    assert "OUTCOMES" in EVALUATOR_SYSTEM_PROMPT or "outcomes" in EVALUATOR_SYSTEM_PROMPT.lower()
