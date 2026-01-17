"""Unit tests for the learning loop."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src.agent.evaluator import EvaluatorDecision
from src.agent.learning_loop import run_learning_loop
from src.agent.loop import AgentResponse
from src.agent.state import AgentState
from src.agent.trajectory import (
    AgentOutput,
    ToolCall,
    Trajectory,
    TrajectoryWithImprovements,
    UserInput,
)
from src.memory.store import (
    Helper,
    Improvements,
    PendingHelper,
    PendingImprovements,
    load_improvements,
)


def create_test_state(improvements_path: Path) -> AgentState:
    """Create a test AgentState with sample data."""
    df = pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Revenue": [100, 200, 300],
    })
    return AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        improvements_path=improvements_path,
        client=MagicMock(),
        model="test-model",
    )


def create_sample_trajectory() -> Trajectory:
    """Create a sample trajectory for testing."""
    return Trajectory(
        messages=(
            UserInput(content="What is the revenue for Product A?"),
            ToolCall(
                name="execute_code",
                input={"code": "df[df['Product'] == 'A']['Revenue'].sum()"},
                result="100",
                is_error=False,
            ),
            AgentOutput(content="The revenue for Product A is $100."),
        ),
        error=None,
    )


def create_helper(name: str) -> Helper:
    """Create a test helper."""
    return Helper(
        name=name,
        category="processing",
        code=f"def {name}(df): pass",
        description=f"Test helper {name}",
        triggered_by="test",
    )


def test_helpers_preserved_when_second_iteration_produces_nothing() -> None:
    """Iteration 1 helpers should survive when iteration 2 produces nothing.

    Scenario:
    - Iteration 1: tool-editor creates helper "validate_product"
    - Iteration 1: evaluator says RERUN_TOOL_EDITOR
    - Iteration 2: tool-editor creates nothing (satisfied with existing)
    - Iteration 2: evaluator says PERSIST_AND_STOP

    Expected: "validate_product" should be persisted to disk
    Bug: Currently the helper is lost because only iteration 2's empty pending is persisted
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        improvements_path = Path(tmpdir)
        state = create_test_state(improvements_path)
        trajectory = create_sample_trajectory()

        # Create the helper that iteration 1 will produce
        helper = create_helper("validate_product")
        pending_with_helper = PendingImprovements(
            pending_helpers=(PendingHelper(helper=helper, is_update=False),)
        )
        pending_empty = PendingImprovements(pending_helpers=())

        # Mock run_tool_editor: iteration 1 creates helper, iteration 2 creates nothing
        iteration_count = 0

        def mock_run_tool_editor(*args, **kwargs) -> TrajectoryWithImprovements:
            nonlocal iteration_count
            iteration_count += 1
            if iteration_count == 1:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_with_helper,
                )
            else:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_empty,
                )

        # Mock run_evaluator: iteration 1 says RERUN, iteration 2 says PERSIST
        evaluator_call_count = 0

        def mock_run_evaluator(*args, **kwargs) -> EvaluatorDecision:
            nonlocal evaluator_call_count
            evaluator_call_count += 1
            if evaluator_call_count == 1:
                return EvaluatorDecision(
                    decision="RERUN_TOOL_EDITOR",
                    reason="Helper wasn't used in retry code",
                    suggestion_for_improvement="Use the helper in your analysis",
                )
            else:
                return EvaluatorDecision(
                    decision="PERSIST_AND_STOP",
                    reason="Learning successful",
                )

        # Mock run_agent_with_trajectory for the retry phase
        def mock_run_agent(*args, **kwargs) -> tuple[AgentResponse, Trajectory]:
            return (
                AgentResponse(answer="The answer is...", error=None, tool_calls=()),
                trajectory,
            )

        with patch("src.agent.learning_loop.run_tool_editor", side_effect=mock_run_tool_editor):
            with patch("src.agent.learning_loop.run_evaluator", side_effect=mock_run_evaluator):
                with patch("src.agent.learning_loop.run_agent_with_trajectory", side_effect=mock_run_agent):
                    result = run_learning_loop(state, trajectory, max_iterations=5)

        # Verify the helper from iteration 1 was persisted
        improvements = load_improvements(improvements_path)

        # This is the assertion that should FAIL with the current bug
        assert len(improvements.helpers) == 1, (
            f"Expected 1 helper to be persisted, got {len(improvements.helpers)}. "
            "Helpers from iteration 1 were lost when iteration 2 produced nothing."
        )
        assert improvements.helpers[0].name == "validate_product"

        # Verify the result reports the helper was created
        assert "validate_product" in result.helpers_created


def test_helpers_accumulated_across_multiple_iterations() -> None:
    """Helpers from multiple iterations should all be persisted.

    Scenario:
    - Iteration 1: creates helper "helper_a"
    - Iteration 1: evaluator says RERUN_TOOL_EDITOR
    - Iteration 2: creates helper "helper_b"
    - Iteration 2: evaluator says PERSIST_AND_STOP

    Expected: Both "helper_a" and "helper_b" should be persisted
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        improvements_path = Path(tmpdir)
        state = create_test_state(improvements_path)
        trajectory = create_sample_trajectory()

        helper_a = create_helper("helper_a")
        helper_b = create_helper("helper_b")
        pending_a = PendingImprovements(
            pending_helpers=(PendingHelper(helper=helper_a, is_update=False),)
        )
        pending_b = PendingImprovements(
            pending_helpers=(PendingHelper(helper=helper_b, is_update=False),)
        )

        iteration_count = 0

        def mock_run_tool_editor(*args, **kwargs) -> TrajectoryWithImprovements:
            nonlocal iteration_count
            iteration_count += 1
            if iteration_count == 1:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_a,
                )
            else:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_b,
                )

        evaluator_call_count = 0

        def mock_run_evaluator(*args, **kwargs) -> EvaluatorDecision:
            nonlocal evaluator_call_count
            evaluator_call_count += 1
            if evaluator_call_count == 1:
                return EvaluatorDecision(
                    decision="RERUN_TOOL_EDITOR",
                    reason="Needs improvement",
                    suggestion_for_improvement="Add more validation",
                )
            else:
                return EvaluatorDecision(
                    decision="PERSIST_AND_STOP",
                    reason="Learning successful",
                )

        def mock_run_agent(*args, **kwargs) -> tuple[AgentResponse, Trajectory]:
            return (
                AgentResponse(answer="The answer is...", error=None, tool_calls=()),
                trajectory,
            )

        with patch("src.agent.learning_loop.run_tool_editor", side_effect=mock_run_tool_editor):
            with patch("src.agent.learning_loop.run_evaluator", side_effect=mock_run_evaluator):
                with patch("src.agent.learning_loop.run_agent_with_trajectory", side_effect=mock_run_agent):
                    run_learning_loop(state, trajectory, max_iterations=5)

        improvements = load_improvements(improvements_path)

        # Both helpers should be persisted
        assert len(improvements.helpers) == 2, (
            f"Expected 2 helpers to be persisted, got {len(improvements.helpers)}. "
            f"Helpers: {[h.name for h in improvements.helpers]}"
        )
        helper_names = {h.name for h in improvements.helpers}
        assert "helper_a" in helper_names
        assert "helper_b" in helper_names


def test_later_iteration_helper_updates_earlier_one() -> None:
    """If iteration 2 creates a helper with the same name, it should replace iteration 1's version.

    Scenario:
    - Iteration 1: creates helper "calculate_margin" (version 1)
    - Iteration 1: evaluator says RERUN_TOOL_EDITOR
    - Iteration 2: creates helper "calculate_margin" (version 2 - improved)
    - Iteration 2: evaluator says PERSIST_AND_STOP

    Expected: Only the version 2 helper should be persisted (not duplicates)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        improvements_path = Path(tmpdir)
        state = create_test_state(improvements_path)
        trajectory = create_sample_trajectory()

        helper_v1 = Helper(
            name="calculate_margin",
            category="processing",
            code="def calculate_margin(df): return 'v1'",
            description="Version 1",
            triggered_by="test",
        )
        helper_v2 = Helper(
            name="calculate_margin",
            category="processing",
            code="def calculate_margin(df): return 'v2'",
            description="Version 2 - improved",
            triggered_by="test",
        )
        pending_v1 = PendingImprovements(
            pending_helpers=(PendingHelper(helper=helper_v1, is_update=False),)
        )
        pending_v2 = PendingImprovements(
            pending_helpers=(PendingHelper(helper=helper_v2, is_update=True),)
        )

        iteration_count = 0

        def mock_run_tool_editor(*args, **kwargs) -> TrajectoryWithImprovements:
            nonlocal iteration_count
            iteration_count += 1
            if iteration_count == 1:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_v1,
                )
            else:
                return TrajectoryWithImprovements(
                    trajectory=trajectory,
                    pending_improvements=pending_v2,
                )

        evaluator_call_count = 0

        def mock_run_evaluator(*args, **kwargs) -> EvaluatorDecision:
            nonlocal evaluator_call_count
            evaluator_call_count += 1
            if evaluator_call_count == 1:
                return EvaluatorDecision(
                    decision="RERUN_TOOL_EDITOR",
                    reason="Formula needs fixing",
                    suggestion_for_improvement="Fix the margin formula",
                )
            else:
                return EvaluatorDecision(
                    decision="PERSIST_AND_STOP",
                    reason="Learning successful",
                )

        def mock_run_agent(*args, **kwargs) -> tuple[AgentResponse, Trajectory]:
            return (
                AgentResponse(answer="The answer is...", error=None, tool_calls=()),
                trajectory,
            )

        with patch("src.agent.learning_loop.run_tool_editor", side_effect=mock_run_tool_editor):
            with patch("src.agent.learning_loop.run_evaluator", side_effect=mock_run_evaluator):
                with patch("src.agent.learning_loop.run_agent_with_trajectory", side_effect=mock_run_agent):
                    run_learning_loop(state, trajectory, max_iterations=5)

        improvements = load_improvements(improvements_path)

        # Only one helper should be persisted (no duplicates)
        assert len(improvements.helpers) == 1, (
            f"Expected 1 helper (no duplicates), got {len(improvements.helpers)}"
        )
        # It should be the v2 version
        assert "v2" in improvements.helpers[0].code, (
            "Expected v2 version of helper to be persisted"
        )
