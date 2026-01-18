"""End-to-end tests for the learning loop.

These tests:
1. Test the learning loop in isolation using captured trajectories
2. Use LLM-as-judge evaluation for helper quality assessment

Requires ANTHROPIC_API_KEY environment variable.
"""

import os
from pathlib import Path

import anthropic
import pytest

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent
from src.agent.state import AgentState
from src.agent.trajectory import get_tool_calls, had_error
from src.config import Config
from src.evaluation.evaluator import (
    evaluate_learning_loop_result,
    extract_percentage_with_sign,
)
from src.memory.store import load_improvements


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("ANTHROPIC_API_KEY") is None,
        reason="ANTHROPIC_API_KEY not set",
    ),
]

# Trajectories where descriptions say "MUST be created" - require helpers
NAMES_REQUIRING_HELPERS = {
    "error_then_recovery",  # "A helper MUST be created for column discovery"
    "empty_result",  # "A helper MUST be created for pre-validating filter values"
    "invalid_product",  # "A helper MUST be created to validate categorical values"
}


class TestLearningLoop:
    """Tests for the learning loop in isolation using captured trajectories."""

    @pytest.fixture
    def agent_state(self, temp_improvements_dir: Path) -> AgentState:
        """Create agent state with temporary improvements directory."""
        config = Config(
            claude_model="claude-haiku-4-5",
            improvements_path=str(temp_improvements_dir),
            _env_file=None,  # pyright: ignore[reportCallIssue]
        )
        return create_agent(config)

    @pytest.mark.parametrize(
        "trajectory_name",
        [
            "error_then_recovery",
            "success_no_error",
            "empty_result",
            "complex_calculation",
            "invalid_product",
            "yoy_growth",
            "with_correction",
            "with_clarification",
            "follow_on_question",
        ],
    )
    def test_learning_loop_all_trajectories(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
        trajectory_name: str,
    ) -> None:
        """Parametrized test for all trajectory types."""
        from e2e_tests.fixtures.trajectories import ALL_TRAJECTORIES

        # Find trajectory and expected description by name
        trajectory = None
        expected_description = ""
        for name, traj, description in ALL_TRAJECTORIES:
            if name == trajectory_name:
                trajectory = traj
                expected_description = description
                break

        assert trajectory is not None, f"Unknown trajectory: {trajectory_name}"

        result = run_learning_loop(agent_state, trajectory)

        # Deterministic assertions for "MUST" trajectories
        if trajectory_name in NAMES_REQUIRING_HELPERS:
            assert len(result.helpers_created) > 0, (
                f"Trajectory {trajectory_name} description says MUST create helpers "
                f"but got none"
            )

            # Verify helpers were persisted
            improvements = load_improvements(temp_improvements_dir)
            assert len(improvements.helpers) > 0, (
                f"Helpers should be persisted for {trajectory_name}"
            )

        # Validate iteration bounds
        assert result.iterations_used <= 5, "Should not exceed max iterations"

        # For error trajectories, verify retry trajectory improved
        if had_error(trajectory) and result.final_trajectory:
            original_tool_calls = get_tool_calls(trajectory)
            final_tool_calls = get_tool_calls(result.final_trajectory)

            original_error_count = sum(1 for tc in original_tool_calls if tc.is_error)
            final_error_count = sum(1 for tc in final_tool_calls if tc.is_error)

            # Retry should have same or fewer errors
            assert final_error_count <= original_error_count, (
                f"Retry should not increase errors: "
                f"{original_error_count} -> {final_error_count}"
            )

            print(f"Error reduction: {original_error_count} -> {final_error_count}")
            print(f"Tool call change: {len(original_tool_calls)} -> {len(final_tool_calls)}")

        # LLM-as-judge evaluation for quality assessment
        evaluation = evaluate_learning_loop_result(
            client,
            trajectory,
            result,
            temp_improvements_dir,
            expected_description,
        )

        print(f"\n[{trajectory_name}] Evaluation: {evaluation.verdict}")
        print(f"Helpers created: {list(result.helpers_created)}")
        print(f"Reasoning: {evaluation.reasoning}")

        # All trajectories should achieve 'success' verdict
        # 'needs_improvement' means the helper quality wasn't good enough
        assert evaluation.verdict == "success", (
            f"Trajectory {trajectory_name} got verdict '{evaluation.verdict}': "
            f"{evaluation.reasoning}"
        )

    @pytest.mark.parametrize(
        "trajectory_name,failure_description",
        [
            ("operating_margin_missing_opex", "Missing OPEX in formula"),
            ("operating_margin_wrong_revenue", "Wrong revenue line item"),
        ],
    )
    def test_learning_loop_fixes_operating_margin_and_transfers(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
        trajectory_name: str,
        failure_description: str,
    ) -> None:
        """Test that learning loop fixes margin calculation and knowledge transfers.

        This tests Q5 from agent_loop_test.py failure modes. Simulates:
        1. Agent gets "highest operating margin?" WRONG (captured trajectory)
        2. Learning loop creates/updates helper for margin calculation
        3. Agent gets SIMILAR question correct with live API call

        Tests multiple failure modes:
        - Missing OPEX: Uses gross margin formula instead of operating margin
        - Wrong revenue: Uses Gross Revenue instead of Net Revenue

        Expected: All operating margins in Q3 2023 are NEGATIVE (around -22% to -28%).
        """
        from e2e_tests.fixtures.trajectories import (
            DESCRIPTIONS,
            OPERATING_MARGIN_TRAJECTORIES,
        )
        from src.agent.loop import reload_agent_state, run_agent_with_trajectory

        trajectory = OPERATING_MARGIN_TRAJECTORIES[trajectory_name]
        expected_description = DESCRIPTIONS[trajectory_name]

        # Phase 1: Run learning loop on the failure trajectory
        print(f"\n[{failure_description}] Running learning loop...")
        result = run_learning_loop(agent_state, trajectory)

        # Evaluate with LLM
        evaluation = evaluate_learning_loop_result(
            client,
            trajectory,
            result,
            temp_improvements_dir,
            expected_description,
        )

        print(f"Evaluation: {evaluation.verdict}")
        print(f"Helpers created: {list(result.helpers_created)}")
        print(f"Reasoning: {evaluation.reasoning}")

        # Verify learning loop didn't fail completely
        assert evaluation.verdict != "failed", (
            f"Learning loop failed for {failure_description}: {evaluation.reasoning}"
        )

        # Phase 2: Reload state with new helpers
        updated_state = reload_agent_state(agent_state)

        # Phase 3: Ask SIMILAR but different question
        similar_question = "What was the operating margin for Product B in Q3 2023?"
        print(f"\nTesting transfer with: {similar_question}")
        response, _ = run_agent_with_trajectory(
            updated_state, similar_question, max_turns=7, learning_mode=True
        )

        # Validate answer
        assert response.error is None, f"Agent error: {response.error}"
        assert response.answer, "Expected non-empty answer"

        # Expected: negative margin (all products have negative operating margins in Q3 2023)
        percentages = extract_percentage_with_sign(response.answer)
        margin_candidates = [p for p in percentages if abs(p) < 100 and abs(p) > 1]

        print(f"Answer: {response.answer[:200]}...")
        print(f"Extracted percentages: {percentages}")
        print(f"Margin candidates: {margin_candidates}")

        assert any(p < 0 for p in margin_candidates), (
            f"[{failure_description}] Expected negative percentage for operating margin, "
            f"but got: {margin_candidates}. Answer: {response.answer[:300]}"
        )
