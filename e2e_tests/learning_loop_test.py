"""End-to-end tests for the learning loop.

These tests:
1. Test the learning loop in isolation using captured trajectories
2. Use LLM-as-judge evaluation for helper quality assessment

Requires ANTHROPIC_API_KEY environment variable.
"""

import os
from pathlib import Path
from typing import Literal

import anthropic
import pytest
from pydantic import BaseModel

from src.agent.learning_loop import LearningLoopResult, run_learning_loop
from src.agent.loop import create_agent
from src.agent.state import AgentState
from src.agent.trajectory import (
    ToolCall,
    Trajectory,
    get_question,
    get_tool_calls,
    had_error,
    had_recovery,
)
from src.config import Config
from src.memory.store import load_improvements, load_knowledge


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


EvaluationVerdict = Literal["failed", "needs_improvement", "success"]


class LearningLoopEvaluation(BaseModel):
    """Evaluation of a learning loop execution."""

    verdict: EvaluationVerdict
    helper_created: bool
    helper_quality: str
    helper_relevance: str
    reasoning: str


def evaluate_learning_loop_result(
    client: anthropic.Anthropic,
    trajectory: Trajectory,
    learning_result: LearningLoopResult,
    improvements_path: Path,
    expected_description: str,
) -> LearningLoopEvaluation:
    """Use Claude to evaluate whether the learning loop produced good helpers.

    Args:
        client: Anthropic client
        trajectory: The original trajectory that was analyzed
        learning_result: The result from the learning loop
        improvements_path: Path to load created helpers
        expected_description: Description of expected learning outcome for this trajectory

    Returns:
        LearningLoopEvaluation with verdict and reasoning
    """
    # Load any created helpers to show their code
    improvements = load_improvements(improvements_path)
    helper_code = ""
    for helper in improvements.helpers:
        if helper.name in learning_result.helpers_created:
            helper_code += f"\n--- {helper.name} ---\n{helper.code}\n"

    # Load any saved knowledge entries
    knowledge_entries = load_knowledge(improvements_path)
    knowledge_text = ""
    for entry in knowledge_entries:
        knowledge_text += f"\n- {entry.key}: {entry.value}"

    question = get_question(trajectory)
    tool_calls = get_tool_calls(trajectory)

    prompt = f"""Evaluate this learning loop execution.

ORIGINAL TRAJECTORY:
Question: {question}
Had Error: {had_error(trajectory)}
Had Recovery Pattern: {had_recovery(trajectory)}

ERROR CONTEXT:
{_format_error_context(trajectory)}

TOOL CALLS:
{_format_tool_calls_for_evaluation(tool_calls)}

EXPECTED LEARNING OUTCOME:
{expected_description.strip()}

ACTUAL LEARNING OUTPUT:
Helpers Created: {list(learning_result.helpers_created)}
Helper Code:
{helper_code if helper_code else "No helpers were created."}

Knowledge Saved:
{knowledge_text if knowledge_text else "No knowledge entries were saved."}

EVALUATION:
Judge the actual output against the EXPECTED LEARNING OUTCOME above.

- "success": Meets the expected outcome criteria
- "needs_improvement": Partially meets criteria but has issues
- "failed": Required helper not created (when description says "MUST"), OR helper doesn't address the pattern

Respond with a JSON object:
{{
    "verdict": "success" | "needs_improvement" | "failed",
    "helper_created": true | false,
    "helper_quality": "assessment of helper code quality if created",
    "helper_relevance": "does it address the expected pattern?",
    "reasoning": "why this verdict?"
}}"""

    response = client.beta.messages.parse(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        betas=["structured-outputs-2025-11-13"],
        messages=[{"role": "user", "content": prompt}],
        output_format=LearningLoopEvaluation,
    )

    if response.parsed_output is None:
        return LearningLoopEvaluation(
            verdict="needs_improvement",
            helper_created=bool(learning_result.helpers_created),
            helper_quality="Unable to parse evaluation",
            helper_relevance="Unknown",
            reasoning=f"Model response incomplete: stop_reason={response.stop_reason}",
        )

    return response.parsed_output


def _format_tool_calls_for_evaluation(tool_calls: tuple[ToolCall, ...]) -> str:
    """Format tool calls for the evaluation prompt."""
    lines = []
    for i, tc in enumerate(tool_calls, 1):
        code = tc.input.get("code", "")[:300] if isinstance(tc.input, dict) else str(tc.input)[:300]
        result = tc.result[:200] if tc.result else "None"
        lines.append(f"{i}. {tc.name} (error={tc.is_error})")
        lines.append(f"   Code: {code}...")
        lines.append(f"   Result: {result}...")
    return "\n".join(lines)


def _format_error_context(trajectory: Trajectory) -> str:
    """Format detailed error context for evaluation prompt.

    Shows both:
    - Trajectory-level DetectedError (from error detection)
    - Tool call errors (is_error=True on individual calls)
    """
    lines = []

    # Trajectory-level error (DetectedError from error detection)
    if trajectory.error:
        lines.append(f"Detected Error Type: {trajectory.error.error_type}")
        lines.append(f"Error Message: {trajectory.error.message}")
        if trajectory.error.code_executed:
            lines.append(f"Code That Failed:\n{trajectory.error.code_executed[:500]}")
        if trajectory.error.result_content:
            lines.append(f"Error Output:\n{trajectory.error.result_content[:300]}")
    else:
        lines.append("Detected Error: None")

    # Tool call errors (is_error=True on individual calls)
    tool_calls = get_tool_calls(trajectory)
    error_calls = [tc for tc in tool_calls if tc.is_error]
    lines.append(f"\nTool Calls With Errors: {len(error_calls)} of {len(tool_calls)}")
    for tc in error_calls:
        lines.append(f"  - {tc.name}: {tc.result[:200] if tc.result else 'No result'}")

    return "\n".join(lines)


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
        from e2e_tests.agent_loop_test import extract_percentage_with_sign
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
        response, _ = run_agent_with_trajectory(updated_state, similar_question, max_turns=7)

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
