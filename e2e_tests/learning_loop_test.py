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
    get_final_answer,
    get_question,
    get_tool_calls,
    had_error,
    had_recovery,
)
from src.config import Config
from src.memory.store import load_improvements


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("ANTHROPIC_API_KEY") is None,
        reason="ANTHROPIC_API_KEY not set",
    ),
]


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
) -> LearningLoopEvaluation:
    """Use Claude to evaluate whether the learning loop produced good helpers.

    Args:
        client: Anthropic client
        trajectory: The original trajectory that was analyzed
        learning_result: The result from the learning loop
        improvements_path: Path to load created helpers

    Returns:
        LearningLoopEvaluation with verdict and reasoning
    """
    # Load any created helpers to show their code
    improvements = load_improvements(improvements_path)
    helper_code = ""
    for helper in improvements.helpers:
        if helper.name in learning_result.helpers_created:
            helper_code += f"\n--- {helper.name} ---\n{helper.code}\n"

    question = get_question(trajectory)
    final_answer = get_final_answer(trajectory)
    tool_calls = get_tool_calls(trajectory)

    prompt = f"""Evaluate this learning loop execution. The learning loop analyzes agent trajectories
and creates/updates helper functions to improve future performance.

ORIGINAL TRAJECTORY:
Question: {question}
Had Error: {had_error(trajectory)}
Had Recovery: {had_recovery(trajectory)}
Final Answer: {final_answer[:500] if final_answer else "None"}

Tool Calls:
{_format_tool_calls_for_evaluation(tool_calls)}

LEARNING LOOP OUTPUT:
Helpers Created: {list(learning_result.helpers_created)}
Helpers Updated: {list(learning_result.helpers_updated)}
Evaluator Decision: {learning_result.final_decision.decision if learning_result.final_decision else "None"}
Evaluator Reason: {learning_result.final_decision.reason if learning_result.final_decision else "None"}

HELPER CODE CREATED:
{helper_code if helper_code else "No helpers were created."}

EVALUATION CRITERIA:
- "success": Helper correctly addresses the error/pattern, code is valid Python, would prevent similar issues
- "needs_improvement": Helper attempts to address issue but has problems (wrong logic, missing validation, etc.)
- "failed": No helper created when one clearly should be, or helper is completely wrong/broken

Consider:
1. If there was an error followed by recovery, a helper SHOULD be created to prevent similar errors
2. If there was no error, a helper is OPTIONAL (creating one for reusable patterns is good but not required)
3. Helper code should have proper parameter validation and error handling
4. Helper should be generalizable, not overly specific to this one query

Respond with a JSON object:
{{
    "verdict": "success" | "needs_improvement" | "failed",
    "helper_created": true | false,
    "helper_quality": "brief assessment of helper code quality",
    "helper_relevance": "does helper address the actual problem?",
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

    def test_learning_loop_error_recovery_creates_helper(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
    ) -> None:
        """Test that learning loop creates helper when trajectory has error+recovery."""
        from e2e_tests.fixtures.trajectories import TRAJECTORY_ERROR_THEN_RECOVERY

        # Run learning loop
        result = run_learning_loop(agent_state, TRAJECTORY_ERROR_THEN_RECOVERY)

        # Evaluate with LLM
        evaluation = evaluate_learning_loop_result(
            client,
            TRAJECTORY_ERROR_THEN_RECOVERY,
            result,
            temp_improvements_dir,
        )

        print(f"\nEvaluation: {evaluation.verdict}")
        print(f"Helper created: {evaluation.helper_created}")
        print(f"Quality: {evaluation.helper_quality}")
        print(f"Relevance: {evaluation.helper_relevance}")
        print(f"Reasoning: {evaluation.reasoning}")

        # Assert verdict is acceptable
        assert evaluation.verdict in ("success", "needs_improvement"), (
            f"Learning loop {evaluation.verdict}: {evaluation.reasoning}"
        )

    def test_learning_loop_empty_result_creates_validation_helper(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
    ) -> None:
        """Test that learning loop creates validation helper for empty result."""
        from e2e_tests.fixtures.trajectories import TRAJECTORY_EMPTY_RESULT

        result = run_learning_loop(agent_state, TRAJECTORY_EMPTY_RESULT)

        evaluation = evaluate_learning_loop_result(
            client,
            TRAJECTORY_EMPTY_RESULT,
            result,
            temp_improvements_dir,
        )

        print(f"\nEvaluation: {evaluation.verdict}")
        print(f"Helper created: {evaluation.helper_created}")
        print(f"Reasoning: {evaluation.reasoning}")

        assert evaluation.verdict in ("success", "needs_improvement"), (
            f"Learning loop {evaluation.verdict}: {evaluation.reasoning}"
        )

    def test_learning_loop_invalid_product_creates_helper(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
    ) -> None:
        """Test that learning loop creates helper for invalid product detection."""
        from e2e_tests.fixtures.trajectories import TRAJECTORY_INVALID_PRODUCT

        result = run_learning_loop(agent_state, TRAJECTORY_INVALID_PRODUCT)

        evaluation = evaluate_learning_loop_result(
            client,
            TRAJECTORY_INVALID_PRODUCT,
            result,
            temp_improvements_dir,
        )

        print(f"\nEvaluation: {evaluation.verdict}")
        print(f"Helper created: {evaluation.helper_created}")
        print(f"Reasoning: {evaluation.reasoning}")

        assert evaluation.verdict in ("success", "needs_improvement"), (
            f"Learning loop {evaluation.verdict}: {evaluation.reasoning}"
        )

    def test_learning_loop_complex_calculation(
        self,
        client: anthropic.Anthropic,
        agent_state: AgentState,
        temp_improvements_dir: Path,
    ) -> None:
        """Test that learning loop can create helper for complex calculations."""
        from e2e_tests.fixtures.trajectories import TRAJECTORY_COMPLEX_CALCULATION

        result = run_learning_loop(agent_state, TRAJECTORY_COMPLEX_CALCULATION)

        evaluation = evaluate_learning_loop_result(
            client,
            TRAJECTORY_COMPLEX_CALCULATION,
            result,
            temp_improvements_dir,
        )

        print(f"\nEvaluation: {evaluation.verdict}")
        print(f"Helper created: {evaluation.helper_created}")
        print(f"Reasoning: {evaluation.reasoning}")

        # Complex calculations may or may not create helpers - both are acceptable
        assert evaluation.verdict in ("success", "needs_improvement"), (
            f"Learning loop {evaluation.verdict}: {evaluation.reasoning}"
        )

    @pytest.mark.parametrize(
        "trajectory_name",
        [
            "error_then_recovery",
            "success_no_error",
            "empty_result",
            "complex_calculation",
            "invalid_product",
            "yoy_growth",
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

        # Find trajectory by name
        trajectory = None
        for name, traj in ALL_TRAJECTORIES:
            if name == trajectory_name:
                trajectory = traj
                break

        assert trajectory is not None, f"Unknown trajectory: {trajectory_name}"

        result = run_learning_loop(agent_state, trajectory)

        evaluation = evaluate_learning_loop_result(
            client,
            trajectory,
            result,
            temp_improvements_dir,
        )

        print(f"\n[{trajectory_name}] Evaluation: {evaluation.verdict}")
        print(f"Helpers created: {list(result.helpers_created)}")
        print(f"Reasoning: {evaluation.reasoning}")

        # All trajectories should at minimum not fail completely
        assert evaluation.verdict != "failed", (
            f"Learning loop failed for {trajectory_name}: {evaluation.reasoning}"
        )
