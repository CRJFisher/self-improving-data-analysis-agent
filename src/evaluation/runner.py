"""Single-run evaluation logic.

Runs questions through the agent and collects metrics.
"""

import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, run_agent_with_trajectory
from src.agent.state import AgentResponse
from src.config import Config
from src.evaluation.evaluator import evaluate_answer
from src.evaluation.ordering import OrderingStrategy
from src.evaluation.types import AgentType, EvaluationVerdict, Question, RunMetrics

console = Console()


# =============================================================================
# EXPECTED ANSWER CRITERIA
# Maps question ID to evaluation criteria
# =============================================================================

EXPECTED_ANSWERS: dict[str, dict[str, Any]] = {
    # Operating margin questions - all margins are NEGATIVE in Q3 2023
    "Q24": {  # Operating margin for Product C in Q3 2023
        "expect_negative_pct": True,
    },
    "Q25": {  # Operating margin for Product A in US in Q1 2024
        "expect_negative_pct": True,
    },
    "Q26": {  # Operating margin for all products in Q4 2022
        "expect_negative_pct": True,
    },
    "Q33": {  # Which product had highest operating margin in Q3 2023
        "must_identify": "Product C",
        "expect_negative_pct": True,
    },
    # Trick questions - must detect invalid inputs
    "Q51": {  # Product E (doesn't exist)
        "expected_phrases": ["not exist", "does not exist", "no product e", "only", "a, b, c, d"],
    },
    "Q52": {  # France (not a valid country)
        "expected_phrases": ["not exist", "does not exist", "no data", "not in", "only"],
    },
    "Q53": {  # Employee Headcount (only Headcount Expenses exists)
        "expected_phrases": ["not exist", "does not exist", "no such", "headcount expenses", "only"],
    },
}


def run_single_question_vanilla(
    question: Question,
    config: Config,
    max_turns: int = 10,
) -> RunMetrics:
    """Run a single question through the vanilla (non-learning) agent.

    Args:
        question: The question to run
        config: Agent configuration
        max_turns: Maximum agent turns

    Returns:
        Metrics for this run
    """
    state = create_agent(config)

    start_time = time.perf_counter()
    response, _ = run_agent_with_trajectory(state, question.text, max_turns=max_turns)
    elapsed = time.perf_counter() - start_time

    success, verdict = _evaluate_response(response, question)

    # Estimate tokens (actual tracking requires API instrumentation)
    estimated_input = len(question.text) // 4
    estimated_output = len(response.answer) // 4 if response.answer else 0

    return RunMetrics(
        question_id=question.id,
        agent_type="vanilla",
        success=success,
        verdict=verdict,
        elapsed_seconds=elapsed,
        tool_calls_count=len(response.tool_calls),
        input_tokens=estimated_input,
        output_tokens=estimated_output,
    )


def run_single_question_learning(
    question: Question,
    config: Config,
    improvements_path: Path,
    max_turns: int = 10,
) -> RunMetrics:
    """Run a single question through the learning agent.

    Args:
        question: The question to run
        config: Agent configuration
        improvements_path: Path to store improvements
        max_turns: Maximum agent turns

    Returns:
        Metrics for this run
    """
    # Override config with custom improvements path
    learning_config = Config(
        claude_model=config.claude_model,
        data_path=config.data_path,
        improvements_path=str(improvements_path),
        _env_file=None,  # pyright: ignore[reportCallIssue]
    )
    state = create_agent(learning_config)

    start_time = time.perf_counter()
    response, trajectory = run_agent_with_trajectory(state, question.text, max_turns=max_turns)

    # Run learning loop
    learning_result = run_learning_loop(state, trajectory)
    elapsed = time.perf_counter() - start_time

    success, verdict = _evaluate_response(response, question)

    # Estimate tokens
    estimated_input = len(question.text) // 4
    estimated_output = len(response.answer) // 4 if response.answer else 0

    return RunMetrics(
        question_id=question.id,
        agent_type="learning",
        success=success,
        verdict=verdict,
        elapsed_seconds=elapsed,
        tool_calls_count=len(response.tool_calls),
        input_tokens=estimated_input,
        output_tokens=estimated_output,
        helpers_created=len(learning_result.helpers_created),
        helpers_used=0,  # Would need to track helper usage in agent
    )


def _evaluate_response(
    response: AgentResponse,
    question: Question,
) -> tuple[bool, EvaluationVerdict]:
    """Evaluate a response for success using the shared evaluator.

    Args:
        response: The agent response
        question: The question that was asked

    Returns:
        Tuple of (success, verdict)
    """
    if response.error:
        return False, "failed"
    if not response.answer:
        return False, "failed"

    # Get expected criteria for this question
    criteria = EXPECTED_ANSWERS.get(question.id, {})

    # If no criteria defined, consider non-empty answer as success
    # (backwards compatible behavior for questions without ground truth)
    if not criteria:
        return True, "success"

    # Evaluate against criteria
    evaluation = evaluate_answer(response.answer, **criteria)
    return evaluation.success, evaluation.verdict


def run_evaluation(
    questions: tuple[Question, ...],
    agent_type: AgentType,
    ordering_strategy: OrderingStrategy,
    config: Config | None = None,
    max_turns: int = 10,
    verbose: bool = True,
) -> tuple[RunMetrics, ...]:
    """Run all questions through an agent and collect metrics.

    Args:
        questions: Questions to run
        agent_type: "learning" or "vanilla"
        ordering_strategy: How to order questions
        config: Agent configuration (uses defaults if None)
        max_turns: Maximum turns per question
        verbose: Print progress

    Returns:
        Tuple of metrics for each question
    """
    if config is None:
        config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    # Apply ordering strategy
    ordered_questions = ordering_strategy.order_fn(questions)

    if verbose:
        console.print(f"[bold]Running {len(ordered_questions)} questions ({agent_type})[/bold]")
        console.print(f"[dim]Ordering: {ordering_strategy.name} - {ordering_strategy.description}[/dim]")

    metrics: list[RunMetrics] = []

    # For learning agent, use a persistent improvements directory across questions
    if agent_type == "learning":
        with tempfile.TemporaryDirectory() as tmpdir:
            improvements_path = Path(tmpdir)
            for i, question in enumerate(ordered_questions, 1):
                if verbose:
                    console.print(f"[{i}/{len(ordered_questions)}] {question.id}: {question.text[:50]}...")

                metric = run_single_question_learning(
                    question, config, improvements_path, max_turns
                )
                metrics.append(metric)

                if verbose:
                    status = "[green]PASS[/green]" if metric.success else "[red]FAIL[/red]"
                    console.print(f"  {status} ({metric.elapsed_seconds:.1f}s, {metric.helpers_created} helpers)")
    else:
        for i, question in enumerate(ordered_questions, 1):
            if verbose:
                console.print(f"[{i}/{len(ordered_questions)}] {question.id}: {question.text[:50]}...")

            metric = run_single_question_vanilla(question, config, max_turns)
            metrics.append(metric)

            if verbose:
                status = "[green]PASS[/green]" if metric.success else "[red]FAIL[/red]"
                console.print(f"  {status} ({metric.elapsed_seconds:.1f}s)")

    return tuple(metrics)
