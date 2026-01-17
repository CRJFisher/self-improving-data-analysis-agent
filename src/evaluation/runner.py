"""Single-run evaluation logic.

Runs questions through the agent and collects metrics.
"""

import tempfile
import time
from pathlib import Path

from rich.console import Console

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, run_agent_with_trajectory
from src.agent.state import AgentResponse
from src.config import Config
from src.evaluation.ordering import OrderingStrategy
from src.evaluation.types import AgentType, EvaluationVerdict, Question, RunMetrics

console = Console()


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

    success, verdict = _evaluate_response(response)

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

    success, verdict = _evaluate_response(response)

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


def _evaluate_response(response: AgentResponse) -> tuple[bool, EvaluationVerdict]:
    """Evaluate a response for success.

    Args:
        response: The agent response

    Returns:
        Tuple of (success, verdict)
    """
    if response.error:
        return False, "failed"
    if not response.answer:
        return False, "failed"
    # For now, consider any non-empty answer without error as success
    # A more sophisticated evaluation would use LLM-as-judge
    return True, "success"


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
