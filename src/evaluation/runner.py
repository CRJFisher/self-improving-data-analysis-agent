"""Single-run evaluation logic.

Runs questions through the agent and collects metrics.
"""

import tempfile
import time
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd
from rich.console import Console

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, run_agent_with_trajectory
from src.agent.state import AgentResponse
from src.config import Config
from src.evaluation.evaluator import (
    evaluate_answer_with_llm,
    validate_identification,
    validate_negative_percentage,
    validate_numeric_answer,
    validate_trick_question,
)
from src.evaluation.ground_truth import compute_expected_answer
from src.evaluation.ordering import OrderingStrategy
from src.evaluation.types import AgentType, EvaluationVerdict, Question, RunMetrics

console = Console()

# Module-level DataFrame cache
_df_cache: pd.DataFrame | None = None


def _get_dataframe(config: Config | None = None) -> pd.DataFrame:
    """Load and cache the financial data DataFrame.

    Args:
        config: Optional config with data_path (uses default if None)

    Returns:
        The financial data DataFrame
    """
    global _df_cache
    if _df_cache is not None:
        return _df_cache

    if config is None:
        config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    data_path = Path(config.data_path)

    # Handle both file path and directory path
    if data_path.is_file():
        csv_file = data_path
    elif data_path.is_dir():
        csv_files = list(data_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {data_path}")
        csv_file = csv_files[0]
    else:
        raise FileNotFoundError(f"Data path not found: {data_path}")

    _df_cache = pd.read_csv(csv_file)
    return _df_cache


# =============================================================================
# EXPECTED ANSWER CRITERIA
# Maps question ID to evaluation criteria (for trick questions and special cases)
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
        "expected_phrases": ["not exist", "does not exist", "no data", "not in", "only", "france"],
    },
    "Q53": {  # Employee Headcount (only Headcount Expenses exists)
        "expected_phrases": ["not exist", "does not exist", "no such", "headcount expenses", "only"],
    },
}


def run_single_question_vanilla(
    question: Question,
    config: Config,
    max_turns: int = 10,
    eval_client: anthropic.Anthropic | None = None,
) -> RunMetrics:
    """Run a single question through the vanilla (non-learning) agent.

    Args:
        question: The question to run
        config: Agent configuration
        max_turns: Maximum agent turns
        eval_client: Anthropic client for LLM evaluation (reused across questions)

    Returns:
        Metrics for this run
    """
    state = create_agent(config)

    start_time = time.perf_counter()
    response, _ = run_agent_with_trajectory(state, question.text, max_turns=max_turns)
    elapsed = time.perf_counter() - start_time

    success, verdict = _evaluate_response(response, question, config, eval_client)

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
    eval_client: anthropic.Anthropic | None = None,
) -> RunMetrics:
    """Run a single question through the learning agent.

    Args:
        question: The question to run
        config: Agent configuration
        improvements_path: Path to store improvements
        max_turns: Maximum agent turns
        eval_client: Anthropic client for LLM evaluation (reused across questions)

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
    response, trajectory = run_agent_with_trajectory(
        state, question.text, max_turns=max_turns, learning_mode=True
    )

    # Run learning loop
    learning_result = run_learning_loop(state, trajectory)
    elapsed = time.perf_counter() - start_time

    success, verdict = _evaluate_response(response, question, learning_config, eval_client)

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
    config: Config | None = None,
    client: anthropic.Anthropic | None = None,
) -> tuple[bool, EvaluationVerdict]:
    """Evaluate a response for success using programmatic validation + LLM-as-judge.

    Both programmatic validation AND LLM-as-judge must pass (strictest option).
    Programmatic checks run first to fail fast on obvious errors.

    Args:
        response: The agent response
        question: The question that was asked
        config: Optional config with data_path for loading DataFrame
        client: Anthropic client for LLM evaluation

    Returns:
        Tuple of (success, verdict)
    """
    if response.error:
        return False, "failed"
    if not response.answer:
        return False, "failed"

    # Get expected answer from ground truth
    df = _get_dataframe(config)
    expected = compute_expected_answer(question.id, df)

    # Get additional criteria (for trick questions, negative percentages, etc.)
    additional_criteria = EXPECTED_ANSWERS.get(question.id)

    # =========================================================================
    # STEP 1: Programmatic validation (fail fast on obvious errors)
    # =========================================================================

    # Validate numeric answers with 0.5% tolerance
    if expected is not None and isinstance(expected, (int, float)):
        numeric_result = validate_numeric_answer(response.answer, float(expected))
        if not numeric_result.success:
            return False, "failed"

    # Validate additional criteria
    if additional_criteria:
        # Check negative percentage requirement (operating margin questions)
        if additional_criteria.get("expect_negative_pct"):
            pct_result = validate_negative_percentage(response.answer)
            if not pct_result.success:
                return False, "failed"

        # Check trick question phrase detection
        if additional_criteria.get("expected_phrases"):
            trick_result = validate_trick_question(
                response.answer, additional_criteria["expected_phrases"]
            )
            if not trick_result.success:
                return False, "failed"

        # Check identification requirement (e.g., "Product C" as THE answer)
        if additional_criteria.get("must_identify"):
            id_result = validate_identification(
                response.answer, additional_criteria["must_identify"]
            )
            if not id_result.success:
                return False, "failed"

    # =========================================================================
    # STEP 2: LLM-as-judge for edge cases and complex answers
    # =========================================================================

    # Create client if not provided
    if client is None:
        client = anthropic.Anthropic()

    # Use LLM to judge answer correctness (for breakdowns, comparisons, etc.)
    judgement = evaluate_answer_with_llm(
        client=client,
        question_text=question.text,
        answer=response.answer,
        expected_value=expected,
        additional_criteria=additional_criteria,
    )

    return judgement.is_correct, judgement.verdict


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

    # Create a single client for LLM evaluation (reused across all questions)
    eval_client = anthropic.Anthropic()

    # For learning agent, use a persistent improvements directory across questions
    if agent_type == "learning":
        with tempfile.TemporaryDirectory() as tmpdir:
            improvements_path = Path(tmpdir)
            for i, question in enumerate(ordered_questions, 1):
                if verbose:
                    console.print(f"[{i}/{len(ordered_questions)}] {question.id}: {question.text[:50]}...")

                metric = run_single_question_learning(
                    question, config, improvements_path, max_turns, eval_client
                )
                metrics.append(metric)

                if verbose:
                    status = "[green]PASS[/green]" if metric.success else "[red]FAIL[/red]"
                    console.print(f"  {status} ({metric.elapsed_seconds:.1f}s, {metric.helpers_created} helpers)")
    else:
        for i, question in enumerate(ordered_questions, 1):
            if verbose:
                console.print(f"[{i}/{len(ordered_questions)}] {question.id}: {question.text[:50]}...")

            metric = run_single_question_vanilla(question, config, max_turns, eval_client)
            metrics.append(metric)

            if verbose:
                status = "[green]PASS[/green]" if metric.success else "[red]FAIL[/red]"
                console.print(f"  {status} ({metric.elapsed_seconds:.1f}s)")

    return tuple(metrics)
