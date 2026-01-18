"""Overlap-based comparison demonstrating learning agent value.

Compares learning vs vanilla agents under two scenarios:
1. High Overlap: Questions with similar knowledge requirements (helpers reused)
2. Low Overlap: Diverse questions (helpers rarely reused)

This demonstrates that the learning agent is economically justified only when
there is significant question overlap allowing helper reuse.
"""

import tempfile
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.agent.learning_loop import run_learning_loop
from src.agent.loop import create_agent, run_agent_with_trajectory
from src.config import Config
from src.evaluation.questions import QUESTIONS
from src.evaluation.runner import _evaluate_response
from src.evaluation.types import (
    EconomicMetrics,
    OverlapScenarioResult,
    PerQuestionMetrics,
    Question,
)

console = Console()


# =============================================================================
# QUESTION SUBSETS
# =============================================================================

def get_high_overlap_questions() -> tuple[Question, ...]:
    """Get questions with high knowledge overlap.

    These questions share similar schema knowledge and formulas,
    maximizing helper reuse potential.

    Strategy: All questions using F2 (total line item) with S8 (OPEX L2).
    These all need to understand OPEX categories and aggregation.
    """
    # Questions that share F2 + OPEX knowledge (S8)
    # This creates a cluster where helpers learned early will help later questions
    high_overlap_ids = {
        # F2 + S8: OPEX line items - all share the same L2 knowledge
        "Q5",   # Marketing Expenses Q2 2023
        "Q6",   # R&D Expenses Q1 2024
        "Q7",   # Headcount Expenses Q4 2022
        "Q8",   # IT Expenses Q3 2021
        "Q54",  # Sales Expenses Q4 2021
        "Q49",  # G&A Japan 2023
        # F2 + S7: COGS line items - share L2 COGS knowledge
        "Q9",   # Direct Labor Q1 2023
        "Q10",  # Direct Materials Q2 2020
        "Q46",  # Manufacturing Overhead Q1 2021
        # F6: Total OPEX - builds on OPEX knowledge
        "Q21",  # OPEX Product B 2022
        "Q22",  # OPEX Germany Q4 2023
        # F12: OPEX breakdown - uses same L2 knowledge
        "Q23",  # OPEX breakdown Product D Q3 2022
        "Q36",  # OPEX breakdown all products Q2 2023
        # More F2 with related schema
        "Q44",  # Interest Expense Q3 2023 (L2 Other)
        "Q55",  # Revenue Adjustment 2023 (L2 NetRev)
    }

    return tuple(q for q in QUESTIONS if q.id in high_overlap_ids)


def get_low_overlap_questions() -> tuple[Question, ...]:
    """Get questions with low knowledge overlap.

    These questions use diverse formulas and schema knowledge,
    minimizing helper reuse potential.

    Strategy: One question per formula type, diverse schema combinations.
    """
    # Diverse questions - one per major formula, different schema
    low_overlap_ids = {
        # F1: Gross Revenue lookup
        "Q1",   # Product A, US, Q1 2020
        # F3: Net Revenue calculation
        "Q11",  # Net Revenue Q4 2023
        # F4: YoY growth
        "Q14",  # OPEX YoY Q1 2022 vs Q1 2023
        # F5: COGS
        "Q18",  # COGS Product A 2023
        # F7: Operating margin
        "Q24",  # Operating margin Product C Q3 2023
        # F8: Gross margin
        "Q27",  # Gross margin Product B Q2 2023
        # F9: Product comparison
        "Q29",  # Compare Product A vs B Q1 2023
        # F10: Country comparison
        "Q31",  # Compare US vs Germany Q2 2023
        # F11: Highest/lowest
        "Q33",  # Highest operating margin Q3 2023
        # F12: Breakdown
        "Q20",  # COGS breakdown Product C Q1 2024
        # F13: Multi-year
        "Q38",  # Gross Revenue 2020-2024 Product A
        # F14: Percentage of total
        "Q40",  # Percentage of 2023 revenue from Product B
        # Trick question (different schema)
        "Q51",  # Invalid product E
        # Additional diversity
        "Q42",  # FX impact (L2 Other - S9)
        "Q59",  # Variance analysis (expert)
    }

    return tuple(q for q in QUESTIONS if q.id in low_overlap_ids)


# =============================================================================
# SCENARIO RUNNER
# =============================================================================

def run_scenario(
    scenario_name: str,
    questions: tuple[Question, ...],
    config: Config | None = None,
    max_turns: int = 10,
    verbose: bool = True,
) -> OverlapScenarioResult:
    """Run a complete overlap scenario with both agents.

    Args:
        scenario_name: Name of the scenario ("high_overlap" or "low_overlap")
        questions: Questions to run
        config: Agent configuration
        max_turns: Maximum turns per question
        verbose: Print progress

    Returns:
        OverlapScenarioResult with per-question metrics and economics
    """
    if config is None:
        config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    if verbose:
        console.print(f"\n[bold]Running {scenario_name} scenario ({len(questions)} questions)[/bold]")

    # Run vanilla agent
    if verbose:
        console.print("\n[dim]Running vanilla agent...[/dim]")
    vanilla_per_question = _run_vanilla_evaluation(questions, config, max_turns, verbose)

    # Run learning agent
    if verbose:
        console.print("\n[dim]Running learning agent...[/dim]")
    learning_per_question = _run_learning_evaluation(questions, config, max_turns, verbose)

    # Compute economics
    vanilla_economics = _compute_economics(vanilla_per_question, is_learning=False)
    learning_economics = _compute_economics(learning_per_question, is_learning=True)

    return OverlapScenarioResult(
        scenario_name=scenario_name,
        question_count=len(questions),
        question_ids=tuple(q.id for q in questions),
        learning_per_question=learning_per_question,
        vanilla_per_question=vanilla_per_question,
        learning_economics=learning_economics,
        vanilla_economics=vanilla_economics,
    )


def _run_vanilla_evaluation(
    questions: tuple[Question, ...],
    config: Config,
    max_turns: int,
    verbose: bool,
) -> tuple[PerQuestionMetrics, ...]:
    """Run vanilla agent and collect per-question metrics."""
    metrics: list[PerQuestionMetrics] = []
    state = create_agent(config)

    for i, question in enumerate(questions, 1):
        if verbose:
            console.print(f"  [{i}/{len(questions)}] {question.id}: {question.text[:50]}...")

        start_time = time.perf_counter()
        response, _ = run_agent_with_trajectory(state, question.text, max_turns=max_turns)
        elapsed = time.perf_counter() - start_time

        success, _ = _evaluate_response(response, question)

        # Estimate tokens
        estimated_tokens = (len(question.text) // 4) + (len(response.answer) // 4 if response.answer else 0)

        metrics.append(PerQuestionMetrics(
            position=i,
            question_id=question.id,
            agent_type="vanilla",
            success=success,
            elapsed_seconds=elapsed,
            total_tokens=estimated_tokens,
            helpers_created=0,
            cumulative_helpers=0,
        ))

        if verbose:
            status = "[green]PASS[/green]" if success else "[red]FAIL[/red]"
            console.print(f"    {status} ({elapsed:.1f}s)")

    return tuple(metrics)


def _run_learning_evaluation(
    questions: tuple[Question, ...],
    config: Config,
    max_turns: int,
    verbose: bool,
) -> tuple[PerQuestionMetrics, ...]:
    """Run learning agent and collect per-question metrics with helper tracking."""
    metrics: list[PerQuestionMetrics] = []
    cumulative_helpers = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        improvements_path = Path(tmpdir)

        for i, question in enumerate(questions, 1):
            if verbose:
                console.print(f"  [{i}/{len(questions)}] {question.id}: {question.text[:50]}...")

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

            success, _ = _evaluate_response(response, question)

            # Track helpers
            helpers_this_question = len(learning_result.helpers_created)
            cumulative_helpers += helpers_this_question

            # Estimate tokens
            estimated_tokens = (len(question.text) // 4) + (len(response.answer) // 4 if response.answer else 0)

            metrics.append(PerQuestionMetrics(
                position=i,
                question_id=question.id,
                agent_type="learning",
                success=success,
                elapsed_seconds=elapsed,
                total_tokens=estimated_tokens,
                helpers_created=helpers_this_question,
                cumulative_helpers=cumulative_helpers,
            ))

            if verbose:
                status = "[green]PASS[/green]" if success else "[red]FAIL[/red]"
                helper_info = f", +{helpers_this_question} helpers" if helpers_this_question > 0 else ""
                console.print(f"    {status} ({elapsed:.1f}s{helper_info}, total: {cumulative_helpers})")

    return tuple(metrics)


def _compute_economics(
    metrics: tuple[PerQuestionMetrics, ...],
    is_learning: bool,
) -> EconomicMetrics:
    """Compute economic metrics from per-question data."""
    total_tokens = sum(m.total_tokens for m in metrics)
    correct_answers = sum(1 for m in metrics if m.success)
    total_time = sum(m.elapsed_seconds for m in metrics)

    if is_learning:
        helpers_created = sum(m.helpers_created for m in metrics)
        # Count questions where we had helpers available (after first helper created)
        # This is a proxy for reuse - in a real implementation we'd track actual usage
        first_helper_position = next(
            (m.position for m in metrics if m.helpers_created > 0),
            len(metrics) + 1
        )
        reuse_count = sum(
            1 for m in metrics
            if m.position > first_helper_position and m.cumulative_helpers > 0
        )
    else:
        helpers_created = 0
        reuse_count = 0

    return EconomicMetrics(
        total_tokens=total_tokens,
        correct_answers=correct_answers,
        total_questions=len(metrics),
        total_time_seconds=total_time,
        helpers_created=helpers_created,
        helper_reuse_count=reuse_count,
    )


# =============================================================================
# REPORTING
# =============================================================================

def format_scenario_comparison(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
) -> str:
    """Format a comparison of high vs low overlap scenarios."""
    lines = [
        "=" * 70,
        "OVERLAP COMPARISON: LEARNING AGENT ECONOMIC ANALYSIS",
        "=" * 70,
        "",
    ]

    for scenario in [high_overlap, low_overlap]:
        learn = scenario.learning_economics
        vanilla = scenario.vanilla_economics

        token_diff = learn.total_tokens - vanilla.total_tokens
        token_pct = (token_diff / vanilla.total_tokens * 100) if vanilla.total_tokens else 0
        cost_diff = learn.tokens_per_correct - vanilla.tokens_per_correct
        cost_pct = (cost_diff / vanilla.tokens_per_correct * 100) if vanilla.tokens_per_correct != float("inf") else 0

        winner = "Learning WINS" if scenario.learning_wins_economically else "Vanilla WINS"

        lines.extend([
            f"SCENARIO: {scenario.scenario_name.upper()} ({scenario.question_count} questions)",
            "=" * 70,
            f"                     {'Learning':>12}    {'Vanilla':>12}    {'Diff':>12}",
            "-" * 70,
            f"Tokens used:         {learn.total_tokens:>12,}    {vanilla.total_tokens:>12,}    {token_diff:>+12,} ({token_pct:+.1f}%)",
            f"Correct answers:     {learn.correct_answers:>12}/{learn.total_questions:<3}  {vanilla.correct_answers:>12}/{vanilla.total_questions:<3}  {learn.correct_answers - vanilla.correct_answers:>+12}",
            f"Cost per correct:    {learn.tokens_per_correct:>12,.0f}    {vanilla.tokens_per_correct:>12,.0f}    {cost_diff:>+12,.0f} ({cost_pct:+.1f}%)",
            f"Helpers created:     {learn.helpers_created:>12}    {'N/A':>12}",
            f"Helper reuse rate:   {learn.helper_reuse_rate:>11.0%}     {'N/A':>12}",
            f"Total time:          {learn.total_time_seconds:>11.1f}s    {vanilla.total_time_seconds:>11.1f}s",
            "",
            f">>> {winner} <<<",
            "",
        ])

    # Summary
    lines.extend([
        "=" * 70,
        "SUMMARY",
        "=" * 70,
        "",
    ])

    if high_overlap.learning_wins_economically and not low_overlap.learning_wins_economically:
        lines.extend([
            "CONCLUSION: Learning agent value depends on question overlap.",
            "",
            "- High overlap: Learning agent is MORE cost-efficient",
            "  (helpers get reused, reducing per-question cost)",
            "",
            "- Low overlap: Learning agent is LESS cost-efficient",
            "  (helpers created but not reused, wasted overhead)",
            "",
            "IMPLICATION: Usage analytics are critical for deployment decisions.",
            "Deploy learning agent only when expecting high question similarity.",
        ])
    else:
        lines.extend([
            f"High overlap winner: {'Learning' if high_overlap.learning_wins_economically else 'Vanilla'}",
            f"Low overlap winner: {'Learning' if low_overlap.learning_wins_economically else 'Vanilla'}",
            "",
            "Note: Results may vary based on specific questions and model behavior.",
        ])

    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


def print_scenario_table(result: OverlapScenarioResult) -> None:
    """Print a Rich table for a single scenario result."""
    table = Table(title=f"{result.scenario_name.upper()} Scenario Results")

    table.add_column("Metric", style="cyan")
    table.add_column("Learning", justify="right", style="blue")
    table.add_column("Vanilla", justify="right", style="dim")
    table.add_column("Diff", justify="right")

    learn = result.learning_economics
    vanilla = result.vanilla_economics

    # Success rate
    table.add_row(
        "Success Rate",
        f"{learn.success_rate:.1%}",
        f"{vanilla.success_rate:.1%}",
        f"{learn.success_rate - vanilla.success_rate:+.1%}",
    )

    # Tokens
    token_diff = learn.total_tokens - vanilla.total_tokens
    table.add_row(
        "Total Tokens",
        f"{learn.total_tokens:,}",
        f"{vanilla.total_tokens:,}",
        f"{token_diff:+,}",
    )

    # Cost per correct
    cost_diff = learn.tokens_per_correct - vanilla.tokens_per_correct
    style = "green" if cost_diff < 0 else "red"
    table.add_row(
        "Cost/Correct",
        f"{learn.tokens_per_correct:,.0f}",
        f"{vanilla.tokens_per_correct:,.0f}",
        f"[{style}]{cost_diff:+,.0f}[/{style}]",
    )

    # Helpers
    table.add_row(
        "Helpers Created",
        f"{learn.helpers_created}",
        "N/A",
        "",
    )

    table.add_row(
        "Helper Reuse Rate",
        f"{learn.helper_reuse_rate:.0%}",
        "N/A",
        "",
    )

    console.print(table)


def run_overlap_comparison(
    config: Config | None = None,
    verbose: bool = True,
) -> tuple[OverlapScenarioResult, OverlapScenarioResult]:
    """Run both overlap scenarios and print comparison.

    Args:
        config: Agent configuration
        verbose: Print progress

    Returns:
        Tuple of (high_overlap_result, low_overlap_result)
    """
    high_questions = get_high_overlap_questions()
    low_questions = get_low_overlap_questions()

    if verbose:
        console.print(f"[bold]High-overlap questions:[/bold] {len(high_questions)}")
        console.print(f"[bold]Low-overlap questions:[/bold] {len(low_questions)}")

    high_result = run_scenario("high_overlap", high_questions, config, verbose=verbose)
    low_result = run_scenario("low_overlap", low_questions, config, verbose=verbose)

    if verbose:
        print()
        print(format_scenario_comparison(high_result, low_result))

    return high_result, low_result


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys

    scenario = None
    if len(sys.argv) > 1:
        if sys.argv[1] == "--scenario":
            if len(sys.argv) > 2:
                scenario = sys.argv[2]

    if scenario == "high":
        questions = get_high_overlap_questions()
        result = run_scenario("high_overlap", questions)
        print_scenario_table(result)
    elif scenario == "low":
        questions = get_low_overlap_questions()
        result = run_scenario("low_overlap", questions)
        print_scenario_table(result)
    else:
        # Run both scenarios
        run_overlap_comparison()
