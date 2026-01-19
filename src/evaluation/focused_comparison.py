"""Focused comparison targeting question categories where learning excels.

This evaluation focuses on:
1. Operating margin questions (F7) - vanilla often uses wrong formula
2. Trick questions - invalid input detection
3. Very hard questions - multi-formula chains

These categories differentiate learning from vanilla agents.
"""

from collections.abc import Sequence

from rich.console import Console
from rich.table import Table

from src.config import Config
from src.evaluation.ordering import STRATEGIES
from src.evaluation.questions import (
    QUESTIONS,
    TRICK_QUESTIONS,
    VERY_HARD_QUESTIONS,
)
from src.evaluation.runner import run_evaluation
from src.evaluation.types import Question, RunMetrics

console = Console()


# Operating margin questions (F7 formula)
OPERATING_MARGIN_QUESTIONS = tuple(
    q for q in QUESTIONS if "F7" in q.formulas
)

# Question categories for focused evaluation
FOCUSED_CATEGORIES: dict[str, tuple[Question, ...]] = {
    "operating_margin": OPERATING_MARGIN_QUESTIONS,
    "trick": TRICK_QUESTIONS,
    "very_hard": VERY_HARD_QUESTIONS,
}


def compute_category_results(
    metrics: Sequence[RunMetrics],
    questions: tuple[Question, ...],
) -> dict[str, float | int]:
    """Compute success rate and counts for a question category.

    Args:
        metrics: Run metrics from evaluation
        questions: Questions in this category

    Returns:
        Dict with success_rate, successes, total
    """
    question_ids = {q.id for q in questions}
    category_metrics = [m for m in metrics if m.question_id in question_ids]

    if not category_metrics:
        return {"success_rate": 0.0, "successes": 0, "total": 0}

    successes = sum(1 for m in category_metrics if m.success)
    total = len(category_metrics)

    return {
        "success_rate": successes / total if total > 0 else 0.0,
        "successes": successes,
        "total": total,
    }


def run_focused_comparison(
    categories: dict[str, tuple[Question, ...]] | None = None,
    config: Config | None = None,
    verbose: bool = True,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Run focused comparison on specific question categories.

    Args:
        categories: Question categories to test (defaults to FOCUSED_CATEGORIES)
        config: Agent configuration
        verbose: Print progress

    Returns:
        Results dict with structure: {category: {agent_type: {metrics}}}
    """
    if categories is None:
        categories = FOCUSED_CATEGORIES
    if config is None:
        config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    # Collect all questions from categories
    all_questions_set: set[str] = set()
    for questions in categories.values():
        all_questions_set.update(q.id for q in questions)

    all_questions = tuple(q for q in QUESTIONS if q.id in all_questions_set)

    if verbose:
        console.print(f"\n[bold]Focused Evaluation: {len(all_questions)} questions[/bold]")
        for cat_name, cat_questions in categories.items():
            console.print(f"  {cat_name}: {len(cat_questions)} questions")

    # Use sequential ordering
    ordering_strategy = STRATEGIES[0]

    # Run vanilla agent
    if verbose:
        console.print("\n[bold blue]Running vanilla agent...[/bold blue]")
    vanilla_metrics = run_evaluation(
        all_questions, "vanilla", ordering_strategy, config=config, verbose=verbose
    )

    # Run learning agent
    if verbose:
        console.print("\n[bold green]Running learning agent...[/bold green]")
    learning_metrics = run_evaluation(
        all_questions, "learning", ordering_strategy, config=config, verbose=verbose
    )

    # Compute results per category
    results: dict[str, dict[str, dict[str, float | int]]] = {}

    for cat_name, cat_questions in categories.items():
        results[cat_name] = {
            "vanilla": compute_category_results(vanilla_metrics, cat_questions),
            "learning": compute_category_results(learning_metrics, cat_questions),
        }

    # Compute unique totals (avoid double-counting overlapping questions)
    results["__unique_total__"] = {
        "vanilla": compute_category_results(vanilla_metrics, all_questions),
        "learning": compute_category_results(learning_metrics, all_questions),
    }

    return results


def print_focused_report(
    results: dict[str, dict[str, dict[str, float | int]]],
) -> None:
    """Print a formatted report of focused comparison results.

    Args:
        results: Results from run_focused_comparison
    """
    console.print("\n")
    console.print("=" * 70)
    console.print("[bold]FOCUSED EVALUATION: LEARNING VS VANILLA[/bold]")
    console.print("=" * 70)

    table = Table(show_header=True, header_style="bold")
    table.add_column("Category", style="cyan")
    table.add_column("Vanilla", justify="center")
    table.add_column("Learning", justify="center")
    table.add_column("Improvement", justify="center")

    # Extract unique totals (computed separately to avoid double-counting)
    unique_totals = results.get("__unique_total__")

    for cat_name, cat_results in results.items():
        # Skip the unique totals entry (handled separately)
        if cat_name == "__unique_total__":
            continue
        vanilla = cat_results["vanilla"]
        learning = cat_results["learning"]

        vanilla_rate = vanilla["success_rate"]
        learning_rate = learning["success_rate"]

        # Calculate improvement
        if vanilla_rate > 0:
            improvement = ((learning_rate - vanilla_rate) / vanilla_rate) * 100
            improvement_str = f"{improvement:+.0f}%"
        elif learning_rate > 0:
            improvement_str = "+INF"
        else:
            improvement_str = "0%"

        # Color coding
        if learning_rate > vanilla_rate:
            learning_style = "[green]"
            vanilla_style = "[red]"
        elif learning_rate < vanilla_rate:
            learning_style = "[red]"
            vanilla_style = "[green]"
        else:
            learning_style = ""
            vanilla_style = ""

        table.add_row(
            cat_name.replace("_", " ").title(),
            f"{vanilla_style}{vanilla_rate:.0%} ({vanilla['successes']}/{vanilla['total']})",
            f"{learning_style}{learning_rate:.0%} ({learning['successes']}/{learning['total']})",
            improvement_str,
        )

    # Add totals row using unique totals (avoids double-counting overlapping questions)
    if unique_totals is not None:
        total_vanilla = unique_totals["vanilla"]
        total_learning = unique_totals["learning"]
        total_vanilla_success = int(total_vanilla["successes"])
        total_learning_success = int(total_learning["successes"])
        total_questions = int(total_vanilla["total"])

        if total_questions > 0:
            vanilla_total_rate = total_vanilla_success / total_questions
            learning_total_rate = total_learning_success / total_questions

            if vanilla_total_rate > 0:
                total_improvement = ((learning_total_rate - vanilla_total_rate) / vanilla_total_rate) * 100
                total_improvement_str = f"{total_improvement:+.0f}%"
            elif learning_total_rate > 0:
                total_improvement_str = "+INF"
            else:
                total_improvement_str = "0%"

            table.add_row(
                "[bold]TOTAL (unique)[/bold]",
                f"[bold]{vanilla_total_rate:.0%} ({total_vanilla_success}/{total_questions})[/bold]",
                f"[bold]{learning_total_rate:.0%} ({total_learning_success}/{total_questions})[/bold]",
                f"[bold]{total_improvement_str}[/bold]",
            )

    console.print(table)
    console.print("=" * 70)

    # Summary
    console.print("\n[bold]Key Findings:[/bold]")
    for cat_name, cat_results in results.items():
        # Skip the unique totals entry
        if cat_name == "__unique_total__":
            continue
        vanilla_rate = cat_results["vanilla"]["success_rate"]
        learning_rate = cat_results["learning"]["success_rate"]

        if learning_rate > vanilla_rate:
            console.print(
                f"  [green]\u2713[/green] {cat_name.replace('_', ' ').title()}: "
                f"Learning wins ({learning_rate:.0%} vs {vanilla_rate:.0%})"
            )
        elif learning_rate < vanilla_rate:
            console.print(
                f"  [red]\u2717[/red] {cat_name.replace('_', ' ').title()}: "
                f"Vanilla wins ({vanilla_rate:.0%} vs {learning_rate:.0%})"
            )
        else:
            console.print(
                f"  [yellow]=[/yellow] {cat_name.replace('_', ' ').title()}: "
                f"Tie ({learning_rate:.0%})"
            )


# Entry point
if __name__ == "__main__":
    import sys

    # Check for --dry-run flag
    dry_run = "--dry-run" in sys.argv

    if dry_run:
        console.print("[bold]DRY RUN: Showing question categories[/bold]\n")
        for cat_name, cat_questions in FOCUSED_CATEGORIES.items():
            console.print(f"[cyan]{cat_name}[/cyan] ({len(cat_questions)} questions):")
            for q in cat_questions:
                console.print(f"  {q.id}: {q.text[:60]}...")
            console.print()
    else:
        results = run_focused_comparison(verbose=True)
        print_focused_report(results)
