"""Statistical comparison between learning and vanilla agents.

Provides:
- Fisher's exact test for success rate comparison
- Welch's t-test for time and token comparison
- Cohen's d for effect size
- Formatted report output
"""

from collections.abc import Sequence

import numpy as np
from rich.console import Console

from src.config import Config
from src.evaluation.ordering import STRATEGIES, OrderingStrategy
from src.evaluation.questions import QUESTIONS
from src.evaluation.runner import run_evaluation
from src.evaluation.types import ComparisonStats, Question, RunMetrics

console = Console()


def compute_comparison_stats(
    learning_metrics: Sequence[RunMetrics],
    vanilla_metrics: Sequence[RunMetrics],
) -> ComparisonStats:
    """Compute statistical comparison between learning and vanilla agents.

    Uses:
    - Fisher's exact test for success rate (handles small samples)
    - Welch's t-test for time and tokens (handles unequal variances)
    - Cohen's d for effect size
    - Odds ratio for success rate effect size

    Args:
        learning_metrics: Metrics from learning agent runs
        vanilla_metrics: Metrics from vanilla agent runs

    Returns:
        ComparisonStats with all statistical measures
    """
    try:
        from scipy import stats  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            "scipy is required for statistical comparison. "
            "Install with: uv sync --extra test"
        ) from e

    n_learning = len(learning_metrics)
    n_vanilla = len(vanilla_metrics)

    # Success rate comparison
    learning_successes = sum(1 for m in learning_metrics if m.success)
    vanilla_successes = sum(1 for m in vanilla_metrics if m.success)

    success_rate_learning = learning_successes / n_learning if n_learning > 0 else 0
    success_rate_vanilla = vanilla_successes / n_vanilla if n_vanilla > 0 else 0

    # Fisher's exact test for success rate
    contingency = [
        [learning_successes, n_learning - learning_successes],
        [vanilla_successes, n_vanilla - vanilla_successes],
    ]
    fisher_result = stats.fisher_exact(contingency)
    success_p: float = float(fisher_result[1])  # type: ignore[arg-type]

    # Odds ratio for success rate (with small offset to avoid division by zero)
    a, b = learning_successes + 0.5, n_learning - learning_successes + 0.5
    c, d = vanilla_successes + 0.5, n_vanilla - vanilla_successes + 0.5
    odds_ratio = (a * d) / (b * c) if b * c > 0 else 1.0

    # Time comparison
    learning_times = [m.elapsed_seconds for m in learning_metrics]
    vanilla_times = [m.elapsed_seconds for m in vanilla_metrics]

    mean_time_learning = float(np.mean(learning_times)) if learning_times else 0
    mean_time_vanilla = float(np.mean(vanilla_times)) if vanilla_times else 0

    time_p: float = 1.0
    time_cohens_d: float = 0.0
    if len(learning_times) > 1 and len(vanilla_times) > 1:
        ttest_time_result = stats.ttest_ind(learning_times, vanilla_times, equal_var=False)
        time_p = float(ttest_time_result[1])  # type: ignore[arg-type]
        time_cohens_d = _cohens_d(learning_times, vanilla_times)

    # Token comparison
    learning_tokens = [m.total_tokens for m in learning_metrics]
    vanilla_tokens = [m.total_tokens for m in vanilla_metrics]

    mean_tokens_learning = float(np.mean(learning_tokens)) if learning_tokens else 0
    mean_tokens_vanilla = float(np.mean(vanilla_tokens)) if vanilla_tokens else 0

    tokens_p: float = 1.0
    tokens_cohens_d: float = 0.0
    if len(learning_tokens) > 1 and len(vanilla_tokens) > 1:
        ttest_tokens_result = stats.ttest_ind(learning_tokens, vanilla_tokens, equal_var=False)
        tokens_p = float(ttest_tokens_result[1])  # type: ignore[arg-type]
        tokens_cohens_d = _cohens_d(learning_tokens, vanilla_tokens)

    return ComparisonStats(
        n_learning=n_learning,
        n_vanilla=n_vanilla,
        success_rate_learning=success_rate_learning,
        success_rate_vanilla=success_rate_vanilla,
        success_rate_diff=success_rate_learning - success_rate_vanilla,
        success_rate_p_value=success_p,
        success_rate_significant=success_p < 0.05,
        mean_time_learning=mean_time_learning,
        mean_time_vanilla=mean_time_vanilla,
        time_diff=mean_time_learning - mean_time_vanilla,
        time_p_value=time_p,
        time_significant=time_p < 0.05,
        time_cohens_d=time_cohens_d,
        mean_tokens_learning=mean_tokens_learning,
        mean_tokens_vanilla=mean_tokens_vanilla,
        tokens_diff=mean_tokens_learning - mean_tokens_vanilla,
        tokens_p_value=tokens_p,
        tokens_significant=tokens_p < 0.05,
        tokens_cohens_d=tokens_cohens_d,
        success_odds_ratio=odds_ratio,
    )


def _cohens_d(group1: Sequence[float | int], group2: Sequence[float | int]) -> float:
    """Calculate Cohen's d effect size.

    Args:
        group1: First group values
        group2: Second group values

    Returns:
        Cohen's d value
    """
    n1, n2 = len(group1), len(group2)
    var1 = float(np.var(group1, ddof=1))
    var2 = float(np.var(group2, ddof=1))
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def _interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size.

    Args:
        d: Cohen's d value

    Returns:
        Human-readable interpretation
    """
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def format_comparison_report(stats: ComparisonStats) -> str:
    """Format comparison stats as a human-readable report.

    Args:
        stats: Comparison statistics

    Returns:
        Formatted report string
    """
    lines = [
        "=" * 70,
        "LEARNING VS VANILLA COMPARISON",
        "=" * 70,
        "",
        f"Sample Size: learning={stats.n_learning}, vanilla={stats.n_vanilla}",
        "",
        "SUCCESS RATE:",
        f"  Learning:  {stats.success_rate_learning:.1%}",
        f"  Vanilla:   {stats.success_rate_vanilla:.1%}",
        f"  Diff:      {stats.success_rate_diff:+.1%}",
    ]

    sig = "**" if stats.success_rate_significant else ""
    lines.extend([
        f"  p-value:   {stats.success_rate_p_value:.4f} {sig}",
        f"  Odds ratio: {stats.success_odds_ratio:.2f}",
        f"  Significant at α=0.05: {'YES' if stats.success_rate_significant else 'NO'}",
        "",
        "TIME (seconds per question):",
        f"  Learning:  {stats.mean_time_learning:.2f}s",
        f"  Vanilla:   {stats.mean_time_vanilla:.2f}s",
    ])

    pct_change = ((stats.time_diff / stats.mean_time_vanilla) * 100) if stats.mean_time_vanilla else 0
    sig = "*" if stats.time_significant else ""
    lines.extend([
        f"  Diff:      {stats.time_diff:+.2f}s ({pct_change:+.1f}%)",
        f"  p-value:   {stats.time_p_value:.4f} {sig}",
        f"  Cohen's d: {stats.time_cohens_d:.2f} ({_interpret_cohens_d(stats.time_cohens_d)})",
        "",
        "TOKEN USAGE:",
        f"  Learning:  {stats.mean_tokens_learning:,.0f}",
        f"  Vanilla:   {stats.mean_tokens_vanilla:,.0f}",
    ])

    pct_change = ((stats.tokens_diff / stats.mean_tokens_vanilla) * 100) if stats.mean_tokens_vanilla else 0
    sig = "*" if stats.tokens_significant else ""
    lines.extend([
        f"  Diff:      {stats.tokens_diff:+,.0f} ({pct_change:+.1f}%)",
        f"  p-value:   {stats.tokens_p_value:.4f} {sig}",
        f"  Cohen's d: {stats.tokens_cohens_d:.2f} ({_interpret_cohens_d(stats.tokens_cohens_d)})",
        "",
        "=" * 70,
    ])

    return "\n".join(lines)


def print_comparison_report(stats: ComparisonStats) -> None:
    """Print a formatted comparison report.

    Args:
        stats: Comparison statistics
    """
    print(format_comparison_report(stats))


def run_comparison(
    questions: tuple[Question, ...] | None = None,
    n_runs: int = 1,
    ordering_strategy: OrderingStrategy | None = None,
    config: Config | None = None,
    verbose: bool = True,
) -> ComparisonStats:
    """Run full comparison: evaluate both agents and compute statistics.

    Args:
        questions: Questions to run (defaults to all QUESTIONS)
        n_runs: Number of runs per agent type
        ordering_strategy: Question ordering (defaults to sequential)
        config: Agent configuration
        verbose: Print progress

    Returns:
        ComparisonStats comparing the two agents
    """
    if questions is None:
        questions = QUESTIONS
    if ordering_strategy is None:
        ordering_strategy = STRATEGIES[0]  # sequential
    if config is None:
        config = Config(_env_file=None)  # pyright: ignore[reportCallIssue]

    all_learning_metrics: list[RunMetrics] = []
    all_vanilla_metrics: list[RunMetrics] = []

    for run_num in range(1, n_runs + 1):
        if verbose:
            console.print(f"\n[bold]Run {run_num}/{n_runs}[/bold]")

        # Run vanilla agent
        vanilla_metrics = run_evaluation(
            questions, "vanilla", ordering_strategy, config, verbose=verbose
        )
        all_vanilla_metrics.extend(vanilla_metrics)

        # Run learning agent
        learning_metrics = run_evaluation(
            questions, "learning", ordering_strategy, config, verbose=verbose
        )
        all_learning_metrics.extend(learning_metrics)

    # Compute and return comparison stats
    stats = compute_comparison_stats(all_learning_metrics, all_vanilla_metrics)

    if verbose:
        print_comparison_report(stats)

    return stats


# Entry point for running as a module
if __name__ == "__main__":
    import sys

    # Parse command line arguments
    n_questions = 10  # Default to 10 questions for quick test
    n_runs = 1

    if len(sys.argv) > 1:
        n_questions = int(sys.argv[1])
    if len(sys.argv) > 2:
        n_runs = int(sys.argv[2])

    # Run comparison
    subset = QUESTIONS[:n_questions]
    console.print(f"[bold]Running comparison with {n_questions} questions, {n_runs} run(s)[/bold]")
    run_comparison(questions=subset, n_runs=n_runs)
