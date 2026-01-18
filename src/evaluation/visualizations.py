"""Visualization module for overlap comparison results.

Generates charts to demonstrate the economic impact of question overlap
on learning agent effectiveness.
"""

from pathlib import Path

from src.evaluation.types import OverlapScenarioResult


def generate_overlap_report(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate all charts for overlap comparison.

    Args:
        high_overlap: Results from high-overlap scenario
        low_overlap: Results from low-overlap scenario
        output_dir: Directory to save charts (defaults to experiments/charts)

    Returns:
        Dictionary mapping chart names to file paths
    """
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        import numpy as np
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for visualizations. "
            "Install with: uv add matplotlib"
        ) from e

    if output_dir is None:
        output_dir = Path("experiments/charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    charts = {}

    # Chart 1: Learning Curve Comparison
    charts["learning_curve"] = _plot_learning_curves(
        high_overlap, low_overlap, output_dir, plt, np
    )

    # Chart 2: Helper Accumulation
    charts["helper_accumulation"] = _plot_helper_accumulation(
        high_overlap, low_overlap, output_dir, plt, np
    )

    # Chart 3: Economic Comparison (Key Chart)
    charts["economic_comparison"] = _plot_economic_comparison(
        high_overlap, low_overlap, output_dir, plt, np
    )

    # Chart 4: ROI Break-Even
    charts["roi_breakeven"] = _plot_roi_breakeven(
        high_overlap, low_overlap, output_dir, plt, np
    )

    # Chart 5: Time Per Question Trend
    charts["time_trend"] = _plot_time_trend(
        high_overlap, low_overlap, output_dir, plt, np
    )

    return charts


def _plot_learning_curves(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path,
    plt,
    np,
) -> Path:
    """Plot cumulative success rate over questions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, scenario, title in [
        (axes[0], high_overlap, "High Overlap"),
        (axes[1], low_overlap, "Low Overlap"),
    ]:
        # Calculate cumulative success rates
        learning = scenario.learning_per_question
        vanilla = scenario.vanilla_per_question

        positions = [m.position for m in learning]

        learning_cumsum = np.cumsum([1 if m.success else 0 for m in learning])
        learning_rate = learning_cumsum / np.arange(1, len(learning) + 1) * 100

        vanilla_cumsum = np.cumsum([1 if m.success else 0 for m in vanilla])
        vanilla_rate = vanilla_cumsum / np.arange(1, len(vanilla) + 1) * 100

        ax.plot(positions, learning_rate, 'b-', linewidth=2, label='Learning', marker='o', markersize=4)
        ax.plot(positions, vanilla_rate, 'gray', linewidth=2, label='Vanilla', marker='s', markersize=4, linestyle='--')

        ax.set_xlabel('Question Number')
        ax.set_ylabel('Cumulative Success Rate (%)')
        ax.set_title(f'{title}: Learning Curve')
        ax.legend()
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = output_dir / "learning_curve.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def _plot_helper_accumulation(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path,
    plt,
    np,
) -> Path:
    """Plot helper accumulation over questions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, scenario, title, color in [
        (axes[0], high_overlap, "High Overlap", '#2ecc71'),
        (axes[1], low_overlap, "Low Overlap", '#e74c3c'),
    ]:
        learning = scenario.learning_per_question
        positions = [m.position for m in learning]
        cumulative = [m.cumulative_helpers for m in learning]
        created = [m.helpers_created for m in learning]

        # Area chart for cumulative helpers
        ax.fill_between(positions, cumulative, alpha=0.3, color=color)
        ax.plot(positions, cumulative, color=color, linewidth=2, label='Cumulative Helpers')

        # Bar chart for helpers created per question
        ax2 = ax.twinx()
        ax2.bar(positions, created, alpha=0.5, color='orange', width=0.6, label='Created This Question')
        ax2.set_ylabel('Helpers Created', color='orange')
        ax2.tick_params(axis='y', labelcolor='orange')

        ax.set_xlabel('Question Number')
        ax.set_ylabel('Total Helpers Available', color=color)
        ax.tick_params(axis='y', labelcolor=color)
        ax.set_title(f'{title}: Helper Accumulation')
        ax.grid(True, alpha=0.3)

        # Add annotations
        final_helpers = cumulative[-1] if cumulative else 0
        ax.annotate(f'Final: {final_helpers}',
                    xy=(positions[-1], cumulative[-1]) if positions else (0, 0),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, color=color, fontweight='bold')

    plt.tight_layout()
    path = output_dir / "helper_accumulation.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def _plot_economic_comparison(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path,
    plt,
    np,
) -> Path:
    """Plot economic comparison (key chart)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    scenarios = ['High Overlap', 'Low Overlap']
    x = np.arange(len(scenarios))
    width = 0.35

    learning_costs = [
        high_overlap.learning_economics.tokens_per_correct,
        low_overlap.learning_economics.tokens_per_correct,
    ]
    vanilla_costs = [
        high_overlap.vanilla_economics.tokens_per_correct,
        low_overlap.vanilla_economics.tokens_per_correct,
    ]

    bars1 = ax.bar(x - width/2, learning_costs, width, label='Learning Agent', color='#3498db')
    bars2 = ax.bar(x + width/2, vanilla_costs, width, label='Vanilla Agent', color='#95a5a6')

    ax.set_ylabel('Tokens per Correct Answer')
    ax.set_title('Economic Comparison: Cost per Correct Answer')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.legend()

    # Add value labels on bars
    for bar, cost in zip(bars1, learning_costs):
        height = bar.get_height()
        ax.annotate(f'{cost:,.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    for bar, cost in zip(bars2, vanilla_costs):
        height = bar.get_height()
        ax.annotate(f'{cost:,.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    # Add winner annotations
    for i, (learn, vanilla, scenario) in enumerate(zip(learning_costs, vanilla_costs, scenarios)):
        winner = "Learning WINS" if learn < vanilla else "Vanilla WINS"
        color = '#27ae60' if learn < vanilla else '#c0392b'
        ax.annotate(winner,
                    xy=(i, max(learn, vanilla)),
                    xytext=(0, 20), textcoords="offset points",
                    ha='center', fontsize=11, fontweight='bold', color=color)

    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    path = output_dir / "economic_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def _plot_roi_breakeven(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path,
    plt,
    np,
) -> Path:
    """Plot cumulative ROI showing break-even point."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, scenario, title in [
        (axes[0], high_overlap, "High Overlap"),
        (axes[1], low_overlap, "Low Overlap"),
    ]:
        learning = scenario.learning_per_question
        vanilla = scenario.vanilla_per_question

        positions = list(range(1, len(learning) + 1))

        # Cumulative tokens for each agent
        learning_cum = np.cumsum([m.total_tokens for m in learning])
        vanilla_cum = np.cumsum([m.total_tokens for m in vanilla])

        # ROI = savings = vanilla_tokens - learning_tokens
        savings = vanilla_cum - learning_cum

        # Find break-even point (where savings become positive)
        breakeven = None
        for i, s in enumerate(savings):
            if s > 0:
                breakeven = i + 1
                break

        ax.plot(positions, savings, 'b-', linewidth=2, marker='o', markersize=4)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
        ax.fill_between(positions, savings, 0,
                        where=[s > 0 for s in savings],
                        alpha=0.3, color='green', label='Savings')
        ax.fill_between(positions, savings, 0,
                        where=[s <= 0 for s in savings],
                        alpha=0.3, color='red', label='Overhead')

        ax.set_xlabel('Question Number')
        ax.set_ylabel('Cumulative Savings (Vanilla - Learning tokens)')
        ax.set_title(f'{title}: ROI Break-Even Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)

        if breakeven:
            ax.axvline(x=breakeven, color='green', linestyle=':', linewidth=2)
            ax.annotate(f'Break-even: Q{breakeven}',
                        xy=(breakeven, 0),
                        xytext=(10, 30), textcoords='offset points',
                        fontsize=10, fontweight='bold', color='green',
                        arrowprops=dict(arrowstyle='->', color='green'))
        else:
            ax.annotate('No break-even\n(Learning always costs more)',
                        xy=(positions[-1] * 0.7, savings.min() * 0.5),
                        fontsize=10, fontweight='bold', color='red',
                        ha='center')

    plt.tight_layout()
    path = output_dir / "roi_breakeven.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def _plot_time_trend(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path,
    plt,
    np,
) -> Path:
    """Plot time per question with trend lines."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, scenario, title in [
        (axes[0], high_overlap, "High Overlap"),
        (axes[1], low_overlap, "Low Overlap"),
    ]:
        learning = scenario.learning_per_question
        vanilla = scenario.vanilla_per_question

        positions = np.array([m.position for m in learning])
        learning_times = np.array([m.elapsed_seconds for m in learning])
        vanilla_times = np.array([m.elapsed_seconds for m in vanilla])

        # Plot actual times
        ax.plot(positions, learning_times, 'bo-', label='Learning', alpha=0.7, markersize=5)
        ax.plot(positions, vanilla_times, 'gs--', label='Vanilla', alpha=0.7, markersize=5)

        # Add trend lines
        if len(positions) > 1:
            z_learn = np.polyfit(positions, learning_times, 1)
            p_learn = np.poly1d(z_learn)
            ax.plot(positions, p_learn(positions), 'b-', linewidth=2, alpha=0.8)

            z_vanilla = np.polyfit(positions, vanilla_times, 1)
            p_vanilla = np.poly1d(z_vanilla)
            ax.plot(positions, p_vanilla(positions), 'g-', linewidth=2, alpha=0.8)

            # Annotate trend direction
            learn_trend = "decreasing" if z_learn[0] < 0 else "increasing"
            ax.annotate(f'Learning trend: {learn_trend}',
                        xy=(0.02, 0.98), xycoords='axes fraction',
                        fontsize=9, color='blue', va='top')

        ax.set_xlabel('Question Number')
        ax.set_ylabel('Time (seconds)')
        ax.set_title(f'{title}: Time per Question')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = output_dir / "time_trend.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def generate_summary_dashboard(
    high_overlap: OverlapScenarioResult,
    low_overlap: OverlapScenarioResult,
    output_dir: Path | None = None,
) -> Path:
    """Generate a single dashboard image with all key metrics."""
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        import numpy as np
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for visualizations. "
            "Install with: uv add matplotlib"
        ) from e

    if output_dir is None:
        output_dir = Path("experiments/charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Learning Agent Value Analysis: Overlap Comparison', fontsize=14, fontweight='bold')

    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # 1. Economic comparison (top left, spanning 2 columns)
    ax1 = fig.add_subplot(gs[0, :2])
    _add_economic_bars(ax1, high_overlap, low_overlap, np)

    # 2. Key metrics table (top right)
    ax2 = fig.add_subplot(gs[0, 2])
    _add_metrics_table(ax2, high_overlap, low_overlap)

    # 3. Learning curve - high overlap (bottom left)
    ax3 = fig.add_subplot(gs[1, 0])
    _add_learning_curve(ax3, high_overlap, "High Overlap", np)

    # 4. Learning curve - low overlap (bottom middle)
    ax4 = fig.add_subplot(gs[1, 1])
    _add_learning_curve(ax4, low_overlap, "Low Overlap", np)

    # 5. Helper accumulation comparison (bottom right)
    ax5 = fig.add_subplot(gs[1, 2])
    _add_helper_comparison(ax5, high_overlap, low_overlap, np)

    path = output_dir / "summary_dashboard.png"
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


def _add_economic_bars(ax, high, low, np):
    """Add economic comparison bars to axis."""
    scenarios = ['High Overlap', 'Low Overlap']
    x = np.arange(len(scenarios))
    width = 0.35

    learning = [high.learning_economics.tokens_per_correct, low.learning_economics.tokens_per_correct]
    vanilla = [high.vanilla_economics.tokens_per_correct, low.vanilla_economics.tokens_per_correct]

    ax.bar(x - width/2, learning, width, label='Learning', color='#3498db')
    ax.bar(x + width/2, vanilla, width, label='Vanilla', color='#95a5a6')
    ax.set_ylabel('Tokens per Correct Answer')
    ax.set_title('Cost Efficiency Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')


def _add_metrics_table(ax, high, low):
    """Add key metrics table to axis."""
    ax.axis('off')

    data = [
        ['Metric', 'High Overlap', 'Low Overlap'],
        ['Questions', str(high.question_count), str(low.question_count)],
        ['Learning Success', f"{high.learning_economics.success_rate:.0%}", f"{low.learning_economics.success_rate:.0%}"],
        ['Vanilla Success', f"{high.vanilla_economics.success_rate:.0%}", f"{low.vanilla_economics.success_rate:.0%}"],
        ['Helpers Created', str(high.learning_economics.helpers_created), str(low.learning_economics.helpers_created)],
        ['Helper Reuse', f"{high.learning_economics.helper_reuse_rate:.0%}", f"{low.learning_economics.helper_reuse_rate:.0%}"],
        ['Winner', 'Learning' if high.learning_wins_economically else 'Vanilla',
         'Learning' if low.learning_wins_economically else 'Vanilla'],
    ]

    table = ax.table(cellText=data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    # Style header row
    for i in range(3):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(color='white', fontweight='bold')


def _add_learning_curve(ax, scenario, title, np):
    """Add learning curve to axis."""
    learning = scenario.learning_per_question
    vanilla = scenario.vanilla_per_question

    positions = [m.position for m in learning]
    learning_rate = np.cumsum([1 if m.success else 0 for m in learning]) / np.arange(1, len(learning) + 1) * 100
    vanilla_rate = np.cumsum([1 if m.success else 0 for m in vanilla]) / np.arange(1, len(vanilla) + 1) * 100

    ax.plot(positions, learning_rate, 'b-', label='Learning')
    ax.plot(positions, vanilla_rate, 'gray', linestyle='--', label='Vanilla')
    ax.set_xlabel('Question #')
    ax.set_ylabel('Success %')
    ax.set_title(f'{title}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def _add_helper_comparison(ax, high, low, np):
    """Add helper comparison bars."""
    x = np.arange(2)
    created = [high.learning_economics.helpers_created, low.learning_economics.helpers_created]
    reuse = [high.learning_economics.helper_reuse_count, low.learning_economics.helper_reuse_count]

    ax.bar(x - 0.2, created, 0.4, label='Created', color='#e74c3c')
    ax.bar(x + 0.2, reuse, 0.4, label='Reused', color='#2ecc71')
    ax.set_xticks(x)
    ax.set_xticklabels(['High\nOverlap', 'Low\nOverlap'])
    ax.set_ylabel('Count')
    ax.set_title('Helper Creation vs Reuse')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
