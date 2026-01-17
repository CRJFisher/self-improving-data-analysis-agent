"""Phase display context managers for TUI."""

from contextlib import contextmanager
from typing import Iterator

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from src.display.themes import PHASE_COLORS

console = Console()


@contextmanager
def phase_panel(
    phase_name: str,
    phase_type: str,
    subtitle: str | None = None,
) -> Iterator[None]:
    """Context manager that wraps content in a phase panel.

    Args:
        phase_name: Display name for the phase (e.g., "User-Interaction Agent")
        phase_type: Key for PHASE_COLORS (e.g., "user_interaction")
        subtitle: Optional subtitle (e.g., question preview, iteration info)
    """
    color = PHASE_COLORS.get(phase_type, "white")

    # Build title
    title = f"[bold {color}]{phase_name}[/bold {color}]"

    # Build subtitle if provided
    subtitle_text = f"[dim]{subtitle}[/dim]" if subtitle else None

    # Print opening
    console.print()
    console.print(
        Panel(
            Text(""),  # Empty panel start marker
            title=title,
            subtitle=subtitle_text,
            border_style=color,
            padding=(0, 1),
        ),
        end="",
    )
    console.print()

    try:
        yield
    finally:
        # Print closing rule
        console.print(Rule(style=color))
        console.print()


def phase_header(
    phase_name: str,
    phase_type: str,
    subtitle: str | None = None,
) -> None:
    """Print a phase header without requiring a context manager.

    Use this for phases that don't have a clear end boundary.
    """
    color = PHASE_COLORS.get(phase_type, "white")
    title = f"[bold {color}]{phase_name}[/bold {color}]"

    if subtitle:
        title += f" [dim]- {subtitle}[/dim]"

    console.print()
    console.print(Rule(title, style=color))


def phase_footer(phase_type: str) -> None:
    """Print a phase footer line."""
    color = PHASE_COLORS.get(phase_type, "white")
    console.print(Rule(style=color))
    console.print()


def iteration_header(iteration: int, max_iterations: int) -> None:
    """Print a learning loop iteration header."""
    console.print()
    console.print(
        Rule(
            f"[bold green]Iteration {iteration}/{max_iterations}[/bold green]",
            style="green",
        )
    )


def decision_display(
    decision: str,
    reason: str,
    suggestion: str | None = None,
    helpers_persisted: int = 0,
) -> None:
    """Display an evaluator decision prominently."""
    # Decision styling
    if decision == "PERSIST_AND_STOP":
        decision_style = "green bold"
        decision_icon = "[green]OK[/green]"
    else:
        decision_style = "yellow bold"
        decision_icon = "[yellow]...[/yellow]"

    console.print()
    console.print(f"  {decision_icon} Decision: [{decision_style}]{decision}[/]")
    console.print(f"  [dim]Reason: {reason}[/dim]")

    if suggestion:
        console.print(f"  [yellow]Suggestion: {suggestion}[/yellow]")

    if helpers_persisted > 0:
        console.print(f"  [green]Persisted {helpers_persisted} helper(s)[/green]")
