"""Reusable Rich components for TUI display."""

from typing import Any

import pandas as pd
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from src.display.themes import (
    CODE_MAX_LINES,
    CODE_THEME,
    CODE_TRUNCATE_SHOW_FIRST,
    CODE_TRUNCATE_SHOW_LAST,
    STATUS_ERROR,
    STATUS_SUCCESS,
)

console = Console()


def display_code(code: str, title: str = "Code") -> RenderableType:
    """Display Python code with syntax highlighting.

    For long code (>CODE_MAX_LINES), shows first N lines, truncation notice,
    and last M lines.
    """
    lines = code.strip().split("\n")

    if len(lines) <= CODE_MAX_LINES:
        syntax = Syntax(
            code.strip(),
            "python",
            theme=CODE_THEME,
            line_numbers=True,
            word_wrap=True,
        )
        return Panel(syntax, title=f"[bold]{title}[/bold]", border_style="dim")

    # Truncate long code
    first_part = "\n".join(lines[:CODE_TRUNCATE_SHOW_FIRST])
    last_part = "\n".join(lines[-CODE_TRUNCATE_SHOW_LAST:])
    hidden_count = len(lines) - CODE_TRUNCATE_SHOW_FIRST - CODE_TRUNCATE_SHOW_LAST

    first_syntax = Syntax(
        first_part,
        "python",
        theme=CODE_THEME,
        line_numbers=True,
        word_wrap=True,
    )
    truncation_notice = Text(
        f"  ... {hidden_count} more lines ...",
        style="dim italic",
    )
    last_syntax = Syntax(
        last_part,
        "python",
        theme=CODE_THEME,
        line_numbers=True,
        word_wrap=True,
        start_line=len(lines) - CODE_TRUNCATE_SHOW_LAST + 1,
    )

    return Panel(
        Group(first_syntax, truncation_notice, last_syntax),
        title=f"[bold]{title}[/bold]",
        border_style="dim",
    )


def display_result(value: Any, max_rows: int = 15) -> RenderableType:
    """Format a result value for display.

    Handles DataFrames, dicts, lists, scalars, and errors.
    """
    if value is None:
        return Text("None", style="dim italic")

    if isinstance(value, pd.DataFrame):
        return _format_dataframe(value, max_rows)

    if isinstance(value, pd.Series):
        return _format_series(value, max_rows)

    if isinstance(value, dict):
        return _format_dict(value)

    if isinstance(value, (list, tuple)):
        return _format_list(value, max_rows)

    if isinstance(value, float):
        if abs(value) >= 1000:
            return Text(f"{value:,.2f}", style="green bold")
        elif abs(value) < 0.01 and value != 0:
            return Text(f"{value:.6f}", style="green bold")
        else:
            return Text(f"{value:.4f}", style="green bold")

    if isinstance(value, (int, bool)):
        return Text(str(value), style="green bold")

    # String or other - just display as-is
    return Text(str(value), style="green")


def _format_dataframe(df: pd.DataFrame, max_rows: int) -> Table:
    """Format a DataFrame as a Rich Table."""
    table = Table(
        title=f"DataFrame ({len(df)} rows x {len(df.columns)} cols)",
        show_header=True,
        header_style="bold cyan",
        row_styles=["", "dim"],
    )

    for col in df.columns:
        table.add_column(str(col), overflow="fold")

    display_df = df.head(max_rows) if len(df) > max_rows else df
    for _, row in display_df.iterrows():
        table.add_row(*[str(v) for v in row.values])

    if len(df) > max_rows:
        table.add_row(*["..." for _ in df.columns], style="dim italic")

    return table


def _format_series(series: pd.Series, max_rows: int) -> Table:
    """Format a Series as a Rich Table."""
    table = Table(
        title=f"Series ({len(series)} items)",
        show_header=True,
        header_style="bold cyan",
    )

    table.add_column("Index")
    table.add_column(str(series.name) if series.name else "Value")

    display_series = series.head(max_rows) if len(series) > max_rows else series
    for idx, val in display_series.items():
        table.add_row(str(idx), str(val))

    if len(series) > max_rows:
        table.add_row("...", "...", style="dim italic")

    return table


def _format_dict(d: dict) -> RenderableType:
    """Format a dict for display."""
    if not d:
        return Text("{}", style="dim")

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="green")

    for key, value in d.items():
        val_str = str(value)
        if len(val_str) > 100:
            val_str = val_str[:100] + "..."
        table.add_row(str(key), val_str)

    return table


def _format_list(lst: list | tuple, max_items: int) -> RenderableType:
    """Format a list for display."""
    if not lst:
        return Text("[]", style="dim")

    display_lst = lst[:max_items] if len(lst) > max_items else lst
    lines = [f"  {i}. {item}" for i, item in enumerate(display_lst)]

    if len(lst) > max_items:
        lines.append(f"  ... ({len(lst) - max_items} more items)")

    return Text("\n".join(lines), style="green")


def display_tool_call(
    name: str,
    code: str | None,
    result: str,
    is_error: bool,
) -> None:
    """Display a complete tool call with code and result.

    Shows the tool name, syntax-highlighted code (if execute_code),
    and formatted result.
    """
    status = STATUS_ERROR if is_error else STATUS_SUCCESS
    result_style = "red" if is_error else "green"

    # Tool header
    console.print(f"\n[cyan]Tool:[/cyan] {name}")

    # Show code with syntax highlighting for execute_code
    if code:
        console.print(display_code(code))

    # Show result
    result_panel = Panel(
        Text(result, style=result_style),
        title=f"[bold]Result {status}[/bold]",
        border_style=result_style,
    )
    console.print(result_panel)


def display_helper_code(
    name: str,
    code: str,
    description: str,
    is_update: bool,
) -> None:
    """Display a helper function being created or updated."""
    action = "Updating" if is_update else "Creating"
    action_style = "yellow" if is_update else "green"

    console.print(f"\n[{action_style}]{action} helper:[/] [bold]{name}[/bold]")
    console.print(f"[dim]{description}[/dim]")
    console.print(display_code(code, title=f"Helper: {name}"))


def display_answer(answer: str) -> None:
    """Display the final answer from the agent."""
    console.print(f"\n[bold]Answer:[/bold] {answer}\n")


def display_error(message: str, code: str | None = None) -> None:
    """Display an error message with optional code context."""
    parts: list[RenderableType] = [Text(message, style="red bold")]

    if code:
        parts.append(Text("\n\nCode that caused the error:", style="dim"))
        parts.append(
            Syntax(code, "python", theme=CODE_THEME, line_numbers=True)
        )

    console.print(
        Panel(
            Group(*parts),
            title="[bold red]Error[/bold red]",
            border_style="red",
        )
    )
