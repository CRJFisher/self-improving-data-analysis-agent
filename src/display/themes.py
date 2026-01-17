"""Color constants and styling for TUI display."""

# Phase colors (for panel borders and titles)
PHASE_COLORS = {
    "user_interaction": "blue",
    "learning_loop": "green",
    "tool_editor": "magenta",
    "retry": "yellow",
    "evaluator": "cyan",
}

# Status indicators
STATUS_SUCCESS = "[green]OK[/green]"
STATUS_ERROR = "[red]X[/red]"
STATUS_RUNNING = "[yellow]...[/yellow]"
STATUS_PENDING = "[dim]o[/dim]"

# Code display settings
CODE_THEME = "monokai"
CODE_MAX_LINES = 25
CODE_TRUNCATE_SHOW_FIRST = 20
CODE_TRUNCATE_SHOW_LAST = 3
