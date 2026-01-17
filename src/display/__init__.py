"""TUI display module for visual output."""

from src.display.components import (
    display_answer,
    display_code,
    display_error,
    display_helper_code,
    display_result,
    display_tool_call,
)
from src.display.phases import (
    decision_display,
    iteration_header,
    phase_footer,
    phase_header,
    phase_panel,
)
from src.display.themes import (
    CODE_MAX_LINES,
    CODE_THEME,
    PHASE_COLORS,
    STATUS_ERROR,
    STATUS_PENDING,
    STATUS_RUNNING,
    STATUS_SUCCESS,
)

__all__ = [
    # Components
    "display_answer",
    "display_code",
    "display_error",
    "display_helper_code",
    "display_result",
    "display_tool_call",
    # Phases
    "decision_display",
    "iteration_header",
    "phase_footer",
    "phase_header",
    "phase_panel",
    # Themes
    "CODE_MAX_LINES",
    "CODE_THEME",
    "PHASE_COLORS",
    "STATUS_ERROR",
    "STATUS_PENDING",
    "STATUS_RUNNING",
    "STATUS_SUCCESS",
]
