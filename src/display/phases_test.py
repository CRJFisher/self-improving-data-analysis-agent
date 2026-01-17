"""Tests for display phases."""

from io import StringIO

from rich.console import Console

from src.display.phases import (
    phase_header,
    iteration_header,
    decision_display,
)
from src.display.themes import PHASE_COLORS


def capture_console_output(func, *args, **kwargs) -> str:
    """Capture console output from a function call."""
    output = StringIO()
    # Temporarily replace the console in the module
    import src.display.phases as phases_module

    original_console = phases_module.console
    phases_module.console = Console(file=output, force_terminal=True, width=100)
    try:
        func(*args, **kwargs)
        return output.getvalue()
    finally:
        phases_module.console = original_console


class TestPhaseHeader:
    def test_displays_phase_name(self) -> None:
        result = capture_console_output(
            phase_header, "Test Phase", "user_interaction"
        )
        assert "Test Phase" in result

    def test_displays_subtitle(self) -> None:
        result = capture_console_output(
            phase_header, "Test Phase", "user_interaction", "My Subtitle"
        )
        assert "My Subtitle" in result


class TestIterationHeader:
    def test_displays_iteration_info(self) -> None:
        result = capture_console_output(iteration_header, 2, 5)
        assert "2" in result
        assert "5" in result


class TestDecisionDisplay:
    def test_persist_and_stop_decision(self) -> None:
        result = capture_console_output(
            decision_display,
            "PERSIST_AND_STOP",
            "Helper improved results",
        )
        assert "PERSIST_AND_STOP" in result
        assert "Helper improved results" in result

    def test_rerun_decision_with_suggestion(self) -> None:
        result = capture_console_output(
            decision_display,
            "RERUN_TOOL_EDITOR",
            "Need better helper",
            suggestion="Add validation",
        )
        assert "RERUN_TOOL_EDITOR" in result
        assert "Add validation" in result

    def test_helpers_persisted_count(self) -> None:
        result = capture_console_output(
            decision_display,
            "PERSIST_AND_STOP",
            "Success",
            helpers_persisted=3,
        )
        assert "3" in result
        assert "helper" in result


class TestPhaseColors:
    def test_all_phase_types_have_colors(self) -> None:
        expected_phases = [
            "user_interaction",
            "learning_loop",
            "tool_editor",
            "retry",
            "evaluator",
        ]
        for phase in expected_phases:
            assert phase in PHASE_COLORS
