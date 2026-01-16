"""Trajectory data structures for recording agent execution.

A trajectory captures the full history of an agent's execution for a query,
including the question, code executed, results, and any errors. This is used
by the learning loop to understand what happened and create/improve helpers.
"""

from dataclasses import dataclass, field

from src.errors.detection import DetectedError


@dataclass(frozen=True)
class ToolCall:
    """Record of a single tool call."""

    name: str
    input: dict
    result: str
    is_error: bool = False


@dataclass(frozen=True)
class Trajectory:
    """Complete record of an agent's execution for a query.

    Used by the Tool-Editor agent to understand what happened and
    potentially create or improve helper functions.
    """

    question: str
    tool_calls: tuple[ToolCall, ...]
    final_answer: str
    error: DetectedError | None = None
    loop_error: str | None = None  # Error from the agent loop itself (e.g., max turns)

    @property
    def code_executed(self) -> str:
        """Get the last code that was executed, if any."""
        for tc in reversed(self.tool_calls):
            if tc.name == "execute_code":
                return tc.input.get("code", "")
        return ""

    @property
    def last_result(self) -> str:
        """Get the result of the last tool call, if any."""
        if self.tool_calls:
            return self.tool_calls[-1].result
        return ""

    @property
    def had_error(self) -> bool:
        """Check if the trajectory had any errors."""
        return self.error is not None or self.loop_error is not None

    @property
    def had_recovery(self) -> bool:
        """Check if there was an error followed by successful recovery.

        This is a signal that learning should capture the recovery pattern.
        """
        if not self.tool_calls or len(self.tool_calls) < 2:
            return False

        # Look for error followed by success
        found_error = False
        for tc in self.tool_calls:
            if tc.is_error:
                found_error = True
            elif found_error and not tc.is_error:
                return True
        return False


@dataclass(frozen=True)
class TrajectoryWithImprovements:
    """Trajectory paired with any improvements that were made."""

    trajectory: Trajectory
    helpers_created: tuple[str, ...] = field(default_factory=tuple)
    helpers_updated: tuple[str, ...] = field(default_factory=tuple)

    @property
    def had_changes(self) -> bool:
        """Check if any helpers were created or updated."""
        return bool(self.helpers_created or self.helpers_updated)
