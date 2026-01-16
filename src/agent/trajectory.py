"""Trajectory data structures for recording agent execution.

A trajectory captures the full history of an agent's execution for a query,
using a flexible message list to support multi-turn conversations including
user feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

from src.errors.detection import DetectedError

if TYPE_CHECKING:
    from src.memory.store import PendingImprovements


# Message types for trajectory
@dataclass(frozen=True)
class UserInput:
    """User's question or input."""

    content: str


@dataclass(frozen=True)
class ToolCall:
    """Record of a single tool call."""

    name: str
    input: dict
    result: str
    is_error: bool = False


@dataclass(frozen=True)
class AgentOutput:
    """Agent's text response."""

    content: str


@dataclass(frozen=True)
class UserFeedback:
    """User's feedback on an answer."""

    content: str


# Union type for any message
Message = Union[UserInput, ToolCall, AgentOutput, UserFeedback]


@dataclass(frozen=True)
class Trajectory:
    """Complete record of an agent's execution for a query.

    Uses a message list for flexibility in capturing multi-turn conversations
    including user feedback.
    """

    messages: tuple[Message, ...]
    error: DetectedError | None = None
    loop_error: str | None = None  # Error from the agent loop itself (e.g., max turns)


# Helper functions to extract data from trajectories


def get_question(trajectory: Trajectory) -> str:
    """Get the initial user question (first UserInput)."""
    for msg in trajectory.messages:
        if isinstance(msg, UserInput):
            return msg.content
    return ""


def get_tool_calls(trajectory: Trajectory) -> tuple[ToolCall, ...]:
    """Get all tool calls from the trajectory."""
    return tuple(m for m in trajectory.messages if isinstance(m, ToolCall))


def get_final_answer(trajectory: Trajectory) -> str:
    """Get the last agent output."""
    for msg in reversed(trajectory.messages):
        if isinstance(msg, AgentOutput):
            return msg.content
    return ""


def get_user_feedback(trajectory: Trajectory) -> str | None:
    """Get user feedback if any (last UserFeedback)."""
    for msg in reversed(trajectory.messages):
        if isinstance(msg, UserFeedback):
            return msg.content
    return None


def get_code_executed(trajectory: Trajectory) -> str:
    """Get the last code that was executed, if any."""
    for tc in reversed(get_tool_calls(trajectory)):
        if tc.name == "execute_code":
            return tc.input.get("code", "")
    return ""


def get_last_result(trajectory: Trajectory) -> str:
    """Get the result of the last tool call, if any."""
    tool_calls = get_tool_calls(trajectory)
    if tool_calls:
        return tool_calls[-1].result
    return ""


def had_error(trajectory: Trajectory) -> bool:
    """Check if the trajectory had any errors."""
    return trajectory.error is not None or trajectory.loop_error is not None


def had_recovery(trajectory: Trajectory) -> bool:
    """Check if there was an error followed by successful recovery.

    This is a signal that learning should capture the recovery pattern.
    """
    tool_calls = get_tool_calls(trajectory)
    if len(tool_calls) < 2:
        return False

    # Look for error followed by success
    found_error = False
    for tc in tool_calls:
        if tc.is_error:
            found_error = True
        elif found_error and not tc.is_error:
            return True
    return False


def with_feedback(trajectory: Trajectory, feedback: str) -> Trajectory:
    """Return a new trajectory with user feedback appended."""
    return Trajectory(
        messages=trajectory.messages + (UserFeedback(content=feedback),),
        error=trajectory.error,
        loop_error=trajectory.loop_error,
    )


@dataclass(frozen=True)
class TrajectoryWithImprovements:
    """Trajectory paired with pending improvements from the tool-editor.

    The pending_improvements are not yet persisted to disk. They are held
    in memory until the evaluator confirms they should be persisted.
    """

    trajectory: Trajectory
    pending_improvements: PendingImprovements

    @property
    def helpers_created(self) -> tuple[str, ...]:
        """Names of newly created helpers."""
        return self.pending_improvements.helpers_created

    @property
    def helpers_updated(self) -> tuple[str, ...]:
        """Names of updated helpers."""
        return self.pending_improvements.helpers_updated

    @property
    def had_changes(self) -> bool:
        """Check if any helpers were created or updated."""
        return self.pending_improvements.had_changes
