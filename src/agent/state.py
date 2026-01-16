from dataclasses import dataclass, field
from pathlib import Path

import anthropic
import pandas as pd

from src.memory.store import Improvements


@dataclass(frozen=True)
class AgentState:
    """Immutable agent state passed through the loop."""

    df: pd.DataFrame
    improvements: Improvements
    improvements_path: Path
    client: anthropic.Anthropic
    model: str


@dataclass(frozen=True)
class ToolResult:
    """Result from a tool execution."""

    tool_use_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class AgentResponse:
    """Final response from the agent."""

    answer: str
    tool_calls: tuple[dict, ...] = field(default_factory=tuple)
    error: str | None = None
