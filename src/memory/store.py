"""In-memory storage for learned helper functions and knowledge.

Implements a Voyager-style skill library where helpers are stored as executable
Python code. Helpers are categorized as either:
- Discovery: Expose dataset structure (e.g., get_valid_products, get_l1_l2_mapping)
- Processing: Perform reusable calculations (e.g., calculate_operating_margin)

Note: All state is in-memory only. Nothing is persisted to disk.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal


HelperCategory = Literal["discovery", "processing"]


@dataclass(frozen=True)
class KnowledgeEntry:
    """A piece of domain knowledge stored as a key-value pair.

    Keys are unique identifiers that allow entries to be updated.
    """

    key: str
    value: str
    context: str  # What triggered this learning (for audit trail)
    created_at: str = ""

    def __post_init__(self) -> None:
        # Set created_at if not provided (workaround for frozen dataclass)
        if not self.created_at:
            object.__setattr__(
                self, "created_at", datetime.now(timezone.utc).isoformat()
            )


@dataclass(frozen=True)
class Helper:
    """A learned helper function stored as executable code."""

    name: str
    category: HelperCategory
    code: str
    description: str
    triggered_by: str
    created_at: str = ""

    def __post_init__(self) -> None:
        # Set created_at if not provided (workaround for frozen dataclass)
        if not self.created_at:
            object.__setattr__(
                self, "created_at", datetime.now(timezone.utc).isoformat()
            )


@dataclass(frozen=True)
class Improvements:
    """Collection of learned helper functions."""

    helpers: tuple[Helper, ...]

    @property
    def discovery_helpers(self) -> tuple[Helper, ...]:
        """Get all discovery helpers."""
        return tuple(h for h in self.helpers if h.category == "discovery")

    @property
    def processing_helpers(self) -> tuple[Helper, ...]:
        """Get all processing helpers."""
        return tuple(h for h in self.helpers if h.category == "processing")


@dataclass(frozen=True)
class PendingHelper:
    """A helper created during the learning loop.

    Used during the learning loop to track helpers before they are
    verified by re-running the user-interaction agent.
    """

    helper: Helper
    is_update: bool  # True if this updates an existing helper


@dataclass(frozen=True)
class PendingImprovements:
    """Collection of helpers created during learning.

    These are created by the tool-editor and held in memory until the
    evaluator confirms they should be merged into the agent state.
    """

    pending_helpers: tuple[PendingHelper, ...]

    @property
    def helpers_created(self) -> tuple[str, ...]:
        """Names of newly created helpers."""
        return tuple(p.helper.name for p in self.pending_helpers if not p.is_update)

    @property
    def helpers_updated(self) -> tuple[str, ...]:
        """Names of updated helpers."""
        return tuple(p.helper.name for p in self.pending_helpers if p.is_update)

    @property
    def had_changes(self) -> bool:
        """Check if any helpers were created or updated."""
        return bool(self.pending_helpers)

    @property
    def all_helpers(self) -> tuple[Helper, ...]:
        """Get all helper objects."""
        return tuple(p.helper for p in self.pending_helpers)


def merge_improvements_with_pending(
    improvements: Improvements,
    pending: PendingImprovements,
) -> Improvements:
    """Create a new Improvements object with pending helpers merged in.

    Used to inject pending helpers into AgentState. Updates replace existing
    helpers with the same name.

    Args:
        improvements: Current improvements
        pending: Pending helpers to merge

    Returns:
        New Improvements with pending helpers included (updates replace existing)
    """
    # Build dict of existing helpers (name -> helper)
    helpers_dict = {h.name: h for h in improvements.helpers}

    # Merge pending helpers (updates replace existing)
    for ph in pending.pending_helpers:
        helpers_dict[ph.helper.name] = ph.helper

    return Improvements(helpers=tuple(helpers_dict.values()))


def merge_knowledge(
    existing: tuple[KnowledgeEntry, ...],
    new_entry: KnowledgeEntry,
) -> tuple[KnowledgeEntry, ...]:
    """Merge a new knowledge entry into existing entries (in-memory).

    If an entry with the same key exists, it is replaced.

    Args:
        existing: Existing knowledge entries
        new_entry: New entry to merge

    Returns:
        Tuple of knowledge entries with new entry merged
    """
    entries = [e for e in existing if e.key != new_entry.key]
    entries.append(new_entry)
    return tuple(entries)


def exec_helpers(improvements: Improvements) -> dict[str, Callable[..., Any]]:
    """Execute helper code strings and return callable functions.

    All helpers are executed in a shared namespace so they can call each other.

    Args:
        improvements: The improvements containing helpers to execute

    Returns:
        Dictionary mapping helper names to callable functions
    """
    # Import pandas and numpy for helper code
    namespace: dict[str, Any] = {}
    exec("import pandas as pd", namespace)
    exec("import numpy as np", namespace)

    # Execute all helper code in the shared namespace
    for helper in improvements.helpers:
        exec(helper.code, namespace)

    # Extract just the helper functions
    return {h.name: namespace[h.name] for h in improvements.helpers}


def format_helpers_for_prompt(improvements: Improvements) -> str:
    """Format helpers for inclusion in the system prompt.

    Args:
        improvements: The improvements containing helpers to format

    Returns:
        Formatted string listing helpers by category with descriptions
    """
    if not improvements.helpers:
        return ""

    lines = []

    discovery = improvements.discovery_helpers
    processing = improvements.processing_helpers

    if discovery:
        lines.append(
            "## Available Discovery Helpers (call these first to understand the data)"
        )
        for h in discovery:
            lines.append(f"- {h.name}(df, ...): {h.description}")
        lines.append("")

    if processing:
        lines.append("## Available Processing Helpers (use these in your analysis)")
        for h in processing:
            lines.append(f"- {h.name}(...): {h.description}")
        lines.append("")

    if lines:
        lines.insert(0, "")  # Add leading newline for separation

    return "\n".join(lines)


def get_helpers_code_block(improvements: Improvements) -> str:
    """Get all helper code concatenated for injection into execution namespace.

    Args:
        improvements: The improvements containing helpers

    Returns:
        All helper code joined with newlines, or empty string if no helpers
    """
    if not improvements.helpers:
        return ""

    return "\n\n".join(h.code for h in improvements.helpers)


def format_knowledge_for_prompt(entries: tuple[KnowledgeEntry, ...]) -> str:
    """Format knowledge entries for inclusion in system prompt.

    Args:
        entries: Tuple of knowledge entries to format

    Returns:
        Formatted string listing knowledge as key-value pairs
    """
    if not entries:
        return ""

    lines = ["## Known Domain Knowledge", ""]
    for e in entries:
        lines.append(f"- **{e.key}**: {e.value}")

    return "\n".join(lines)
