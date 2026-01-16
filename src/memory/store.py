"""Persistent memory storage for learned helper functions.

Implements a Voyager-style skill library where helpers are stored as executable
Python code. Helpers are categorized as either:
- Discovery: Expose dataset structure (e.g., get_valid_products, get_l1_l2_mapping)
- Processing: Perform reusable calculations (e.g., calculate_operating_margin)
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal
import json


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
    """A helper created but not yet persisted to disk.

    Used during the learning loop to track helpers before they are
    verified by re-running the user-interaction agent.
    """

    helper: Helper
    is_update: bool  # True if this updates an existing helper


@dataclass(frozen=True)
class PendingImprovements:
    """Collection of helpers created during learning, not yet persisted.

    These are created by the tool-editor and held in memory until the
    evaluator confirms they should be persisted.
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


def load_improvements(path: Path) -> Improvements:
    """Load all improvements from JSON file.

    Args:
        path: Path to improvements directory or JSON file

    Returns:
        Improvements containing all loaded helpers
    """
    json_path = _get_json_path(path)

    if not json_path.exists():
        return Improvements(helpers=())

    data = json.loads(json_path.read_text())
    helpers = tuple(
        Helper(
            name=h["name"],
            category=h["category"],
            code=h["code"],
            description=h["description"],
            triggered_by=h["triggered_by"],
            created_at=h.get("created_at", ""),
        )
        for h in data.get("helpers", [])
    )
    return Improvements(helpers=helpers)


def save_helper(helper: Helper, path: Path) -> None:
    """Add or replace a helper in the improvements file.

    If a helper with the same name exists, it is REPLACED (not duplicated).
    This enables iterative improvement across loop iterations.

    Args:
        helper: The helper to save
        path: Path to improvements directory or JSON file
    """
    improvements = load_improvements(path)

    # Replace if exists, otherwise append
    helpers = [h for h in improvements.helpers if h.name != helper.name]
    helpers.append(helper)

    _write_improvements(path, helpers)


def delete_helper(name: str, path: Path) -> bool:
    """Remove a helper from the improvements file.

    Args:
        name: Name of the helper to delete
        path: Path to improvements directory or JSON file

    Returns:
        True if helper was found and deleted, False otherwise
    """
    improvements = load_improvements(path)
    original_count = len(improvements.helpers)

    helpers = [h for h in improvements.helpers if h.name != name]

    if len(helpers) == original_count:
        return False

    _write_improvements(path, helpers)
    return True


def merge_improvements_with_pending(
    improvements: Improvements,
    pending: PendingImprovements,
) -> Improvements:
    """Create a new Improvements object with pending helpers merged in.

    Used to inject pending helpers into AgentState before re-running
    the user-interaction agent. Does NOT persist to disk.

    Args:
        improvements: Current persisted improvements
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


def persist_pending_improvements(
    pending: PendingImprovements,
    path: Path,
) -> None:
    """Persist pending helpers to the improvements file.

    Called only when the evaluator decides learning was successful.

    Args:
        pending: The pending improvements to persist
        path: Path to improvements directory or JSON file
    """
    for ph in pending.pending_helpers:
        save_helper(ph.helper, path)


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


def _get_json_path(path: Path) -> Path:
    """Get the path to the improvements.json file.

    Args:
        path: Either a directory path or direct path to JSON file

    Returns:
        Path to the improvements.json file
    """
    if path.suffix == ".json":
        return path
    return path / "improvements.json"


def _write_improvements(path: Path, helpers: list[Helper]) -> None:
    """Write improvements to JSON file.

    Args:
        path: Path to improvements directory or JSON file
        helpers: List of helpers to write
    """
    json_path = _get_json_path(path)

    # Ensure directory exists
    json_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "helpers": [
            {
                "name": h.name,
                "category": h.category,
                "code": h.code,
                "description": h.description,
                "triggered_by": h.triggered_by,
                "created_at": h.created_at,
            }
            for h in helpers
        ]
    }
    json_path.write_text(json.dumps(data, indent=2))


# Knowledge storage functions


def _get_knowledge_json_path(path: Path) -> Path:
    """Get the path to the knowledge.json file.

    Args:
        path: Either a directory path or direct path to JSON file

    Returns:
        Path to the knowledge.json file
    """
    if path.suffix == ".json":
        return path
    return path / "knowledge.json"


def load_knowledge(path: Path) -> tuple[KnowledgeEntry, ...]:
    """Load all knowledge entries from JSON file.

    Args:
        path: Path to knowledge directory or JSON file

    Returns:
        Tuple of KnowledgeEntry objects
    """
    json_path = _get_knowledge_json_path(path)

    if not json_path.exists():
        return ()

    data = json.loads(json_path.read_text())
    return tuple(
        KnowledgeEntry(
            key=k["key"],
            value=k["value"],
            context=k["context"],
            created_at=k.get("created_at", ""),
        )
        for k in data.get("knowledge", [])
    )


def save_knowledge(entry: KnowledgeEntry, path: Path) -> None:
    """Add or replace a knowledge entry (keyed by entry.key).

    If an entry with the same key exists, it is REPLACED (not duplicated).

    Args:
        entry: The knowledge entry to save
        path: Path to knowledge directory or JSON file
    """
    existing = load_knowledge(path)

    # Replace if exists, otherwise append
    entries = [e for e in existing if e.key != entry.key]
    entries.append(entry)

    _write_knowledge(path, entries)


def _write_knowledge(path: Path, entries: list[KnowledgeEntry]) -> None:
    """Write knowledge entries to JSON file.

    Args:
        path: Path to knowledge directory or JSON file
        entries: List of knowledge entries to write
    """
    json_path = _get_knowledge_json_path(path)

    # Ensure directory exists
    json_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "knowledge": [
            {
                "key": e.key,
                "value": e.value,
                "context": e.context,
                "created_at": e.created_at,
            }
            for e in entries
        ]
    }
    json_path.write_text(json.dumps(data, indent=2))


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
