"""Error detection for agent tool results.

Detects when code execution returned empty results or errors,
enabling the agent to retry with reflection context.
"""

from dataclasses import dataclass
from typing import Literal

ErrorType = Literal["empty_result", "execution_error"]


@dataclass(frozen=True)
class DetectedError:
    """Detected error from tool execution."""

    error_type: ErrorType
    message: str
    code_executed: str
    result_content: str


# Patterns that indicate empty results (simple substring match)
EMPTY_INDICATORS = (
    "empty dataframe",
    "no data found",
    "no matching",
    "number of records: 0",
)

# Patterns that need word boundary checking
EMPTY_WORD_PATTERNS = (
    " 0 rows",  # Space before ensures word boundary
    "\n0 rows",
    "(0 rows",
)

# Exact matches for empty containers (checked separately)
EMPTY_CONTAINERS = ("[]", "{}")

# Patterns that indicate execution errors
ERROR_INDICATORS = ("NameError", "KeyError", "TypeError", "ValueError", "AttributeError")

# Patterns that indicate error prefix (must check more carefully)
ERROR_PREFIXES = ("Error:",)


def is_empty_result(content: str) -> bool:
    """Check if result indicates empty/no data found."""
    content_lower = content.lower()

    # Check for empty indicator phrases
    for indicator in EMPTY_INDICATORS:
        if indicator in content_lower:
            return True

    # Check for word-boundary patterns (e.g., "0 rows" but not "10 rows")
    for pattern in EMPTY_WORD_PATTERNS:
        if pattern in content_lower:
            return True

    # Special case: starts with "0 rows"
    if content_lower.startswith("0 rows"):
        return True

    # Check for empty containers (exact match or as the trimmed result)
    content_stripped = content.strip()
    if content_stripped in EMPTY_CONTAINERS:
        return True

    return False


def is_execution_error(content: str) -> bool:
    """Check if result indicates an execution error."""
    # Check for Python error types
    for error_type in ERROR_INDICATORS:
        if error_type in content:
            return True

    # Check for error prefix, but only at the start of a line
    for prefix in ERROR_PREFIXES:
        if content.startswith(prefix) or f"\n{prefix}" in content:
            return True

    return False


def detect_error(tool_result_content: str, code: str) -> DetectedError | None:
    """Detect if a tool result indicates an error worth retrying.

    Args:
        tool_result_content: The content returned from the tool
        code: The code that was executed

    Returns:
        DetectedError if an error was found, None if the result looks successful
    """
    if is_empty_result(tool_result_content):
        return DetectedError(
            error_type="empty_result",
            message="Query returned no results",
            code_executed=code,
            result_content=tool_result_content,
        )

    if is_execution_error(tool_result_content):
        return DetectedError(
            error_type="execution_error",
            message="Code execution failed",
            code_executed=code,
            result_content=tool_result_content,
        )

    return None
