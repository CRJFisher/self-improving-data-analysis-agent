"""Execute helper functions in a sandboxed environment.

This module provides sandboxed execution of helper functions using the same
Docker container used for execute_code. This ensures helpers run with the
same security constraints as user code.
"""

from typing import Any

import pandas as pd

from src.execution.sandbox import ExecutionResult, execute_sandboxed
from src.memory.store import Helper


def execute_helper_sandboxed(
    helper: Helper,
    tool_input: dict[str, Any],
    df: pd.DataFrame,
) -> str:
    """Execute a helper function in the Docker sandbox.

    Builds code that:
    1. Defines the helper function
    2. Defines analyze(df) that calls the helper with tool_input

    Uses the same sandbox as execute_code for security:
    - Memory limit: 128MB
    - CPU quota: 50%
    - Network disabled
    - Read-only filesystem
    - Non-root user

    Args:
        helper: The helper to execute
        tool_input: Arguments from the tool call (excluding df)
        df: DataFrame to pass to the helper

    Returns:
        Formatted result string
    """
    code = build_helper_execution_code(helper, tool_input)
    result = execute_sandboxed(code, df)
    return format_helper_result(result)


def build_helper_execution_code(
    helper: Helper,
    tool_input: dict[str, Any],
) -> str:
    """Build code string with helper + analyze() wrapper.

    The generated code defines:
    1. The original helper function
    2. An analyze(df) function that calls the helper with provided args

    Args:
        helper: The helper containing the function code
        tool_input: Arguments to pass to the helper (excluding df)

    Returns:
        Complete Python code ready for sandboxed execution
    """
    # Build the argument list for the helper call
    args_parts: list[str] = ["df"]  # df is always first

    for key, value in tool_input.items():
        # Use repr() to safely serialize values (handles strings, None, etc.)
        args_parts.append(f"{key}={_safe_repr(value)}")

    args_str = ", ".join(args_parts)

    # Combine helper code with analyze wrapper
    code = f"""{helper.code}

def analyze(df):
    return {helper.name}({args_str})
"""
    return code


def _safe_repr(value: Any) -> str:
    """Safely represent a value for code generation.

    Uses repr() which handles:
    - Strings with quotes/escapes
    - None -> 'None'
    - Booleans -> 'True'/'False'
    - Numbers -> literal representation
    """
    return repr(value)


def format_helper_result(result: ExecutionResult) -> str:
    """Format ExecutionResult for tool response.

    Matches the format used by handle_execute_code for consistency.

    Args:
        result: The execution result from the sandbox

    Returns:
        Formatted string for the tool response
    """
    if result.success:
        formatted_value = _format_value(result.value)
        if result.printed_output:
            return f"{result.printed_output}\n\nResult: {formatted_value}"
        return f"Result: {formatted_value}"
    else:
        if result.printed_output:
            return f"{result.printed_output}\n\nError: {result.error}"
        return f"Error: {result.error}"


def _format_value(value: Any) -> str:
    """Format a result value for display.

    Handles common types with appropriate formatting.
    """
    if value is None:
        return "No result returned (function returned None)"

    # Handle pandas types
    if isinstance(value, pd.DataFrame):
        if len(value) > 20:
            return f"DataFrame with {len(value)} rows:\n{value.head(20).to_string()}\n... (truncated)"
        return value.to_string()

    if isinstance(value, pd.Series):
        if len(value) > 20:
            return f"Series with {len(value)} items:\n{value.head(20).to_string()}\n... (truncated)"
        return value.to_string()

    # Handle numpy arrays
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            if len(value) > 20:
                return f"Array with {len(value)} items: {value[:20].tolist()}... (truncated)"
            return str(value.tolist())
    except ImportError:
        pass

    # Handle numeric types
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.4f}"

    if isinstance(value, dict):
        lines = [f"  {k}: {v}" for k, v in value.items()]
        return "{\n" + "\n".join(lines) + "\n}"

    return str(value)
