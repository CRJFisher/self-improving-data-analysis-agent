"""Tool handlers for agent tool calls."""

from src.agent.state import AgentState
from src.execution.sandbox import execute_sandboxed
from src.memory.store import Helper, KnowledgeEntry, PendingHelper, save_helper, save_knowledge


def handle_execute_code(state: AgentState, tool_input: dict) -> str:
    """Execute Python code in a sandboxed environment.

    The code must define an `analyze(df)` function that takes the dataframe
    and returns the result.
    """
    code = tool_input.get("code", "")

    if not code.strip():
        return "Error: No code provided"

    result = execute_sandboxed(code, state.df)

    if result.success:
        formatted_value = _format_result(result.value)
        # Include print output if any was captured
        if result.printed_output:
            return f"{result.printed_output}\n\nResult: {formatted_value}"
        return f"Result: {formatted_value}"
    else:
        # Include any print output even on error (helpful for debugging)
        if result.printed_output:
            return f"{result.printed_output}\n\nError: {result.error}"
        return f"Error: {result.error}"


def _format_result(value) -> str:
    """Format the result value for display."""
    if value is None:
        return "No result returned (function returned None)"

    # Handle pandas types
    try:
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            if len(value) > 20:
                return f"DataFrame with {len(value)} rows:\n{value.head(20).to_string()}\n... (truncated)"
            return value.to_string()

        if isinstance(value, pd.Series):
            if len(value) > 20:
                return f"Series with {len(value)} items:\n{value.head(20).to_string()}\n... (truncated)"
            return value.to_string()
    except ImportError:
        pass

    # Handle numeric types
    if isinstance(value, float):
        # Format as currency if it looks like a financial value
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.4f}"

    if isinstance(value, dict):
        # Format dict nicely
        lines = [f"  {k}: {v}" for k, v in value.items()]
        return "{\n" + "\n".join(lines) + "\n}"

    return str(value)


def handle_save_helper(state: AgentState, tool_input: dict) -> str:
    """Save a learned helper function to the improvements store.

    Creates or updates a helper function based on the tool input.
    If a helper with the same name already exists, it is replaced.
    """
    try:
        helper = Helper(
            name=tool_input["name"],
            category=tool_input["category"],
            code=tool_input["code"],
            description=tool_input["description"],
            triggered_by=tool_input["triggered_by"],
        )

        save_helper(helper, state.improvements_path)

        return f"Helper '{helper.name}' saved successfully to improvements store."
    except KeyError as e:
        return f"Error: Missing required field: {e}"
    except Exception as e:
        return f"Error saving helper: {e}"


def handle_save_helper_pending(
    tool_input: dict,
    existing_helper_names: set[str],
) -> tuple[str, PendingHelper]:
    """Create a PendingHelper without persisting to disk.

    Used during the learning loop to collect helpers before they are
    verified by re-running the user-interaction agent.

    Args:
        tool_input: Tool input containing helper fields
        existing_helper_names: Set of existing helper names (to determine if update)

    Returns:
        Tuple of (success message, PendingHelper)

    Raises:
        KeyError: If required field is missing
    """
    helper = Helper(
        name=tool_input["name"],
        category=tool_input["category"],
        code=tool_input["code"],
        description=tool_input["description"],
        triggered_by=tool_input["triggered_by"],
    )

    is_update = helper.name in existing_helper_names
    pending = PendingHelper(helper=helper, is_update=is_update)

    action = "updated" if is_update else "created"
    return f"Helper '{helper.name}' {action} (pending verification).", pending


def handle_save_knowledge(state: AgentState, tool_input: dict) -> str:
    """Save domain knowledge as a key-value pair.

    Creates or updates a knowledge entry based on the tool input.
    If an entry with the same key already exists, it is replaced.
    """
    try:
        entry = KnowledgeEntry(
            key=tool_input["key"],
            value=tool_input["value"],
            context=tool_input["context"],
        )

        save_knowledge(entry, state.improvements_path)

        return f"Knowledge saved: '{entry.key}' = {entry.value}"
    except KeyError as e:
        return f"Error: Missing required field: {e}"
    except Exception as e:
        return f"Error saving knowledge: {e}"
