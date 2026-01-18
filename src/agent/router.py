from src.agent import tool_handlers as handlers
from src.agent.state import AgentState, ToolResult
from src.memory.helper_executor import execute_helper_sandboxed
from src.memory.helper_tools import find_helper_by_name


def process_tool_call(
    state: AgentState,
    tool_use_id: str,
    tool_name: str,
    tool_input: dict,
) -> ToolResult:
    """Route tool call to appropriate handler."""
    # Check for helper tool calls first (helper names match tool names directly)
    helper = find_helper_by_name(state.improvements, tool_name)
    if helper is not None:
        try:
            result = execute_helper_sandboxed(helper, tool_input, state.df)
            return ToolResult(tool_use_id=tool_use_id, content=result)
        except Exception as e:
            return ToolResult(
                tool_use_id=tool_use_id,
                content=f"Error executing helper {tool_name}: {e!s}",
                is_error=True,
            )

    handler_map = {
        "execute_code": handlers.handle_execute_code,
        "save_helper": handlers.handle_save_helper,
        "save_knowledge": handlers.handle_save_knowledge,
    }

    handler = handler_map.get(tool_name)
    if handler is None:
        return ToolResult(
            tool_use_id=tool_use_id,
            content=f"Unknown tool: {tool_name}",
            is_error=True,
        )

    try:
        result = handler(state, tool_input)
        return ToolResult(tool_use_id=tool_use_id, content=result)
    except Exception as e:
        return ToolResult(
            tool_use_id=tool_use_id,
            content=f"Error executing {tool_name}: {e!s}",
            is_error=True,
        )
