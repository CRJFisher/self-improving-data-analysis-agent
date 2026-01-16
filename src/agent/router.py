from src.agent import tool_handlers as handlers
from src.agent.state import AgentState, ToolResult


def process_tool_call(
    state: AgentState,
    tool_use_id: str,
    tool_name: str,
    tool_input: dict,
) -> ToolResult:
    """Route tool call to appropriate handler."""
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
