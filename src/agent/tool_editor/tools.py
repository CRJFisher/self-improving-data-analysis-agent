"""Tool definitions for the Tool-Editor Agent."""

from anthropic.types import ToolParam

TOOL_NAMES = ("save_helper", "save_knowledge")

SAVE_HELPER_DESCRIPTION = """Save a learned helper function to the improvements store.

When creating/editing helpers, follow these requirements:

1. AGGRESSIVE PARAMETER VALIDATION
   - ALWAYS validate that parameter values exist in the dataset
   - Raise ValueError with descriptive message listing valid options
   - Example: raise ValueError(f"Value '{value}' not found. Valid: {valid_values}")

2. AGGRESSIVE LOGGING
   - Log ALL intermediate values using print() with function name prefix
   - Example: print(f"[function_name] filtered_count: {len(filtered_df)}")
   - This enables future Tool-Editor agents to diagnose issues and rewrite helpers

3. CLEAR DOCSTRINGS
   - Explain WHEN to use the helper
   - Document parameters, return type, and possible errors"""

SAVE_HELPER_TOOL: ToolParam = {
    "name": "save_helper",
    "description": SAVE_HELPER_DESCRIPTION,
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Function name (snake_case)",
            },
            "category": {
                "type": "string",
                "enum": ["discovery", "processing"],
                "description": "discovery = exposes data structure; processing = performs calculations",
            },
            "code": {
                "type": "string",
                "description": "Complete Python function definition with docstring explaining WHEN to use it",
            },
            "description": {
                "type": "string",
                "description": "One-line description for the helper list in the prompt",
            },
            "triggered_by": {
                "type": "string",
                "description": "Error/situation that triggered this learning",
            },
        },
        "required": ["name", "category", "code", "description", "triggered_by"],
    },
}

SAVE_KNOWLEDGE_DESCRIPTION = """Save domain knowledge as a key-value pair.

Use this for DEFINITIONS and FACTS that don't need code:
- Category groupings or mappings clarified by the user
- Threshold definitions provided by the user
- Any term or concept the user has clarified

If a key already exists, the value will be updated.

Do NOT use this for reusable code - use save_helper instead."""

SAVE_KNOWLEDGE_TOOL: ToolParam = {
    "name": "save_knowledge",
    "description": SAVE_KNOWLEDGE_DESCRIPTION,
    "input_schema": {
        "type": "object",
        "properties": {
            "key": {
                "type": "string",
                "description": "Unique key to identify this knowledge entry",
            },
            "value": {
                "type": "string",
                "description": "The knowledge value to store",
            },
            "context": {
                "type": "string",
                "description": "What triggered this learning (for audit trail)",
            },
        },
        "required": ["key", "value", "context"],
    },
}

TOOLS: list[ToolParam] = [SAVE_HELPER_TOOL, SAVE_KNOWLEDGE_TOOL]


def get_tools() -> list[ToolParam]:
    """Return the tool definitions for the Tool-Editor Agent."""
    return TOOLS
