from anthropic.types import ToolParam

TOOL_NAMES = ("analyze_data", "get_schema", "validate_result", "search_improvements")

TOOLS: list[ToolParam] = [
    {
        "name": "analyze_data",
        "description": (
            "Generate and execute pandas code to analyze the dataset. "
            "Use this to answer questions about the financial data."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The analysis question to answer",
                },
                "approach": {
                    "type": "string",
                    "description": "Brief description of the analysis approach",
                },
            },
            "required": ["question", "approach"],
        },
    },
    {
        "name": "get_schema",
        "description": "Get the schema and sample data from the CSV to understand its structure.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "validate_result",
        "description": (
            "Validate if a computed result makes sense given the question and data context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "result": {
                    "type": "string",
                    "description": "The computed result to validate",
                },
                "question": {
                    "type": "string",
                    "description": "The original question",
                },
            },
            "required": ["result", "question"],
        },
    },
    {
        "name": "search_improvements",
        "description": (
            "Search for relevant learned knowledge and improvements "
            "that may help with the current analysis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for relevant improvements",
                },
            },
            "required": ["query"],
        },
    },
]


def get_tools() -> list[ToolParam]:
    """Return the tool definitions for Claude."""
    return TOOLS
