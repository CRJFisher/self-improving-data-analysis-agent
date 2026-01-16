"""Tool definitions for the User-Interaction Agent."""

from anthropic.types import ToolParam

TOOL_NAMES = ("execute_code",)

EXECUTE_CODE_DESCRIPTION = """Execute Python code to analyze the dataframe.

Write a function named `analyze` that takes `df` (a pandas DataFrame) as its only parameter and returns the result.

Example:
```python
def analyze(df):
    # Filter and aggregate data
    filtered = df[df['category'] == 'A']
    return filtered['value'].sum()
```

Available in namespace: df, pd (pandas), np (numpy).
Your function will be called and its return value sent back to you.

IMPORTANT: Always define a function named `analyze` that takes `df` as parameter."""

EXECUTE_CODE_TOOL: ToolParam = {
    "name": "execute_code",
    "description": EXECUTE_CODE_DESCRIPTION,
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code defining an analyze(df) function",
            },
        },
        "required": ["code"],
    },
}

TOOLS: list[ToolParam] = [EXECUTE_CODE_TOOL]


def get_tools() -> list[ToolParam]:
    """Return the tool definitions for the User-Interaction Agent."""
    return TOOLS
