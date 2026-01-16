from anthropic.types import ToolParam

TOOL_NAMES = ("execute_code",)

EXECUTE_CODE_DESCRIPTION = """Execute Python code to analyze the dataframe.

Write a function named `analyze` that takes `df` (a pandas DataFrame) as its only parameter and returns the result.

Example:
```python
def analyze(df):
    # Filter for Product A in Q1 2020
    filtered = df[
        (df['Product'] == 'Product A') &
        (df['Fiscal Quarter'] == 'Q1') &
        (df['Fiscal Year'] == 2020) &
        (df['FSLine Statement L2'] == 'Gross Revenue')
    ]
    return filtered['Amount in USD'].sum()
```

Available in namespace: df, pd (pandas), np (numpy).
Your function will be called and its return value sent back to you.

IMPORTANT: Always define a function named `analyze` that takes `df` as parameter."""

TOOLS: list[ToolParam] = [
    {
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
    },
]


def get_tools() -> list[ToolParam]:
    """Return the tool definitions for Claude."""
    return TOOLS
