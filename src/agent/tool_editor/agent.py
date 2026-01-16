"""Tool-Editor Agent configuration.

The Tool-Editor Agent reviews trajectories and creates/edits helper functions
to improve future agent performance. It runs after each user query to capture
learnings.
"""

from src.agent.trajectory import (
    AgentOutput,
    ToolCall,
    Trajectory,
    UserFeedback,
    UserInput,
    had_error,
    had_recovery,
)
from src.memory.store import Improvements, format_helpers_for_prompt

TOOL_EDITOR_SYSTEM_PROMPT = """You are a Tool Editor agent that improves data analysis by creating reusable helper functions.

You review agent trajectories (question, code, results) and decide whether to create or update helper functions.

## When to Create Helpers

Create a helper when you see:

1. **Error + Recovery**: The agent made a mistake and fixed it. Capture the fix as a helper.
   - Example: Agent filtered by a value that doesn't exist in the expected column → Create discovery helper to show valid values

2. **Reusable Calculation**: Any formula or computation pattern that could be reused.
   - Example: A ratio, percentage, or aggregation that appears useful → Create processing helper

3. **Data Validation Pattern**: Code that checks if values exist before filtering.
   - Example: Verifying a category exists before filtering → Create discovery helper

## Two Helper Categories

**Discovery Helpers** (category: "discovery")
- Expose dataset structure so agents can explore before assuming
- Examples: get_unique_values, get_column_mapping, get_value_ranges
- Call these FIRST to understand the data

**Processing Helpers** (category: "processing")
- Perform reusable calculations or transformations
- Examples: calculate_ratio, aggregate_by_category, filter_by_criteria
- Use these in analysis code

## Helper Requirements

When creating/editing helpers, you MUST:

1. **AGGRESSIVE PARAMETER VALIDATION**
   - Validate EVERY parameter passed to the function, ensuring that all values exist in the dataset
   - Raise ValueError with descriptive message listing valid options
   ```python
   valid_values = df['column_name'].unique().tolist()
   if value not in valid_values:
       raise ValueError(f"Value '{{value}}' not found. Valid: {{valid_values}}")
   ```

2. **AGGRESSIVE LOGGING**
   - Log ALL intermediate values using print() with function name prefix
   ```python
   print(f"[function_name] intermediate_value: {{value}}")
   print(f"[function_name] filtered_rows: {{len(filtered_df)}}")
   ```

3. **CLEAR DOCSTRINGS**
   - Explain WHEN to use the helper
   - Document parameters, return type, and possible errors

## Example Good Helper

```python
def calculate_ratio(df, numerator_filter: dict, denominator_filter: dict, value_column: str) -> float:
    \"\"\"Calculate a ratio between two filtered aggregations.

    Use this when you need to compute ratios like percentages, rates, or proportions
    between two subsets of data.

    Args:
        df: The dataset
        numerator_filter: Dict of {{column: value}} pairs for numerator
        denominator_filter: Dict of {{column: value}} pairs for denominator
        value_column: Column to sum for both numerator and denominator

    Returns:
        The ratio as a float (0.0 if denominator is 0)

    Raises:
        ValueError: If filter values don't exist in dataset
    \"\"\"
    # Validate inputs
    for col, val in numerator_filter.items():
        valid_values = df[col].unique().tolist()
        if val not in valid_values:
            raise ValueError(f"Value '{{val}}' not found in column '{{col}}'. Valid: {{valid_values}}")

    for col, val in denominator_filter.items():
        valid_values = df[col].unique().tolist()
        if val not in valid_values:
            raise ValueError(f"Value '{{val}}' not found in column '{{col}}'. Valid: {{valid_values}}")

    # Build filter masks
    num_mask = pd.Series(True, index=df.index)
    for col, val in numerator_filter.items():
        num_mask &= df[col] == val

    denom_mask = pd.Series(True, index=df.index)
    for col, val in denominator_filter.items():
        denom_mask &= df[col] == val

    # Calculate values
    numerator = df[num_mask][value_column].sum()
    denominator = df[denom_mask][value_column].sum()

    # Log intermediate values
    print(f"[calculate_ratio] Numerator: {{numerator}}")
    print(f"[calculate_ratio] Denominator: {{denominator}}")

    if denominator == 0:
        print(f"[calculate_ratio] Warning: Denominator is 0, returning 0.0")
        return 0.0

    ratio = numerator / denominator
    print(f"[calculate_ratio] Ratio: {{ratio}}")

    return ratio
```

## Available Helpers

{existing_helpers}

## Trajectory to Review (chronological)

{trajectory}

**Summary:**
- Had Error: {had_error}
- Had Recovery: {had_recovery}

## User Feedback Guidance

**CRITICAL**: User feedback (shown as "User Feedback:" in trajectory) is the highest-value learning signal.

1. **Corrections** - User says answer was wrong → Analyze WHY and create helper to prevent
2. **Clarifications** - User clarifies a term or concept → Capture domain knowledge with save_knowledge

## When to use save_knowledge vs save_helper

- **save_helper**: For reusable CODE (functions with validation, logging)
- **save_knowledge**: For DEFINITIONS and FACTS that don't need code
  - Category groupings or mappings clarified by the user
  - Threshold definitions provided by the user
  - Any term or concept the user has clarified

Knowledge is stored as key-value pairs. If a key already exists, the value will be updated.

## Your Task

Review the trajectory above and decide whether to create or update any helpers or save any knowledge.

- If you see a pattern worth capturing as code, use the save_helper tool
- If you see domain knowledge worth capturing, use the save_knowledge tool
- If a helper already exists but could be improved, save it with the same name (it will be replaced)
- If nothing needs to be captured, just respond with "No helpers needed"
"""


def _truncate(text: str, max_len: int = 300) -> str:
    """Truncate text with ellipsis if too long."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def format_trajectory_chronologically(trajectory: Trajectory) -> str:
    """Format trajectory messages in chronological order."""
    lines: list[str] = []
    for i, msg in enumerate(trajectory.messages, 1):
        if isinstance(msg, UserInput):
            lines.append(f"{i}. **User:** {msg.content}")
        elif isinstance(msg, ToolCall):
            code = ""
            if isinstance(msg.input, dict):
                code = msg.input.get("code", "")
            code = _truncate(code)
            result = _truncate(msg.result, 200) if msg.result else "(no result)"
            error_marker = " [ERROR]" if msg.is_error else ""
            lines.append(f"{i}. **Tool Call ({msg.name}){error_marker}**")
            if code:
                lines.append(f"   ```python\n   {code}\n   ```")
            lines.append(f"   Result: {result}")
        elif isinstance(msg, AgentOutput):
            answer = _truncate(msg.content) if msg.content else "(no answer)"
            lines.append(f"{i}. **Agent:** {answer}")
        elif isinstance(msg, UserFeedback):
            lines.append(f"{i}. **User Feedback:** {msg.content}")
    return "\n".join(lines)


def build_tool_editor_prompt(
    trajectory: Trajectory, improvements: Improvements
) -> str:
    """Build the system prompt for the Tool-Editor Agent.

    Args:
        trajectory: The trajectory to analyze for learning opportunities
        improvements: Current improvements to show existing helpers

    Returns:
        Complete system prompt for the Tool-Editor agent
    """
    existing_helpers = format_helpers_for_prompt(improvements)
    if not existing_helpers:
        existing_helpers = "(No helpers created yet)"

    # Format trajectory chronologically
    trajectory_str = format_trajectory_chronologically(trajectory)
    if not trajectory_str:
        trajectory_str = "(No messages in trajectory)"

    # Summary info
    error_flag = had_error(trajectory)
    recovery_flag = had_recovery(trajectory)

    return TOOL_EDITOR_SYSTEM_PROMPT.format(
        existing_helpers=existing_helpers,
        trajectory=trajectory_str,
        had_error=error_flag,
        had_recovery=recovery_flag,
    )
