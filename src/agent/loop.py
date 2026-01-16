import anthropic
from anthropic.types import MessageParam
import pandas as pd
from rich.console import Console

from src.agent.router import process_tool_call
from src.agent.state import AgentResponse, AgentState
from src.agent.tools import get_tools
from src.analysis.schema import extract_schema, format_schema_for_prompt
from src.config import Config
from src.errors.detection import detect_error, DetectedError

console = Console()

SYSTEM_PROMPT_TEMPLATE = """You are a data analysis assistant. You have access to a pandas DataFrame called `df`.

Generate and run code to answer the question.

Be precise with financial calculations. If data doesn't exist, say so clearly.

{schema_section}"""


def build_system_prompt(df: pd.DataFrame) -> str:
    """Build the system prompt with schema information."""
    schema = extract_schema(df)
    schema_section = format_schema_for_prompt(schema)
    return SYSTEM_PROMPT_TEMPLATE.format(schema_section=schema_section)


def build_reflection_message(error: DetectedError) -> str:
    """Build a reflection message to help the agent recover from an error."""
    if error.error_type == "empty_result":
        return f"""Your code returned empty/no results.

**Code executed:**
```python
{error.code_executed}
```

**Result:**
{error.result_content}

This might be because:
1. Filter conditions don't match any data - check what values actually exist in the columns
2. Column names might be at wrong level
3. The combination of filters might be too restrictive

Please explore the data to understand what values exist, then try a different approach."""

    elif error.error_type == "execution_error":
        return f"""Your code had an error.

**Code executed:**
```python
{error.code_executed}
```

**Error:**
{error.result_content}

Please fix the error and try again."""

    return error.result_content


def run_agent(
    state: AgentState,
    question: str,
    max_turns: int = 10,
    max_empty_responses: int = 2,
    max_retries_per_error: int = 1,
) -> AgentResponse:
    """Main agentic loop - process a question and return an answer."""
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    tool_calls_made: list[dict] = []
    empty_response_count = 0
    retry_count = 0  # Track retries for error recovery

    for _ in range(max_turns):
        response = state.client.messages.create(
            model=state.model,
            max_tokens=4096,
            system=build_system_prompt(state.df),
            tools=get_tools(),
            messages=messages,
        )

        # Check if we have a final text response
        if response.stop_reason == "end_turn":
            text_blocks = [b.text for b in response.content if b.type == "text"]
            final_text = "".join(text_blocks).strip()

            # Handle premature end_turn with empty response.
            # Per Claude API docs, this can happen when Claude interprets that the
            # assistant turn is complete after tool results. The fix is to add a
            # continuation prompt in a NEW user message (not mixed with tool results).
            # See: https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
            if not final_text and tool_calls_made:
                empty_response_count += 1
                if empty_response_count >= max_empty_responses:
                    return AgentResponse(
                        answer="",
                        error="Agent returned empty response multiple times",
                        tool_calls=tuple(tool_calls_made),
                    )
                # Add continuation prompt in a NEW user message
                console.print("[yellow]Empty response, requesting continuation...[/yellow]")
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": "Please provide your answer based on the tool results above."})
                continue

            return AgentResponse(
                answer=final_text,
                tool_calls=tuple(tool_calls_made),
            )

        # Process tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    console.print(f"[cyan]Tool:[/cyan] {block.name}")
                    console.print(f"[dim]Input: {block.input}[/dim]")

                    tool_calls_made.append({
                        "name": block.name,
                        "input": block.input,
                    })
                    result = process_tool_call(
                        state, block.id, block.name, block.input
                    )

                    if result.is_error:
                        console.print(f"[red]Error: {result.content}[/red]")
                    else:
                        # Truncate long results for display
                        display_content = result.content
                        if len(display_content) > 100:
                            display_content = display_content[:100] + "..."
                        console.print(f"[green]Result: {display_content}[/green]")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": result.tool_use_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    })
                elif block.type == "text":
                    console.print(f"[dim]Agent: {block.text}[/dim]")

            # Add assistant response and tool results to messages
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            # Check for errors in execute_code results and add reflection if needed
            for block in response.content:
                if block.type == "tool_use" and block.name == "execute_code":
                    block_input = block.input if isinstance(block.input, dict) else {}
                    code = str(block_input.get("code", ""))
                    # Find the corresponding result
                    for result in tool_results:
                        if result["tool_use_id"] == block.id:
                            error = detect_error(result["content"], code)
                            if error and retry_count < max_retries_per_error:
                                retry_count += 1
                                reflection = build_reflection_message(error)
                                console.print(
                                    f"[yellow]Error detected, adding reflection (retry {retry_count}/{max_retries_per_error})[/yellow]"
                                )
                                messages.append({"role": "user", "content": reflection})
                            elif not error:
                                # Reset retry count on success
                                retry_count = 0
                            break

    return AgentResponse(
        answer="",
        error="Max turns exceeded without final response",
    )


def create_agent(config: Config) -> AgentState:
    """Initialize agent state from configuration."""
    df = pd.read_csv(config.data_path)
    client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY from environment
    improvements = load_improvements(config.improvements_path)

    return AgentState(
        df=df,
        improvements=tuple(improvements),
        client=client,
        model=config.claude_model,
    )


def load_improvements(path: str) -> list[dict]:
    """Load improvements from storage. Stub for Task 06."""
    # Will be implemented in Task 06
    return []
