import logging
import os

import anthropic
from anthropic.types import MessageParam
import pandas as pd
from rich.console import Console

from src.agent.router import process_tool_call
from src.agent.state import AgentResponse, AgentState
from src.agent.trajectory import (
    AgentOutput,
    Message,
    ToolCall,
    Trajectory,
    UserInput,
)
from src.agent.user_interaction import build_user_interaction_prompt, get_tools, EXECUTE_CODE_TOOL
from src.config import Config
from src.display import display_tool_call
from src.errors.detection import detect_error, DetectedError
from src.memory.helper_tools import get_helper_tools
from src.memory.store import Improvements

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), force=True)
logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

console = Console()


def build_system_prompt(state: AgentState, learning_mode: bool = False) -> str:
    """Build the system prompt with schema information and optionally knowledge.

    Args:
        state: Agent state with DataFrame and knowledge
        learning_mode: If True, include learned knowledge in the prompt.
            Set to False for vanilla/baseline agents.
    """
    return build_user_interaction_prompt(
        state.df, state.knowledge, include_improvements=learning_mode
    )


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


def create_agent(config: Config) -> AgentState:
    """Initialize agent state from configuration.

    All state starts empty - nothing is loaded from disk.
    """
    df = pd.read_csv(config.data_path)
    client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY from environment

    return AgentState(
        df=df,
        improvements=Improvements(helpers=()),
        knowledge=(),
        client=client,
        model=config.claude_model,
    )


def run_agent_with_trajectory(
    state: AgentState,
    question: str,
    max_turns: int = 10,
    max_empty_responses: int = 2,
    max_retries_per_error: int = 1,
    learning_mode: bool = False,
) -> tuple[AgentResponse, Trajectory]:
    """Run the agent and return both response and trajectory.

    This is used by the learning loop to capture the full execution history.
    The trajectory uses a message list format to capture the conversation
    chronologically.

    Args:
        state: Agent state with DataFrame and improvements
        question: The user's question
        max_turns: Maximum number of agent turns
        max_empty_responses: Maximum consecutive empty responses before failing
        max_retries_per_error: Maximum retries per detected error
        learning_mode: If True, helpers are exposed as callable tools
    """
    # Compute tools based on mode
    if learning_mode and state.improvements.helpers:
        helper_tools = get_helper_tools(state.improvements)
        tools = [EXECUTE_CODE_TOOL] + helper_tools
    else:
        tools = get_tools()

    tool_names = [t['name'] for t in tools]
    logger.debug(f"Tools available: {tool_names}")
    if logger.isEnabledFor(logging.DEBUG):
        console.print(f"[dim][DEBUG] Tools available: {tool_names}[/dim]")

    messages: list[MessageParam] = [{"role": "user", "content": question}]
    trajectory_messages: list[Message] = [UserInput(content=question)]
    empty_response_count = 0
    retry_count = 0
    last_error: DetectedError | None = None

    for _ in range(max_turns):
        response = state.client.messages.create(
            model=state.model,
            max_tokens=8192,
            system=build_system_prompt(state, learning_mode=learning_mode),
            tools=tools,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            text_blocks = [b.text for b in response.content if b.type == "text"]
            final_text = "".join(text_blocks).strip()

            if not final_text and any(isinstance(m, ToolCall) for m in trajectory_messages):
                empty_response_count += 1
                if empty_response_count >= max_empty_responses:
                    agent_response = AgentResponse(
                        answer="",
                        error="Agent returned empty response multiple times",
                        tool_calls=tuple(
                            {"name": m.name, "input": m.input}
                            for m in trajectory_messages
                            if isinstance(m, ToolCall)
                        ),
                    )
                    trajectory = Trajectory(
                        messages=tuple(trajectory_messages),
                        error=last_error,
                        loop_error="Agent returned empty response multiple times",
                    )
                    return agent_response, trajectory

                console.print("[yellow]Empty response, requesting continuation...[/yellow]")
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": "Please provide your answer based on the tool results above."})
                continue

            # Record final agent output
            if final_text:
                trajectory_messages.append(AgentOutput(content=final_text))

            agent_response = AgentResponse(
                answer=final_text,
                tool_calls=tuple(
                    {"name": m.name, "input": m.input}
                    for m in trajectory_messages
                    if isinstance(m, ToolCall)
                ),
            )
            trajectory = Trajectory(
                messages=tuple(trajectory_messages),
                error=last_error,
            )
            return agent_response, trajectory

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    block_input = block.input if isinstance(block.input, dict) else {}
                    logger.debug(f"Tool called: {block.name} with input: {block_input}")
                    if logger.isEnabledFor(logging.DEBUG):
                        console.print(f"[dim][DEBUG] Tool called: {block.name}[/dim]")

                    result = process_tool_call(
                        state, block.id, block.name, block_input
                    )

                    # Record tool call in trajectory
                    trajectory_messages.append(ToolCall(
                        name=block.name,
                        input=block_input,
                        result=result.content,
                        is_error=result.is_error,
                    ))

                    # Display tool call with syntax-highlighted code
                    code = str(block_input.get("code", "")) if block.name == "execute_code" else None
                    display_tool_call(
                        name=block.name,
                        code=code,
                        result=result.content,
                        is_error=result.is_error,
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": result.tool_use_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    })
                elif block.type == "text":
                    console.print(f"[dim]Agent: {block.text}[/dim]")

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

            # Error detection and reflection
            for block in response.content:
                if block.type == "tool_use" and block.name == "execute_code":
                    block_input = block.input if isinstance(block.input, dict) else {}
                    code = str(block_input.get("code", ""))
                    for tr in tool_results:
                        if tr["tool_use_id"] == block.id:
                            error = detect_error(str(tr["content"]), code)
                            if error:
                                last_error = error
                                if retry_count < max_retries_per_error:
                                    retry_count += 1
                                    reflection = build_reflection_message(error)
                                    console.print(
                                        f"[yellow]Error detected, adding reflection (retry {retry_count}/{max_retries_per_error})[/yellow]"
                                    )
                                    messages.append({"role": "user", "content": reflection})
                            else:
                                retry_count = 0
                            break

    agent_response = AgentResponse(
        answer="",
        error="Max turns exceeded without final response",
    )
    trajectory = Trajectory(
        messages=tuple(trajectory_messages),
        error=last_error,
        loop_error="Max turns exceeded without final response",
    )
    return agent_response, trajectory
