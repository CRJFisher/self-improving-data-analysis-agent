"""Learning Loop orchestration.

The Learning Loop runs after each user query to potentially improve the
agent's capabilities through learned helper functions.

Architecture:
1. User-Interaction Agent runs and produces a trajectory
2. Tool-Editor Agent reviews trajectory and may create/edit helpers
3. Evaluator Agent decides: STOP or CONTINUE?
4. If CONTINUE, re-run User-Interaction with updated tools
5. Loop until STOP or max iterations reached
"""

from dataclasses import dataclass

from anthropic.types import MessageParam
from rich.console import Console

from src.agent.evaluator import EvaluatorDecision, run_evaluator
from src.agent.router import process_tool_call
from src.agent.state import AgentState
from src.agent.tool_editor import build_tool_editor_prompt, get_tools as get_tool_editor_tools
from src.agent.trajectory import (
    Trajectory,
    TrajectoryWithImprovements,
)
from src.memory.store import load_improvements

console = Console()

DEFAULT_MAX_ITERATIONS = 5


@dataclass(frozen=True)
class LearningLoopResult:
    """Result of running the learning loop."""

    final_trajectory: Trajectory
    iterations_used: int
    helpers_created: tuple[str, ...]
    helpers_updated: tuple[str, ...]
    final_decision: EvaluatorDecision | None


def run_learning_loop(
    state: AgentState,
    trajectory: Trajectory,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> LearningLoopResult:
    """Run the learning loop to potentially improve agent capabilities.

    Args:
        state: Current agent state
        trajectory: Initial trajectory from user-interaction
        max_iterations: Maximum learning iterations (default 5)

    Returns:
        LearningLoopResult with final trajectory and changes made
    """
    all_helpers_created: list[str] = []
    all_helpers_updated: list[str] = []
    current_trajectory = trajectory
    final_decision: EvaluatorDecision | None = None
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        console.print(f"[dim]Learning loop iteration {iteration}/{max_iterations}[/dim]")

        # 1. Run Tool-Editor Agent
        trajectory_with_improvements = run_tool_editor(
            state, current_trajectory, iteration
        )

        # Track all changes
        all_helpers_created.extend(trajectory_with_improvements.helpers_created)
        all_helpers_updated.extend(trajectory_with_improvements.helpers_updated)

        # 2. Run Evaluator
        decision = run_evaluator(
            client=state.client,
            model=state.model,
            trajectory_with_improvements=trajectory_with_improvements,
            iteration=iteration,
            max_iterations=max_iterations,
        )
        final_decision = decision

        console.print(f"[dim]Evaluator: {decision.decision} - {decision.reason}[/dim]")

        # 3. Check if we should stop
        if decision.decision == "STOP":
            break

        # 4. If CONTINUE, reload improvements and we'd re-run
        # But since the User-Interaction Agent needs to be re-run with the same
        # question, we'll let the caller handle that by returning the result
        # The caller (main.py) can decide to re-run if needed

        # For now, we just do one iteration of Tool-Editor per trajectory
        # A full implementation would re-run the User-Interaction Agent here
        break

    return LearningLoopResult(
        final_trajectory=current_trajectory,
        iterations_used=iteration,
        helpers_created=tuple(all_helpers_created),
        helpers_updated=tuple(all_helpers_updated),
        final_decision=final_decision,
    )


def run_tool_editor(
    state: AgentState,
    trajectory: Trajectory,
    iteration: int,
) -> TrajectoryWithImprovements:
    """Run the Tool-Editor Agent to potentially create/edit helpers.

    Args:
        state: Current agent state
        trajectory: Trajectory to analyze
        iteration: Current iteration number

    Returns:
        TrajectoryWithImprovements with any changes made
    """
    # Load current improvements for context
    improvements = load_improvements(state.improvements_path)

    # Build the Tool-Editor prompt
    system_prompt = build_tool_editor_prompt(trajectory, improvements)

    # Get tool definitions
    tools = get_tool_editor_tools()

    # Run the Tool-Editor agent loop
    messages: list[MessageParam] = [
        {
            "role": "user",
            "content": "Review this trajectory and create/update helpers as needed.",
        }
    ]

    helpers_created: list[str] = []
    helpers_updated: list[str] = []

    # Get names of existing helpers to track creates vs updates
    existing_helper_names = {h.name for h in improvements.helpers}

    for _ in range(5):  # Max turns for tool editor
        response = state.client.messages.create(
            model=state.model,
            max_tokens=4096,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        # Check for final response
        if response.stop_reason == "end_turn":
            # Tool-Editor is done
            break

        # Process tool calls
        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    console.print(f"[cyan]Tool-Editor: {block.name}[/cyan]")

                    # Track helper name for reporting
                    if block.name == "save_helper":
                        block_input = block.input if isinstance(block.input, dict) else {}
                        helper_name = str(block_input.get("name", ""))
                        if helper_name:
                            if helper_name in existing_helper_names:
                                helpers_updated.append(helper_name)
                                console.print(f"[yellow]Updating helper: {helper_name}[/yellow]")
                            else:
                                helpers_created.append(helper_name)
                                existing_helper_names.add(helper_name)
                                console.print(f"[green]Creating helper: {helper_name}[/green]")

                    result = process_tool_call(
                        state, block.id, block.name, block.input if isinstance(block.input, dict) else {}
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": result.tool_use_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    })

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

    return TrajectoryWithImprovements(
        trajectory=trajectory,
        helpers_created=tuple(helpers_created),
        helpers_updated=tuple(helpers_updated),
    )
