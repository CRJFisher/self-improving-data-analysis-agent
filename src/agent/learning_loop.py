"""Learning Loop orchestration.

The Learning Loop runs after each user query to potentially improve the
agent's capabilities through learned helper functions.

Architecture:
1. User-Interaction Agent runs and produces a trajectory
2. Tool-Editor Agent reviews trajectory and may create/edit helpers (not persisted)
3. Re-run User-Interaction Agent with pending helpers
4. Evaluator Agent compares original vs retry trajectory
5. If PERSIST_AND_STOP, persist helpers; if RERUN_TOOL_EDITOR, iterate with feedback
6. Loop until PERSIST_AND_STOP or max iterations reached
"""

from dataclasses import dataclass

from anthropic.types import MessageParam
from rich.console import Console

from src.agent.evaluator import EvaluatorDecision, run_evaluator
from src.agent.loop import run_agent_with_trajectory
from src.agent.state import AgentState
from src.agent.tool_editor import build_tool_editor_prompt, get_tools as get_tool_editor_tools
from src.agent.tool_handlers import handle_save_helper_pending
from src.agent.trajectory import (
    Trajectory,
    TrajectoryWithImprovements,
    get_question,
)
from src.memory.store import (
    PendingHelper,
    PendingImprovements,
    load_improvements,
    merge_improvements_with_pending,
    persist_pending_improvements,
)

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

    The loop:
    1. Runs tool-editor to create helpers (not persisted)
    2. Re-runs user-interaction agent with pending helpers
    3. Evaluator compares original vs retry trajectory
    4. Persists helpers if successful, or iterates with feedback

    Args:
        state: Current agent state
        trajectory: Initial trajectory from user-interaction
        max_iterations: Maximum learning iterations (default 5)

    Returns:
        LearningLoopResult with final trajectory and changes made
    """
    all_helpers_created: list[str] = []
    all_helpers_updated: list[str] = []
    original_trajectory = trajectory
    current_trajectory = trajectory
    final_decision: EvaluatorDecision | None = None
    tool_editor_feedback: str | None = None
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        console.print(f"[dim]Learning loop iteration {iteration}/{max_iterations}[/dim]")

        # 1. Run Tool-Editor Agent (does NOT persist helpers)
        trajectory_with_improvements = run_tool_editor(
            state, current_trajectory, iteration, feedback=tool_editor_feedback
        )
        pending = trajectory_with_improvements.pending_improvements

        # Track all changes
        all_helpers_created.extend(pending.helpers_created)
        all_helpers_updated.extend(pending.helpers_updated)

        # 2. If no changes, stop early (nothing to test)
        if not pending.had_changes:
            final_decision = EvaluatorDecision(
                decision="PERSIST_AND_STOP",
                reason="No helpers were created or updated - nothing to test",
            )
            console.print(f"[dim]Evaluator: {final_decision.decision} - {final_decision.reason}[/dim]")
            break

        # 3. Inject pending improvements into state (in-memory only)
        merged_improvements = merge_improvements_with_pending(state.improvements, pending)
        state_with_pending = AgentState(
            df=state.df,
            improvements=merged_improvements,
            improvements_path=state.improvements_path,
            client=state.client,
            model=state.model,
        )

        # 4. Re-run User-Interaction Agent with the same question
        console.print("[dim]Re-running with new helpers...[/dim]")
        _, retry_trajectory = run_agent_with_trajectory(
            state_with_pending,
            get_question(original_trajectory),  # Always use original question
        )

        # 5. Run Evaluator to compare original vs retry trajectory
        decision = run_evaluator(
            client=state.client,
            model=state.model,
            original_trajectory=original_trajectory,
            retry_trajectory=retry_trajectory,
            pending_improvements=pending,
            iteration=iteration,
            max_iterations=max_iterations,
        )
        final_decision = decision

        console.print(f"[dim]Evaluator: {decision.decision} - {decision.reason}[/dim]")

        # 6. If learning was successful, persist helpers and stop
        if decision.decision == "PERSIST_AND_STOP":
            persist_pending_improvements(pending, state.improvements_path)
            console.print(f"[green]Persisted {len(pending.pending_helpers)} helper(s)[/green]")
            current_trajectory = retry_trajectory
            break

        # 7. If RERUN_TOOL_EDITOR, continue with feedback
        tool_editor_feedback = decision.tool_editor_feedback
        current_trajectory = retry_trajectory
        if tool_editor_feedback:
            console.print(f"[yellow]Tool-Editor feedback: {tool_editor_feedback}[/yellow]")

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
    feedback: str | None = None,
) -> TrajectoryWithImprovements:
    """Run the Tool-Editor Agent to potentially create/edit helpers.

    Helpers are NOT persisted to disk. They are returned as PendingImprovements
    for verification by re-running the user-interaction agent.

    Args:
        state: Current agent state
        trajectory: Trajectory to analyze
        iteration: Current iteration number
        feedback: Optional feedback from evaluator on previous iteration

    Returns:
        TrajectoryWithImprovements with pending helpers (not persisted)
    """
    # Load current improvements for context
    improvements = load_improvements(state.improvements_path)

    # Build the Tool-Editor prompt
    system_prompt = build_tool_editor_prompt(trajectory, improvements)

    # Add feedback section if provided
    if feedback:
        system_prompt += f"""

## Feedback from Previous Iteration

The evaluator provided the following feedback on the helpers you created:

{feedback}

Please address this feedback when creating or updating helpers.
"""

    # Get tool definitions
    tools = get_tool_editor_tools()

    # Run the Tool-Editor agent loop
    user_message = "Review this trajectory and create/update helpers as needed."
    if feedback:
        user_message += "\n\nNote: Address the feedback from the previous iteration."

    messages: list[MessageParam] = [
        {
            "role": "user",
            "content": user_message,
        }
    ]

    pending_helpers: list[PendingHelper] = []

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

                    if block.name == "save_helper":
                        block_input = block.input if isinstance(block.input, dict) else {}

                        try:
                            # Use pending handler instead of persisting
                            result_msg, pending_helper = handle_save_helper_pending(
                                block_input, existing_helper_names
                            )
                            pending_helpers.append(pending_helper)

                            # Update existing names for tracking
                            existing_helper_names.add(pending_helper.helper.name)

                            action = "Updating" if pending_helper.is_update else "Creating"
                            console.print(f"[{'yellow' if pending_helper.is_update else 'green'}]{action} helper: {pending_helper.helper.name}[/]")

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result_msg,
                                "is_error": False,
                            })
                        except KeyError as e:
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": f"Error: Missing required field: {e}",
                                "is_error": True,
                            })
                    else:
                        # Unknown tool
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": f"Error: Unknown tool '{block.name}'",
                            "is_error": True,
                        })

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

    # Build PendingImprovements from collected helpers
    pending_improvements = PendingImprovements(pending_helpers=tuple(pending_helpers))

    return TrajectoryWithImprovements(
        trajectory=trajectory,
        pending_improvements=pending_improvements,
    )
