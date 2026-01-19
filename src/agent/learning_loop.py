"""Learning Loop orchestration.

The Learning Loop runs after each user query to potentially improve the
agent's capabilities through learned helper functions.

Architecture:
1. User-Interaction Agent runs and produces a trajectory
2. Tool-Editor Agent reviews trajectory and may create/edit helpers (in-memory only)
3. Re-run User-Interaction Agent with pending helpers
4. Evaluator Agent compares original vs retry trajectory
5. If PERSIST_AND_STOP, merge helpers into state; if RERUN_TOOL_EDITOR, iterate with feedback
6. Loop until PERSIST_AND_STOP or max iterations reached

Note: All state is in-memory only. Nothing is persisted to disk.
"""

from dataclasses import dataclass

from anthropic.types import MessageParam
from rich.console import Console

from src.agent.evaluator import EvaluatorDecision, run_evaluator
from src.display import (
    decision_display,
    display_helper_code,
    iteration_header,
    phase_footer,
    phase_header,
)
from src.agent.loop import run_agent_with_trajectory
from src.agent.state import AgentState
from src.agent.tool_editor import build_tool_editor_prompt, get_tools as get_tool_editor_tools
from src.agent.tool_handlers import handle_save_helper_pending, handle_save_knowledge_pending
from src.agent.trajectory import (
    Trajectory,
    get_question,
    get_tool_calls,
)
from src.memory.store import (
    KnowledgeEntry,
    PendingHelper,
    PendingImprovements,
    merge_improvements_with_pending,
    merge_knowledge,
)

console = Console()

DEFAULT_MAX_ITERATIONS = 5


def _format_tool_outputs(trajectory: Trajectory) -> str:
    """Format tool call results from a trajectory for feedback."""
    tool_calls = get_tool_calls(trajectory)
    if not tool_calls:
        return "(No tool calls)"

    lines = []
    for i, tc in enumerate(tool_calls, 1):
        error_marker = " [ERROR]" if tc.is_error else ""
        result = tc.result[:300] + "..." if tc.result and len(tc.result) > 300 else tc.result
        lines.append(f"{i}. `{tc.name}`{error_marker}: {result}")
    return "\n".join(lines)


@dataclass(frozen=True)
class ToolEditorResult:
    """Result from running the tool-editor."""

    pending_improvements: PendingImprovements
    knowledge_entries: tuple[KnowledgeEntry, ...]


@dataclass(frozen=True)
class LearningLoopResult:
    """Result of running the learning loop."""

    final_trajectory: Trajectory
    iterations_used: int
    helpers_created: tuple[str, ...]
    helpers_updated: tuple[str, ...]
    final_decision: EvaluatorDecision | None
    updated_state: AgentState


def run_learning_loop(
    state: AgentState,
    trajectory: Trajectory,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> LearningLoopResult:
    """Run the learning loop to potentially improve agent capabilities.

    The loop:
    1. Runs tool-editor to create helpers (in-memory only)
    2. Re-runs user-interaction agent with pending helpers
    3. Evaluator compares original vs retry trajectory
    4. Merges helpers into state if successful, or iterates with feedback

    All state changes are in-memory only - nothing is persisted to disk.

    Args:
        state: Current agent state
        trajectory: Initial trajectory from user-interaction
        max_iterations: Maximum learning iterations (default 5)

    Returns:
        LearningLoopResult with final trajectory, changes made, and updated state
    """
    all_helpers_created: list[str] = []
    all_helpers_updated: list[str] = []
    cumulative_pending_helpers: list[PendingHelper] = []  # Track helpers across iterations
    accumulated_knowledge: tuple[KnowledgeEntry, ...] = state.knowledge  # Start with existing knowledge
    original_trajectory = trajectory
    current_trajectory = trajectory
    final_decision: EvaluatorDecision | None = None
    suggestion_for_improvement: str | None = None
    previous_pending: PendingImprovements | None = None
    previous_retry_trajectory: Trajectory | None = None
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        iteration_header(iteration, max_iterations)

        # 1. Run Tool-Editor Agent (does NOT persist - returns in-memory results)
        phase_header("Tool-Editor", "tool_editor", f"Iteration {iteration}")
        tool_editor_result = run_tool_editor(
            state,
            current_trajectory,
            iteration,
            feedback=suggestion_for_improvement,
            previous_pending=previous_pending,
            retry_trajectory=previous_retry_trajectory,
        )
        pending = tool_editor_result.pending_improvements
        phase_footer("tool_editor")

        # Accumulate knowledge from this iteration
        for entry in tool_editor_result.knowledge_entries:
            accumulated_knowledge = merge_knowledge(accumulated_knowledge, entry)

        # Track all changes for reporting
        all_helpers_created.extend(pending.helpers_created)
        all_helpers_updated.extend(pending.helpers_updated)

        # Accumulate helpers across iterations (dedupe by name, later wins)
        if pending.had_changes:
            for ph in pending.pending_helpers:
                # Remove any existing helper with same name (update semantics)
                cumulative_pending_helpers = [
                    p for p in cumulative_pending_helpers if p.helper.name != ph.helper.name
                ]
                cumulative_pending_helpers.append(ph)

        # 2. If no changes THIS iteration, check if we have cumulative helpers
        if not pending.had_changes:
            # If we have accumulated helpers from previous iterations, merge them
            if cumulative_pending_helpers:
                cumulative_pending = PendingImprovements(
                    pending_helpers=tuple(cumulative_pending_helpers)
                )
                final_decision = EvaluatorDecision(
                    decision="PERSIST_AND_STOP",
                    reason="No new helpers this iteration - keeping previous helpers",
                )
                decision_display(
                    final_decision.decision,
                    final_decision.reason,
                    helpers_persisted=len(cumulative_pending_helpers),
                )
            else:
                final_decision = EvaluatorDecision(
                    decision="PERSIST_AND_STOP",
                    reason="No helpers were created or updated - nothing to test",
                )
                decision_display(
                    final_decision.decision,
                    final_decision.reason,
                )
            break

        # 3. Inject ALL accumulated improvements into state (in-memory)
        # Use cumulative helpers so retry has access to all helpers from all iterations
        cumulative_pending = PendingImprovements(
            pending_helpers=tuple(cumulative_pending_helpers)
        )
        merged_improvements = merge_improvements_with_pending(state.improvements, cumulative_pending)
        state_with_pending = AgentState(
            df=state.df,
            improvements=merged_improvements,
            knowledge=accumulated_knowledge,
            client=state.client,
            model=state.model,
        )

        # 4. Re-run User-Interaction Agent with the same question
        phase_header("Retry Execution", "retry", "With new helpers")
        _, retry_trajectory = run_agent_with_trajectory(
            state_with_pending,
            get_question(original_trajectory),  # Always use original question
            learning_mode=True,  # Enable helper tools
        )
        phase_footer("retry")

        # 5. Run Evaluator to compare original vs retry trajectory
        phase_header("Evaluator", "evaluator", "Comparing trajectories")
        decision = run_evaluator(
            client=state.client,
            model=state.model,
            original_trajectory=original_trajectory,
            retry_trajectory=retry_trajectory,
            pending_improvements=cumulative_pending,  # Show all accumulated helpers
            iteration=iteration,
            max_iterations=max_iterations,
        )
        final_decision = decision

        # 6. If learning was successful, merge ALL accumulated helpers and stop
        if decision.decision == "PERSIST_AND_STOP":
            decision_display(
                decision.decision,
                decision.reason,
                helpers_persisted=len(cumulative_pending_helpers),
            )
            phase_footer("evaluator")
            current_trajectory = retry_trajectory
            break

        # 7. If RERUN_TOOL_EDITOR, continue with feedback
        suggestion_for_improvement = decision.suggestion_for_improvement
        decision_display(
            decision.decision,
            decision.reason,
            suggestion=suggestion_for_improvement,
        )
        phase_footer("evaluator")

        previous_pending = pending
        previous_retry_trajectory = retry_trajectory
        current_trajectory = retry_trajectory

    # Build final state with merged improvements and accumulated knowledge
    if cumulative_pending_helpers:
        cumulative_pending = PendingImprovements(
            pending_helpers=tuple(cumulative_pending_helpers)
        )
        final_improvements = merge_improvements_with_pending(state.improvements, cumulative_pending)
    else:
        final_improvements = state.improvements

    updated_state = AgentState(
        df=state.df,
        improvements=final_improvements,
        knowledge=accumulated_knowledge,
        client=state.client,
        model=state.model,
    )

    return LearningLoopResult(
        final_trajectory=current_trajectory,
        iterations_used=iteration,
        helpers_created=tuple(all_helpers_created),
        helpers_updated=tuple(all_helpers_updated),
        final_decision=final_decision,
        updated_state=updated_state,
    )


def run_tool_editor(
    state: AgentState,
    trajectory: Trajectory,
    iteration: int,
    feedback: str | None = None,
    previous_pending: PendingImprovements | None = None,
    retry_trajectory: Trajectory | None = None,
) -> ToolEditorResult:
    """Run the Tool-Editor Agent to potentially create/edit helpers.

    Helpers and knowledge are NOT persisted to disk. They are returned
    for the learning loop to track in-memory.

    Args:
        state: Current agent state
        trajectory: Trajectory to analyze
        iteration: Current iteration number
        feedback: Optional suggestion for improvement from evaluator
        previous_pending: Helpers created in the previous iteration
        retry_trajectory: Trajectory from the retry run with previous helpers

    Returns:
        ToolEditorResult with pending helpers and knowledge entries (not persisted)
    """
    # Use current improvements from state for context
    improvements = state.improvements

    # Build the Tool-Editor prompt (include schema for context)
    system_prompt = build_tool_editor_prompt(trajectory, improvements, state.df)

    # Add previous iteration context if this is a retry
    if feedback or previous_pending:
        system_prompt += """

## Previous Iteration Results

"""
        # Show what helpers were created
        if previous_pending and previous_pending.had_changes:
            system_prompt += "### Helpers You Created\n\n"
            for ph in previous_pending.pending_helpers:
                action = "Updated" if ph.is_update else "Created"
                system_prompt += f"**{action}: {ph.helper.name}**\n"
                system_prompt += f"- Description: {ph.helper.description}\n"
                system_prompt += f"```python\n{ph.helper.code}\n```\n\n"

        # Show the retry trajectory tool outputs
        if retry_trajectory:
            system_prompt += "### Tool Outputs from Retry Run\n\n"
            system_prompt += _format_tool_outputs(retry_trajectory)
            system_prompt += "\n\n"

        # Show the suggestion for improvement
        if feedback:
            system_prompt += f"### Suggestion for Improvement\n\n{feedback}\n"

        system_prompt += "\nPlease address this feedback when updating your helpers."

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
    knowledge_entries: list[KnowledgeEntry] = []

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
                            # Use pending handler - doesn't persist to disk
                            result_msg, pending_helper = handle_save_helper_pending(
                                block_input, existing_helper_names
                            )
                            pending_helpers.append(pending_helper)

                            # Update existing names for tracking
                            existing_helper_names.add(pending_helper.helper.name)

                            # Display helper code with syntax highlighting
                            display_helper_code(
                                name=pending_helper.helper.name,
                                code=pending_helper.helper.code,
                                description=pending_helper.helper.description,
                                is_update=pending_helper.is_update,
                            )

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
                    elif block.name == "save_knowledge":
                        # Collect knowledge entry - doesn't persist to disk
                        block_input = block.input if isinstance(block.input, dict) else {}

                        try:
                            result_msg, entry = handle_save_knowledge_pending(block_input)
                            knowledge_entries.append(entry)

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

    # Build result from collected helpers and knowledge
    pending_improvements = PendingImprovements(pending_helpers=tuple(pending_helpers))

    return ToolEditorResult(
        pending_improvements=pending_improvements,
        knowledge_entries=tuple(knowledge_entries),
    )
