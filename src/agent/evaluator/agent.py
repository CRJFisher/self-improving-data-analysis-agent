"""Evaluator Agent for deciding whether learning was successful.

The Evaluator compares the original trajectory (before helpers) with the
retry trajectory (after re-running with new helpers) to determine if the
helpers improved the agent's performance.
"""

from dataclasses import dataclass
from typing import Literal

import anthropic
from pydantic import BaseModel

from src.agent.trajectory import (
    AgentOutput,
    ToolCall,
    Trajectory,
    UserFeedback,
    UserInput,
    get_tool_calls,
    had_error,
)
from src.memory.store import PendingImprovements


@dataclass(frozen=True)
class EvaluatorDecision:
    """Decision from the Evaluator Agent."""

    decision: Literal["RERUN_TOOL_EDITOR", "PERSIST_AND_STOP"]
    reason: str
    suggestion_for_improvement: str | None = None  # Actionable suggestion for next tool-editor iteration


class EvaluatorResponse(BaseModel):
    """Response schema for the Evaluator LLM call."""

    decision: Literal["RERUN_TOOL_EDITOR", "PERSIST_AND_STOP"]
    reason: str
    suggestion_for_improvement: str | None = None


EVALUATOR_SYSTEM_PROMPT = """You are an Evaluator agent that decides whether newly created helpers improved the agent's performance.

You will be given:
1. The ORIGINAL trajectory (before new helpers were created)
2. The RETRY trajectory (after re-running with new helpers)
3. The pending helpers that were created

Your job is to compare the two trajectories and decide if learning was successful.

## Comparison Criteria

Compare the two trajectories on:
1. **Correctness**: Did the retry produce a better/more correct answer?
2. **Efficiency**: Did retry use fewer tool calls or avoid errors?
3. **Learning Application**: Did the retry apply the knowledge from the new helper?
   - IMPORTANT: Success does NOT require calling the helper function explicitly
   - If retry implements the same correct logic INLINE, that demonstrates learning
   - Look for: correct formulas, correct column names, correct validation patterns
   - Example: Helper defines "Operating Margin = (Revenue - COGS - OPEX) / Revenue"
     → Retry uses this exact formula inline = SUCCESS (learned the correct approach)
4. **Error Resolution**: Did the helper knowledge fix errors from the original?

## Decision Logic

### PERSIST_AND_STOP (learning successful)

Choose this when ANY of these are true:
- The retry answer is better/more correct than the original
- The retry had fewer errors than the original
- The retry used fewer tool calls (more efficient)
- The retry shows the same logic pattern as documented in the helper (even if inline)
- The retry applied correct methodology that addresses the original issue

### RERUN_TOOL_EDITOR (needs iteration)

Choose this ONLY when:
- The helper has bugs that caused NEW errors in the retry
- The answer got WORSE (not just different - actually worse)
- The helper approach is fundamentally wrong and needs to be rewritten

When returning RERUN_TOOL_EDITOR, you MUST provide specific, actionable feedback in suggestion_for_improvement.

## Important

- Be VERY conservative with RERUN_TOOL_EDITOR - only iterate if there's a clear regression
- If the retry is equal to OR better than the original, choose PERSIST_AND_STOP
- The fact that a helper wasn't explicitly called is NOT a reason to iterate
- Focus on OUTCOMES (did the answer improve?) not MECHANICS (was the helper called?)

Now evaluate the following:
"""


def _truncate(text: str, max_len: int = 200) -> str:
    """Truncate text with ellipsis if too long."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _format_trajectory(trajectory: Trajectory, label: str) -> str:
    """Format a trajectory chronologically for the evaluator prompt."""
    tool_calls = get_tool_calls(trajectory)
    error_count = sum(1 for tc in tool_calls if tc.is_error)

    lines = [f"## {label}", ""]
    for i, msg in enumerate(trajectory.messages, 1):
        if isinstance(msg, UserInput):
            lines.append(f"{i}. **User:** {msg.content}")
        elif isinstance(msg, ToolCall):
            code = ""
            if isinstance(msg.input, dict):
                code = msg.input.get("code", "")
            code = _truncate(code)
            result = _truncate(msg.result, 150) if msg.result else "(no result)"
            error_marker = " [ERROR]" if msg.is_error else ""
            lines.append(f"{i}. **Tool ({msg.name}){error_marker}:** {code}...")
            lines.append(f"   → {result}")
        elif isinstance(msg, AgentOutput):
            lines.append(f"{i}. **Agent:** {_truncate(msg.content)}...")
        elif isinstance(msg, UserFeedback):
            lines.append(f"{i}. **Feedback:** {msg.content}")

    lines.append("")
    lines.append(
        f"**Summary:** {len(tool_calls)} tool calls, {error_count} errors, "
        f"had_error={had_error(trajectory)}"
    )

    return "\n".join(lines)


def _format_pending_helpers(pending: PendingImprovements) -> str:
    """Format pending helpers for the evaluator prompt."""
    if not pending.had_changes:
        return "## Pending Helpers\n\nNone"

    lines = ["## Pending Helpers\n"]
    for ph in pending.pending_helpers:
        action = "Updated" if ph.is_update else "Created"
        lines.append(f"**{action}: {ph.helper.name}**")
        lines.append(f"- Description: {ph.helper.description}")
        lines.append(f"- Category: {ph.helper.category}")
        lines.append(f"- Code:\n```python\n{ph.helper.code}\n```\n")

    return "\n".join(lines)


def run_evaluator(
    client: anthropic.Anthropic,
    model: str,
    original_trajectory: Trajectory,
    retry_trajectory: Trajectory,
    pending_improvements: PendingImprovements,
    iteration: int,
    max_iterations: int,
) -> EvaluatorDecision:
    """Run the Evaluator to compare trajectories and decide if learning succeeded.

    Args:
        client: Anthropic client
        model: Model to use
        original_trajectory: Trajectory from the original run (before helpers)
        retry_trajectory: Trajectory from re-run with new helpers
        pending_improvements: The helpers created by the tool-editor
        iteration: Current iteration number (1-indexed)
        max_iterations: Maximum allowed iterations

    Returns:
        EvaluatorDecision with PERSIST_AND_STOP or RERUN_TOOL_EDITOR
    """
    # Build the evaluation context comparing both trajectories
    context = _format_trajectory(original_trajectory, "ORIGINAL TRAJECTORY (without new helpers)")
    context += "\n"
    context += _format_trajectory(retry_trajectory, "RETRY TRAJECTORY (with new helpers)")
    context += "\n"
    context += _format_pending_helpers(pending_improvements)
    context += f"\n\n## Iteration Info\n\nCurrent iteration: {iteration} of {max_iterations}"

    # If we're at max iterations, force PERSIST_AND_STOP
    if iteration >= max_iterations:
        return EvaluatorDecision(
            decision="PERSIST_AND_STOP",
            reason=f"Maximum iterations ({max_iterations}) reached - persisting current helpers",
        )

    # Call the LLM for evaluation with structured outputs
    response = client.beta.messages.parse(
        model=model,
        max_tokens=512,
        betas=["structured-outputs-2025-11-13"],
        system=EVALUATOR_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": context}],
        output_format=EvaluatorResponse,
    )

    parsed = response.parsed_output
    if parsed is None:
        return EvaluatorDecision(
            decision="PERSIST_AND_STOP",
            reason="Could not parse evaluator response - persisting current helpers",
        )

    return EvaluatorDecision(
        decision=parsed.decision,
        reason=parsed.reason,
        suggestion_for_improvement=parsed.suggestion_for_improvement,
    )
