"""Evaluator Agent for deciding whether to continue the learning loop.

The Evaluator is a simple LLM call (not a full agent loop) that decides
whether to STOP or CONTINUE the learning loop based on the trajectory
and any changes made by the Tool-Editor.
"""

from dataclasses import dataclass
from typing import Literal
import json

import anthropic

from src.agent.trajectory import TrajectoryWithImprovements


@dataclass(frozen=True)
class EvaluatorDecision:
    """Decision from the Evaluator Agent."""

    decision: Literal["STOP", "CONTINUE"]
    reason: str


EVALUATOR_SYSTEM_PROMPT = """You are an Evaluator agent that decides whether to continue or stop the learning loop.

You will be given:
1. A trajectory (question, code executed, result)
2. Whether any helpers were created or updated

Your job is to decide: Should we re-run the query with the updated tools, or stop?

## Output Format

Respond with ONLY a JSON object in this exact format:
```json
{
  "decision": "STOP" or "CONTINUE",
  "reason": "Brief explanation"
}
```

## Criteria for CONTINUE

- A tool was created or edited (should re-run to verify it works)
- The result seems incorrect based on the query
- There was an error that the new tool might fix

## Criteria for STOP

- No tools were modified (nothing new to test)
- Query was answered successfully with no issues
- Max iterations have been reached (you'll be told)
- The answer looks correct and complete

## Important

- Be conservative with CONTINUE - only continue if there's a clear reason to re-run
- If the Tool-Editor made changes, it's usually worth one re-run to verify
- If no changes were made, STOP (nothing new to test)

Now evaluate the following:
"""


def run_evaluator(
    client: anthropic.Anthropic,
    model: str,
    trajectory_with_improvements: TrajectoryWithImprovements,
    iteration: int,
    max_iterations: int,
) -> EvaluatorDecision:
    """Run the Evaluator to decide whether to continue or stop.

    Args:
        client: Anthropic client
        model: Model to use
        trajectory_with_improvements: The trajectory with any changes made
        iteration: Current iteration number (1-indexed)
        max_iterations: Maximum allowed iterations

    Returns:
        EvaluatorDecision with STOP or CONTINUE and reason
    """
    trajectory = trajectory_with_improvements.trajectory

    # Build the evaluation context
    context = f"""
## Trajectory

**Question:** {trajectory.question}

**Code Executed:**
```python
{trajectory.code_executed or "(no code)"}
```

**Last Result:** {trajectory.last_result[:500] if trajectory.last_result else "(no result)"}

**Final Answer:** {trajectory.final_answer[:500] if trajectory.final_answer else "(no answer)"}

**Had Error:** {trajectory.had_error}

## Changes Made

**Helpers Created:** {list(trajectory_with_improvements.helpers_created) or "None"}
**Helpers Updated:** {list(trajectory_with_improvements.helpers_updated) or "None"}

## Iteration Info

Current iteration: {iteration} of {max_iterations}
"""

    # If we're at max iterations, force STOP
    if iteration >= max_iterations:
        return EvaluatorDecision(
            decision="STOP",
            reason=f"Maximum iterations ({max_iterations}) reached",
        )

    # If no changes were made, STOP (nothing to re-test)
    if not trajectory_with_improvements.had_changes:
        return EvaluatorDecision(
            decision="STOP",
            reason="No helpers were created or updated - nothing to re-test",
        )

    # Call the LLM for evaluation
    response = client.messages.create(
        model=model,
        max_tokens=256,
        system=EVALUATOR_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": context}],
    )

    # Parse the response - extract text from TextBlock
    response_text = ""
    for block in response.content:
        if block.type == "text":
            response_text = block.text
            break

    try:
        # Extract JSON from response (handle markdown code blocks)
        json_text = response_text
        if "```json" in json_text:
            json_text = json_text.split("```json")[1].split("```")[0]
        elif "```" in json_text:
            json_text = json_text.split("```")[1].split("```")[0]

        data = json.loads(json_text.strip())

        decision = data.get("decision", "STOP").upper()
        if decision not in ("STOP", "CONTINUE"):
            decision = "STOP"

        return EvaluatorDecision(
            decision=decision,
            reason=data.get("reason", "No reason provided"),
        )
    except (json.JSONDecodeError, IndexError, KeyError):
        # If we can't parse, default to STOP
        return EvaluatorDecision(
            decision="STOP",
            reason=f"Could not parse evaluator response: {response_text[:100]}",
        )
