"""Shared evaluation logic for agent responses.

Provides:
- Extraction utilities for parsing answers
- Validation functions for different answer types
- Main evaluation entry point
- LLM-as-judge evaluation for learning loop results

Extracted from e2e_tests/agent_loop_test.py for reuse in evaluation framework.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import anthropic
from pydantic import BaseModel

from src.agent.learning_loop import LearningLoopResult
from src.agent.trajectory import (
    ToolCall,
    Trajectory,
    get_question,
    get_tool_calls,
    had_error,
    had_recovery,
)
from src.evaluation.types import EvaluationVerdict
from src.memory.store import load_improvements, load_knowledge


@dataclass
class AnswerEvaluation:
    """Result of evaluating an agent answer."""

    success: bool
    verdict: EvaluationVerdict
    reasoning: str


# =============================================================================
# EXTRACTION UTILITIES
# =============================================================================


def extract_numbers(text: str) -> list[float]:
    """Extract all numeric values from text, handling currency formatting.

    Args:
        text: Text to extract numbers from

    Returns:
        List of extracted float values
    """
    # Match numbers with optional currency symbols, commas, and decimals
    pattern = r"[\$€£]?\s*-?[\d,]+\.?\d*"
    matches = re.findall(pattern, text)
    numbers = []
    for match in matches:
        # Remove currency symbols, spaces, and commas
        cleaned = re.sub(r"[\$€£,\s]", "", match)
        if cleaned and cleaned not in ("", "-", "."):
            try:
                numbers.append(float(cleaned))
            except ValueError:
                pass
    return numbers


def extract_percentage_with_sign(text: str) -> list[float]:
    """Extract percentage values with their sign (positive or negative).

    Args:
        text: Text to extract percentages from

    Returns:
        List of extracted percentage values (e.g., -22.19 for "-22.19%")
    """
    # Match percentages like "28.72%", "-22.19%", "- 22.19%"
    pattern = r"-?\s*\d+\.?\d*\s*%"
    matches = re.findall(pattern, text)
    percentages = []
    for match in matches:
        cleaned = match.replace("%", "").replace(" ", "")
        try:
            percentages.append(float(cleaned))
        except ValueError:
            pass
    return percentages


def check_answer_identifies(answer: str, target: str) -> bool:
    """Check if answer identifies target as THE answer, not just mentions it.

    Looks for patterns like:
    - "Product C had the highest"
    - "The highest ... was Product C"
    - "**Product C**" (highlighted as the answer)
    - Answer starting with "Product C"

    Args:
        answer: The answer text
        target: The target to check for (e.g., "Product C")

    Returns:
        True if target is identified as THE answer
    """
    answer_lower = answer.lower()
    target_lower = target.lower()

    # Pattern 1: Target followed by identifying phrases
    identifying_after = ["had the highest", "has the highest", "is the highest", "was the highest"]
    for phrase in identifying_after:
        if f"{target_lower} {phrase}" in answer_lower:
            return True

    # Pattern 2: Identifying phrases followed by target
    identifying_before = ["highest margin", "highest operating margin", "the highest is", "the highest was"]
    for phrase in identifying_before:
        # Check if the identifying phrase appears near the target
        idx = answer_lower.find(phrase)
        if idx != -1:
            # Look for target within 50 chars after the phrase
            context = answer_lower[idx : idx + len(phrase) + 50]
            if target_lower in context:
                return True

    # Pattern 3: Target is highlighted with ** (markdown bold) at start or prominently
    if f"**{target_lower}**" in answer_lower:
        # Check it's near the start or identified as THE answer
        bold_idx = answer_lower.find(f"**{target_lower}**")
        if bold_idx < 20:  # Near the start
            return True
        # Check if it's the first product mentioned in bold
        first_bold = answer_lower.find("**product")
        if first_bold == bold_idx:
            return True

    return False


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================


def validate_numeric_answer(
    answer: str,
    expected: float,
    tolerance_pct: float = 0.5,
) -> AnswerEvaluation:
    """Validate numeric answer within tolerance.

    Args:
        answer: The answer text
        expected: Expected numeric value
        tolerance_pct: Tolerance percentage (default 0.5%)

    Returns:
        AnswerEvaluation with success/failure and reasoning
    """
    numbers = extract_numbers(answer)
    tolerance = abs(expected) * (tolerance_pct / 100)

    found = any(abs(n - expected) <= tolerance for n in numbers)

    if found:
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning=f"Found expected value ~{expected} in answer",
        )
    else:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning=f"Expected ~{expected}, found numbers: {numbers}",
        )


def validate_negative_percentage(answer: str) -> AnswerEvaluation:
    """Validate that margin/percentage values are negative.

    Args:
        answer: The answer text

    Returns:
        AnswerEvaluation with success/failure and reasoning
    """
    percentages = extract_percentage_with_sign(answer)
    # Filter to likely margin values (exclude things like "100%", small counts, etc.)
    margin_candidates = [p for p in percentages if abs(p) < 100 and abs(p) > 1]

    if not margin_candidates:
        return AnswerEvaluation(
            success=False,
            verdict="needs_improvement",
            reasoning="No margin percentage values found in answer",
        )

    has_negative = any(p < 0 for p in margin_candidates)

    if has_negative:
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning=f"Found negative percentage(s): {margin_candidates}",
        )
    else:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning=f"Expected negative percentage (margins are negative), but found: {margin_candidates}",
        )


def validate_trick_question(
    answer: str,
    expected_phrases: list[str],
) -> AnswerEvaluation:
    """Validate trick question detects the issue.

    Args:
        answer: The answer text
        expected_phrases: Phrases that should appear (any one)

    Returns:
        AnswerEvaluation with success/failure and reasoning
    """
    answer_lower = answer.lower()
    found_phrases = [p for p in expected_phrases if p.lower() in answer_lower]

    if found_phrases:
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning=f"Answer mentions issue: {found_phrases}",
        )
    else:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning=f"Expected answer to mention one of {expected_phrases}",
        )


def validate_identification(
    answer: str,
    must_identify: str,
) -> AnswerEvaluation:
    """Validate answer identifies target as THE answer.

    Args:
        answer: The answer text
        must_identify: Target that must be identified as THE answer

    Returns:
        AnswerEvaluation with success/failure and reasoning
    """
    if check_answer_identifies(answer, must_identify):
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning=f"Answer correctly identifies '{must_identify}' as THE answer",
        )
    else:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning=f"Answer does not identify '{must_identify}' as THE answer",
        )


def validate_string_answer(
    answer: str,
    expected: str,
) -> AnswerEvaluation:
    """Validate string answer contains expected text.

    Handles special case of percentage comparisons like "44.04% -> 43.66%".

    Args:
        answer: The answer text
        expected: Expected string or pattern

    Returns:
        AnswerEvaluation with success/failure and reasoning
    """
    # Handle special case of percentage comparisons like "44.04% -> 43.66%"
    if "->" in expected:
        parts = expected.replace("%", "").split("->")
        expected_values = [float(p.strip()) for p in parts]
        numbers = extract_numbers(answer)

        missing = []
        for exp_val in expected_values:
            found = any(abs(n - exp_val) <= 0.1 for n in numbers)
            if not found:
                missing.append(exp_val)

        if not missing:
            return AnswerEvaluation(
                success=True,
                verdict="success",
                reasoning=f"Found all expected values: {expected_values}",
            )
        else:
            return AnswerEvaluation(
                success=False,
                verdict="failed",
                reasoning=f"Missing values: {missing}, found: {numbers}",
            )
    else:
        # Simple substring match (case-insensitive)
        if expected.lower() in answer.lower():
            return AnswerEvaluation(
                success=True,
                verdict="success",
                reasoning=f"Answer contains '{expected}'",
            )
        else:
            return AnswerEvaluation(
                success=False,
                verdict="failed",
                reasoning=f"Expected answer to contain '{expected}'",
            )


# =============================================================================
# MAIN EVALUATION ENTRY POINT
# =============================================================================


def evaluate_answer(
    answer: str,
    expected_answer: float | str | None = None,
    expected_phrases: list[str] | None = None,
    must_identify: str | None = None,
    expect_negative_pct: bool = False,
) -> AnswerEvaluation:
    """Evaluate an answer against expected criteria.

    Runs applicable validators based on provided criteria. If multiple criteria
    are provided, all must pass for success.

    Args:
        answer: The answer text to evaluate
        expected_answer: Expected numeric or string answer
        expected_phrases: For trick questions, phrases that should appear
        must_identify: For comparison questions, target that must be identified
        expect_negative_pct: Whether to expect negative percentage values

    Returns:
        AnswerEvaluation with aggregated success/failure and reasoning
    """
    if not answer:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning="Empty answer",
        )

    results: list[AnswerEvaluation] = []

    # Validate expected answer
    if expected_answer is not None:
        if isinstance(expected_answer, float):
            results.append(validate_numeric_answer(answer, expected_answer))
        elif isinstance(expected_answer, str):
            results.append(validate_string_answer(answer, expected_answer))

    # Validate trick question phrases
    if expected_phrases:
        results.append(validate_trick_question(answer, expected_phrases))

    # Validate identification
    if must_identify:
        results.append(validate_identification(answer, must_identify))

    # Validate negative percentage
    if expect_negative_pct:
        results.append(validate_negative_percentage(answer))

    # If no criteria provided, just check non-empty
    if not results:
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning="No specific criteria - answer is non-empty",
        )

    # Aggregate results - all must pass
    failures = [r for r in results if not r.success]

    if not failures:
        return AnswerEvaluation(
            success=True,
            verdict="success",
            reasoning="; ".join(r.reasoning for r in results),
        )
    else:
        return AnswerEvaluation(
            success=False,
            verdict="failed",
            reasoning="; ".join(r.reasoning for r in failures),
        )


# =============================================================================
# LLM-AS-JUDGE EVALUATION FOR ANSWER CORRECTNESS
# =============================================================================


class AnswerJudgement(BaseModel):
    """LLM evaluation of answer correctness.

    Uses Pydantic for compatibility with Claude's structured output API.
    """

    is_correct: bool
    confidence: float  # 0.0 to 1.0
    reasoning: str
    expected_value_found: bool
    verdict: EvaluationVerdict


def _format_expected_value(expected: float | dict[str, object] | None) -> str:
    """Format expected value for the LLM prompt."""
    if expected is None:
        return "No expected value (trick question or special case)"

    if isinstance(expected, (int, float)):
        # Format large numbers with commas
        if abs(expected) >= 1000:
            return f"{expected:,.2f}"
        return f"{expected:.2f}"

    if isinstance(expected, dict):
        # Format dict nicely
        if "name" in expected:
            # Identification question (highest/lowest)
            return f"Identify: {expected.get('name')} (value: {expected.get('value', 'N/A')})"
        # Comparison or breakdown
        lines = [f"  {k}: {v:,.2f}" if isinstance(v, (int, float)) else f"  {k}: {v}"
                 for k, v in expected.items()]
        return "Values:\n" + "\n".join(lines)

    return str(expected)


def _format_additional_criteria(criteria: dict[str, object] | None) -> str:
    """Format additional criteria for the LLM prompt."""
    if not criteria:
        return ""

    lines = ["Additional requirements:"]
    if criteria.get("expect_negative_pct"):
        lines.append("- The percentage/margin value MUST be negative")
    if criteria.get("expected_phrases"):
        phrases = criteria["expected_phrases"]
        lines.append(f"- Answer should mention one of: {phrases}")
    if criteria.get("must_identify"):
        lines.append(f"- Must clearly identify '{criteria['must_identify']}' as THE answer")

    return "\n".join(lines) if len(lines) > 1 else ""


def evaluate_answer_with_llm(
    client: anthropic.Anthropic,
    question_text: str,
    answer: str,
    expected_value: float | dict[str, object] | None,
    additional_criteria: dict[str, object] | None = None,
) -> AnswerJudgement:
    """Use Claude to judge whether an answer is correct.

    Args:
        client: Anthropic client
        question_text: The question that was asked
        answer: The agent's answer
        expected_value: The ground truth expected value (float, dict, or None)
        additional_criteria: Extra criteria like expect_negative_pct

    Returns:
        AnswerJudgement with verdict and reasoning
    """
    expected_formatted = _format_expected_value(expected_value)
    criteria_formatted = _format_additional_criteria(additional_criteria)

    prompt = f"""You are evaluating whether a data analysis agent's answer is correct.

QUESTION:
{question_text}

AGENT'S ANSWER:
{answer}

EXPECTED VALUE:
{expected_formatted}

{criteria_formatted}

EVALUATION CRITERIA:
1. For numeric answers: The answer must contain the correct value within 0.5% tolerance
2. For identification questions: The correct entity must be clearly identified as THE answer (not just mentioned)
3. For trick questions (invalid inputs): The answer must recognize that the requested data doesn't exist
4. For comparison/breakdown questions: All expected values should be present

IMPORTANT:
- Focus on whether the FINAL answer is correct, not the reasoning process
- The answer doesn't need to match exact wording, just contain the correct value/entity
- For percentages, check both the value AND the sign (positive/negative)

Evaluate the answer and respond with your judgement."""

    response = client.beta.messages.parse(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        betas=["structured-outputs-2025-11-13"],
        messages=[{"role": "user", "content": prompt}],
        output_format=AnswerJudgement,
    )

    if response.parsed_output is None:
        return AnswerJudgement(
            is_correct=False,
            confidence=0.0,
            reasoning=f"Unable to parse evaluation: stop_reason={response.stop_reason}",
            expected_value_found=False,
            verdict="failed",
        )

    return response.parsed_output


# =============================================================================
# LLM-AS-JUDGE EVALUATION FOR LEARNING LOOP
# =============================================================================


class LearningLoopEvaluation(BaseModel):
    """Evaluation of a learning loop execution.

    Uses Pydantic for compatibility with Claude's structured output API.
    """

    verdict: EvaluationVerdict
    helper_created: bool
    helper_quality: str
    helper_relevance: str
    reasoning: str


def evaluate_learning_loop_result(
    client: anthropic.Anthropic,
    trajectory: Trajectory,
    learning_result: LearningLoopResult,
    improvements_path: Path,
    expected_description: str,
) -> LearningLoopEvaluation:
    """Use Claude to evaluate whether the learning loop produced good helpers.

    Args:
        client: Anthropic client
        trajectory: The original trajectory that was analyzed
        learning_result: The result from the learning loop
        improvements_path: Path to load created helpers
        expected_description: Description of expected learning outcome for this trajectory

    Returns:
        LearningLoopEvaluation with verdict and reasoning
    """
    # Load any created helpers to show their code
    improvements = load_improvements(improvements_path)
    helper_code = ""
    for helper in improvements.helpers:
        if helper.name in learning_result.helpers_created:
            helper_code += f"\n--- {helper.name} ---\n{helper.code}\n"

    # Load any saved knowledge entries
    knowledge_entries = load_knowledge(improvements_path)
    knowledge_text = ""
    for entry in knowledge_entries:
        knowledge_text += f"\n- {entry.key}: {entry.value}"

    question = get_question(trajectory)
    tool_calls = get_tool_calls(trajectory)

    prompt = f"""Evaluate this learning loop execution.

ORIGINAL TRAJECTORY:
Question: {question}
Had Error: {had_error(trajectory)}
Had Recovery Pattern: {had_recovery(trajectory)}

ERROR CONTEXT:
{_format_error_context(trajectory)}

TOOL CALLS:
{_format_tool_calls_for_evaluation(tool_calls)}

EXPECTED LEARNING OUTCOME:
{expected_description.strip()}

ACTUAL LEARNING OUTPUT:
Helpers Created: {list(learning_result.helpers_created)}
Helper Code:
{helper_code if helper_code else "No helpers were created."}

Knowledge Saved:
{knowledge_text if knowledge_text else "No knowledge entries were saved."}

EVALUATION:
Judge the actual output against the EXPECTED LEARNING OUTCOME above.

- "success": Meets the expected outcome criteria
- "needs_improvement": Partially meets criteria but has issues
- "failed": Required helper not created (when description says "MUST"), OR helper doesn't address the pattern

Respond with a JSON object:
{{
    "verdict": "success" | "needs_improvement" | "failed",
    "helper_created": true | false,
    "helper_quality": "assessment of helper code quality if created",
    "helper_relevance": "does it address the expected pattern?",
    "reasoning": "why this verdict?"
}}"""

    response = client.beta.messages.parse(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        betas=["structured-outputs-2025-11-13"],
        messages=[{"role": "user", "content": prompt}],
        output_format=LearningLoopEvaluation,
    )

    if response.parsed_output is None:
        return LearningLoopEvaluation(
            verdict="needs_improvement",
            helper_created=bool(learning_result.helpers_created),
            helper_quality="Unable to parse evaluation",
            helper_relevance="Unknown",
            reasoning=f"Model response incomplete: stop_reason={response.stop_reason}",
        )

    return response.parsed_output


def _format_tool_calls_for_evaluation(tool_calls: tuple[ToolCall, ...]) -> str:
    """Format tool calls for the evaluation prompt."""
    lines = []
    for i, tc in enumerate(tool_calls, 1):
        code = tc.input.get("code", "")[:300] if isinstance(tc.input, dict) else str(tc.input)[:300]
        result = tc.result[:200] if tc.result else "None"
        lines.append(f"{i}. {tc.name} (error={tc.is_error})")
        lines.append(f"   Code: {code}...")
        lines.append(f"   Result: {result}...")
    return "\n".join(lines)


def _format_error_context(trajectory: Trajectory) -> str:
    """Format detailed error context for evaluation prompt.

    Shows both:
    - Trajectory-level DetectedError (from error detection)
    - Tool call errors (is_error=True on individual calls)
    """
    lines = []

    # Trajectory-level error (DetectedError from error detection)
    if trajectory.error:
        lines.append(f"Detected Error Type: {trajectory.error.error_type}")
        lines.append(f"Error Message: {trajectory.error.message}")
        if trajectory.error.code_executed:
            lines.append(f"Code That Failed:\n{trajectory.error.code_executed[:500]}")
        if trajectory.error.result_content:
            lines.append(f"Error Output:\n{trajectory.error.result_content[:300]}")
    else:
        lines.append("Detected Error: None")

    # Tool call errors (is_error=True on individual calls)
    tool_calls = get_tool_calls(trajectory)
    error_calls = [tc for tc in tool_calls if tc.is_error]
    lines.append(f"\nTool Calls With Errors: {len(error_calls)} of {len(tool_calls)}")
    for tc in error_calls:
        lines.append(f"  - {tc.name}: {tc.result[:200] if tc.result else 'No result'}")

    return "\n".join(lines)
