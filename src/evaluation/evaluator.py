"""Shared evaluation logic for agent responses.

Provides:
- Extraction utilities for parsing answers
- Validation functions for different answer types
- Main evaluation entry point

Extracted from e2e_tests/agent_loop_test.py for reuse in evaluation framework.
"""

import re
from dataclasses import dataclass
from typing import Literal

EvaluationVerdict = Literal["failed", "needs_improvement", "success"]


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
