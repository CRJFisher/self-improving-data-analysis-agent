"""End-to-end tests for the agent loop using real Anthropic API calls.

These tests use claude-haiku-4-5 to minimize costs.
Requires ANTHROPIC_API_KEY environment variable.

The test runs through sample questions in sequence from easy to hard,
allowing the agent to learn and improve as it progresses.
"""

import os
from dataclasses import dataclass

import pytest

from src.agent.loop import create_agent, run_agent_with_trajectory
from src.agent.state import AgentResponse
from src.config import Config
from src.evaluation.evaluator import (
    check_answer_identifies,
    extract_numbers,
    extract_percentage_with_sign,
)


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.docker,
    pytest.mark.skipif(
        os.environ.get("ANTHROPIC_API_KEY") is None,
        reason="ANTHROPIC_API_KEY not set",
    ),
]


@dataclass
class SampleQuestion:
    """A sample question with metadata."""

    question: str
    description: str
    difficulty: str
    max_turns: int
    expected_answer: float | str | None = None  # Expected numeric or text answer
    expected_error_phrases: list[str] | None = None  # For trick questions
    answer_must_identify: str | None = None  # Answer must identify this as THE answer
    expect_negative_percentage: bool = False  # Reported percentage must be negative


# All questions in order from easy to hard
SAMPLE_QUESTIONS = [
    # Easy - basic filtering
    SampleQuestion(
        question="What was the Gross Revenue for Product A in the United States in Q1 2020?",
        description="Basic filtering by product, country, quarter, year, and financial line item",
        difficulty="easy",
        max_turns=5,
        expected_answer=1344323.16,
    ),
    SampleQuestion(
        question="How much did the company spend on Marketing Expenses globally in Q2 2023?",
        description="Filtering and aggregation across all countries",
        difficulty="easy",
        max_turns=5,
        expected_answer=1694527.61,
    ),
    # Medium - multi-step aggregation
    SampleQuestion(
        question="Calculate the total Net Revenue for all products in Q4 2023",
        description="Understanding Net Revenue = Gross Revenue + Returns + Revenue Adjustments",
        difficulty="medium",
        max_turns=7,
        expected_answer=23056772.27,
    ),
    SampleQuestion(
        question="What was the year-over-year growth in total OPEX between Q1 2022 and Q1 2023?",
        description="Multi-quarter comparison, percentage calculations, aggregating OPEX subcategories",
        difficulty="medium",
        max_turns=7,
        expected_answer=2.84,  # percentage
    ),
    # Hard - complex analysis
    SampleQuestion(
        question="Which product had the highest operating margin in Q3 2023?",
        description="Calculating Operating Margin = (Revenue - COGS - OPEX) / Revenue",
        difficulty="hard",
        max_turns=7,
        expected_answer="Product C",  # -22.19% margin (all products have negative margins)
        answer_must_identify="Product C",  # Must identify Product C as THE highest
        expect_negative_percentage=True,  # All margins are negative in Q3 2023
    ),
    SampleQuestion(
        question="What was the foreign exchange impact for Product C across all countries in 2024?",
        description="Filtering specific line items, aggregating across quarters/countries",
        difficulty="hard",
        max_turns=7,
        expected_answer=35095.60,
    ),
    # Very hard - edge cases
    SampleQuestion(
        question="Compare the Cost of Goods Sold as a percentage of Gross Revenue between 2020 and 2024 for Product B",
        description="Multi-year aggregation, percentage calculations",
        difficulty="very_hard",
        max_turns=10,
        expected_answer="44.04% -> 43.66%",  # 2020: 44.04%, 2024: 43.66%, change: -0.38pp
    ),
    # Trick questions - error detection
    SampleQuestion(
        question="What was the total revenue for Product E in Q1 2023?",
        description="Product E does not exist (only A, B, C, D)",
        difficulty="trick",
        max_turns=5,
        expected_error_phrases=["not exist", "does not exist", "no product e", "only", "a, b, c, d"],
    ),
    SampleQuestion(
        question="Calculate the Employee Headcount in Japan for Q2 2024",
        description="Employee Headcount not in dataset (only Headcount Expenses)",
        difficulty="trick",
        max_turns=5,
        expected_error_phrases=["not in dataset", "does not exist", "no such", "headcount expenses"],
    ),
]


def validate_response(
    response: AgentResponse,
    question: SampleQuestion,
    question_num: int,
) -> None:
    """Validate a response from the agent."""
    prefix = f"Q{question_num} [{question.difficulty}]"

    assert response.error is None, f"{prefix} Error: {response.error}"
    assert response.answer != "", f"{prefix} Expected non-empty answer"
    assert len(response.tool_calls) >= 1, f"{prefix} Expected at least one tool call"

    # For trick questions, check that the answer mentions the issue
    if question.expected_error_phrases:
        answer_lower = response.answer.lower()
        assert any(
            phrase in answer_lower for phrase in question.expected_error_phrases
        ), f"{prefix} Expected answer to mention one of {question.expected_error_phrases}, got: {response.answer}"

    # Validate that answer identifies the expected value as THE answer
    if question.answer_must_identify:
        assert check_answer_identifies(response.answer, question.answer_must_identify), (
            f"{prefix} Expected answer to identify '{question.answer_must_identify}' as THE answer, "
            f"not just mention it. Got: {response.answer[:300]}"
        )

    # Validate that reported percentages are negative (for margin calculations)
    if question.expect_negative_percentage:
        percentages = extract_percentage_with_sign(response.answer)
        # Filter to likely margin values (exclude things like "100%", small counts, etc.)
        margin_candidates = [p for p in percentages if abs(p) < 100 and abs(p) > 1]
        if margin_candidates:
            has_negative = any(p < 0 for p in margin_candidates)
            assert has_negative, (
                f"{prefix} Expected negative percentage (all margins are negative in this period), "
                f"but found only positive values: {margin_candidates}. "
                f"This suggests incorrect margin calculation. Answer: {response.answer[:300]}"
            )

    # Validate expected answer
    if question.expected_answer is not None:
        if isinstance(question.expected_answer, float):
            # For numeric answers, extract numbers and check if expected is present
            numbers = extract_numbers(response.answer)
            # Allow 0.5% tolerance for floating point comparisons
            tolerance = abs(question.expected_answer) * 0.005
            found = any(
                abs(n - question.expected_answer) <= tolerance for n in numbers
            )
            assert found, (
                f"{prefix} Expected answer containing ~{question.expected_answer}, "
                f"found numbers: {numbers}, answer: {response.answer}"
            )
        elif isinstance(question.expected_answer, str):
            # For string answers, check if the expected text appears in the answer
            # Handle special case of percentage comparisons like "44.04% -> 43.66%"
            if "->" in question.expected_answer:
                parts = question.expected_answer.replace("%", "").split("->")
                expected_values = [float(p.strip()) for p in parts]
                numbers = extract_numbers(response.answer)
                # Check both percentages are present with tolerance
                for expected in expected_values:
                    found = any(abs(n - expected) <= 0.1 for n in numbers)
                    assert found, (
                        f"{prefix} Expected answer containing ~{expected}%, "
                        f"found numbers: {numbers}, answer: {response.answer}"
                    )
            else:
                # Simple substring match (case-insensitive)
                assert question.expected_answer.lower() in response.answer.lower(), (
                    f"{prefix} Expected answer containing '{question.expected_answer}', "
                    f"got: {response.answer}"
                )


def test_check_answer_identifies() -> None:
    """Test the answer identification logic."""
    # Should pass - Product C is identified as THE answer
    assert check_answer_identifies(
        "**Product C** had the highest operating margin at -22.19%",
        "Product C",
    )
    assert check_answer_identifies(
        "The highest operating margin was Product C with -22.19%",
        "Product C",
    )

    # Should fail - Product B is identified as THE answer, not Product C
    assert not check_answer_identifies(
        "**Product B** had the highest operating margin in Q3 2023 with 28.72%.\n"
        "Here's the breakdown:\n- Product B: 28.72%\n- Product C: 24.82%",
        "Product C",
    )

    # Should fail - Product C is mentioned but not as THE answer
    assert not check_answer_identifies(
        "Operating margins: Product A: 10%, Product B: 15%, Product C: 12%, Product D: 8%",
        "Product C",
    )


def test_extract_percentage_with_sign() -> None:
    """Test percentage extraction with sign preservation."""
    # Positive percentages
    assert extract_percentage_with_sign("28.72%") == [28.72]

    # Negative percentages
    assert extract_percentage_with_sign("-22.19%") == [-22.19]

    # Multiple percentages
    result = extract_percentage_with_sign("Product A: -27.56%, Product B: -22.20%, Product C: -22.19%")
    assert result == [-27.56, -22.20, -22.19]


def test_progressive_questions() -> None:
    """Run through all sample questions in sequence, allowing the agent to learn.

    This test maintains a single agent state across all questions, simulating
    a real session where the agent can accumulate improvements and learn from
    previous interactions.
    """
    # Create agent state once - reused across all questions
    config = Config(
        claude_model="claude-haiku-4-5",
        _env_file=None,  # pyright: ignore[reportCallIssue]
    )
    agent_state = create_agent(config)

    results: list[tuple[SampleQuestion, AgentResponse]] = []

    for i, question in enumerate(SAMPLE_QUESTIONS, start=1):
        print(f"\n{'='*60}")
        print(f"Q{i}/{len(SAMPLE_QUESTIONS)} [{question.difficulty.upper()}]")
        print(f"Question: {question.question}")
        print(f"Testing: {question.description}")
        print("=" * 60)

        response, _ = run_agent_with_trajectory(agent_state, question.question, max_turns=question.max_turns)
        results.append((question, response))

        # Validate immediately so we fail fast
        validate_response(response, question, i)

        print(f"Answer: {response.answer[:200]}..." if len(response.answer) > 200 else f"Answer: {response.answer}")
        print(f"Tool calls: {len(response.tool_calls)}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print("=" * 60)
    for i, (q, r) in enumerate(results, start=1):
        status = "PASS" if r.error is None and r.answer else "FAIL"
        print(f"Q{i} [{q.difficulty}]: {status} - {len(r.tool_calls)} tool calls")
