"""End-to-end tests using real Anthropic API calls.

These tests use claude-haiku-4-5 to minimize costs.
Requires ANTHROPIC_API_KEY environment variable.

The test runs through sample questions in sequence from easy to hard,
allowing the agent to learn and improve as it progresses.
"""

import os
from dataclasses import dataclass

import pytest

from src.agent.loop import create_agent, run_agent
from src.agent.state import AgentResponse
from src.config import Config


pytestmark = [
    pytest.mark.e2e,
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
    expected_error_phrases: list[str] | None = None  # For trick questions


# All questions in order from easy to hard
SAMPLE_QUESTIONS = [
    # Easy - basic filtering
    SampleQuestion(
        question="What was the Gross Revenue for Product A in the United States in Q1 2020?",
        description="Basic filtering by product, country, quarter, year, and financial line item",
        difficulty="easy",
        max_turns=5,
    ),
    SampleQuestion(
        question="How much did the company spend on Marketing Expenses globally in Q2 2023?",
        description="Filtering and aggregation across all countries",
        difficulty="easy",
        max_turns=5,
    ),
    # Medium - multi-step aggregation
    SampleQuestion(
        question="Calculate the total Net Revenue for all products in Q4 2023",
        description="Understanding Net Revenue = Gross Revenue + Returns + Revenue Adjustments",
        difficulty="medium",
        max_turns=7,
    ),
    SampleQuestion(
        question="What was the year-over-year growth in total OPEX between Q1 2022 and Q1 2023?",
        description="Multi-quarter comparison, percentage calculations, aggregating OPEX subcategories",
        difficulty="medium",
        max_turns=7,
    ),
    # Hard - complex analysis
    SampleQuestion(
        question="Which product had the highest operating margin in Q3 2023?",
        description="Calculating Operating Margin = (Revenue - COGS - OPEX) / Revenue",
        difficulty="hard",
        max_turns=7,
    ),
    SampleQuestion(
        question="What was the foreign exchange impact for Product C across all countries in 2024?",
        description="Filtering specific line items, aggregating across quarters/countries",
        difficulty="hard",
        max_turns=7,
    ),
    # Very hard - edge cases
    SampleQuestion(
        question="Compare the Cost of Goods Sold as a percentage of Gross Revenue between 2020 and 2024 for Product B",
        description="Multi-year aggregation, percentage calculations",
        difficulty="very_hard",
        max_turns=10,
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

        response = run_agent(agent_state, question.question, max_turns=question.max_turns)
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
