"""Type definitions for the evaluation framework.

Schema Knowledge (S) - What exists in the data:
    S1: Products = {A, B, C, D}
    S2: Countries = {Australia, Canada, Germany, Japan, UK, US}
    S3: Years = {2020-2024}
    S4: Quarters = {Q1, Q2, Q3, Q4}
    S5: L1 categories = {Net Revenue, COGS, OPEX, Other Income/Expenses}
    S6: L2 under Net Revenue = {Gross Revenue, Returns and Refunds, Revenue Adjustment}
    S7: L2 under COGS = {Direct Labor, Direct Materials, Manufacturing Overhead}
    S8: L2 under OPEX = {Marketing, R&D, Sales, G&A, IT, Headcount Expenses}
    S9: L2 under Other = {Interest Income, Interest Expense, FX Gain/Loss}
    S10: Column name = "Amount in USD"

Formulas (F) - How to calculate (maps to ground_truth.py):
    F1: Gross Revenue lookup (product/country/quarter)
    F2: Total line item (L2 aggregation)
    F3: Net Revenue = Gross + Returns + Adjustments
    F4: YoY Growth = (Current - Prior) / Prior × 100
    F5: Total COGS
    F6: Total OPEX
    F7: Operating Margin = (NetRev - COGS - OPEX) / NetRev
    F8: Gross Margin = (NetRev - COGS) / NetRev
    F9: Product comparison
    F10: Country comparison
    F11: Highest/lowest finder
    F12: Category breakdown
    F13: Multi-year total
    F14: Percentage of total
"""

from dataclasses import dataclass, field
from typing import Literal


# Difficulty levels from simple to most complex
Difficulty = Literal["easy", "medium", "hard", "very_hard", "expert", "composite", "trick"]


@dataclass(frozen=True)
class Question:
    """A test question for evaluation.

    Attributes:
        id: Unique identifier (e.g., "Q1", "Q2")
        text: The question text to ask the agent
        formula_id: Ground truth formula to validate answer (e.g., "F1", "F2")
        difficulty: Complexity level (easy through composite, or trick)
        schema_knowledge: Schema pieces required (e.g., ("S1", "S5", "S6"))
        formulas: Formula pieces required (e.g., ("F1", "F4"))
        answer_type: Type of expected answer ("numeric", "text", "comparison", "breakdown")
        is_trick: Whether this is a trick question testing invalid inputs
    """

    id: str
    text: str
    formula_id: str
    difficulty: Difficulty
    schema_knowledge: tuple[str, ...] = field(default_factory=tuple)
    formulas: tuple[str, ...] = field(default_factory=tuple)
    answer_type: Literal["numeric", "text", "comparison", "breakdown"] = "numeric"
    is_trick: bool = False

    @property
    def complexity(self) -> int:
        """Complexity score = # schema pieces + # formulas required."""
        return len(self.schema_knowledge) + len(self.formulas)


EvaluationVerdict = Literal["failed", "needs_improvement", "success"]
AgentType = Literal["learning", "vanilla"]


@dataclass(frozen=True)
class RunMetrics:
    """Metrics for a single agent run on a question.

    Captures outcome, performance, and learning-specific metrics.
    """

    question_id: str
    agent_type: AgentType

    # Outcome metrics
    success: bool  # Did it answer correctly?
    verdict: EvaluationVerdict  # LLM evaluation verdict

    # Performance metrics
    elapsed_seconds: float
    tool_calls_count: int
    input_tokens: int
    output_tokens: int

    # Learning-specific (only for learning agent)
    helpers_created: int = 0
    helpers_used: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens used (input + output)."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ComparisonStats:
    """Statistical comparison between learning and vanilla agents.

    Contains:
    - Success rate comparison with Fisher's exact test
    - Time comparison with Welch's t-test and Cohen's d
    - Token usage comparison with Welch's t-test and Cohen's d
    - Effect sizes (odds ratio for success, Cohen's d for continuous)
    """

    # Sample sizes
    n_learning: int
    n_vanilla: int

    # Success rate comparison
    success_rate_learning: float
    success_rate_vanilla: float
    success_rate_diff: float
    success_rate_p_value: float  # Fisher's exact test
    success_rate_significant: bool

    # Speed comparison (seconds)
    mean_time_learning: float
    mean_time_vanilla: float
    time_diff: float
    time_p_value: float  # Welch's t-test
    time_significant: bool
    time_cohens_d: float

    # Token usage comparison
    mean_tokens_learning: float
    mean_tokens_vanilla: float
    tokens_diff: float
    tokens_p_value: float  # Welch's t-test
    tokens_significant: bool
    tokens_cohens_d: float

    # Effect size for success rate
    success_odds_ratio: float


@dataclass(frozen=True)
class PerQuestionMetrics:
    """Detailed metrics for a single question at a specific position in the sequence.

    Captures per-question data for learning curve analysis.
    """

    position: int  # 1-indexed position in the sequence
    question_id: str
    agent_type: AgentType

    # Outcome
    success: bool
    elapsed_seconds: float
    total_tokens: int

    # Learning-specific
    helpers_created: int  # New helpers created on this question
    cumulative_helpers: int  # Total helpers available at this point


@dataclass(frozen=True)
class EconomicMetrics:
    """Economic analysis metrics for a scenario.

    Computes cost-efficiency measures for comparing agents.
    """

    total_tokens: int
    correct_answers: int
    total_questions: int
    total_time_seconds: float

    # Learning-specific
    helpers_created: int
    helper_reuse_count: int  # Questions where existing helper was used

    @property
    def success_rate(self) -> float:
        """Success rate as a fraction."""
        return self.correct_answers / self.total_questions if self.total_questions > 0 else 0

    @property
    def tokens_per_correct(self) -> float:
        """Tokens used per correct answer (lower is better)."""
        return self.total_tokens / self.correct_answers if self.correct_answers > 0 else float("inf")

    @property
    def helper_reuse_rate(self) -> float:
        """Fraction of questions that benefited from existing helpers."""
        # Reuse rate = questions that could use a helper / total after first helper created
        if self.helpers_created == 0:
            return 0.0
        # After first helper, remaining questions could potentially reuse
        potential_reuse_questions = self.total_questions - 1  # All but first
        return self.helper_reuse_count / potential_reuse_questions if potential_reuse_questions > 0 else 0


@dataclass(frozen=True)
class OverlapScenarioResult:
    """Results from running a single overlap scenario.

    Contains per-question metrics and aggregated economics for both agents.
    """

    scenario_name: str  # "high_overlap" or "low_overlap"
    question_count: int
    question_ids: tuple[str, ...]

    # Per-question metrics for learning curve analysis
    learning_per_question: tuple[PerQuestionMetrics, ...]
    vanilla_per_question: tuple[PerQuestionMetrics, ...]

    # Aggregated economics
    learning_economics: EconomicMetrics
    vanilla_economics: EconomicMetrics

    @property
    def learning_wins_economically(self) -> bool:
        """True if learning agent has lower tokens per correct answer."""
        return self.learning_economics.tokens_per_correct < self.vanilla_economics.tokens_per_correct
