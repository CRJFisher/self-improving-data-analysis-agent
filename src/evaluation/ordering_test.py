"""Tests for ordering strategies."""

import pytest

from src.evaluation.ordering import (
    STRATEGIES,
    OrderingStrategy,
    get_strategy,
    _sequential,
    _random,
    _simple_first,
    _filtered_first,
    _interleaved,
    _clustered_by_formula,
)
from src.evaluation.questions import QUESTIONS
from src.evaluation.types import Question


@pytest.fixture
def sample_questions() -> tuple[Question, ...]:
    """Create a small sample of questions for testing."""
    return (
        Question(id="Q1", text="Simple 1", formula_id="F1", difficulty="easy"),
        Question(id="Q2", text="Simple 2", formula_id="F1", difficulty="easy"),
        Question(id="Q3", text="Filtered 1", formula_id="F2", difficulty="hard"),
        Question(id="Q4", text="Filtered 2", formula_id="F2", difficulty="hard"),
        Question(id="Q5", text="Simple 3", formula_id="F3", difficulty="medium"),
        Question(id="Q6", text="Filtered 3", formula_id="F3", difficulty="very_hard"),
    )


class TestStrategiesConstant:
    """Tests for the STRATEGIES constant."""

    def test_strategies_is_tuple(self) -> None:
        """STRATEGIES should be a tuple."""
        assert isinstance(STRATEGIES, tuple)

    def test_has_six_strategies(self) -> None:
        """Should have exactly 6 strategies."""
        assert len(STRATEGIES) == 6

    def test_all_are_ordering_strategy(self) -> None:
        """All items should be OrderingStrategy instances."""
        for strategy in STRATEGIES:
            assert isinstance(strategy, OrderingStrategy)

    def test_strategy_names_unique(self) -> None:
        """Strategy names should be unique."""
        names = [s.name for s in STRATEGIES]
        assert len(names) == len(set(names))

    def test_expected_strategy_names(self) -> None:
        """Should have the expected strategy names."""
        names = {s.name for s in STRATEGIES}
        expected = {"sequential", "random", "simple_first", "filtered_first", "interleaved", "clustered"}
        assert names == expected


class TestGetStrategy:
    """Tests for get_strategy function."""

    def test_get_sequential(self) -> None:
        """Should return sequential strategy."""
        strategy = get_strategy("sequential")
        assert strategy.name == "sequential"

    def test_get_random(self) -> None:
        """Should return random strategy."""
        strategy = get_strategy("random")
        assert strategy.name == "random"

    def test_invalid_name_raises(self) -> None:
        """Should raise ValueError for invalid name."""
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_strategy("nonexistent")

    def test_error_message_includes_valid_names(self) -> None:
        """Error message should include valid strategy names."""
        with pytest.raises(ValueError, match="sequential"):
            get_strategy("bad")


class TestSequentialStrategy:
    """Tests for sequential ordering."""

    def test_preserves_order(self, sample_questions: tuple[Question, ...]) -> None:
        """Should preserve original order."""
        result = _sequential(sample_questions)
        assert result == sample_questions

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _sequential(sample_questions)
        assert len(result) == len(sample_questions)

    def test_returns_tuple(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return a tuple."""
        result = _sequential(sample_questions)
        assert isinstance(result, tuple)


class TestRandomStrategy:
    """Tests for random ordering."""

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _random(sample_questions)
        assert len(result) == len(sample_questions)

    def test_contains_all_questions(self, sample_questions: tuple[Question, ...]) -> None:
        """Should contain all original questions."""
        result = _random(sample_questions)
        assert set(result) == set(sample_questions)

    def test_returns_tuple(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return a tuple."""
        result = _random(sample_questions)
        assert isinstance(result, tuple)

    def test_multiple_calls_can_differ(self, sample_questions: tuple[Question, ...]) -> None:
        """Multiple calls may produce different orders."""
        # Run multiple times and check that at least one differs
        results = [_random(sample_questions) for _ in range(10)]
        # At least some should differ (very unlikely all 10 are identical)
        unique_results = set(results)
        assert len(unique_results) > 1 or len(sample_questions) <= 2


class TestSimpleFirstStrategy:
    """Tests for simple_first ordering."""

    def test_simple_before_filtered(self, sample_questions: tuple[Question, ...]) -> None:
        """Simple questions should come before filtered."""
        result = _simple_first(sample_questions)

        # Find transition point
        simple_count = sum(1 for q in sample_questions if q.difficulty in ("easy", "medium"))

        # First N should be simple
        for q in result[:simple_count]:
            assert q.difficulty in ("easy", "medium", "simple")

        # Rest should be filtered/harder
        for q in result[simple_count:]:
            assert q.difficulty in ("hard", "very_hard", "expert", "filtered")

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _simple_first(sample_questions)
        assert len(result) == len(sample_questions)


class TestFilteredFirstStrategy:
    """Tests for filtered_first ordering."""

    def test_filtered_before_simple(self, sample_questions: tuple[Question, ...]) -> None:
        """Filtered questions should come before simple."""
        result = _filtered_first(sample_questions)

        # Find count of filtered
        filtered_count = sum(1 for q in sample_questions if q.difficulty in ("hard", "very_hard", "expert", "filtered"))

        # First N should be filtered
        for q in result[:filtered_count]:
            assert q.difficulty in ("hard", "very_hard", "expert", "filtered")

        # Rest should be simple
        for q in result[filtered_count:]:
            assert q.difficulty in ("easy", "medium", "simple")

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _filtered_first(sample_questions)
        assert len(result) == len(sample_questions)


class TestInterleavedStrategy:
    """Tests for interleaved ordering."""

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _interleaved(sample_questions)
        assert len(result) == len(sample_questions)

    def test_contains_all_questions(self, sample_questions: tuple[Question, ...]) -> None:
        """Should contain all original questions."""
        result = _interleaved(sample_questions)
        assert set(result) == set(sample_questions)

    def test_alternates_when_balanced(self) -> None:
        """Should alternate when equal simple and filtered."""
        questions = (
            Question(id="S1", text="Simple", formula_id="F1", difficulty="easy"),
            Question(id="F1", text="Filtered", formula_id="F1", difficulty="hard"),
            Question(id="S2", text="Simple", formula_id="F1", difficulty="easy"),
            Question(id="F2", text="Filtered", formula_id="F1", difficulty="hard"),
        )
        result = _interleaved(questions)
        # Should alternate S, F, S, F
        assert result[0].difficulty in ("easy", "medium", "simple")
        assert result[1].difficulty in ("hard", "very_hard", "expert", "filtered")


class TestClusteredStrategy:
    """Tests for clustered by formula ordering."""

    def test_returns_same_length(self, sample_questions: tuple[Question, ...]) -> None:
        """Should return same number of questions."""
        result = _clustered_by_formula(sample_questions)
        assert len(result) == len(sample_questions)

    def test_contains_all_questions(self, sample_questions: tuple[Question, ...]) -> None:
        """Should contain all original questions."""
        result = _clustered_by_formula(sample_questions)
        assert set(result) == set(sample_questions)

    def test_groups_by_formula(self, sample_questions: tuple[Question, ...]) -> None:
        """Questions with same formula should be adjacent."""
        result = _clustered_by_formula(sample_questions)

        # Build formula groups
        current_formula = None
        seen_formulas: set[str] = set()

        for q in result:
            if q.formula_id != current_formula:
                # Transitioning to new formula
                assert q.formula_id not in seen_formulas, f"Formula {q.formula_id} appears non-contiguously"
                if current_formula is not None:
                    seen_formulas.add(current_formula)
                current_formula = q.formula_id


class TestWithRealQuestions:
    """Integration tests with actual QUESTIONS data."""

    def test_all_strategies_work_with_real_questions(self) -> None:
        """All strategies should work with the actual question set."""
        for strategy in STRATEGIES:
            result = strategy.order_fn(QUESTIONS)
            assert len(result) == len(QUESTIONS)
            assert set(result) == set(QUESTIONS)

    def test_sequential_preserves_real_order(self) -> None:
        """Sequential should preserve order of real questions."""
        result = get_strategy("sequential").order_fn(QUESTIONS)
        assert result == QUESTIONS

    def test_simple_first_with_real_questions(self) -> None:
        """Simple first should work with real questions."""
        result = get_strategy("simple_first").order_fn(QUESTIONS)
        # Check first question is easy or medium
        assert result[0].difficulty in ("easy", "medium", "simple")

    def test_filtered_first_with_real_questions(self) -> None:
        """Filtered first should work with real questions."""
        result = get_strategy("filtered_first").order_fn(QUESTIONS)
        # First question should be hard or above (or trick)
        assert result[0].difficulty in ("hard", "very_hard", "expert", "filtered", "trick")

    def test_clustered_groups_same_formulas(self) -> None:
        """Clustered should group questions by formula."""
        result = get_strategy("clustered").order_fn(QUESTIONS)

        # Verify F1 questions are contiguous
        f1_indices = [i for i, q in enumerate(result) if q.formula_id == "F1"]
        if len(f1_indices) > 1:
            assert f1_indices[-1] - f1_indices[0] == len(f1_indices) - 1
