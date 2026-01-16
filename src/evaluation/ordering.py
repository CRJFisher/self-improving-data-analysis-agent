"""Ordering strategies for question sequencing.

Different orderings test how the learning agent performs under various conditions:
- Does it learn better when simple questions come first?
- Does randomization affect learning quality?
- Does clustering by topic help or hurt?
"""

import random
from collections.abc import Callable
from dataclasses import dataclass

from src.evaluation.types import Question


@dataclass(frozen=True)
class OrderingStrategy:
    """A strategy for ordering questions.

    Attributes:
        name: Short identifier for the strategy
        description: Human-readable description
        order_fn: Function that takes questions and returns reordered questions
    """

    name: str
    description: str
    order_fn: Callable[[tuple[Question, ...]], tuple[Question, ...]]


def _sequential(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Keep questions in original order."""
    return questions


def _random(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Randomize question order."""
    shuffled = list(questions)
    random.shuffle(shuffled)
    return tuple(shuffled)


# Difficulty levels considered "simple" (easier)
SIMPLE_DIFFICULTIES = frozenset({"easy", "medium", "simple"})
# Difficulty levels considered "filtered" (harder)
FILTERED_DIFFICULTIES = frozenset({"hard", "very_hard", "expert", "composite", "trick", "filtered"})


def _is_simple(q: Question) -> bool:
    """Check if question is simple (easy/medium difficulty)."""
    return q.difficulty in SIMPLE_DIFFICULTIES


def _is_filtered(q: Question) -> bool:
    """Check if question is filtered (hard+ difficulty)."""
    return q.difficulty in FILTERED_DIFFICULTIES


def _simple_first(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Simple questions before filtered questions."""
    simple = [q for q in questions if _is_simple(q)]
    filtered = [q for q in questions if _is_filtered(q)]
    return tuple(simple + filtered)


def _filtered_first(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Filtered questions before simple questions."""
    simple = [q for q in questions if _is_simple(q)]
    filtered = [q for q in questions if _is_filtered(q)]
    return tuple(filtered + simple)


def _interleaved(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Alternate between simple and filtered questions."""
    simple = [q for q in questions if _is_simple(q)]
    filtered = [q for q in questions if _is_filtered(q)]

    result: list[Question] = []
    s_idx, f_idx = 0, 0

    while s_idx < len(simple) or f_idx < len(filtered):
        if s_idx < len(simple):
            result.append(simple[s_idx])
            s_idx += 1
        if f_idx < len(filtered):
            result.append(filtered[f_idx])
            f_idx += 1

    return tuple(result)


def _clustered_by_formula(questions: tuple[Question, ...]) -> tuple[Question, ...]:
    """Group questions by formula type."""
    by_formula: dict[str, list[Question]] = {}
    for q in questions:
        if q.formula_id not in by_formula:
            by_formula[q.formula_id] = []
        by_formula[q.formula_id].append(q)

    # Sort by formula ID and flatten
    result: list[Question] = []
    for formula_id in sorted(by_formula.keys()):
        result.extend(by_formula[formula_id])

    return tuple(result)


# Available ordering strategies
STRATEGIES: tuple[OrderingStrategy, ...] = (
    OrderingStrategy(
        name="sequential",
        description="Questions in original order",
        order_fn=_sequential,
    ),
    OrderingStrategy(
        name="random",
        description="Randomized order (different each run)",
        order_fn=_random,
    ),
    OrderingStrategy(
        name="simple_first",
        description="Simple questions before filtered questions",
        order_fn=_simple_first,
    ),
    OrderingStrategy(
        name="filtered_first",
        description="Filtered questions before simple questions",
        order_fn=_filtered_first,
    ),
    OrderingStrategy(
        name="interleaved",
        description="Alternating simple and filtered questions",
        order_fn=_interleaved,
    ),
    OrderingStrategy(
        name="clustered",
        description="Grouped by formula type",
        order_fn=_clustered_by_formula,
    ),
)


def get_strategy(name: str) -> OrderingStrategy:
    """Get a strategy by name.

    Args:
        name: Strategy name

    Returns:
        The matching strategy

    Raises:
        ValueError: If strategy name is not found
    """
    for strategy in STRATEGIES:
        if strategy.name == name:
            return strategy
    valid_names = [s.name for s in STRATEGIES]
    raise ValueError(f"Unknown strategy '{name}'. Valid strategies: {valid_names}")
