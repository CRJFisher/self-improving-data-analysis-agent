"""Evaluation framework for comparing learning vs vanilla agents.

This module provides comprehensive statistical evaluation over large sample sizes:
- 50-60 test questions with ground truth formulas
- Multi-run evaluation with different ordering strategies
- Statistical comparison (p-values, effect sizes, confidence intervals)
- ComparisonStats between learning vs vanilla agents
"""

from src.evaluation.types import (
    ComparisonStats,
    Difficulty,
    Question,
    RunMetrics,
)

__all__ = [
    "ComparisonStats",
    "Difficulty",
    "Question",
    "RunMetrics",
]
