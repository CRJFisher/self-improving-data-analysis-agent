"""Evaluator Agent module.

The Evaluator Agent decides whether to continue or stop the learning loop.
"""

from src.agent.evaluator.agent import EvaluatorDecision, run_evaluator

__all__ = ["EvaluatorDecision", "run_evaluator"]
