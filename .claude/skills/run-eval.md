---
description: Run learning vs vanilla agent evaluation. Usage: /run-eval [n_questions] [n_runs] [strategy]
---

Run the evaluation framework to compare learning agent vs vanilla agent performance.

## Overview

The evaluation runs questions through both agent types and computes statistical comparison:
- **Success rate** comparison with Fisher's exact test
- **Time** comparison with Welch's t-test and Cohen's d effect size
- **Token usage** comparison with Welch's t-test and Cohen's d effect size

## Arguments

- `n_questions` (optional): Number of questions to run (default: 10, max: 60)
- `n_runs` (optional): Number of evaluation runs (default: 1)
- `strategy` (optional): Ordering strategy - one of:
  - `sequential` (default) - Questions in original order
  - `random` - Randomized order
  - `simple_first` - Easy questions before hard
  - `filtered_first` - Hard questions before easy
  - `interleaved` - Alternating easy/hard
  - `clustered` - Grouped by formula type

## Instructions

Parse the `$ARGS` to extract parameters. Examples:
- `/run-eval` → 10 questions, 1 run, sequential
- `/run-eval 20` → 20 questions, 1 run, sequential
- `/run-eval 30 3` → 30 questions, 3 runs, sequential
- `/run-eval 60 5 random` → 60 questions, 5 runs, random ordering

Run the evaluation:
```bash
export $(grep -v '^#' .env | xargs) 2>/dev/null; uv run python -m src.evaluation.comparison $ARGS 2>&1
```

## Interpreting Results

After running, explain the results:

1. **Success Rate**: Higher is better. p-value < 0.05 means statistically significant difference.
2. **Time**: Lower is better. Negative diff means learning agent is faster.
3. **Tokens**: Lower is better. Negative diff means learning agent uses fewer tokens.
4. **Cohen's d**: Effect size interpretation:
   - < 0.2: negligible
   - 0.2-0.5: small
   - 0.5-0.8: medium
   - > 0.8: large
5. **Odds Ratio**: > 1 means learning agent has higher success odds

## Quick Reference

```bash
# Quick smoke test (10 questions)
uv run python -m src.evaluation.comparison

# Full evaluation (60 questions, 3 runs)
uv run python -m src.evaluation.comparison 60 3

# Test with different orderings
uv run python -c "
from src.evaluation.comparison import run_comparison
from src.evaluation.ordering import get_strategy
from src.evaluation.questions import QUESTIONS

stats = run_comparison(QUESTIONS[:20], n_runs=1, ordering_strategy=get_strategy('simple_first'))
"
```

## Programmatic Usage

```python
from src.evaluation.comparison import run_comparison, format_comparison_report
from src.evaluation.ordering import get_strategy
from src.evaluation.questions import QUESTIONS

# Run comparison
stats = run_comparison(
    questions=QUESTIONS[:30],
    n_runs=3,
    ordering_strategy=get_strategy("random"),
    verbose=True,
)

# Get formatted report
print(format_comparison_report(stats))

# Access individual stats
print(f"Learning success rate: {stats.success_rate_learning:.1%}")
print(f"Significant difference: {stats.success_rate_significant}")
```
