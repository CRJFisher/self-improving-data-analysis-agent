# Task 07c: Evaluation Strategy & Future Architecture

> **Status: Documented but Unimplemented**
>
> Due to current time constraints, the work outlined in this document is left unimplemented. This document serves as a record of findings and a roadmap for future work.

## Evaluation Findings

### What We Built

We created an evaluation framework comparing learning vs vanilla agents across two scenarios:

1. **High-Overlap Scenario**: 15 questions requiring similar knowledge (OPEX/COGS calculations)
2. **Low-Overlap Scenario**: 15 diverse questions (one per formula type)

The hypothesis was that the learning agent would demonstrate economic advantage (lower tokens per correct answer) in high-overlap scenarios due to helper reuse.

### What We Observed

**Both agents achieved 100% success rate on all questions.**

| Scenario     | Vanilla Success | Learning Success | Economic Winner                |
| ------------ | --------------- | ---------------- | ------------------------------ |
| High Overlap | 100%            | 100%             | Vanilla (no learning overhead) |
| Low Overlap  | 100%            | 100%             | Vanilla (no learning overhead) |

**Key insight**: The evaluation questions were too easy. When both agents succeed, the learning agent's overhead (tool-editor loop, helper creation) becomes pure cost with no accuracy benefit.

### Where Vanilla Actually Fails

Evidence from `e2e_tests/agent_loop_test.py` reveals vanilla fails on:

| Question Type         | Vanilla Error Pattern                                      | Correct Answer                                  |
| --------------------- | ---------------------------------------------------------- | ----------------------------------------------- |
| Operating Margin (Q5) | Uses Gross Margin formula (missing OPEX) → positive 27-29% | Product C at **-22.19%** (all margins NEGATIVE) |
| Operating Margin      | Uses L2 (Gross Revenue) instead of L1 (Net Revenue)        | Must use Net Revenue (L1)                       |
| Trick: Product E (Q8) | May silently return $0                                     | "Product E doesn't exist"                       |
| Trick: Headcount (Q9) | Column confusion                                           | "Only Headcount Expenses exists"                |

The **operating margin question is the critical differentiator** - vanilla consistently produces wrong positive margins when all margins should be negative.

## Future Architecture: Two-Phase Evolution

### Phase 1: Move Self-Validation into Vanilla Agent

**Current state**: Vanilla agent trusts its first answer. Learning agent's advantage comes from correcting errors through tool improvement.

**Future state**: Vanilla agent should perform self-validation:

```
Vanilla Agent v2 Flow:
1. Generate analysis code
2. Execute and get result
3. SELF-VALIDATE:
   - "Are these margins reasonable?"
   - "Does this match expected data ranges?"
   - Write debug scripts to explore data before filtering
4. If validation fails → self-correct and retry
5. Return answer
```

**Impact on learning economics**:

- Vanilla accuracy increases (reducing the error-rate gap)
- Vanilla token usage increases (self-validation costs tokens)
- Learning becomes an **efficiency booster** (avoiding repeated validation) rather than an **accuracy improver**

### Self-Validation as Learning Trigger

A key insight: self-validation can determine whether a learning loop should be performed *after* the main processing completes. Instead of always running learning (expensive) or never running it (misses opportunities), use signals from the trajectory to decide.

**Trigger 1: Unexpected Insight Discovery (`contained_insight`)**

During self-validation, the agent may discover something unexpected about the data or processing:

```
Self-Validation discovers:
- "The margins are all negative - this is unusual, let me verify..."
- "Product E doesn't exist in the data - this was not expected..."
- "L1 vs L2 distinction matters here - I initially used the wrong level..."
```

When this happens, flag the trajectory:

```python
@dataclass
class TrajectoryMetadata:
    contained_insight: bool = False  # Self-validation discovered something unexpected
    insight_description: str | None = None  # What was discovered
```

If `contained_insight=True`, queue a post-hoc learning loop to capture the insight as a reusable helper or validation rule.

**Trigger 2: User Clarification/Correction (`user_corrected`)**

If the user provides feedback that corrects the agent's assumptions:

```
User: "No, operating margin should include OPEX, not just COGS"
User: "Product codes are case-sensitive in this dataset"
User: "The 'Amount' column is in thousands, not raw dollars"
```

Flag the trajectory:

```python
@dataclass
class TrajectoryMetadata:
    user_corrected: bool = False  # User provided clarification/correction
    correction_description: str | None = None  # What was corrected
```

If `user_corrected=True`, trigger a learning loop to encode the correction as domain knowledge.

**Learning Loop Decision Matrix**:

| Trigger                      | Learning Action                              |
| ---------------------------- | -------------------------------------------- |
| `contained_insight=True`     | Extract insight as validation rule or helper |
| `user_corrected=True`        | Encode correction as domain knowledge        |
| Both flags false             | No learning needed (routine processing)      |
| High reuse pattern detected  | Pre-emptive learning for efficiency          |

This approach makes learning **demand-driven** rather than always-on, reducing overhead while capturing valuable knowledge.

### Phase 2: Reposition Learning for Hard Problems + Efficiency

With vanilla performing self-validation, learning's value proposition shifts:

#### Value 1: Solving Extremely Hard Problems

Some problems are too complex for single-shot self-validation:

- Multi-step calculations requiring chained formulas
- Questions requiring domain-specific knowledge not inferable from data
- Edge cases that require accumulated experience

Learning captures these solutions as reusable helpers.

#### Value 2: Token/Latency Efficiency for High-Reuse Environments

In production environments with usage analytics:

```
Usage Analytics Dashboard:
┌─────────────────────────────────────────────────┐
│ Question Pattern          | Frequency | Reuse?  │
├─────────────────────────────────────────────────┤
│ "Operating margin for X"  | 47/day    | YES     │
│ "YoY growth for product Y"| 32/day    | YES     │
│ "Total revenue Q4"        | 28/day    | YES     │
│ [one-off questions]       | ~5/day    | NO      │
└─────────────────────────────────────────────────┘
```

**Routing decision**:

- High-frequency patterns → Learning agent (amortized cost)
- One-off questions → Vanilla agent (no learning overhead)

Economic model:

```
Learning Cost = Initial_Learning_Cost + (N * Reuse_Cost)
Vanilla Cost  = N * (Generation_Cost + Validation_Cost)

Breakeven at: N = Initial_Learning_Cost / (Validation_Cost - Reuse_Cost)
```

For high-reuse patterns, learning becomes economically superior because:

1. Learning cost is paid once
2. Reuse cost << Validation cost (no re-discovery needed)

## Implementation Roadmap (Deferred)

### Step 1: Error-Rate Evaluation

- Create `src/evaluation/error_rate_comparison.py`
- Focus on questions where vanilla fails (operating margin, trick questions)
- Measure error reduction from learning

### Step 2: Vanilla Self-Validation

- Add validation loop to vanilla agent
- Implement sanity checks (sign checks, range checks, data existence)
- Measure new vanilla accuracy and token usage

### Step 3: Usage Analytics Integration

- Track question patterns and frequencies
- Implement routing logic based on reuse potential
- Add economic dashboard for learning ROI

### Step 4: Hard Problem Corpus

- Curate questions that require accumulated knowledge
- Test learning on multi-step complex problems
- Document the "irreducibly hard" problem space

## Files Reference

Existing evaluation infrastructure:

- `src/evaluation/types.py` - Type definitions including economic metrics
- `src/evaluation/overlap_comparison.py` - High/low overlap scenarios
- `src/evaluation/visualizations.py` - Chart generation
- `experiments/charts/` - Generated evaluation visualizations

## Summary

The evaluation revealed that learning's value cannot be demonstrated on easy questions where vanilla succeeds. Future work should:

1. **Short-term**: Focus evaluation on error-prone questions (operating margin, tricks)
2. **Medium-term**: Add self-validation to vanilla, shifting learning's value to efficiency
3. **Long-term**: Build usage analytics to route questions optimally between agents

This positions learning as valuable for two distinct use cases:

- **Accuracy**: On extremely hard problems vanilla cannot self-correct
- **Efficiency**: On high-reuse patterns where amortized learning cost beats repeated validation

## Additional Future Work: Composite Functions

**Deferred due to time constraints.**

Currently, custom helper functions are standalone. A natural evolution is allowing helpers to call each other, building up a codebase of composable functions:

```python
# Level 1: Atomic helpers
def get_net_revenue(df, product, country, quarter): ...
def get_total_cogs(df, product, country, quarter): ...
def get_total_opex(df, product, country, quarter): ...

# Level 2: Composite helpers (call Level 1)
def get_operating_income(df, product, country, quarter):
    revenue = get_net_revenue(df, product, country, quarter)
    cogs = get_total_cogs(df, product, country, quarter)
    opex = get_total_opex(df, product, country, quarter)
    return revenue - cogs - opex

# Level 3: Higher-order composites
def get_operating_margin(df, product, country, quarter):
    income = get_operating_income(df, product, country, quarter)
    revenue = get_net_revenue(df, product, country, quarter)
    return income / revenue if revenue != 0 else 0
```

**Benefits:**

- Reduces code duplication in generated scripts
- Makes complex calculations tractable (call functions vs write 50+ line scripts)
- Vanilla agent must write everything inline; learning agent just composes calls

**Hypothesis for future testing:**

For very complex questions (stacking multiple calculations), vanilla may fail due to:

- Context length limitations
- Compounding errors in long scripts
- Difficulty maintaining consistency across repeated logic

Learning agent with composite helpers could handle these by composing pre-validated building blocks.
