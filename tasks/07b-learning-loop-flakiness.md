# Task 07b: Learning Loop Flakiness Fixes

## Objective

Address root causes of flakiness in learning loop e2e tests. Currently, tests pass when run individually but may fail in full suite runs due to evaluator inconsistency and state management issues.

## Flaky Test Cases

**Primary flaky test:**

```
e2e_tests/learning_loop_test.py::TestLearningLoop::test_learning_loop_fixes_operating_margin_and_transfers[operating_margin_wrong_revenue-Wrong revenue line item]
```

**Observed behavior:**

- Passes consistently when run in isolation: `pytest -k "operating_margin_wrong_revenue"`
- Fails intermittently (~40% of runs) when run as part of full suite: `pytest e2e_tests/learning_loop_test.py -m e2e`

**Failure mode:** Evaluator triggers `RERUN_TOOL_EDITOR` in iteration 1 because "helper wasn't used", then iteration 2 produces no helpers, causing the helpers from iteration 1 to be lost.

## Background

After improving the tool-editor prompt (adding "Wrong Answer" pattern, enhanced discovery/processing helper guidance), the tests pass more consistently. However, fundamental architectural issues cause intermittent failures.

---

## Root Cause Analysis

### Problem 1: Evaluator Conflates "Helper Called" with "Learning Successful"

**Current behavior**: The evaluator checks if the helper function was explicitly called in the retry code:

```
- **Helper Usage**: Was the new helper actually used in the retry code?
```

**Problem**: When the retry implements the CORRECT logic inline (without calling the helper function), the evaluator sees "helper not used" and triggers `RERUN_TOOL_EDITOR`. But this is actually success - the agent learned the correct approach.

**Example failure**:

```
Reason: The helper was created but was NOT actually used in the retry trajectory.
The retry code executed a manual analysis using groupby and direct calculation...
```

The retry got the RIGHT answer (-22.19% negative margin) using the CORRECT formula, but was penalized.

### Problem 2: Learning Loop Loses Helpers on RERUN_TOOL_EDITOR

**Current behavior** in `src/agent/learning_loop.py`:

```python
# Each iteration overwrites pending
pending = trajectory_with_improvements.pending_improvements
```

**Problem**: When evaluator returns `RERUN_TOOL_EDITOR`:

1. Iteration 1 creates helpers → stored in `pending`
2. Evaluator returns `RERUN_TOOL_EDITOR`
3. Iteration 2's tool-editor produces no new helpers (thinks existing ones are fine)
4. `pending` is overwritten with empty `PendingImprovements`
5. **Helpers from iteration 1 are lost**

### Problem 3: Evaluator Misinterprets Answer Changes as Regressions

**Current behavior**: Evaluator compares "original vs retry" without knowing which is correct.

**Example failure**:

```
"the answer changed from 'Product A at 18.34%' to 'Product C at -22.19%'...
This is a fundamental correctness failure"
```

**Problem**: The negative margins are CORRECT. The original answer was WRONG. Without ground truth, the evaluator can't distinguish improvement from regression.

### Problem 4: No Ground Truth for Evaluation

The evaluator has no way to know the CORRECT answer. It can only compare trajectories but not judge correctness.

---

## Implementation Plan

### 7b.1 Fix Evaluator Prompt: Success = Correct Logic, Not Just Helper Call

**File**: `src/agent/evaluator/agent.py`

Update `EVALUATOR_SYSTEM_PROMPT` to recognize that inline implementation of correct logic equals success:

```python
## Comparison Criteria

Compare the two trajectories on:
1. **Correctness**: Did the retry produce a better/more correct answer?
2. **Efficiency**: Did retry use fewer tool calls or avoid errors?
3. **Learning Application**: Did the retry apply the knowledge from the new helper?
   - IMPORTANT: Success does NOT require calling the helper function
   - If retry implements the same correct logic inline, that demonstrates learning
   - Look for: correct formulas, correct column names, correct validation patterns
4. **Error Resolution**: Did the helper knowledge fix errors from the original?

## Decision Logic

### PERSIST_AND_STOP (learning successful)

Choose this when:
- The retry answer is better/more correct than the original
- The retry applied the correct approach (whether via helper call OR inline code)
- The retry shows the same logic pattern documented in the helper
- Example: Helper defines "Operating Margin = (Revenue - COGS - OPEX) / Revenue"
  → Retry uses this exact formula inline = SUCCESS (learned the correct approach)
```

### 7b.2 Fix Learning Loop: Preserve Helpers Across Iterations

**File**: `src/agent/learning_loop.py`

When `RERUN_TOOL_EDITOR` is returned, preserve previous helpers as fallback:

```python
def run_learning_loop(...) -> LearningLoopResult:
    ...
    cumulative_pending: list[PendingHelper] = []  # Track all helpers created

    for iteration in range(1, max_iterations + 1):
        ...
        # Run Tool-Editor
        trajectory_with_improvements = run_tool_editor(...)
        pending = trajectory_with_improvements.pending_improvements

        # Accumulate helpers (don't lose previous iteration's work)
        if pending.had_changes:
            cumulative_pending.extend(pending.pending_helpers)

        # If no changes this iteration, use cumulative helpers
        if not pending.had_changes and cumulative_pending:
            pending = PendingImprovements(pending_helpers=tuple(cumulative_pending))

        # If still no changes, stop early
        if not pending.had_changes:
            ...
```

**Test case**:

- Iteration 1 creates helper A
- Evaluator says RERUN_TOOL_EDITOR
- Iteration 2 creates nothing
- Result: Helper A should still be persisted (not lost)

### 7b.3 Pass Expected Outcomes to Evaluator (Optional Enhancement)

**Files**:

- `src/agent/evaluator/agent.py`
- `src/agent/learning_loop.py`

For trajectories with known correct answers (like operating margin tests), pass ground truth hints:

```python
def run_evaluator(
    ...
    expected_outcome_hint: str | None = None,  # e.g., "All operating margins should be NEGATIVE"
) -> EvaluatorDecision:
    ...
```

Update prompt:

```text
## Expected Outcome (if provided)

{expected_outcome_hint}

Use this to judge whether the retry answer is more correct than the original.
If the retry matches the expected outcome and the original doesn't, the retry is better.
```

### 7b.4 Add Defensive PERSIST_AND_STOP Heuristics

**File**: `src/agent/evaluator/agent.py`

Add heuristics to prevent false `RERUN_TOOL_EDITOR` decisions:

```python
# Before LLM evaluation, check for obvious success patterns
def should_force_persist(
    original_trajectory: Trajectory,
    retry_trajectory: Trajectory,
    pending_improvements: PendingImprovements,
) -> bool:
    """Check for patterns that indicate clear success."""

    original_errors = sum(1 for tc in get_tool_calls(original_trajectory) if tc.is_error)
    retry_errors = sum(1 for tc in get_tool_calls(retry_trajectory) if tc.is_error)

    # If retry has fewer errors, it's an improvement
    if retry_errors < original_errors:
        return True

    # If retry uses fewer tool calls with same/better result, it's an improvement
    if len(get_tool_calls(retry_trajectory)) < len(get_tool_calls(original_trajectory)):
        if retry_errors <= original_errors:
            return True

    return False
```

---

## Files to Modify

| File                              | Changes                                                                      |
| --------------------------------- | ---------------------------------------------------------------------------- |
| `src/agent/evaluator/agent.py`    | Update prompt to recognize inline logic as success; add defensive heuristics |
| `src/agent/learning_loop.py`      | Accumulate helpers across iterations; don't lose on RERUN_TOOL_EDITOR        |
| `src/agent/learning_loop_test.py` | Add test for helper preservation across iterations                           |
| `e2e_tests/learning_loop_test.py` | Potentially add expected outcome hints for margin tests                      |

---

## Implementation Order (TDD)

1. **Unit test for helper preservation**: Write test that iteration 1 helpers survive iteration 2 producing nothing
2. **Fix `learning_loop.py`**: Implement cumulative helper tracking
3. **Unit test for evaluator heuristics**: Write test for `should_force_persist()`
4. **Update evaluator prompt**: Add inline-logic-as-success guidance
5. **Run e2e tests**: Verify flakiness is reduced
6. **Optional**: Add expected outcome hints for margin tests

---

## Verification

### Unit Tests

```bash
uv run pytest src/agent/learning_loop_test.py -v -k "helper_preservation"
uv run pytest src/agent/evaluator/agent_test.py -v -k "force_persist"
```

### E2E Tests (run multiple times to check flakiness)

```bash
# Run full suite 3 times
for i in 1 2 3; do
  echo "=== Run $i ==="
  export $(grep -v '^#' .env | xargs)
  uv run pytest e2e_tests/learning_loop_test.py -m e2e -v
done
```

### Manual Flakiness Check

```bash
# Run the previously flaky test 5 times
for i in 1 2 3 4 5; do
  export $(grep -v '^#' .env | xargs)
  uv run pytest e2e_tests/learning_loop_test.py -m e2e -v -k "operating_margin_wrong_revenue"
  echo "---"
done
```

---

## Acceptance Criteria

- [ ] `operating_margin_wrong_revenue` test passes consistently (5/5 runs)
- [ ] Helpers from iteration 1 are not lost when iteration 2 produces nothing
- [ ] Evaluator recognizes inline implementation of correct logic as success
- [ ] Full e2e test suite passes consistently (10/11 or 11/11)
- [ ] Existing unit tests continue to pass

---

## Success Metrics

| Metric                                     | Before       | Target       |
| ------------------------------------------ | ------------ | ------------ |
| Full suite pass rate                       | ~90% (10/11) | 100% (11/11) |
| `operating_margin_wrong_revenue` pass rate | ~60%         | 100%         |
| Helper preservation on RERUN               | Lost         | Preserved    |

---

## Risk Assessment

| Risk                              | Mitigation                                                                  |
| --------------------------------- | --------------------------------------------------------------------------- |
| Over-permissive PERSIST_AND_STOP  | Defensive heuristics only apply when errors decrease or efficiency improves |
| Cumulative helpers grow too large | Limit to 3 iterations max; existing helpers can be updated                  |
| LLM variability in evaluator      | Defensive heuristics reduce reliance on LLM judgment                        |
