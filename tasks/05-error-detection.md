# Task 05: Error Detection & Classification

## Objective
Build system to detect when the agent produces incorrect or invalid results, and classify error types.

## Error Categories

### 1. Execution Errors (Easy to Detect)
- Code fails to run (syntax error, runtime exception)
- Signal: Exception raised

### 2. Data Errors (Medium)
- Query references non-existent columns/values
- Signal: KeyError, empty result set

### 3. Logic Errors (Hard)
- Code runs but produces wrong answer
- Signal: Result validation fails

### 4. Edge Case Errors (Hard)
- Special cases not handled (nulls, negatives, date ranges)
- Signal: Unexpected result patterns

## Detection Mechanisms

### 5.1 Execution Validation
```python
def validate_execution(result: ExecutionResult) -> ValidationResult:
    if not result.success:
        return ValidationResult(
            valid=False,
            error_type="execution_error",
            details=result.error
        )
    return ValidationResult(valid=True)
```

### 5.2 Result Sanity Checks
```python
def validate_result(result: Any, query_context: dict) -> ValidationResult:
    """Check if result makes sense"""

    # Empty result check
    if result is None or (isinstance(result, pd.DataFrame) and result.empty):
        return ValidationResult(
            valid=False,
            error_type="empty_result",
            suggestion="Check filter conditions"
        )

    # Numeric sanity (revenue shouldn't be negative total)
    if query_context.get('expected_type') == 'revenue':
        if isinstance(result, (int, float)) and result < 0:
            return ValidationResult(
                valid=False,
                error_type="logic_error",
                suggestion="Revenue total unexpectedly negative"
            )

    # More domain-specific checks...
```

### 5.3 Self-Verification (Agent-Assisted)
Ask the agent to verify its own work:
```
Given the question: "{question}"
And the generated code: "{code}"
And the result: "{result}"

Does this answer make sense? Check for:
1. Did we filter correctly?
2. Did we aggregate correctly?
3. Is the result in the expected range?
```

### 5.4 User Feedback Loop

```python
def request_validation(question: str, result: Any) -> bool:
    """Ask user if result is correct (for uncertain results)"""
    ...

def record_feedback(question: str, result: Any, correct: bool) -> None:
    """Record user feedback for learning"""
    ...
```

## Error Classification Schema

```python
@dataclass(frozen=True)
class DetectedError:
    error_type: Literal[
        "execution_error",
        "data_error",
        "logic_error",
        "edge_case_error"
    ]
    severity: Literal["low", "medium", "high"]
    original_question: str
    generated_code: str
    result: Any
    root_cause: str  # Agent's analysis
    suggested_fix: str  # What should change
```

## Verification Steps
1. [ ] Execution errors are caught and classified
2. [ ] Empty results trigger validation warning
3. [ ] Basic sanity checks work (negative revenue, etc.)
4. [ ] Self-verification prompt produces useful analysis
5. [ ] Error classification is logged

## Test Scenarios

### Scenario A: Non-existent Product
```
Q: "Revenue for Product E"
Expected: Detect data_error, explain Product E doesn't exist
```

### Scenario B: Logic Error
```
Q: "Total revenue" (but agent forgets to handle negative returns)
Expected: Detect logic_error if gross revenue returned instead of net
```

### Scenario C: Date Filtering Bug
```
Q: "Q1 2024 revenue" (but agent filters wrong quarter)
Expected: Self-verification catches mismatch
```

## Acceptance Criteria
- Clear error categorization
- Automatic detection of obvious errors
- Agent can self-verify uncertain results
- Errors are packaged for improvement system (Task 06)
