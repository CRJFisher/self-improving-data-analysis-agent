# Task 08: Demo Scenarios & Testing

## Objective
Create test scenarios that demonstrate cross-session learning for the live demo.

## Demo Structure

### Part 1: Initial State (Session 1)
Show the agent making a mistake and learning from it.

### Part 2: Learning Process
Show error detection, analysis, and improvement creation.

### Part 3: Fresh Session (Session 2)
Demonstrate that the improvement persists and prevents repeat errors.

### Part 4: Evidence
Show the stored improvement (file diff, database entry).

---

## Recommended Demo Scenarios

### Scenario A: Date Filtering Error

**Session 1:**
```
User: "What was the total revenue for Product A in Q1 2024?"

Agent (mistake): Filters by quarter but not year, returns data from all Q1s
Error detected: Result includes 2020-2023 data
Learning: Creates helper for proper quarter+year filtering
```

**Session 2:**
```
User: "What were the OPEX costs for Product B in Q2 2023?"

Agent (improved): Uses learned filter_by_quarter_and_year() helper
Result: Correct single-quarter data
Evidence: Show stored helper function
```

### Scenario B: Net Revenue Calculation

**Session 1:**
```
User: "What was the Net Revenue for Product C in 2024?"

Agent (mistake): Returns Gross Revenue only, ignoring Returns and Adjustments
Error detected: Didn't include negative line items
Learning: Creates validation rule about Net Revenue components
```

**Session 2:**
```
User: "Calculate Net Revenue for all products in Q3 2023"

Agent (improved): Correctly sums Gross Revenue + Returns + Adjustments
Result: Accurate net revenue
Evidence: Show validation rule
```

### Scenario C: Product Validation

**Session 1:**
```
User: "What was revenue for Product E?"

Agent (mistake): Attempts query, gets empty result or error
Error detected: Product E doesn't exist
Learning: Creates domain knowledge about valid products
```

**Session 2:**
```
User: "Compare Product F and Product A revenue"

Agent (improved): Immediately identifies Product F as invalid
Result: Clear error message without executing bad query
Evidence: Show domain knowledge entry
```

---

## Test Script Template

```python
# test_cross_session_learning.py

def test_session_1():
    """First session - agent makes mistake and learns"""
    state = create_agent("data/financial_data.csv")

    # Ask question that triggers known failure pattern
    response = run_agent(state, "What was revenue for Product A in Q1 2024?")

    # Verify error was detected
    assert response.had_error or response.improvement_created

    # Verify improvement was persisted
    improvements = load_all_improvements()
    assert len(improvements) > 0

def test_session_2():
    """Fresh session - agent applies learning"""
    # Simulate fresh session (new agent state)
    state = create_agent("data/financial_data.csv")

    # Verify improvements were loaded
    assert len(state.improvements) > 0

    # Ask similar question
    response = run_agent(state, "What were OPEX costs for Product B in Q2 2023?")

    # Verify correct answer without error
    assert response.success
    assert not response.had_error

    # Verify improvement was used (check logs)
    assert "filter_by_quarter" in response.code_executed
```

---

## Demo Checklist

### Before Demo
- [ ] Clean improvement store (start fresh)
- [ ] Prepare test questions
- [ ] Have backup recorded demo ready
- [ ] Test full flow end-to-end

### During Demo
1. [ ] Show empty/minimal improvement store
2. [ ] Run Session 1 question
3. [ ] Show error detection happening
4. [ ] Show improvement being created
5. [ ] Show improvement storage (file/DB)
6. [ ] **Restart application** (proves fresh session)
7. [ ] Run Session 2 question
8. [ ] Show successful result
9. [ ] Show evidence improvement was used

### Demo Tips
- Have a "reset" script to clear improvements
- Use verbose logging during demo
- Prepare 2-3 backup scenarios
- Time the demo (aim for 5-10 minutes)

---

## Verification Steps
1. [ ] At least one full demo scenario works end-to-end
2. [ ] Session restart is clearly visible
3. [ ] Improvement storage is inspectable
4. [ ] Can repeat demo reliably

## Acceptance Criteria
- Compelling demonstration of cross-session learning
- Clear evidence that improvement persists
- No "magic" - process is transparent and explainable
