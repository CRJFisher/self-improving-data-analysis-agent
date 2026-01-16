# Task 07: Improvement Application & Retrieval

## Objective

Load and apply learned improvements to new sessions and queries.

## Application Points

### 7.1 Session Initialization

When agent starts:

```python
def create_agent(csv_path: str) -> AgentState:
    """Initialize agent with data, improvements, and validation rules"""
    df = pd.read_csv(csv_path)
    improvements = load_all_improvements()
    helpers = inject_helpers(improvements)
    rules = load_validation_rules(improvements)
    return AgentState(df=df, improvements=improvements, helpers=helpers, rules=rules)
```

### 7.2 Query-Time Retrieval

Before generating code:

```python
def prepare_context(state: AgentState, question: str) -> AnalysisContext:
    """Gather relevant improvements for this query"""
    relevant = search_improvements(state.improvements, question)

    return AnalysisContext(
        schema=get_schema(state.df),
        helpers=relevant.helpers,
        rules=relevant.validation_rules,
        knowledge=relevant.domain_knowledge,
        patterns=relevant.code_patterns
    )
```

### 7.3 Prompt Injection

Include improvements in system prompt:

```
You are a data analysis agent. Use these learned helpers and rules:

AVAILABLE HELPERS:
{helpers_list}

VALIDATION RULES:
{rules_list}

KNOWN FACTS:
{knowledge_list}

When generating code, prefer using learned helpers over raw pandas when applicable.
```

### 7.4 Code Generation Integration

```python
def generate_analysis_code(
    state: AgentState,
    question: str,
    context: AnalysisContext
) -> str:
    """Generate code with improvements applied"""
    # Include helpers in execution namespace
    namespace = {
        'df': state.df,
        'pd': pd,
        **context.helpers  # Learned functions
    }

    # Generate code that can use helpers
    code = generate_code_with_llm(
        client=state.client,
        question=question,
        available_helpers=list(context.helpers.keys()),
        validation_rules=context.rules
    )

    return code
```

## Retrieval Strategies

### Strategy A: Load All (Simple)

- Load all improvements at session start
- Include all in every prompt
- Pro: Simple, guaranteed availability
- Con: Context bloat as improvements grow

### Strategy B: Keyword Matching

- Index improvements by keywords
- Match query terms to improvement tags
- Pro: Reduces irrelevant context
- Con: May miss semantic matches

### Strategy C: Semantic Search (Advanced)

- Embed improvements and queries
- Vector similarity retrieval
- Pro: Best relevance matching
- Con: More complex setup

### Recommended: Start with A, evolve to B/C

MVP: Load all improvements (manageable for demo scale)
Future: Add semantic retrieval as improvements grow

## Improvement Application Flow

```
New Session Starts
       │
       ▼
┌──────────────────┐
│ Load Improvements│
│ from storage     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Inject helpers   │
│ into namespace   │
└────────┬─────────┘
         │
         ▼
User asks question
         │
         ▼
┌──────────────────┐
│ Search relevant  │
│ improvements     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Include in prompt│
│ for code gen     │
└────────┬─────────┘
         │
         ▼
Generate & Execute
```

## Verification Steps

1. [ ] Improvements load at session start
2. [ ] Helper functions are callable in execution
3. [ ] Relevant rules appear in code generation prompt
4. [ ] Query that previously failed now succeeds
5. [ ] Evidence that improvement was used (logging)

## Demo Scenario

**Session 1:**

- User asks about Q1 revenue
- Agent makes date filtering error
- Error detected, improvement created: `filter_by_quarter()` helper

**Session 2 (fresh start):**

- Agent loads improvements including `filter_by_quarter()`
- Different user asks about Q2 revenue
- Agent uses learned helper
- Query succeeds without repeating error

## Acceptance Criteria

- Clear before/after demonstration
- Logged evidence of improvement usage
- No manual intervention between sessions

## Evaluation Strategy

Current e2e tests check "did it answer correctly?" but for self-improvement we need to prove:

1. **Regression**: The improvement prevents the original error
2. **Generalization**: Similar queries benefit from the learned helper
3. **Non-regression**: Existing functionality still works

### Improvement Test Scenarios

Structure evaluation as paired scenarios:

```python
# e2e_tests/improvement_scenarios.py

IMPROVEMENT_SCENARIOS = [
    {
        "name": "quarter_filtering",
        "description": "Learn to filter by quarter AND year together",
        # Phase 1: Trigger the error
        "trigger_query": "What was the total revenue for Product A in Q1?",
        "expected_initial_failure": "ambiguous_date",  # Missing year
        # Phase 2: Test generalization (after learning)
        "test_queries": [
            "What was Q2 revenue for Product B in 2023?",
            "Show Q3 2024 OPEX for all products",
            "Calculate Q4 revenue by country for 2022",
        ],
        "expected_success_after_learning": True,
    },
    {
        "name": "net_revenue_calculation",
        "description": "Learn that Net Revenue includes Returns (negative)",
        "trigger_query": "What was the net revenue in 2024?",
        "expected_initial_failure": "missing_returns_adjustment",
        "test_queries": [
            "Calculate net revenue for Product C in Q1 2023",
            "Compare net revenue between 2022 and 2023",
        ],
        "expected_success_after_learning": True,
    },
    {
        "name": "invalid_product_detection",
        "description": "Learn to validate product names exist",
        "trigger_query": "What was revenue for Product E?",
        "expected_initial_failure": "invalid_product",
        "test_queries": [
            "Show data for Product Z",
            "Calculate margins for Product XYZ",
        ],
        "expected_graceful_rejection": True,  # Should reject, not error
    },
]
```

### Evaluation Flow

```text
For each scenario:
    1. Clear improvements.json (fresh state)
    2. Run trigger_query → expect failure
    3. Verify tool learner creates improvement
    4. Fresh session: run test_queries → expect success
    5. Compare: same test_queries WITHOUT improvements → should fail

This proves:
    - The system learns from errors
    - Learned improvements generalize
    - Improvements persist across sessions
```

### Metrics to Capture

```python
@dataclass
class EvaluationResult:
    scenario_name: str
    trigger_failed_initially: bool      # Should be True
    improvement_was_created: bool       # Should be True
    test_queries_passed_after: int      # Should be len(test_queries)
    test_queries_passed_without: int    # Should be 0 (proves improvement helps)
```

### Running Evaluation

```bash
# Run full improvement evaluation suite
uv run pytest e2e_tests/test_improvements.py -v

# Run specific scenario
uv run pytest e2e_tests/test_improvements.py -k "quarter_filtering"
```

### Demo Evaluation Checklist

For the live demo, show this sequence:

1. [ ] Query fails: "Q1 revenue for Product A" (no year)
2. [ ] Agent recovers and answers correctly
3. [ ] Tool learner creates `filter_by_quarter` helper
4. [ ] Show `improvements.json` with new helper
5. [ ] **Restart the process** (fresh session)
6. [ ] Query succeeds first try: "Q2 revenue for Product B in 2023"
7. [ ] Show logs proving helper was loaded and used
