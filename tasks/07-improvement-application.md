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

---

## Comprehensive Evaluation Framework

### The Path Dependency Problem

Evaluation of self-improving agents is **path dependent** and **stateful**. When the agent learns from Question A and applies that learning to Question B, the order A→B gives different results than B→A. This makes single-run evaluation unreliable.

**Solution: Multi-Run Evaluation Protocol**

Run the same question set multiple times with different orderings:

| Strategy | Description | Purpose |
|----------|-------------|---------|
| `difficulty_ascending` | Easy → Hard | Best case for learning (current) |
| `difficulty_descending` | Hard → Easy | Tests learning under pressure |
| `random` (×5) | Shuffled with different seeds | Statistical robustness |
| `category_blocked` | All filtering, then all ratios, etc. | Tests category-specific learning |
| `interleaved` | Alternate categories | Balanced exposure |
| `adversarial` | Trick questions first | Stress test |

**Recommended: 10 runs minimum** - aggregate metrics across runs to measure true performance and ordering sensitivity.

### Key Evaluation Metrics

- **Mean accuracy** across runs (primary metric)
- **Accuracy std dev** - high = sensitive to ordering
- **Improvement effectiveness** - do later questions benefit from earlier learning?
- **Convergence** - does performance stabilize?
- **Accuracy drop-off curve** - how does accuracy decline as complexity increases?

---

## Two-Dimensional Complexity Framework

Questions require two types of knowledge that the agent must learn:

### Schema Knowledge (S) - What exists in the data

| ID | Knowledge | Example Learning Trigger |
|----|-----------|-------------------------|
| S1 | Products = {A, B, C, D} | Filter for Product E returns 0 rows |
| S2 | Countries = {Australia, Canada, Germany, Japan, UK, US} | Filter for "France" fails |
| S3 | Years = {2020-2024} | Query for 2019 or 2025 fails |
| S4 | Quarters = {Q1, Q2, Q3, Q4} | - |
| S5 | L1 categories = {Net Revenue, COGS, OPEX, Other Income/Expenses} | Agent tries "Revenue" instead of "Net Revenue" |
| S6 | L2 under Net Revenue = {Gross Revenue, Returns and Refunds, Revenue Adjustment} | Agent doesn't know Returns are negative |
| S7 | L2 under COGS = {Direct Labor, Direct Materials, Manufacturing Overhead} | - |
| S8 | L2 under OPEX = 6 items (Marketing, R&D, Sales, G&A, IT, Headcount Expenses) | "Employee Headcount" vs "Headcount Expenses" |
| S9 | L2 under Other = {Interest Income, Interest Expense, FX Gain/Loss} | - |
| S10 | Column name = "Amount in USD" | Agent tries "Amount" or "Revenue" |

### Formulas (F) - How to calculate

**Basic Formulas (F1-F9):**

| ID | Formula | Required Schema |
|----|---------|-----------------|
| F1 | Net Revenue = Gross + Returns + Adjustments | S6 |
| F2 | Total COGS = Labor + Materials + Overhead | S7 |
| F3 | Total OPEX = sum of 6 OPEX items | S8 |
| F4 | Operating Margin = (NetRev - COGS - OPEX) / NetRev | S5, F1, F2, F3 |
| F5 | Gross Profit = Net Revenue - COGS | F1, F2 |
| F6 | Gross Margin = Gross Profit / Net Revenue | F5 |
| F7 | YoY Growth = (Current - Prior) / Prior × 100 | - |
| F8 | COGS % of Revenue = COGS / Gross Revenue × 100 | S6, F2 |
| F9 | Operating Income = Net Revenue - COGS - OPEX | F1, F2, F3 |

**Composite Formulas (F10-F14) - for Expert/Composite questions:**

| ID | Formula | Required Formulas |
|----|---------|-------------------|
| F10 | Margin Change = Margin(Y2) - Margin(Y1) | F4 × 2 |
| F11 | Best Improver = argmax(Margin Change across products) | F10 × 4 products |
| F12 | OPEX % of Revenue = OPEX / Gross Revenue × 100 | S6, F3 |
| F13 | Ratio Improvement Comparison = compare(F8 change, F12 change) | F7, F8, F12 |
| F14 | Conditional Sum = sum(F9) where F4 > 0 | F4, F9 × 4 products |

### Complexity Score (Linear Scale)

**Complexity = # Schema pieces + # Formulas required**

| Complexity | Difficulty | Example |
|------------|------------|---------|
| 1-2 | Easy | Single filter (S1 + S10) |
| 3-4 | Medium | L1 aggregation (S5 + S6 + F1) |
| 5-6 | Hard | Ratio calculation (S5 + S6 + S7 + F1 + F8) |
| 7-9 | Very Hard | Operating margin for one product (F4 requires F1+F2+F3) |
| 10-12 | Expert | Compare margins across products + time periods |
| 13-16 | Composite | Multi-formula chains with YoY comparisons |

---

## Composite Question Examples (Complexity 10-16)

**Composite Type 1: Multi-Product Comparison + Ratio (Complexity 10-12)**

- "Which product had the best improvement in operating margin between 2022 and 2024?"
- Requires: S1, S5, S6, S7, S8 + F1, F2, F3, F4, F7
- Steps: Calculate margin for each product in both years, compute change, compare

**Composite Type 2: Cross-Metric Analysis (Complexity 12-14)**

- "For Product A, did COGS % of revenue improve faster than OPEX % of revenue between 2020 and 2024?"
- Requires: S1, S5, S6, S7, S8 + F2, F3, F7, F8, plus OPEX % formula
- Steps: Multiple ratio calculations, multiple YoY calculations, comparison

**Composite Type 3: Conditional Aggregation (Complexity 14-16)**

- "What was the total operating income for products that had positive operating margin in Q4 2023?"
- Requires: S1, S5, S6, S7, S8 + F1, F2, F3, F4, F9
- Steps: Calculate margin for each product, filter positive, sum operating income

---

## Question Design for Learning Transfer

**Key Insight**: Questions should share knowledge pieces so learning from Q1 helps with Q2.

Example learning chain:

```text
Q1: "Gross Revenue for Product E?" → Learns S1 (Products = A,B,C,D)
Q2: "Net Revenue for Product D?" → Uses S1, learns F1 (Net Revenue formula)
Q3: "Operating Margin for Product A?" → Uses S1, uses F1, learns F4
Q4: "Which product had highest margin?" → Uses S1, uses F4
```

### Learning Transfer Chains

**Chain A: Product Validation (S1)**

```text
Q10 (trick): "Product E revenue?" → Learns S1 (Products = A,B,C,D)
Q1: "Product A gross revenue?" → Uses S1
Q3: "Product B net revenue?" → Uses S1
Q8: "Product B margin?" → Uses S1
```

**Chain B: Net Revenue Formula (F1)**

```text
Q3: "Net Revenue for Product B?" → Learns F1 (Gross + Returns + Adj)
Q8: "Operating margin?" → Uses F1
Q9: "Highest margin?" → Uses F1
```

**Chain C: OPEX Structure (S8 + F3)**

```text
Q11 (trick): "Employee Headcount?" → Learns S8 (it's "Headcount Expenses")
Q2: "Marketing Expenses?" → Uses S8
Q5: "Total OPEX?" → Learns F3 (sum of 6 items)
Q6: "YoY OPEX growth?" → Uses S8 + F3
Q8: "Operating margin?" → Uses F3
```

---

## Target Question Distribution (50-60 questions)

| Difficulty | Count | Complexity | Key Knowledge |
|------------|-------|------------|---------------|
| Easy | 8 | 1-2 | Single filters, basic L2 items |
| Medium | 10 | 3-4 | L1 aggregations, simple formulas (F1, F2, F3) |
| Hard | 10 | 5-6 | Ratios (F7, F8), single-period comparisons |
| Very Hard | 8 | 7-9 | Combined formulas (F4), multi-product |
| Expert | 6 | 10-12 | Multi-product + multi-period + formula chains |
| Composite | 4 | 13-16 | Conditional aggregations, cross-metric analysis |
| Trick | 14 | 1-2 | Schema validation (S1, S2, S3, S8, S9) |

**Linear scaling of difficulty:**

- Each level adds ~2 complexity points
- Composite questions are 2x the complexity of Hard questions
- Provides clear gradient for measuring agent capability limits

**Key coverage requirements:**

- S1 (Products): Used in 20+ questions, tested by 4 trick questions
- S5 (L1 categories): Used in 30+ questions
- S8 (OPEX items): Used in 12+ questions, tested by 3 trick questions
- F1 (Net Revenue): Used in 15+ questions
- F4 (Operating Margin): Used in 8+ questions (core to Expert/Composite)
- F7 (YoY Growth): Used in 10+ questions

---

## Sample Question Matrix

| # | Question | S1 | S5 | S6 | S7 | S8 | F1 | F2 | F3 | F4 | F7 | Complexity |
|---|----------|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|------------|
| 1 | Gross Revenue for Product A, US, Q1 2020? | x | x | x | | | | | | | | 3 (Easy) |
| 2 | Marketing Expenses globally Q2 2023? | | | | | x | | | | | | 2 (Easy) |
| 3 | Total Net Revenue for Product B in Q4 2023? | x | x | x | | | x | | | | | 4 (Medium) |
| 4 | Total COGS for Product C in 2023? | x | x | | x | | | x | | | | 4 (Medium) |
| 5 | Total OPEX for Product D in Q1 2024? | x | x | | | x | | | x | | | 4 (Medium) |
| 6 | YoY growth in OPEX Q1 2022 vs Q1 2023? | | x | | | x | | | x | | x | 5 (Hard) |
| 7 | COGS as % of Gross Revenue for Product A 2024? | x | x | x | x | | | x | | | | 5 (Hard) |
| 8 | Operating margin for Product B Q3 2023? | x | x | x | x | x | x | x | x | x | | 9 (V.Hard) |
| 9 | Which product had highest margin Q3 2023? | x | x | x | x | x | x | x | x | x | | 9 (V.Hard) |
| 10 | YoY change in operating margin for Product A? | x | x | x | x | x | x | x | x | x | x | 11 (Expert) |
| 11 | Which product improved margin most 2022→2024? | x | x | x | x | x | x | x | x | x | x | 12 (Expert) |
| 12 | Total op. income for products with positive margin Q4 2023? | x | x | x | x | x | x | x | x | x | | 14 (Composite) |
| 13 | Did COGS% improve faster than OPEX% for Product A 2020→2024? | x | x | x | x | x | x | x | x | | x | 15 (Composite) |
| 14 | Revenue for Product E? (trick) | x | | | | | | | | | | 1 (Trick) |
| 15 | Employee Headcount in Japan? (trick) | | | | | x | | | | | | 1 (Trick) |

---

## Implementation: Evaluation Module

### File Structure

```text
src/evaluation/
├── __init__.py
├── types.py              # Question dataclass with knowledge tracking
├── questions.py          # All 50-60 questions with S/F annotations
├── ground_truth.py       # Basic formulas (F1-F9) + Composite formulas (F10-F14)
├── ground_truth_test.py  # Tests for each formula function
├── mixing.py             # Ordering strategies
├── mixing_test.py        # Tests
└── runner.py             # Multi-run evaluation with metrics by difficulty tier
```

### Data Structures

```python
# src/evaluation/types.py
from dataclasses import dataclass

@dataclass(frozen=True)
class Question:
    id: str
    text: str
    difficulty: str  # easy, medium, hard, very_hard, expert, composite, trick
    schema_knowledge: tuple[str, ...]  # e.g., ("S1", "S5", "S6")
    formulas: tuple[str, ...]  # e.g., ("F1", "F4")
    complexity: int  # len(schema_knowledge) + len(formulas)
    expected_answer: float | str
    tolerance: float  # For numeric answers (0.005 = 0.5%)
    answer_type: str  # "numeric", "text", "error_phrase"
    expected_error_phrases: tuple[str, ...] | None  # For trick questions
```

### Ground Truth Functions

```python
# src/evaluation/ground_truth.py

# Basic formulas (F1-F9)
def compute_net_revenue(df, product, quarter, year) -> float  # F1
def compute_total_cogs(df, product, quarter, year) -> float  # F2
def compute_total_opex(df, product, quarter, year) -> float  # F3
def compute_operating_margin(df, product, quarter, year) -> float  # F4
def compute_gross_profit(df, product, quarter, year) -> float  # F5
def compute_gross_margin(df, product, quarter, year) -> float  # F6
def compute_yoy_growth(df, l1, quarter, year_a, year_b) -> float  # F7
def compute_cogs_percentage(df, product, year) -> float  # F8
def compute_operating_income(df, product, quarter, year) -> float  # F9

# Composite formulas (F10-F14) - build on basic formulas
def compute_margin_change(df, product, year_a, year_b) -> float  # F10
def find_best_margin_improver(df, year_a, year_b) -> str  # F11
def compute_opex_percentage(df, product, year) -> float  # F12
def compare_ratio_improvements(df, product, year_a, year_b) -> str  # F13
def sum_income_for_positive_margin(df, quarter, year) -> float  # F14
```

### Mixing Strategies

```python
# src/evaluation/mixing.py

ORDERING_STRATEGIES = [
    "difficulty_ascending",   # Current behavior
    "difficulty_descending",
    "random",
    "category_blocked",
    "interleaved",
    "adversarial",
]

def run_evaluation_suite(questions, num_runs=10):
    """Run questions with different orderings, aggregate results."""
    ...
```

### Validation Tolerances

- Numeric answers: **0.5% tolerance** (handles rounding)
- Text answers: **case-insensitive substring match**
- Trick questions: **must contain error acknowledgment phrase**

---

## Verification Checklist

After implementation:

- [ ] All 50-60 questions have schema_knowledge and formulas annotated
- [ ] Complexity scores range linearly from 1 to 16
- [ ] Each S piece appears in 3+ questions with overlapping usage
- [ ] Each basic F (F1-F9) appears in 3+ questions
- [ ] Each composite F (F10-F14) appears in 2+ questions
- [ ] Ground truth functions tested against manual calculations
- [ ] Composite functions verified to correctly chain basic functions
- [ ] Run eval with 5+ orderings, measure accuracy std dev by difficulty tier
- [ ] Manually verify 10-12 randomly selected answers (including 2 Composite)
- [ ] Document accuracy drop-off curve as complexity increases
- [ ] Document which learning chains show transfer effect
