# Task 06: Persistent Memory System

## Objective

Design and implement cross-session storage for learned improvements.

## Core Requirement

Session N+1 must be measurably better than Session N through persistent learning.

## Selected Approach: Simplified Voyager-Style Skill Library

Based on research into self-improving agent architectures (see `data/AI Agent Self-Improvement Research.md`), we adopt a **simplified Voyager pattern**:

> "Code is the optimal storage medium for agentic skills. While natural language is ambiguous, code is executable, testable, and compositional." — Voyager research

### Why Voyager for This Task

1. **Natural alignment**: The agent generates Python/pandas code; storing learned patterns AS Python functions is the most direct representation
2. **Testable**: Helpers can be validated via TDD before storage (prevents "semantic drift")
3. **Demonstrable**: During demo, show the actual Python files created
4. **Composable**: New helpers can call existing helpers

### Simplifications from Original Voyager

| Original Voyager               | Our Simplification                    |
|--------------------------------|---------------------------------------|
| Embedding-based retrieval      | Load-all (sufficient at demo scale)   |
| JavaScript (Minecraft)         | Python/pandas (data analysis)         |
| Complex curriculum generation  | Error-triggered learning only         |

### Alternatives Considered

| Approach                 | Time | Demo-ability | Why Not                                |
|--------------------------|------|--------------|----------------------------------------|
| Reflexion (text lessons) | 1h   | Weak         | Relies on LLM interpretation each time |
| A-MEM/GraphRAG           | 5h+  | Good         | Too complex for 4-6h window            |
| Vector semantic search   | 3h+  | Good         | Unnecessary at demo scale              |
| OPRO (prompt breeding)   | 3h   | Medium       | Tangential to core requirement         |

## Two Categories of Learned Helpers

The Tool Learner agent creates two distinct types of helpers, both stored as executable Python code:

### 1. Discovery Helpers

**Purpose**: Expose dataset structure and constraints so the agent can understand the data before writing analysis code.

**When called**: Before writing analysis logic, to avoid assumptions.

**Examples**:

```python
def get_l1_l2_mapping(df):
    """Show which L2 line items belong to each L1 category.

    Use this to understand the financial hierarchy before filtering.
    L1 = high-level categories (Net Revenue, OPEX, COGS)
    L2 = specific line items (Gross Revenue, Marketing Expenses, etc.)
    """
    return df.groupby("FSLine Statement L1")["FSLine Statement L2"].unique().to_dict()

def get_valid_products(df):
    """List all valid product names in the dataset."""
    return sorted(df["Product"].unique().tolist())

def get_fiscal_range(df):
    """Show available fiscal years and quarters."""
    return {
        "years": sorted(df["Fiscal Year"].unique().tolist()),
        "quarters": sorted(df["Fiscal Quarter"].unique().tolist())
    }

def check_column_value_exists(df, column: str, value: str) -> bool:
    """Check if a value exists in a column before filtering."""
    return value in df[column].values
```

### 2. Processing Helpers

**Purpose**: Perform reusable calculations or transformations that are common across queries.

**When called**: During analysis execution.

**Examples**:

```python
def sum_l1_category(df, l1_category: str, **filters):
    """Sum all L2 items under an L1 category.

    Use this for aggregating Net Revenue, OPEX, COGS, etc.
    These are L1 categories that contain multiple L2 line items.
    """
    mask = df["FSLine Statement L1"] == l1_category
    for col, val in filters.items():
        mask &= df[col] == val
    return df[mask]["Amount in USD"].sum()

def filter_by_quarter(df, quarter: str, year: int):
    """Filter by quarter AND year together.

    Quarter alone is ambiguous (Q1 exists in every year).
    Always specify both quarter and year.
    """
    return df[(df["Fiscal Quarter"] == quarter) & (df["Fiscal Year"] == year)]

def calculate_operating_margin(df, product: str, quarter: str, year: int) -> float:
    """Calculate Operating Margin = (Revenue - COGS - OPEX) / Revenue."""
    filters = {"Product": product, "Fiscal Quarter": quarter, "Fiscal Year": year}
    revenue = sum_l1_category(df, "Net Revenue", **filters)
    cogs = sum_l1_category(df, "Cost of Goods Sold", **filters)
    opex = sum_l1_category(df, "OPEX", **filters)
    if revenue == 0:
        return 0.0
    return (revenue - cogs - opex) / revenue
```

### Why This Distinction Matters

| Type           | Encodes                                        | Prevents                      |
|----------------|------------------------------------------------|-------------------------------|
| **Discovery**  | Schema knowledge ("OPEX is L1, not L2")        | Filtering non-existent values |
| **Processing** | Calculation patterns ("how to compute margin") | Repeated complex logic        |

Both are code (Voyager-style), but discovery helpers teach the agent to **explore before assuming**, while processing helpers provide **reusable computation**.

## How the Agent Knows When to Use Helpers

No complex rule system needed. Helpers are presented in the system prompt with clear descriptions:

```
## Available Discovery Helpers (call these first to understand the data)
- get_l1_l2_mapping(df): Show L1→L2 hierarchy. Use before filtering by category names.
- get_valid_products(df): List valid product names. Use before filtering by product.
- get_fiscal_range(df): Show available years and quarters.

## Available Processing Helpers (use these in your analysis)
- sum_l1_category(df, l1_category, **filters): Sum all L2 items under an L1 category.
- filter_by_quarter(df, quarter, year): Filter by quarter AND year together.
- calculate_operating_margin(df, product, quarter, year): Calculate operating margin.
```

Good docstrings + clear categorization = agent knows when to use them.

## Storage Format: Single JSON File

All helpers stored in one human-readable JSON file:

```json
{
  "helpers": [
    {
      "name": "get_l1_l2_mapping",
      "category": "discovery",
      "code": "def get_l1_l2_mapping(df):\n    \"\"\"Show which L2 line items belong to each L1 category.\n\n    Use this to understand the financial hierarchy before filtering.\n    L1 = high-level categories (Net Revenue, OPEX, COGS)\n    L2 = specific line items (Gross Revenue, Marketing Expenses, etc.)\n    \"\"\"\n    return df.groupby('FSLine Statement L1')['FSLine Statement L2'].unique().to_dict()",
      "description": "Show L1→L2 hierarchy. Use before filtering by category names.",
      "triggered_by": "filtered L2=='OPEX' returned 0 rows",
      "created_at": "2024-01-15T10:30:00Z"
    },
    {
      "name": "sum_l1_category",
      "category": "processing",
      "code": "def sum_l1_category(df, l1_category: str, **filters):\n    ...",
      "description": "Sum all L2 items under an L1 category with optional filters.",
      "triggered_by": "needed to aggregate Net Revenue components",
      "created_at": "2024-01-15T10:35:00Z"
    }
  ]
}
```

### Why JSON?

| Aspect              | Python Files            | JSON                     |
|---------------------|-------------------------|--------------------------|
| Loading             | importlib complexity    | `json.load()` + `exec()` |
| Inspection          | Easy (syntax highlight) | Easy (structured)        |
| Debugging           | Harder (import errors)  | Simpler                  |
| Implementation time | 2+ hours                | 30 min                   |

For a 4-6 hour task, JSON is more pragmatic.

## Learning Loop Architecture

Learning happens via a **multi-agent loop** that runs after each user query. This loop iteratively improves tool definitions until the evaluator is satisfied:

```text
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                      LEARNING LOOP                          │
│                    (max ~5 iterations)                      │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                                                       │  │
│  │  1. User-Interaction Agent                            │  │
│  │     - Runs with current tools                         │  │
│  │     - Produces trajectory (query, code, result)       │  │
│  │                                                       │  │
│  │              ▼                                        │  │
│  │                                                       │  │
│  │  2. Tool-Editor Agent                                 │  │
│  │     - Reviews trajectory                              │  │
│  │     - Can CREATE or EDIT tool definitions             │  │
│  │     - Updates improvements.json                       │  │
│  │                                                       │  │
│  │              ▼                                        │  │
│  │                                                       │  │
│  │  3. Evaluator Agent (structured JSON output)          │  │
│  │     - Decides: STOP or CONTINUE?                      │  │
│  │     - If CONTINUE: re-run User-Interaction with       │  │
│  │       same prompt + updated tools                     │  │
│  │                                                       │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Final Answer (with improved tools persisted)
```

### When Does Learning Trigger?

Learning runs on **ALL trajectories**, not just error recoveries:

1. **Error + recovery**: Code failed, agent fixed it → capture the fix as a helper
2. **Domain-relevant calculation**: Any calculation (margin, growth, ratio) → capture as helper

This proactive approach ensures formulas are captured even when the first attempt succeeds.

### The Three Agents

#### 1. User-Interaction Agent

The main analysis agent that answers user queries.

- **Module**: `src/agent/user_interaction.py`
- **Tools**: `execute_code` + all learned helpers
- **Output**: Trajectory (query, code executed, results, errors)

#### 2. Tool-Editor Agent

Reviews trajectories and creates/edits helper functions.

- **Module**: `src/agent/tool_editor.py`
- **Tools**: `save_helper`
- **Input**: Trajectory from User-Interaction Agent
- **Output**: New or updated helpers in `improvements.json`

**Tool-Editor Requirements** (enforced via system prompt):

```text
When creating/editing helpers:

1. AGGRESSIVE PARAMETER VALIDATION
   - ALWAYS validate that parameter values exist in the dataset
   - Raise ValueError with descriptive message listing valid options
   - Example: raise ValueError(f"Product '{product}' not found. Valid: {valid_products}")

2. AGGRESSIVE LOGGING
   - Log ALL intermediate values using print() with function name prefix
   - Example: print(f"[calculate_margin] Net Revenue: ${net_revenue:,.2f}")
   - This enables future Tool-Editor agents to diagnose issues and rewrite helpers

3. CLEAR DOCSTRINGS
   - Explain WHEN to use the helper
   - Document parameters, return type, and possible errors
```

**Example helper with validation and logging**:

```python
def calculate_operating_margin(df, product: str, quarter: str, year: int) -> float:
    """Calculate operating margin for a product in a period.

    Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue * 100

    Args:
        df: The financial dataset
        product: Product name (must exist in dataset)
        quarter: Fiscal quarter (Q1-Q4)
        year: Fiscal year

    Raises:
        ValueError: If product doesn't exist in dataset
    """
    # Validate inputs
    valid_products = df['Product'].unique().tolist()
    if product not in valid_products:
        raise ValueError(f"Product '{product}' not found. Valid: {valid_products}")

    # Filter data
    data = df[(df['Product'] == product) &
              (df['Fiscal Quarter'] == quarter) &
              (df['Fiscal Year'] == year)]

    # Calculate components
    net_revenue = data[data['FSLine Statement L1'] == 'Net Revenue']['Amount in USD'].sum()
    cogs = data[data['FSLine Statement L1'] == 'Cost of Goods Sold']['Amount in USD'].sum()
    opex = data[data['FSLine Statement L1'] == 'Operating Expenses']['Amount in USD'].sum()

    # Log intermediate values
    print(f"[calculate_operating_margin] Net Revenue: ${net_revenue:,.2f}")
    print(f"[calculate_operating_margin] COGS: ${cogs:,.2f}")
    print(f"[calculate_operating_margin] OPEX: ${opex:,.2f}")

    if net_revenue == 0:
        print(f"[calculate_operating_margin] Warning: Net Revenue is 0, returning 0%")
        return 0.0

    operating_income = net_revenue - cogs - opex
    margin = (operating_income / net_revenue) * 100

    print(f"[calculate_operating_margin] Operating Income: ${operating_income:,.2f}")
    print(f"[calculate_operating_margin] Operating Margin: {margin:.2f}%")

    return margin
```

#### 3. Evaluator Agent

Decides whether to continue iterating or stop.

- **Module**: `src/agent/evaluator.py`
- **Type**: Simple LLM call with structured JSON output (not full agent loop)
- **Input**: Trajectory + any new/edited tools
- **Output**: Structured decision

**Evaluator Output Schema**:

```json
{
  "decision": "STOP" | "CONTINUE",
  "reason": "string explaining the decision"
}
```

**Criteria for CONTINUE**:

- Tool was created or edited (should re-run to verify improvement works)
- Result seems incorrect (should try with new tool)
- Error occurred that new tool might fix

**Criteria for STOP**:

- No tools were modified (nothing to re-test)
- Query was answered successfully with no issues
- Max iterations reached

### Iteration Control

- **Max iterations**: ~5 (configurable via `MAX_LEARNING_ITERATIONS`)
- **Exit conditions**:
  1. Evaluator returns `STOP`
  2. Max iterations reached
  3. Tool-Editor made no changes (nothing to re-test)

### Helper Overwriting (Iterative Improvement)

If a helper with the same name already exists, it is **REPLACED**:

```python
def save_helper(helper: Helper, path: Path) -> None:
    """Add or replace a helper in the improvements file.

    If a helper with the same name exists, it is REPLACED (not duplicated).
    This enables iterative improvement across loop iterations.
    """
    improvements = load_improvements(path)

    # Replace if exists, otherwise append
    helpers = [h for h in improvements.helpers if h.name != helper.name]
    helpers.append(helper)

    _write_improvements(path, helpers)
```

This enables the Tool-Editor to improve helpers based on logged output from previous iterations.

## High-Level Architecture

```text
┌─────────────────────────────────────────────────────────────────────┐
│                           Entry Point                               │
│                         src/main.py                                 │
│  • Loads improvements at session start                              │
│  • Runs User-Interaction Agent                                      │
│  • Calls learning_loop after each query                             │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        Agent Runner                                 │
│                      src/agent/loop.py                              │
│  • Generic agent loop (accepts tools + system_prompt args)          │
│  • Used by User-Interaction, Tool-Editor agents                     │
│  • Returns trajectory data structure                                │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       Learning Loop                                 │
│                 src/agent/learning_loop.py                          │
│  • Orchestrates: Tool-Editor → Evaluator → (re-run?)                │
│  • Caps iterations at MAX_LEARNING_ITERATIONS (~5)                  │
│  • Reloads helpers between iterations                               │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Improvement Store                              │
│                      src/memory/store.py                            │
├─────────────────────────────────────────────────────────────────────┤
│  • load_improvements() - load helpers at session init               │
│  • save_helper() - tool for Tool-Editor (supports overwrite)        │
│  • exec_helpers() - load helper code into execution namespace       │
│  • format_helpers_for_prompt() - list helpers in system prompt      │
├─────────────────────────────────────────────────────────────────────┤
│                    improvements/improvements.json                   │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │  helpers: [{ name, category, code, description, triggered_by }] │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### Module Structure

```text
src/
├── main.py                     # Entry point: query → learning_loop
├── agent/
│   ├── loop.py                 # Generic agent loop (tools + prompt args)
│   ├── learning_loop.py        # Orchestrates the learning loop
│   ├── user_interaction.py     # User-Interaction Agent config
│   ├── tool_editor.py          # Tool-Editor Agent config
│   ├── evaluator.py            # Evaluator Agent (structured output)
│   ├── tools.py                # Tool definitions (execute_code, save_helper)
│   └── tool_handlers.py        # Tool execution handlers
├── memory/
│   └── store.py                # Improvement storage functions
├── execution/
│   └── sandbox.py              # Sandboxed code execution
├── errors/
│   └── detection.py            # Error detection and classification
└── utils/                      # Shared utilities

improvements/
└── improvements.json           # Persisted helpers (single file)
```

### Call Flow

```text
main.py
  │
  ├── load_improvements()                      # Load existing helpers
  │
  ├── run_agent(user_interaction_config)       # First pass
  │     └── loop.py with user_interaction tools/prompt
  │           └── Returns trajectory
  │
  └── run_learning_loop(trajectory)            # Learning iterations
        └── learning_loop.py
              │
              ├── run_agent(tool_editor_config, trajectory)
              │     └── May create/edit helpers
              │
              ├── run_evaluator(trajectory, changes)
              │     └── Returns {"decision": "STOP"|"CONTINUE", "reason": ...}
              │
              └── If CONTINUE and iterations < MAX:
                    └── reload helpers, re-run user_interaction
```

## Retrieval Strategy: Load-All at Session Init

At demo scale (tens of helpers, not thousands), load everything:

1. **All helpers** exec'd into execution namespace
2. **Helper descriptions** listed in system prompt by category

```python
def format_helpers_for_prompt(improvements: Improvements) -> str:
    """Format helpers for inclusion in the system prompt."""
    discovery = [h for h in improvements.helpers if h.category == "discovery"]
    processing = [h for h in improvements.helpers if h.category == "processing"]

    result = "## Available Discovery Helpers (call these first to understand the data)\n"
    for h in discovery:
        result += f"- {h.name}(df): {h.description}\n"

    result += "\n## Available Processing Helpers (use these in your analysis)\n"
    for h in processing:
        result += f"- {h.name}(...): {h.description}\n"

    return result
```

Future scaling: Add embedding-based retrieval when needed. This could be achieved with the new 'Tool Search' feature from Anthropic.

## Implementation

### Data Structures

```python
# src/memory/store.py

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
import json

@dataclass(frozen=True)
class Helper:
    name: str
    category: Literal["discovery", "processing"]
    code: str
    description: str
    triggered_by: str

@dataclass(frozen=True)
class Improvements:
    helpers: list[Helper]
```

### Core Functions

```python
def load_improvements(path: Path) -> Improvements:
    """Load all improvements from JSON file."""
    if not path.exists():
        return Improvements(helpers=[])

    data = json.loads(path.read_text())
    helpers = [Helper(**h) for h in data.get("helpers", [])]
    return Improvements(helpers=helpers)

def exec_helpers(improvements: Improvements) -> dict[str, Callable]:
    """Execute helper code strings and return callable functions."""
    namespace = {}
    for helper in improvements.helpers:
        exec(helper.code, namespace)
    return {h.name: namespace[h.name] for h in improvements.helpers}

def save_helper(helper: Helper, path: Path) -> None:
    """Add a new helper to the improvements file."""
    improvements = load_improvements(path)

    # Replace if exists, otherwise append
    helpers = [h for h in improvements.helpers if h.name != helper.name]
    helpers.append(helper)

    _write_improvements(path, helpers)

def _write_improvements(path: Path, helpers: list[Helper]) -> None:
    """Write improvements to JSON file."""
    data = {
        "helpers": [
            {
                "name": h.name,
                "category": h.category,
                "code": h.code,
                "description": h.description,
                "triggered_by": h.triggered_by,
            }
            for h in helpers
        ]
    }
    path.write_text(json.dumps(data, indent=2))
```

### Tool Definition for Learner Agent

```python
save_helper_tool = {
    "name": "save_helper",
    "description": "Save a learned helper function to the improvements store",
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Function name (snake_case)"},
            "category": {
                "type": "string",
                "enum": ["discovery", "processing"],
                "description": "discovery = exposes data structure; processing = performs calculations"
            },
            "code": {"type": "string", "description": "Complete Python function definition with docstring explaining WHEN to use it"},
            "description": {"type": "string", "description": "One-line description for the helper list in the prompt"},
            "triggered_by": {"type": "string", "description": "Error/situation that triggered this learning"}
        },
        "required": ["name", "category", "code", "description", "triggered_by"]
    }
}
```

## Quality Control: TDD Validation

Before storing a helper:

1. Generate the helper function
2. Generate a test case based on the error that triggered it
3. Run the test in sandbox
4. Only persist if test passes

```python
def validate_helper(helper_code: str, test_code: str) -> bool:
    """Run test to verify helper works before persisting."""
    result = execute_in_sandbox(helper_code + "\n" + test_code)
    return result.success
```

## Storage Structure

```text
improvements/
└── improvements.json    # Single file containing all helpers
```

That's it. One file.

## Versioning and Rollback

- **Versioning**: Git tracks the `improvements/` directory. Each learning event can be a commit.
- **Rollback**: Delete the helper from JSON, or `git revert` to previous state.
- **Conflict resolution**: Newest wins. If a helper with the same name exists, it's replaced.

## Code Executor: ValueError Handling

The sandbox must catch `ValueError` from helper functions and wrap with context:

```python
except ValueError as e:
    return ExecutionResult(
        success=False,
        error=f"Invalid inputs: {e}",
        code_executed=code,
        printed_output=printed_output,
        value=None,
    )
```

This surfaces as `execution_error` type in error detection, enabling the agent to report meaningful validation errors to the user (e.g., "Product E doesn't exist in the dataset").

## Verification Steps

### Memory System

1. [ ] `improvements.json` file created with correct schema
2. [ ] `load_improvements()` parses JSON correctly
3. [ ] `exec_helpers()` makes functions callable
4. [ ] `save_helper()` adds new helpers and overwrites existing with same name
5. [ ] `format_helpers_for_prompt()` formats helpers by category

### Learning Loop

6. [ ] `loop.py` accepts tools and system_prompt as arguments
7. [ ] User-Interaction Agent runs and produces trajectory
8. [ ] Tool-Editor Agent can create/edit helpers via save_helper tool
9. [ ] Evaluator Agent returns structured JSON with decision and reason
10. [ ] Learning loop orchestrates all three agents correctly
11. [ ] Loop stops when evaluator returns STOP or max iterations reached
12. [ ] Re-run with updated tools loads new helpers correctly

### Helper Quality

13. [ ] Helpers include parameter validation (ValueError with descriptive messages)
14. [ ] Helpers log intermediate values with function name prefix
15. [ ] Helpers have clear docstrings explaining when to use them
16. [ ] ValueError from helpers surfaces as "Invalid inputs: ..." error

### Persistence

17. [ ] Helpers survive process restart and load in new session
18. [ ] Discovery helpers listed separately from processing helpers in prompt

## Acceptance Criteria

### Must Have

- Learning loop runs after each user query
- Tool-Editor can create helpers with validation and logging
- Evaluator decides STOP/CONTINUE via structured JSON
- Loop caps at ~5 iterations
- Helpers persist to `improvements.json` and reload on next session
- `improvements.json` is human-readable (can `cat` it in demo)

### Quality Bars

- Helpers include aggressive parameter validation (ValueError)
- Helpers log all intermediate values for learner visibility
- Same-name helpers are overwritten (iterative improvement works)
- ValueError from helpers surfaces as user-friendly error messages

### Demo-ability

- Can show `improvements.json` growing as agent learns
- Can show helper being improved across loop iterations
- Can show validation error when querying non-existent entity
