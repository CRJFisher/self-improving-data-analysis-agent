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

## Tool Learner Agent Architecture

Learning happens via a **separate agent** that runs after the main analysis agent:

```text
User Query
    │
    ▼
┌─────────────────────┐
│   Analysis Agent    │  ← Main loop (answers query)
│   tools: run_code   │
│   + learned helpers │
└──────────┬──────────┘
           │ trajectory: {query, code, result, errors, recovery}
           ▼
    [Error detected AND recovered?]
           │ yes
           ▼
┌─────────────────────┐
│  Tool Learner Agent │  ← Second agent, same loop.py
│  tools: save_helper │
└─────────────────────┘
           │
           ▼
    improvements.json updated
```

### When Does Learning Trigger?

Learning runs when:

1. Code execution failed with a fixable error
2. Agent successfully recovered (retry worked)
3. The fix represents a generalizable pattern

NOT every query triggers learning - only errors worth capturing.

### Tool Learner Agent Design

Reuses `loop.py` with different config:

```python
TOOL_LEARNER_SYSTEM_PROMPT = """
You are a tool learner agent. Given a trajectory (query, code, error, fix),
determine if a reusable helper should be created.

You can create TWO types of helpers:

1. DISCOVERY helpers - expose dataset structure
   - Use when: the error was caused by not understanding the data schema
   - Examples: get_valid_products(), get_l1_l2_mapping(), check_column_exists()
   - These help future queries explore before assuming

2. PROCESSING helpers - perform reusable calculations
   - Use when: the fix involved a calculation pattern that will recur
   - Examples: sum_l1_category(), calculate_margin(), filter_by_quarter()
   - These prevent reimplementing common logic

Criteria for creating a helper:
- The error was caused by a generalizable pattern (not a typo)
- The fix can be abstracted into a reusable function
- Similar queries would benefit from this helper
- The docstring clearly explains WHEN to use it
"""

TOOL_LEARNER_TOOLS = [save_helper_tool]
```

## High-Level Architecture

```text
┌─────────────────────────────────────────┐
│           Improvement Store             │
├─────────────────────────────────────────┤
│         improvements.json               │
│  ┌─────────────────────────────────┐    │
│  │            helpers              │    │
│  │  ┌─────────────┬─────────────┐  │    │
│  │  │  discovery  │  processing │  │    │
│  │  └─────────────┴─────────────┘  │    │
│  └─────────────────────────────────┘    │
├─────────────────────────────────────────┤
│         Functions (src/memory/)         │
│  • load_improvements() - session init   │
│  • save_helper() - tool for learner     │
│  • exec_helpers() - load into namespace │
│  • format_helpers_for_prompt()          │
├─────────────────────────────────────────┤
│       Single File: improvements.json    │
└─────────────────────────────────────────┘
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

Future scaling: Add embedding-based retrieval when needed.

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

## Verification Steps

1. [ ] `improvements.json` file created with correct schema
2. [ ] `load_improvements()` parses JSON correctly
3. [ ] `exec_helpers()` makes functions callable
4. [ ] `save_helper()` adds new helpers and preserves existing
5. [ ] `format_helpers_for_prompt()` formats helpers by category
6. [ ] Tool learner agent can call save_helper tool
7. [ ] Helpers survive process restart and load in new session
8. [ ] Discovery helpers listed separately from processing helpers in prompt

## Acceptance Criteria

- `improvements.json` is human-readable (can `cat` it in demo)
- Each helper has `category` (discovery/processing) and `triggered_by` showing provenance
- New session loads all helpers via `exec_helpers()`
- Analysis agent's prompt lists available helpers by category with descriptions
- Good docstrings in helpers explain when to use them
