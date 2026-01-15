# Task 06: Persistent Memory System

## Objective
Design and implement cross-session storage for learned improvements.

## Core Requirement
Session N+1 must be measurably better than Session N through persistent learning.

## Selected Approach: Voyager-Style Skill Library

Based on research into self-improving agent architectures (see `data/AI Agent Self-Improvement Research.md`), we adopt a **simplified Voyager pattern**:

> "Code is the optimal storage medium for agentic skills. While natural language is ambiguous, code is executable, testable, and compositional." — Voyager research

### Why Voyager for This Task

1. **Natural alignment**: The agent generates Python/pandas code; storing learned patterns AS Python functions is the most direct representation
2. **Testable**: Helpers can be validated via TDD before storage (prevents "semantic drift")
3. **Demonstrable**: During demo, show the actual Python files created
4. **Composable**: New helpers can call existing helpers

### Alternatives Considered

| Approach | Time | Demo-ability | Why Not |
|----------|------|--------------|---------|
| Reflexion (text lessons) | 1h | Weak | Relies on LLM interpretation each time |
| A-MEM/GraphRAG | 5h+ | Good | Too complex for 4-6h window |
| Vector semantic search | 3h+ | Good | Unnecessary at demo scale |
| OPRO (prompt breeding) | 3h | Medium | Tangential to core requirement |

### Chosen: Hybrid File-Based Storage

- **Python files** for executable helpers (Voyager core)
- **JSON files** for rules/knowledge (simple, inspectable)
- **Load-all retrieval** (context won't bloat at demo scale)

## Improvement Types to Store

### 1. Helper Functions (Primary - Voyager Core)

Executable Python functions stored in individual files:

```python
# improvements/helpers/filter_by_quarter.py
"""
Helper: filter_by_quarter
Tags: quarter, date, filtering, fiscal
Created: 2024-01-15 from error in session_001
Trigger: Query mentions quarter filtering
"""

def filter_by_quarter(df, quarter: str, year: int):
    """Filter dataframe by fiscal quarter AND year together.

    Learned lesson: Quarter alone is ambiguous (Q1 2020 vs Q1 2021).
    Always filter by both Quarter AND Year.

    Args:
        df: DataFrame with 'Fiscal Quarter' and 'Fiscal Year' columns
        quarter: e.g., "Q1", "Q2", "Q3", "Q4"
        year: e.g., 2020, 2021

    Returns:
        Filtered DataFrame
    """
    return df[(df['Fiscal Quarter'] == quarter) & (df['Fiscal Year'] == year)]
```

**Key Voyager principles:**
- Docstrings enable retrieval (can embed or keyword-match)
- Function is executable and testable
- Metadata in module docstring for provenance

### 2. Validation Rules (JSON)

Pre-execution checks to prevent known errors:

```json
{
    "id": "val_001",
    "trigger_keywords": ["revenue", "net revenue"],
    "rule": "Net Revenue = Gross Revenue + Returns (returns are negative)",
    "check_code": "assert 'Returns and Refunds' in df['FSLine Statement L2'].values",
    "created_from_error": "session_001_error_003"
}
```

### 3. Domain Knowledge (JSON)

Facts about the data that prevent invalid queries:

```json
{
    "id": "know_001",
    "topic": "valid_products",
    "content": "Valid products are: Product A, Product B, Product C, Product D",
    "usage": "Validate product references; reject queries for non-existent products"
}
```

## High-Level Architecture

```
┌─────────────────────────────────────────┐
│           Improvement Store             │
├─────────────────────────────────────────┤
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  │
│  │ Helpers │  │  Rules  │  │Knowledge│  │
│  │  (.py)  │  │ (.json) │  │ (.json) │  │
│  └─────────┘  └─────────┘  └─────────┘  │
├─────────────────────────────────────────┤
│         Retrieval Interface             │
│  • load_all() - session init            │
│  • save_helper() - persist new function │
│  • save_rule() - persist validation     │
├─────────────────────────────────────────┤
│       File System (improvements/)       │
└─────────────────────────────────────────┘
```

## Key Design Questions (Answered)

### 1. Retrieval Strategy
**Answer: Load-all at session init**

At demo scale (tens of improvements, not thousands), load everything:
- All helpers imported into execution namespace
- All rules included in code generation prompt
- All knowledge facts in system context

Future scaling: Add keyword/tag matching or embeddings when needed.

### 2. Improvement Quality: TDD Validation
**Answer: Test before commit (Voyager self-verification)**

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

### 3. Conflict Resolution
**Answer: Newest wins + logging**

For MVP: If two helpers have overlapping tags, prefer the newer one.
Log when conflicts detected for manual review.

### 4. Versioning
**Answer: Git (the improvements/ directory is version-controlled)**

Each improvement is a file; git history tracks evolution.
Commit message includes the error that triggered the improvement.

### 5. Rollback
**Answer: Delete file + git revert**

Simple file deletion removes an improvement.
Git history allows recovery if needed.

## Storage Structure

```
improvements/
├── helpers/
│   ├── __init__.py              # Auto-generated, imports all helpers
│   ├── filter_by_quarter.py     # Individual helper modules
│   ├── calculate_net_revenue.py
│   └── validate_product.py
├── rules.json                   # All validation rules
├── knowledge.json               # All domain facts
└── manifest.json                # Index with tags, timestamps, provenance
```

### manifest.json Example

```json
{
  "helpers": [
    {
      "name": "filter_by_quarter",
      "file": "helpers/filter_by_quarter.py",
      "tags": ["quarter", "date", "filtering"],
      "created": "2024-01-15T10:30:00Z",
      "triggered_by": "session_001_error_003",
      "description": "Filter by quarter AND year together"
    }
  ],
  "rules": [...],
  "knowledge": [...]
}
```

## Implementation Functions

```python
# src/memory/store.py

@dataclass(frozen=True)
class Improvement:
    name: str
    code: str
    tags: list[str]
    description: str
    triggered_by: str
    created_at: str

def load_all_helpers(improvements_dir: Path) -> dict[str, Callable]:
    """Load all helper functions into a namespace dict."""
    helpers = {}
    helpers_dir = improvements_dir / "helpers"
    for py_file in helpers_dir.glob("*.py"):
        if py_file.name == "__init__.py":
            continue
        module = import_module_from_file(py_file)
        # Extract the main function (same name as file)
        func_name = py_file.stem
        helpers[func_name] = getattr(module, func_name)
    return helpers

def save_helper(improvement: Improvement, improvements_dir: Path) -> None:
    """Persist a new helper function."""
    helpers_dir = improvements_dir / "helpers"
    helpers_dir.mkdir(parents=True, exist_ok=True)

    file_path = helpers_dir / f"{improvement.name}.py"
    file_path.write_text(improvement.code)

    # Update manifest
    update_manifest(improvement, improvements_dir)
```

## Verification Steps

1. [ ] `improvements/` directory structure created
2. [ ] Helper functions persist as `.py` files
3. [ ] `load_all_helpers()` imports functions into namespace
4. [ ] `save_helper()` writes new functions and updates manifest
5. [ ] TDD validation runs before persisting
6. [ ] Helpers survive process restart and load in new session

## Acceptance Criteria

- Helper functions are executable Python files (can `cat` them in demo)
- manifest.json shows provenance (which error triggered each improvement)
- New session loads all helpers automatically
- Code generation prompt includes available helper names
