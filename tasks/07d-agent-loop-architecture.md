# Task 07d: Agent Loop Architecture Fix

> **Status: Critical Architectural Issue Identified**
>
> This blocks effective evaluation - the learning agent cannot properly use helpers.

## Problem Statement

The current architecture has a fundamental flaw: **helpers are injected as prompt descriptions, not as callable tools**.

### Current (Broken) Architecture

```
User-Interaction Agent
├── System Prompt
│   └── "## Available Helpers (call these first)"
│       └── "- validate_product(df, ...): Check if product exists"  ← DESCRIPTION ONLY
└── Tools
    └── execute_code  ← ONLY tool available
```

**What happens:**

1. Agent sees helper DESCRIPTION in prompt
2. Agent thinks `validate_product()` is callable
3. Agent writes code calling `validate_product()`
4. Code executes in sandbox → `validate_product` doesn't exist → ERROR
5. OR agent gets confused about whether to use "available" helpers

### Expected Architecture

```
User-Interaction Agent (Learning Mode)
├── System Prompt
│   └── Standard prompt (no helper descriptions)
└── Tools
    ├── execute_code
    ├── validate_product(df, product)  ← ACTUAL TOOL
    ├── calculate_margin(df, ...)      ← ACTUAL TOOL
    └── ... (all learned helpers as tools)
```

**What should happen:**

1. Agent sees `validate_product` in tool list
2. Agent calls `validate_product` tool directly
3. Tool handler executes the helper code
4. Result returned to agent

## Root Cause Analysis

### 1. `loop.py` is User-Interaction Specific

`src/agent/loop.py` hardcodes the user-interaction agent:

```python
def run_agent_with_trajectory(state: AgentState, question: str, ...) -> ...:
    system_prompt = build_user_interaction_prompt(...)  # ← Hardcoded
    tools = get_user_interaction_tools()               # ← Hardcoded: only execute_code
```

**Problem**: No way to pass additional tools (helpers) to the agent.

### 2. `format_helpers_for_prompt` Is Wrong Approach

`src/memory/store.py:254` formats helpers as prompt text:

```python
def format_helpers_for_prompt(improvements: Improvements) -> str:
    for h in discovery:
        lines.append(f"- {h.name}(df, ...): {h.description}")  # ← Useless description
```

**Problem**: Helpers should be TOOLS, not prompt text.

### 3. `get_helpers_code_block` Is Never Used

`src/memory/store.py:291` exists but is never called in production:

```python
def get_helpers_code_block(improvements: Improvements) -> str:
    """Get all helper code concatenated for injection into execution namespace."""
```

**Problem**: This was intended for execution injection but never wired up.

## Solution: Generalize Agent Loop

### Step 1: Make `loop.py` Accept Tools Parameter

```python
def run_agent_loop(
    state: AgentState,
    system_prompt: str,
    tools: list[ToolDefinition],  # ← NEW: tools as parameter
    initial_message: str,
    max_turns: int = 10,
) -> tuple[AgentResponse, Trajectory]:
    """Generic agent loop that works with any tool set."""
    ...
```

### Step 2: Create Helper Tool Definitions

```python
def helpers_to_tools(improvements: Improvements) -> list[ToolDefinition]:
    """Convert helpers to callable tool definitions."""
    tools = []
    for helper in improvements.helpers:
        tools.append({
            "name": helper.name,
            "description": helper.description,
            "input_schema": extract_schema_from_code(helper.code),
        })
    return tools
```

### Step 3: Create Helper Tool Handler

```python
def handle_helper_call(
    helper: Helper,
    tool_input: dict,
    df: pd.DataFrame,
) -> str:
    """Execute a helper function with the given input."""
    # Compile helper code
    namespace = {"pd": pd, "np": np, "df": df}
    exec(helper.code, namespace)

    # Call the function
    func = namespace[helper.name]
    result = func(**tool_input)

    return format_result(result)
```

### Step 4: Wire Up in Learning Mode

```python
def run_agent_with_trajectory(
    state: AgentState,
    question: str,
    max_turns: int = 10,
    learning_mode: bool = False,  # ← NEW
) -> tuple[AgentResponse, Trajectory]:

    # Base tools
    tools = get_user_interaction_tools()  # execute_code

    # Add helper tools in learning mode
    if learning_mode and state.improvements.helpers:
        helper_tools = helpers_to_tools(state.improvements)
        tools.extend(helper_tools)

    return run_agent_loop(state, system_prompt, tools, question, max_turns)
```

## Impact

### Current Evaluation Results Are Invalid

The "93% vs 71%" comparison is misleading because:

- Learning agent has helpers but CAN'T USE THEM
- Helpers only confuse the agent via prompt pollution
- The learning agent is actually HANDICAPPED, not helped

### After Fix

- Learning agent will have helpers as actual callable tools
- Agent can call `validate_product()` directly
- Helper code executes properly
- True comparison of learning vs vanilla becomes possible

## Files to Modify

### Core Implementation

| File                                  | Change                                              |
| ------------------------------------- | --------------------------------------------------- |
| `src/agent/loop.py`                   | Add `learning_mode` parameter, tool injection logic |
| `src/agent/user_interaction/tools.py` | Export tool definitions                             |
| `src/memory/store.py`                 | Add `helpers_to_tools()` function                   |
| `src/agent/tool_handlers.py`          | Add generic helper handler                          |
| `src/agent/router.py`                 | Route helper tool calls                             |

### Consumer Files (7 total)

| File                                   | Line(s)         | Current Usage                                | Change Needed                                                      |
| -------------------------------------- | --------------- | -------------------------------------------- | ------------------------------------------------------------------ |
| `src/main.py`                          | 62              | `run_agent_with_trajectory(state, question)` | **Yes** - Pass `learning_mode=True` for interactive mode           |
| `src/agent/learning_loop.py`           | 183-186         | Retry with pending helpers                   | **Yes** - Pass `learning_mode=True` for retry runs                 |
| `src/agent/loop_test.py`               | 62, 80, 97, 114 | Unit tests with mocks                        | **Yes** - Add explicit tests for both modes (see below)            |
| `e2e_tests/agent_loop_test.py`         | 261             | Progressive question testing                 | **No** - Tests vanilla agent, keep `learning_mode=False` (default) |
| `e2e_tests/learning_loop_test.py`      | 369             | Transfer learning test                       | **Yes** - Must use `learning_mode=True` to test helpers            |
| `src/evaluation/runner.py`             | 75, 123         | Vanilla & learning evaluation                | **Yes** - Learning runs need `learning_mode=True`                  |
| `src/evaluation/overlap_comparison.py` | 187, 240        | Economic comparison                          | **Yes** - Learning runs need `learning_mode=True`                  |

### Unit Test Reorganization (`src/agent/loop_test.py`)

Current tests (4 total) don't distinguish learning mode. Reorganize into explicit categories:

**Existing tests to keep as vanilla (add explicit `learning_mode=False`):**

- `test_run_agent_simple_response` → `test_vanilla_simple_response`
- `test_run_agent_with_tool_call` → `test_vanilla_with_tool_call`
- `test_run_agent_max_turns_exceeded` → `test_vanilla_max_turns_exceeded`
- `test_run_agent_multiple_tool_calls` → `test_vanilla_multiple_tool_calls`

**New vanilla tests:**

- `test_vanilla_ignores_helpers_when_present` - Verify helpers in `state.improvements` are NOT exposed as tools when `learning_mode=False`

**New learning mode tests (`learning_mode=True`):**

- `test_learning_mode_injects_helper_tools` - Verify helpers become available tools
- `test_learning_mode_no_helpers_graceful` - Verify works when `state.improvements.helpers` is empty
- `test_learning_mode_helper_tool_called` - Verify agent can call a helper tool and get result
- `test_learning_mode_helper_tool_error_handling` - Verify errors from helper execution are handled

### E2E Test Changes

| Test File                         | Changes                                                                     |
| --------------------------------- | --------------------------------------------------------------------------- |
| `e2e_tests/agent_loop_test.py`    | No changes - already tests vanilla behavior (default `learning_mode=False`) |
| `e2e_tests/learning_loop_test.py` | Line 369: Add `learning_mode=True` to test transfer learning                |

### Backward Compatibility

✅ **Safe** - Default value `learning_mode=False` means existing callers work without changes.

⚠️ **Semantic Change** - Callers that _should_ use helpers won't work correctly until explicitly updated.

## Complexity Assessment

**Estimated scope**: Medium-Large refactor

**Key challenges:**

1. Extracting tool schemas from helper code (argument types, descriptions)
2. Making router handle dynamic tool names
3. Ensuring helper execution is sandboxed
4. Backward compatibility with existing tests

## Implementation Order

1. **Unit tests first (TDD):** Reorganize `loop_test.py` - rename existing tests to `test_vanilla_*`, add explicit `learning_mode=False`
2. **Unit tests:** Add failing `test_learning_mode_*` tests
3. Implement `helpers_to_tools()` function
4. Modify `run_agent_with_trajectory()` signature and logic (make new tests pass)
5. Update `src/agent/learning_loop.py` - pass `learning_mode=True`
6. Update `e2e_tests/learning_loop_test.py` - pass `learning_mode=True`
7. Update `src/evaluation/runner.py` - learning runs get `learning_mode=True`
8. Update `src/evaluation/overlap_comparison.py` - learning runs get `learning_mode=True`
9. Update `src/main.py` - interactive mode uses `learning_mode=True`
10. Run full test suite (`uv run pytest`)

## Verification

After implementation:

```bash
# 1. Run a question with helper tools available
uv run python -c "
from src.agent.loop import run_agent_with_trajectory
from src.agent.loop import create_agent
state = create_agent(Config())
# Add a helper to state.improvements
# Run agent
response, _ = run_agent_with_trajectory(state, 'test', learning_mode=True)
# Verify helper tool was available and called
"

# 2. Re-run focused comparison
export $(grep -v '^#' .env | xargs) && uv run python -m src.evaluation.focused_comparison
# Should show REAL learning agent advantage
```

## Relationship to Other Tasks

- **Blocks**: 07c (Evaluation Strategy) - current evaluation is invalid
- **Supersedes**: The "don't persist helpers for successful questions" fix - that was treating symptoms, not root cause
