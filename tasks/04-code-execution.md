# Task 04: Code Execution System

## Objective
Implement safe execution of LLM-generated Python code for data analysis.

## Design Decision: Approach Options

### Option A: Controlled exec() (Recommended for MVP)
```python
def execute_code(code: str, df: pd.DataFrame) -> ExecutionResult:
    """Execute generated code in controlled namespace"""
    namespace = {
        'df': df,
        'pd': pd,
        'np': np,
        # Whitelist safe operations only
    }

    try:
        exec(code, {"__builtins__": safe_builtins}, namespace)
        return ExecutionResult(
            success=True,
            result=namespace.get('result'),
            error=None
        )
    except Exception as e:
        return ExecutionResult(
            success=False,
            result=None,
            error=str(e)
        )
```

**Pros:** Simple, fast, direct access to DataFrame
**Cons:** Security requires careful namespace control
**Mitigations:**
- Restricted builtins (no `open`, `import`, `eval`)
- Timeout wrapper
- Code validation before execution

### Option B: Subprocess Isolation
```python
def execute_in_subprocess(code: str, data_path: str) -> str:
    """Execute in isolated subprocess"""
    # Serialize data, run in subprocess, deserialize result
```

**Pros:** Strong isolation
**Cons:** Serialization overhead, complexity

### Option C: Claude's Code Execution Tool
Use Claude's built-in code execution if available.

**Pros:** Managed sandbox
**Cons:** API dependency, less control

## Recommended Approach

**Use Option A (controlled exec)** for this project because:
1. Data analysis is read-only on a specific DataFrame
2. Code is LLM-generated with clear patterns
3. Simpler to debug and log
4. Faster iteration during development

## Deliverables

### 4.1 Safe Namespace
```python
SAFE_BUILTINS = {
    'len': len,
    'range': range,
    'sum': sum,
    'min': min,
    'max': max,
    'abs': abs,
    'round': round,
    'sorted': sorted,
    'list': list,
    'dict': dict,
    'str': str,
    'int': int,
    'float': float,
    'bool': bool,
    'True': True,
    'False': False,
    'None': None,
}
```

### 4.2 Code Validator
Pre-execution checks:
- No import statements (except whitelisted)
- No file operations
- No network calls
- No exec/eval within code

### 4.3 Timeout Handler
```python
@timeout(30)  # 30 second max
def execute_with_timeout(code: str, namespace: dict):
    exec(code, namespace)
```

### 4.4 Execution Result Model

```python
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ExecutionResult:
    success: bool
    result: Any
    error: str | None
    execution_time: float
    code_executed: str
```

## Verification Steps
1. [ ] Simple pandas query executes successfully
2. [ ] Dangerous code (file ops) is blocked
3. [ ] Timeout triggers for infinite loops
4. [ ] Errors are captured and returned cleanly
5. [ ] Result is extractable from namespace

## Security Checklist
- [ ] No file system access
- [ ] No network access
- [ ] No shell execution
- [ ] No dynamic imports
- [ ] Timeout enforced
- [ ] Memory limits (if possible)

## Acceptance Criteria
- Safe execution of pandas analysis code
- Clear error messages on failure
- Blocked execution of dangerous patterns
- Documented security tradeoffs in design doc
