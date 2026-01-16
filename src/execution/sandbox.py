"""Sandboxed code execution using RestrictedPython and AST validation."""

import ast
import signal
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from RestrictedPython import compile_restricted, safe_globals
from RestrictedPython.Eval import default_guarded_getitem
from RestrictedPython.Guards import (
    guarded_iter_unpack_sequence,
    safe_builtins,
    safer_getattr,
)
from RestrictedPython.PrintCollector import PrintCollector

# Dangerous function names that should be blocked
BLOCKED_CALLS = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "input",
    "breakpoint",
})

# Dangerous attribute patterns (dunder attributes that enable escapes)
BLOCKED_ATTR_PATTERNS = frozenset({
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__globals__",
    "__code__",
    "__builtins__",
    "__import__",
    "__loader__",
    "__spec__",
})

DEFAULT_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ExecutionResult:
    """Result of sandboxed code execution."""

    success: bool
    value: Any
    error: str | None
    code_executed: str = ""
    printed_output: str = ""  # Captured print statements


class CodeValidationError(Exception):
    """Raised when code fails AST validation."""

    pass


class _DangerousPatternVisitor(ast.NodeVisitor):
    """AST visitor that detects dangerous patterns."""

    def __init__(self):
        self.errors: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        self.errors.append(f"Import statements are not allowed: {ast.dump(node)}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.errors.append(
            f"Import statements are not allowed: from {node.module} import ..."
        )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BLOCKED_ATTR_PATTERNS:
            self.errors.append(f"Access to '{node.attr}' is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BLOCKED_ATTR_PATTERNS:
            self.errors.append(f"Access to '{node.id}' is not allowed")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check for direct calls to blocked functions
        if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            self.errors.append(f"Call to '{node.func.id}' is not allowed")
        self.generic_visit(node)


def validate_code(code: str) -> str | None:
    """
    Validate code using AST analysis.

    Returns None if valid, or an error message if invalid.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Syntax error: {e}"

    visitor = _DangerousPatternVisitor()
    visitor.visit(tree)

    if visitor.errors:
        return "; ".join(visitor.errors)

    return None


def _safe_getattr(obj: Any, name: str) -> Any:
    """Guard for attribute access that blocks dangerous attributes."""
    if name.startswith("_"):
        raise AttributeError(f"Access to '{name}' is not allowed")
    return getattr(obj, name)


def _timeout_handler(signum: int, frame: Any) -> None:
    """Signal handler for execution timeout."""
    raise TimeoutError("Code execution timed out")


def execute_sandboxed(
    code: str,
    df: pd.DataFrame,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> ExecutionResult:
    """
    Execute code in a sandboxed environment.

    The code must define an `analyze(df)` function that takes a DataFrame
    and returns the result.

    Args:
        code: Python code defining an analyze(df) function
        df: The DataFrame to pass to the analyze function
        timeout_seconds: Maximum execution time

    Returns:
        ExecutionResult with success status, value or error
    """
    # First validate with AST
    validation_error = validate_code(code)
    if validation_error:
        return ExecutionResult(
            success=False,
            value=None,
            error=f"Code validation failed: {validation_error}",
            code_executed=code,
        )

    # Compile with RestrictedPython
    try:
        byte_code = compile_restricted(
            code,
            filename="<user_code>",
            mode="exec",
        )
    except SyntaxError as e:
        return ExecutionResult(
            success=False,
            value=None,
            error=f"Syntax error: {e}",
            code_executed=code,
        )

    # Build restricted execution namespace
    restricted_builtins = dict(safe_builtins)
    # Remove any remaining dangerous builtins
    for blocked in BLOCKED_CALLS:
        restricted_builtins.pop(blocked, None)

    # Create a shared PrintCollector that persists across function calls
    shared_print_collector = PrintCollector(_getattr_=safer_getattr)

    def make_print_collector(_getattr_: Any = None) -> PrintCollector:
        """Factory that returns the shared collector."""
        return shared_print_collector

    exec_globals: dict[str, Any] = {
        "__builtins__": restricted_builtins,
        "__name__": "__user_code__",
        # Libraries
        "pd": pd,
        "np": np,
        "df": df,
        # RestrictedPython guards
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        "_getattr_": safer_getattr,
        "_getitem_": default_guarded_getitem,
        "_getiter_": iter,
        "_write_": lambda x: x,  # Allow writes to containers
        "_unpack_sequence_": guarded_iter_unpack_sequence,
        # RestrictedPython transforms print() to use _print_
        "_print_": make_print_collector,
    }

    exec_locals: dict[str, Any] = {}

    # Set up timeout (Unix only - on Windows this is a no-op)
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
    except (ValueError, AttributeError):
        # signal.SIGALRM not available (Windows)
        pass

    try:
        # Execute the code to define the function
        exec(byte_code, exec_globals, exec_locals)

        # Check that analyze function was defined
        if "analyze" not in exec_locals:
            return ExecutionResult(
                success=False,
                value=None,
                error="Code must define an 'analyze(df)' function",
                code_executed=code,
            )

        analyze_fn = exec_locals["analyze"]

        # Call the analyze function with the dataframe
        result = analyze_fn(df)

        # Get printed output from the shared collector
        printed_output = shared_print_collector()

        return ExecutionResult(
            success=True,
            value=result,
            error=None,
            code_executed=code,
            printed_output=printed_output,
        )

    except TimeoutError:
        printed_output = shared_print_collector()
        return ExecutionResult(
            success=False,
            value=None,
            error="Code execution timed out",
            code_executed=code,
            printed_output=printed_output,
        )
    except Exception as e:
        printed_output = shared_print_collector()
        return ExecutionResult(
            success=False,
            value=None,
            error=f"{type(e).__name__}: {e}",
            code_executed=code,
            printed_output=printed_output,
        )
    finally:
        # Reset alarm and handler
        try:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        except (ValueError, AttributeError):
            pass
