"""Tests for sandboxed code execution."""

import pandas as pd
import pytest

from src.execution.sandbox import ExecutionResult, execute_sandboxed, validate_code


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample dataframe for testing."""
    return pd.DataFrame({
        "Product": ["Product A", "Product B", "Product A"],
        "Amount": [100.0, 200.0, 150.0],
        "Year": [2020, 2020, 2021],
    })


class TestValidateCode:
    """Tests for AST-based code validation."""

    def test_valid_function_passes(self):
        code = """
def analyze(df):
    return df['Amount'].sum()
"""
        assert validate_code(code) is None

    def test_import_statement_blocked(self):
        code = """
import os
def analyze(df):
    return df['Amount'].sum()
"""
        error = validate_code(code)
        assert error is not None
        assert "import" in error.lower()

    def test_from_import_blocked(self):
        code = """
from pathlib import Path
def analyze(df):
    return df['Amount'].sum()
"""
        error = validate_code(code)
        assert error is not None
        assert "import" in error.lower()

    def test_dunder_attribute_blocked(self):
        code = """
def analyze(df):
    return df.__class__.__bases__
"""
        error = validate_code(code)
        assert error is not None
        assert "__" in error

    def test_builtin_escape_blocked(self):
        code = """
def analyze(df):
    return __builtins__
"""
        error = validate_code(code)
        assert error is not None

    def test_open_call_blocked(self):
        code = """
def analyze(df):
    with open('/etc/passwd') as f:
        return f.read()
"""
        error = validate_code(code)
        assert error is not None
        assert "open" in error.lower()

    def test_eval_call_blocked(self):
        code = """
def analyze(df):
    return eval('1+1')
"""
        error = validate_code(code)
        assert error is not None
        assert "eval" in error.lower()

    def test_exec_call_blocked(self):
        code = """
def analyze(df):
    exec('x = 1')
    return x
"""
        error = validate_code(code)
        assert error is not None
        assert "exec" in error.lower()


class TestExecuteSandboxed:
    """Tests for sandboxed code execution."""

    def test_simple_sum(self, sample_df):
        code = """
def analyze(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0
        assert result.error is None

    def test_filtering(self, sample_df):
        code = """
def analyze(df):
    filtered = df[df['Product'] == 'Product A']
    return filtered['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 250.0

    def test_pandas_available(self, sample_df):
        code = """
def analyze(df):
    return pd.Series([1, 2, 3]).sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 6

    def test_numpy_available(self, sample_df):
        code = """
def analyze(df):
    return np.mean([1, 2, 3, 4, 5])
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 3.0

    def test_syntax_error_returns_error(self, sample_df):
        code = """
def analyze(df)
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert "syntax" in result.error.lower()

    def test_runtime_error_captured(self, sample_df):
        code = """
def analyze(df):
    return df['NonexistentColumn'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert "NonexistentColumn" in result.error or "KeyError" in result.error

    def test_missing_analyze_function(self, sample_df):
        code = """
def wrong_name(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert "analyze" in result.error.lower()

    def test_complex_aggregation(self, sample_df):
        code = """
def analyze(df):
    return df.groupby('Product')['Amount'].sum().to_dict()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == {"Product A": 250.0, "Product B": 200.0}

    def test_print_output_captured(self, sample_df):
        """Print statements should be captured in printed_output."""
        code = """
def analyze(df):
    print("Exploring data...")
    print("Columns:", df.columns.tolist())
    print("Shape:", df.shape)
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0
        assert "Exploring data..." in result.printed_output
        assert "Columns:" in result.printed_output
        assert "Shape:" in result.printed_output

    def test_print_output_with_none_return(self, sample_df):
        """Print output should be captured even when function returns None."""
        code = """
def analyze(df):
    print("Total amount:", df['Amount'].sum())
    # No return statement
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value is None
        assert "Total amount: 450.0" in result.printed_output


class TestSecurityBlocking:
    """Tests to ensure dangerous operations are blocked at runtime."""

    def test_file_operations_blocked(self, sample_df):
        # Even if validation missed it, runtime should block
        code = """
def analyze(df):
    f = open('/etc/passwd', 'r')
    return f.read()
"""
        # Should fail at validation or execution
        validation_error = validate_code(code)
        if validation_error is None:
            result = execute_sandboxed(code, sample_df)
            assert not result.success

    def test_import_at_runtime_blocked(self, sample_df):
        code = """
def analyze(df):
    __import__('os').system('ls')
    return 1
"""
        validation_error = validate_code(code)
        if validation_error is None:
            result = execute_sandboxed(code, sample_df)
            assert not result.success
