"""Tests for helper executor module."""


from src.memory.helper_executor import (
    build_helper_execution_code,
    format_helper_result,
)
from src.memory.store import Helper
from src.execution.sandbox import ExecutionResult


def make_helper(
    name: str = "test_helper",
    code: str = "def test_helper(df):\n    return df",
    description: str = "Test helper",
    category: str = "discovery",
) -> Helper:
    """Create a test helper."""
    return Helper(
        name=name,
        category=category,  # type: ignore[arg-type]
        code=code,
        description=description,
        triggered_by="test",
    )


# =============================================================================
# build_helper_execution_code tests
# =============================================================================


class TestBuildHelperExecutionCode:
    def test_simple_helper_no_args(self) -> None:
        """Should wrap helper with analyze(df) that calls with no extra args."""
        helper = make_helper(
            name="get_products",
            code='def get_products(df):\n    return df["Product"].unique()',
        )
        code = build_helper_execution_code(helper, {})

        # Should contain the original helper code
        assert "def get_products(df):" in code
        assert 'return df["Product"].unique()' in code

        # Should contain analyze wrapper that calls the helper
        assert "def analyze(df):" in code
        assert "return get_products(df)" in code

    def test_helper_with_string_arg(self) -> None:
        """Should pass string argument correctly."""
        helper = make_helper(
            name="filter_by",
            code="def filter_by(df, product):\n    return df[df['Product'] == product]",
        )
        code = build_helper_execution_code(helper, {"product": "Widget A"})

        assert "def analyze(df):" in code
        # String should be quoted (repr uses single quotes)
        assert "product='Widget A'" in code

    def test_helper_with_numeric_arg(self) -> None:
        """Should pass numeric arguments without quotes."""
        helper = make_helper(
            name="filter_by_year",
            code="def filter_by_year(df, year):\n    return df[df['Year'] == year]",
        )
        code = build_helper_execution_code(helper, {"year": 2023})

        assert "return filter_by_year(df, year=2023)" in code

    def test_helper_with_float_arg(self) -> None:
        """Should handle float arguments."""
        helper = make_helper(
            name="filter_threshold",
            code="def filter_threshold(df, threshold):\n    return df",
        )
        code = build_helper_execution_code(helper, {"threshold": 0.5})

        assert "return filter_threshold(df, threshold=0.5)" in code

    def test_helper_with_bool_arg(self) -> None:
        """Should handle boolean arguments."""
        helper = make_helper(
            name="filter_active",
            code="def filter_active(df, include_inactive):\n    return df",
        )
        code = build_helper_execution_code(helper, {"include_inactive": True})

        assert "return filter_active(df, include_inactive=True)" in code

    def test_helper_with_multiple_args(self) -> None:
        """Should handle multiple arguments."""
        helper = make_helper(
            name="complex_filter",
            code="def complex_filter(df, product, year, threshold):\n    return df",
        )
        code = build_helper_execution_code(
            helper, {"product": "A", "year": 2023, "threshold": 0.1}
        )

        assert "def analyze(df):" in code
        # All args should be present (repr uses single quotes for strings)
        assert "product='A'" in code
        assert "year=2023" in code
        assert "threshold=0.1" in code

    def test_escapes_string_with_quotes(self) -> None:
        """Should escape strings containing quotes."""
        helper = make_helper(
            name="filter_by",
            code="def filter_by(df, name):\n    return df",
        )
        code = build_helper_execution_code(helper, {"name": 'O\'Brien'})

        # Should use repr to safely escape
        assert "O\\'Brien" in code or "O'Brien" in code

    def test_escapes_string_with_newlines(self) -> None:
        """Should escape strings containing newlines."""
        helper = make_helper(
            name="filter_by",
            code="def filter_by(df, desc):\n    return df",
        )
        code = build_helper_execution_code(helper, {"desc": "line1\nline2"})

        # Should use repr to escape
        assert "\\n" in code

    def test_none_argument(self) -> None:
        """Should handle None arguments."""
        helper = make_helper(
            name="filter_optional",
            code="def filter_optional(df, value):\n    return df",
        )
        code = build_helper_execution_code(helper, {"value": None})

        assert "value=None" in code


# =============================================================================
# format_helper_result tests
# =============================================================================


class TestFormatHelperResult:
    def test_successful_result(self) -> None:
        """Should format successful result."""
        result = ExecutionResult(
            success=True,
            value="test value",
            error=None,
            printed_output="",
        )
        formatted = format_helper_result(result)

        assert "Result:" in formatted
        assert "test value" in formatted

    def test_successful_result_with_print_output(self) -> None:
        """Should include print output if present."""
        result = ExecutionResult(
            success=True,
            value=42,
            error=None,
            printed_output="Debug: processing...",
        )
        formatted = format_helper_result(result)

        assert "Debug: processing..." in formatted
        assert "42" in formatted

    def test_error_result(self) -> None:
        """Should format error result."""
        result = ExecutionResult(
            success=False,
            value=None,
            error="NameError: name 'x' is not defined",
            printed_output="",
        )
        formatted = format_helper_result(result)

        assert "Error:" in formatted
        assert "NameError" in formatted

    def test_error_with_print_output(self) -> None:
        """Should include print output even on error."""
        result = ExecutionResult(
            success=False,
            value=None,
            error="ValueError: invalid input",
            printed_output="Processing step 1...",
        )
        formatted = format_helper_result(result)

        assert "Processing step 1..." in formatted
        assert "ValueError" in formatted

    def test_none_value(self) -> None:
        """Should handle None value."""
        result = ExecutionResult(
            success=True,
            value=None,
            error=None,
            printed_output="",
        )
        formatted = format_helper_result(result)

        assert "None" in formatted or "No result" in formatted

    def test_float_formatting(self) -> None:
        """Should format floats nicely."""
        result = ExecutionResult(
            success=True,
            value=1234567.89,
            error=None,
            printed_output="",
        )
        formatted = format_helper_result(result)

        # Should have comma formatting for large numbers
        assert "1,234,567.89" in formatted

    def test_list_value(self) -> None:
        """Should handle list values."""
        result = ExecutionResult(
            success=True,
            value=["Product A", "Product B", "Product C"],
            error=None,
            printed_output="",
        )
        formatted = format_helper_result(result)

        assert "Product A" in formatted
        assert "Product B" in formatted
