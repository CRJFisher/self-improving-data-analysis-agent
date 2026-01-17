"""Tests for display components."""

import pandas as pd
from io import StringIO
from rich.console import Console

from src.display.components import (
    display_code,
    display_result,
    _format_dataframe,
    _format_series,
    _format_dict,
    _format_list,
)


def render_to_string(renderable) -> str:
    """Render a Rich renderable to a string for testing."""
    output = StringIO()
    console = Console(file=output, force_terminal=True, width=100)
    console.print(renderable)
    return output.getvalue()


class TestDisplayCode:
    def test_short_code_displays_fully(self) -> None:
        code = "def foo():\n    return 42"
        result = render_to_string(display_code(code))

        # Check for parts of the code (may be split by ANSI codes)
        assert "def" in result
        assert "foo" in result
        assert "return" in result
        assert "42" in result

    def test_long_code_is_truncated(self) -> None:
        lines = [f"line_{i} = {i}" for i in range(50)]
        code = "\n".join(lines)
        result = render_to_string(display_code(code))

        # Should have truncation notice
        assert "more lines" in result

    def test_custom_title(self) -> None:
        code = "x = 1"
        result = render_to_string(display_code(code, title="My Code"))

        assert "My Code" in result


class TestDisplayResult:
    def test_none_value(self) -> None:
        result = render_to_string(display_result(None))
        assert "None" in result

    def test_float_large_value(self) -> None:
        result = render_to_string(display_result(1234567.89))
        assert "1,234,567.89" in result

    def test_float_small_value(self) -> None:
        result = render_to_string(display_result(0.00123456))
        assert "0.001235" in result

    def test_integer_value(self) -> None:
        result = render_to_string(display_result(42))
        assert "42" in result

    def test_string_value(self) -> None:
        result = render_to_string(display_result("hello"))
        assert "hello" in result


class TestFormatDataframe:
    def test_small_dataframe(self) -> None:
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = render_to_string(_format_dataframe(df, max_rows=15))

        assert "a" in result
        assert "b" in result
        assert "1" in result
        assert "2" in result

    def test_large_dataframe_truncated(self) -> None:
        df = pd.DataFrame({"a": range(100)})
        result = render_to_string(_format_dataframe(df, max_rows=5))

        assert "..." in result


class TestFormatSeries:
    def test_small_series(self) -> None:
        series = pd.Series([1, 2, 3], name="values")
        result = render_to_string(_format_series(series, max_rows=15))

        assert "values" in result
        assert "1" in result

    def test_large_series_truncated(self) -> None:
        series = pd.Series(range(100))
        result = render_to_string(_format_series(series, max_rows=5))

        assert "..." in result


class TestFormatDict:
    def test_empty_dict(self) -> None:
        result = render_to_string(_format_dict({}))
        assert "{}" in result

    def test_simple_dict(self) -> None:
        result = render_to_string(_format_dict({"key": "value"}))
        assert "key" in result
        assert "value" in result

    def test_long_value_truncated(self) -> None:
        long_value = "x" * 200
        result = render_to_string(_format_dict({"key": long_value}))
        # Rich may truncate with unicode ellipsis or three dots
        assert "..." in result or "…" in result


class TestFormatList:
    def test_empty_list(self) -> None:
        result = render_to_string(_format_list([], max_items=10))
        assert "[]" in result

    def test_simple_list(self) -> None:
        result = render_to_string(_format_list([1, 2, 3], max_items=10))
        assert "1" in result
        assert "2" in result
        assert "3" in result

    def test_large_list_truncated(self) -> None:
        result = render_to_string(_format_list(list(range(100)), max_items=5))
        assert "more items" in result
