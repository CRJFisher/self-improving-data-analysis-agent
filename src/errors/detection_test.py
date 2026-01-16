"""Tests for error detection module."""

from src.errors.detection import detect_error, is_empty_result, is_execution_error


class TestIsEmptyResult:
    """Tests for is_empty_result function."""

    def test_empty_dataframe_message(self) -> None:
        """Detect Empty DataFrame message."""
        assert is_empty_result("Empty DataFrame\nColumns: []") is True

    def test_zero_rows_message(self) -> None:
        """Detect 0 rows message."""
        assert is_empty_result("DataFrame with 0 rows") is True

    def test_number_of_records_zero(self) -> None:
        """Detect Number of records: 0 pattern."""
        assert is_empty_result("Number of records: 0") is True

    def test_empty_dict(self) -> None:
        """Detect empty dict result."""
        assert is_empty_result("{}") is True

    def test_empty_list(self) -> None:
        """Detect empty list result."""
        assert is_empty_result("[]") is True

    def test_no_matching_data(self) -> None:
        """Detect no matching message."""
        assert is_empty_result("no matching records found") is True

    def test_valid_result_not_empty(self) -> None:
        """Valid numeric result is not empty."""
        assert is_empty_result("1,344,323.16") is False

    def test_dataframe_with_rows_not_empty(self) -> None:
        """DataFrame with rows is not empty."""
        assert is_empty_result("DataFrame with 10 rows and 5 columns") is False

    def test_dict_with_data_not_empty(self) -> None:
        """Dict with data is not empty."""
        assert is_empty_result("{'Total': 1234.56}") is False


class TestIsExecutionError:
    """Tests for is_execution_error function."""

    def test_name_error(self) -> None:
        """Detect NameError."""
        assert is_execution_error("Error: NameError: name 'foo' is not defined") is True

    def test_key_error(self) -> None:
        """Detect KeyError."""
        assert is_execution_error("KeyError: 'NonexistentColumn'") is True

    def test_type_error(self) -> None:
        """Detect TypeError."""
        assert is_execution_error("TypeError: unsupported operand type") is True

    def test_value_error(self) -> None:
        """Detect ValueError."""
        assert is_execution_error("ValueError: invalid literal") is True

    def test_error_prefix(self) -> None:
        """Detect generic Error: prefix."""
        assert is_execution_error("Error: Something went wrong") is True

    def test_valid_result_not_error(self) -> None:
        """Valid result is not an error."""
        assert is_execution_error("Result: 1,344,323.16") is False

    def test_error_in_column_name_not_error(self) -> None:
        """Word 'error' in data context is not an error."""
        # This is a tricky case - "Error" as a word in output shouldn't trigger
        # But our simple heuristic might catch it. For now, we accept this limitation.
        assert is_execution_error("The 'Error Rate' column shows 5%") is False


class TestDetectError:
    """Tests for detect_error function."""

    def test_empty_result_detected(self) -> None:
        """Empty result returns DetectedError with empty_result type."""
        result = detect_error(
            tool_result_content="Empty DataFrame\n0 rows",
            code="df.filter(...)",
        )
        assert result is not None
        assert result.error_type == "empty_result"
        assert result.code_executed == "df.filter(...)"

    def test_execution_error_detected(self) -> None:
        """Execution error returns DetectedError with execution_error type."""
        result = detect_error(
            tool_result_content="Error: NameError: name 'foo' is not defined",
            code="foo()",
        )
        assert result is not None
        assert result.error_type == "execution_error"

    def test_success_returns_none(self) -> None:
        """Successful result returns None (no error)."""
        result = detect_error(
            tool_result_content="Result: 1,344,323.16",
            code="df['Amount'].sum()",
        )
        assert result is None

    def test_preserves_result_content(self) -> None:
        """DetectedError preserves the original result content."""
        content = "Number of records: 0\nFiltered data is empty"
        result = detect_error(tool_result_content=content, code="df[...]")
        assert result is not None
        assert result.result_content == content
