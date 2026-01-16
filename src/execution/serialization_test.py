"""Tests for serialization utilities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.execution.serialization import (
    SerializedData,
    cleanup_temp_files,
    deserialize_result,
    serialize_for_container,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Sample DataFrame for testing."""
    return pd.DataFrame({
        "Product": ["A", "B", "C"],
        "Amount": [100.0, 200.0, 300.0],
        "Count": [1, 2, 3],
    })


class TestSerializeForContainer:
    """Tests for serialize_for_container function."""

    def test_creates_temp_directory(self, sample_df: pd.DataFrame):
        """Creates a temp directory with sandbox_ prefix."""
        result = serialize_for_container(sample_df, "def analyze(df): pass")
        try:
            assert result.temp_dir.exists()
            assert "sandbox_" in result.temp_dir.name
        finally:
            cleanup_temp_files(result)

    def test_creates_parquet_file(self, sample_df: pd.DataFrame):
        """Creates input.parquet with DataFrame contents."""
        result = serialize_for_container(sample_df, "def analyze(df): pass")
        try:
            assert result.df_path.exists()
            assert result.df_path.name == "input.parquet"

            loaded_df = pd.read_parquet(result.df_path)
            pd.testing.assert_frame_equal(loaded_df, sample_df)
        finally:
            cleanup_temp_files(result)

    def test_creates_code_file(self, sample_df: pd.DataFrame):
        """Creates code.py with the provided code."""
        code = "def analyze(df):\n    return df['Amount'].sum()"
        result = serialize_for_container(sample_df, code)
        try:
            assert result.code_path.exists()
            assert result.code_path.name == "code.py"
            assert result.code_path.read_text() == code
        finally:
            cleanup_temp_files(result)

    def test_returns_frozen_dataclass(self, sample_df: pd.DataFrame):
        """Returns a frozen SerializedData dataclass."""
        result = serialize_for_container(sample_df, "def analyze(df): pass")
        try:
            assert isinstance(result, SerializedData)
            with pytest.raises(AttributeError):
                result.temp_dir = Path("/some/other/path")  # type: ignore[misc]
        finally:
            cleanup_temp_files(result)


class TestDeserializeResult:
    """Tests for deserialize_result function."""

    def test_deserialize_primitive_number(self, tmp_path: Path):
        """Deserializes primitive number values."""
        output = {
            "success": True,
            "value": {"type": "number", "value": 42.5},
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert result["value"] == 42.5
        assert result["error"] is None

    def test_deserialize_dataframe(self, tmp_path: Path):
        """Deserializes DataFrame values."""
        output = {
            "success": True,
            "value": {
                "type": "dataframe",
                "value": [{"A": 1, "B": 2}, {"A": 3, "B": 4}],
                "columns": ["A", "B"],
            },
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert isinstance(result["value"], pd.DataFrame)
        expected = pd.DataFrame({"A": [1, 3], "B": [2, 4]})
        pd.testing.assert_frame_equal(result["value"], expected)

    def test_deserialize_series(self, tmp_path: Path):
        """Deserializes Series values."""
        output = {
            "success": True,
            "value": {
                "type": "series",
                "value": {"a": 1, "b": 2},
                "name": "test_series",
            },
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert isinstance(result["value"], pd.Series)
        assert result["value"].name == "test_series"

    def test_deserialize_ndarray(self, tmp_path: Path):
        """Deserializes numpy array values."""
        output = {
            "success": True,
            "value": {"type": "ndarray", "value": [1, 2, 3]},
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert isinstance(result["value"], np.ndarray)
        np.testing.assert_array_equal(result["value"], np.array([1, 2, 3]))

    def test_deserialize_dict(self, tmp_path: Path):
        """Deserializes dict values."""
        output = {
            "success": True,
            "value": {"type": "dict", "value": {"key": "value"}},
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert result["value"] == {"key": "value"}

    def test_deserialize_none(self, tmp_path: Path):
        """Deserializes None values."""
        output = {
            "success": True,
            "value": {"type": "none", "value": None},
            "error": None,
            "printed_output": "",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is True
        assert result["value"] is None

    def test_preserves_error_info(self, tmp_path: Path):
        """Preserves error information."""
        output = {
            "success": False,
            "value": None,
            "error": "KeyError: 'missing_column'",
            "printed_output": "Debug output",
        }
        output_path = tmp_path / "output.json"
        output_path.write_text(json.dumps(output))

        result = deserialize_result(output_path)

        assert result["success"] is False
        assert result["error"] == "KeyError: 'missing_column'"
        assert result["printed_output"] == "Debug output"


class TestCleanupTempFiles:
    """Tests for cleanup_temp_files function."""

    def test_removes_temp_directory(self, sample_df: pd.DataFrame):
        """Removes the temp directory and all contents."""
        result = serialize_for_container(sample_df, "def analyze(df): pass")
        temp_dir = result.temp_dir

        assert temp_dir.exists()
        cleanup_temp_files(result)
        assert not temp_dir.exists()

    def test_handles_missing_directory(self, tmp_path: Path):
        """Handles already-deleted directory gracefully."""
        data = SerializedData(
            temp_dir=tmp_path / "nonexistent",
            df_path=tmp_path / "nonexistent" / "input.parquet",
            code_path=tmp_path / "nonexistent" / "code.py",
        )
        # Should not raise
        cleanup_temp_files(data)
