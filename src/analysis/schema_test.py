"""Tests for schema extraction and formatting."""

import pandas as pd

from src.analysis.schema import extract_schema, format_schema_for_prompt


def test_extract_schema_basic():
    """Should extract column names and dtypes."""
    df = pd.DataFrame({"name": ["Alice", "Bob"], "age": [30, 25]})
    schema = extract_schema(df)

    assert schema["row_count"] == 2
    assert "name" in schema["columns"]
    assert "age" in schema["columns"]


def test_extract_schema_lists_low_cardinality_values():
    """Should list unique values for columns with <= max_unique values."""
    df = pd.DataFrame({"status": ["active", "inactive", "active"]})
    schema = extract_schema(df, max_unique_to_list=10)

    assert schema["columns"]["status"]["unique_values"] == ["active", "inactive"]


def test_extract_schema_hides_high_cardinality_values():
    """Should only show count for columns with > max_unique values."""
    df = pd.DataFrame({"id": list(range(100))})
    schema = extract_schema(df, max_unique_to_list=20)

    assert "unique_values" not in schema["columns"]["id"]
    assert schema["columns"]["id"]["unique_count"] == 100


def test_extract_schema_handles_nan():
    """Should exclude NaN from unique values."""
    df = pd.DataFrame({"value": ["a", "b", None, "a"]})
    schema = extract_schema(df)

    assert schema["columns"]["value"]["unique_values"] == ["a", "b"]


def test_format_schema_for_prompt_basic():
    """Should produce readable prompt section."""
    schema = {
        "row_count": 100,
        "columns": {
            "name": {"dtype": "object", "unique_values": ["Alice", "Bob"]},
            "count": {"dtype": "int64", "unique_count": 50},
        },
    }
    result = format_schema_for_prompt(schema)

    assert "Total rows: 100" in result
    assert "**name**" in result
    assert "'Alice', 'Bob'" in result
    assert "**count**" in result
    assert "50 unique values" in result
