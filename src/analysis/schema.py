"""Schema extraction and formatting for DataFrame prompt injection."""

from typing import Any

import pandas as pd


def extract_schema(df: pd.DataFrame, max_unique_to_list: int = 20) -> dict[str, Any]:
    """Extract schema information from DataFrame for prompt injection.

    Returns a dict with:
    - columns: column names, dtypes, unique values (if low cardinality)
    - row_count: total rows
    """
    schema = {
        "columns": {},
        "row_count": len(df),
    }

    for col in df.columns:
        col_info: dict[str, Any] = {"dtype": str(df[col].dtype)}
        unique_count = df[col].nunique()

        # For columns with reasonable cardinality, list all values
        if unique_count <= max_unique_to_list:
            col_info["unique_values"] = sorted(
                [v for v in df[col].unique().tolist() if pd.notna(v)],
                key=lambda x: str(x),
            )
        else:
            col_info["unique_count"] = unique_count

        schema["columns"][col] = col_info

    return schema


def format_schema_for_prompt(schema: dict[str, Any]) -> str:
    """Format schema dict into a readable prompt section."""
    lines = [
        "## Dataset Schema",
        f"Total rows: {schema['row_count']:,}",
        "",
        "### Columns",
    ]

    for col, info in schema["columns"].items():
        if "unique_values" in info:
            values_str = ", ".join(repr(v) for v in info["unique_values"])
            lines.append(f"- **{col}** ({info['dtype']}): {values_str}")
        else:
            lines.append(
                f"- **{col}** ({info['dtype']}): {info['unique_count']} unique values"
            )

    return "\n".join(lines)
