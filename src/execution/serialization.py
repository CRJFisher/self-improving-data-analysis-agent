"""Serialization utilities for Docker sandbox data transfer."""

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SerializedData:
    """Paths to serialized data files for container execution."""

    temp_dir: Path
    df_path: Path
    code_path: Path


def serialize_for_container(df: pd.DataFrame, code: str) -> SerializedData:
    """Serialize DataFrame and code for container execution.

    Creates a temporary directory with:
    - input.parquet: The DataFrame
    - code.py: The user code

    Args:
        df: DataFrame to pass to the container
        code: Python code defining an analyze(df) function

    Returns:
        SerializedData with paths to the temp directory and files
    """
    temp_dir = Path(tempfile.mkdtemp(prefix="sandbox_"))

    df_path = temp_dir / "input.parquet"
    df.to_parquet(df_path, index=False)

    code_path = temp_dir / "code.py"
    code_path.write_text(code)

    return SerializedData(temp_dir=temp_dir, df_path=df_path, code_path=code_path)


def deserialize_result(output_path: Path) -> dict[str, Any]:
    """Deserialize result from container output.

    Reads the output.json file and reconstructs pandas objects.

    Args:
        output_path: Path to output.json file

    Returns:
        Dict with: success, value, error, printed_output
    """
    with open(output_path, "r") as f:
        data = json.load(f)

    # Reconstruct pandas/numpy objects from serialized form
    if data.get("value") and isinstance(data["value"], dict):
        value_data = data["value"]
        value_type = value_data.get("type")
        raw_value = value_data.get("value")

        if value_type == "dataframe":
            columns = value_data.get("columns", [])
            reconstructed = pd.DataFrame(raw_value)
            if columns:
                reconstructed = reconstructed[columns]
            data["value"] = reconstructed
        elif value_type == "series":
            name = value_data.get("name")
            data["value"] = pd.Series(raw_value, name=name)
        elif value_type == "ndarray":
            data["value"] = np.array(raw_value)
        elif value_type == "none":
            data["value"] = None
        elif value_type in ("primitive", "number", "list", "dict", "str"):
            data["value"] = raw_value

    return data


def cleanup_temp_files(data: SerializedData) -> None:
    """Clean up temporary files created for container execution.

    Args:
        data: SerializedData with temp_dir to remove
    """
    if data.temp_dir.exists():
        shutil.rmtree(data.temp_dir)
