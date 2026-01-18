"""Executor script that runs inside the Docker container.

Reads DataFrame from /workspace/input.parquet
Executes user code's analyze(df) function
Writes result to /workspace/output.json
Captures stdout to include in result
"""

import json
import sys
import traceback
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd


def serialize_value(value):
    """Serialize a value to JSON-compatible format with type info."""
    if value is None:
        return {"type": "none", "value": None}
    if isinstance(value, pd.DataFrame):
        return {
            "type": "dataframe",
            "value": value.to_dict(orient="records"),
            "columns": list(value.columns),
        }
    if isinstance(value, pd.Series):
        return {
            "type": "series",
            "value": value.to_dict(),
            "name": value.name,
        }
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "value": value.tolist()}
    if isinstance(value, (np.integer,)):
        return {"type": "number", "value": int(value)}
    if isinstance(value, (np.floating,)):
        return {"type": "number", "value": float(value)}
    if isinstance(value, (int, float, str, bool)):
        return {"type": "primitive", "value": value}
    if isinstance(value, list):
        return {"type": "list", "value": value}
    if isinstance(value, dict):
        return {"type": "dict", "value": value}
    # Fallback: convert to string
    return {"type": "str", "value": str(value)}


def main():
    """Main execution function."""
    result = {
        "success": False,
        "value": None,
        "error": None,
        "printed_output": "",
    }

    stdout_capture = StringIO()
    old_stdout = sys.stdout

    try:
        # Redirect stdout to capture print statements
        sys.stdout = stdout_capture

        # Load DataFrame from parquet
        input_path = Path("/workspace/input.parquet")
        if not input_path.exists():
            result["error"] = "Input file not found: /workspace/input.parquet"
            return

        df = pd.read_parquet(input_path)

        # Read user code
        code_path = Path("/workspace/code.py")
        if not code_path.exists():
            result["error"] = "Code file not found: /workspace/code.py"
            return

        code = code_path.read_text()

        # Execute the code to define the analyze function
        # Use a single namespace dict so that helper functions defined alongside
        # analyze() are visible when analyze() is called. When exec() uses
        # separate globals/locals, functions get defined in locals but their
        # __globals__ points to globals, causing NameError for sibling functions.
        namespace = {
            "pd": pd,
            "np": np,
            "df": df,
            "__builtins__": __builtins__,
        }

        exec(code, namespace)

        # Check that analyze function was defined
        if "analyze" not in namespace:
            result["error"] = "Code must define an 'analyze(df)' function"
            return

        # Call the analyze function
        analyze_fn = namespace["analyze"]
        value = analyze_fn(df)

        # Serialize the result
        result["success"] = True
        result["value"] = serialize_value(value)

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()

    finally:
        # Restore stdout and capture printed output
        sys.stdout = old_stdout
        result["printed_output"] = stdout_capture.getvalue()

        # Write result to output file
        output_path = Path("/workspace/output.json")
        with open(output_path, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
