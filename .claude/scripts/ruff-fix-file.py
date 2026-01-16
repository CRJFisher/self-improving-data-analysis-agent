#!/usr/bin/env python3
"""Run ruff fix on a specific file after edit.

Uses uvx to run ruff without installing it globally.
Reads file path from hook JSON input via stdin.
"""
# /// script
# requires-python = ">=3.11"
# ///

import json
import subprocess
import sys


def main() -> int:
    """Main entry point."""
    # Read hook input from stdin (JSON format)
    try:
        input_data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0  # No valid input, nothing to check

    # Extract file path from tool_input
    file_path = input_data.get("tool_input", {}).get("file_path", "")

    if not file_path or not file_path.endswith(".py"):
        return 0  # Not a Python file, skip

    # Run ruff fix on the file (auto-fix issues)
    subprocess.run(
        ["uvx", "ruff", "check", "--fix", file_path],
        capture_output=True,  # Suppress output for auto-fix
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
