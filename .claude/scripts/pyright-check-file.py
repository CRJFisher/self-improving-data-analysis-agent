#!/usr/bin/env python3
"""Run pyright type checking on a specific file after edit.

Uses uvx to run pyright without installing it globally.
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
        raw_input = sys.stdin.read()
        if not raw_input.strip():
            return 0  # No input, nothing to check
        input_data = json.loads(raw_input)
    except json.JSONDecodeError:
        return 0  # No valid input, nothing to check

    # Extract file path from tool_input
    file_path = input_data.get("tool_input", {}).get("file_path", "")
    if not file_path or not file_path.endswith(".py"):
        return 0  # Not a Python file or no path, skip

    # Run pyright on the file
    result = subprocess.run(
        ["uvx", "pyright", file_path],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        # Print pyright output to stderr - this is what Claude sees
        print(result.stdout, file=sys.stderr)
        print("\nPyright found type errors. Please fix them before continuing.", file=sys.stderr)
        # Exit code 2 = blocking error (feeds back to Claude)
        # Exit code 1 = non-blocking error (only shown in verbose mode)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
