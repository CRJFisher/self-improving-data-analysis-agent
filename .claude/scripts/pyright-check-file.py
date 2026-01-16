#!/usr/bin/env python3
"""Run pyright type checking on a specific file after edit.

Uses uvx to run pyright without installing it globally.
"""
# /// script
# requires-python = ">=3.11"
# ///

import os
import subprocess
import sys


def main() -> int:
    """Main entry point."""
    # Get file paths from environment variable set by Claude Code hooks
    file_paths_str = os.environ.get("CLAUDE_FILE_PATHS", "")

    if not file_paths_str:
        return 0

    # Handle multiple file paths (newline-separated)
    file_paths = [p.strip() for p in file_paths_str.split("\n") if p.strip()]
    python_files = [p for p in file_paths if p.endswith(".py")]

    if not python_files:
        return 0

    # Run pyright on all Python files
    result = subprocess.run(
        ["uvx", "pyright", *python_files],
        capture_output=False,
    )

    if result.returncode != 0:
        print("\nBLOCK: pyright found type errors. Please fix them.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
