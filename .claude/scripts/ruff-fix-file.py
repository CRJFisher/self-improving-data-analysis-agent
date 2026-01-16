#!/usr/bin/env python3
"""Run ruff fix on a specific file after edit.

Uses uv to run ruff without installing it globally.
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

    # Run ruff fix on all Python files
    subprocess.run(
        ["uvx", "ruff", "check", "--fix", *python_files],
        capture_output=True,  # Suppress output for auto-fix
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
