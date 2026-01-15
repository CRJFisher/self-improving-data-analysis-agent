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
    # Get file path from environment variable set by Claude Code hooks
    file_path = os.environ.get("CLAUDE_FILE_PATHS", "")

    if not file_path:
        return 0

    # Only process Python files
    if not file_path.endswith(".py"):
        return 0

    # Run ruff fix on the file
    subprocess.run(
        ["uvx", "ruff", "check", "--fix", file_path],
        capture_output=True,  # Suppress output for auto-fix
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
