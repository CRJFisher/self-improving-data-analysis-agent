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
    # Get file path from environment variable set by Claude Code hooks
    file_path = os.environ.get("CLAUDE_FILE_PATHS", "")

    if not file_path:
        return 0

    # Only process Python files
    if not file_path.endswith(".py"):
        return 0

    # Run pyright on the file
    result = subprocess.run(
        ["uvx", "pyright", file_path],
        capture_output=False,
    )

    if result.returncode != 0:
        print(f"\nBLOCK: pyright found type errors in {file_path}. Please fix them.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
