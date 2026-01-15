#!/usr/bin/env python3
"""Run pytest tests - runs before Claude stops.

Uses uv to run pytest without installing it globally.
"""
# /// script
# requires-python = ">=3.11"
# ///

import subprocess
import sys
from pathlib import Path


def find_test_files() -> list[Path]:
    """Find all test files in the current directory tree."""
    cwd = Path.cwd()
    return list(cwd.rglob("test_*.py")) + list(cwd.rglob("*_test.py"))


def run_pytest() -> bool:
    """Run pytest using uvx."""
    print("=== Running pytest ===")
    result = subprocess.run(
        ["uvx", "pytest", "-v"],
        capture_output=False,
    )
    return result.returncode == 0


def main() -> int:
    """Main entry point."""
    test_files = find_test_files()

    if not test_files:
        print("No test files found, skipping pytest.")
        return 0

    if not run_pytest():
        print("\nBLOCK: pytest found test failures. Please fix them before stopping.")
        return 1

    print("\nAll tests passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
