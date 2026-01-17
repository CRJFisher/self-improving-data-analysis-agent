#!/usr/bin/env python3
"""Python code quality check - runs before Claude stops.

Uses uv to run ruff and pyright without installing them globally.
"""
# /// script
# requires-python = ">=3.11"
# ///

import subprocess
import sys
from pathlib import Path


def find_python_files() -> list[Path]:
    """Find all Python files in the current directory tree."""
    cwd = Path.cwd()
    return list(cwd.rglob("*.py"))


def run_ruff() -> bool:
    """Run ruff check using uvx."""
    print("=== Running ruff check ===")
    result = subprocess.run(
        ["uvx", "ruff", "check", "."],
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0


def run_pyright() -> bool:
    """Run pyright using uvx."""
    print("\n=== Running pyright ===")
    result = subprocess.run(
        ["uvx", "pyright", "."],
        capture_output=True,
        text=True,
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0


def main() -> int:
    """Main entry point."""
    python_files = find_python_files()

    if not python_files:
        # No Python files, nothing to check
        return 0

    # Run all checks, track failures (don't exit early so all issues are shown)
    ruff_ok = run_ruff()
    pyright_ok = run_pyright()

    if not ruff_ok or not pyright_ok:
        print("\nQuality checks failed. Please fix the issues above.", file=sys.stderr)
        # Exit code 2 = blocking error (feeds back to Claude)
        return 2

    print("\nAll Python quality checks passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
