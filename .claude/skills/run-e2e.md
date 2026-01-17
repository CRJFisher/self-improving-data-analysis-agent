---
description: Run e2e tests with optional filter. Usage: /run-e2e [filter]
---

Run e2e tests for this project. The tests require environment variables from `.env` to be loaded.

## Instructions

Run this command, replacing `$ARGS` with the skill arguments (if any):

**If arguments provided** (use as -k filter):
```bash
export $(grep -v '^#' .env | xargs) 2>/dev/null; uv run pytest e2e_tests/ -m e2e -v -s -k "$ARGS" 2>&1
```

**If no arguments** (run all e2e tests):
```bash
export $(grep -v '^#' .env | xargs) 2>/dev/null; uv run pytest e2e_tests/ -m e2e -v -s 2>&1
```

After running, summarize the results: tests passed/failed and any error details.
