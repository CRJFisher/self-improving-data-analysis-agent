# Self-Improving Data Analysis Agent

A data analysis chatbot that learns from mistakes and improves across sessions by creating reusable helper functions.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Docker daemon running
- Anthropic API key

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd ageemo-data-analysis-agent

# Install dependencies
uv sync

# Copy environment file and add your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY

# Build the Docker sandbox image
docker build -t ageemo-sandbox:latest docker/sandbox/

# Verify the sandbox image was created
docker images | grep ageemo-sandbox
```

## Environment Variables

Configure via `.env` file:

| Variable             | Required | Default                   | Description                   |
| -------------------- | -------- | ------------------------- | ----------------------------- |
| `ANTHROPIC_API_KEY`  | Yes      | -                         | Anthropic API key             |
| `CLAUDE_MODEL`       | No       | `claude-haiku-4-5`        | Claude model to use           |
| `DATA_PATH`          | No       | `data/financial_data.csv` | Path to CSV data file         |
| `IMPROVEMENTS_PATH`  | No       | `improvements/`           | Directory for learned helpers |
| `LOG_LEVEL`          | No       | `INFO`                    | Logging verbosity             |

## Loading Environment Variables

Commands that require `ANTHROPIC_API_KEY` need to load variables from `.env`:

```bash
set -a && source .env && set +a
```

Run this once per terminal session, or prefix individual commands with it.

## Running the Application

```bash
set -a && source .env && set +a && uv run python -m src.main
```

This starts an interactive REPL where you can ask questions about your data. The agent will:

1. Answer questions by generating and executing Python code in a sandboxed Docker container
2. Learn from mistakes by creating reusable helper functions
3. Persist learned helpers for future sessions

## Testing

### Unit Tests

```bash
# Run all unit tests
uv run pytest

# Verbose output
uv run pytest -v

# Run specific test file
uv run pytest src/agent/loop_test.py
```

### E2E Tests

E2E tests require Docker running and `ANTHROPIC_API_KEY` set.

```bash
# Run all e2e tests
set -a && source .env && set +a && uv run pytest -m e2e

# Run with verbose output
set -a && source .env && set +a && uv run pytest -m e2e -v -s
```

## Evaluation

### Debugging the Learning Agent

Use `e2e_tests/learning_loop_test.py` to debug the learning loop with captured trajectories.

```bash
# Run all learning loop tests
set -a && source .env && set +a && uv run pytest -m e2e e2e_tests/learning_loop_test.py -v

# Run a specific trajectory test
set -a && source .env && set +a && uv run pytest -m e2e \
  "e2e_tests/learning_loop_test.py::TestLearningLoop::test_learning_loop_all_trajectories[error_then_recovery]" -v -s
```

Available trajectories:

- `error_then_recovery` - Agent error followed by recovery (expects helper creation)
- `success_no_error` - Clean execution
- `empty_result` - Query returns no data (expects helper creation)
- `complex_calculation` - Multi-step calculations
- `invalid_product` - Trick question with invalid input (expects helper creation)
- `yoy_growth` - Year-over-year growth calculation
- `with_correction` - User provides correction
- `with_clarification` - User provides clarification
- `follow_on_question` - Follow-up question handling

What it tests:

- Helper creation for error recovery patterns
- Iteration bounds (max 5 iterations)
- Error reduction on retries
- LLM-as-judge evaluation quality

### Comparing Learning vs Vanilla Agents

Use `src/evaluation/focused_comparison.py` to compare the learning agent against the vanilla (non-learning) agent.

```bash
# Preview question categories (dry run - no API key needed)
uv run python -m src.evaluation.focused_comparison --dry-run

# Run full comparison
set -a && source .env && set +a && uv run python -m src.evaluation.focused_comparison
```

Categories tested:

- **Operating margin** - Questions using F7 formula (vanilla often uses wrong formula)
- **Trick questions** - Invalid input detection
- **Very hard questions** - Multi-formula calculation chains

Output: Table showing success rates per category with improvement percentages for learning vs vanilla.

## Architecture

See [docs/design.md](docs/design.md) for detailed architecture documentation.

## Project Structure

```text
src/
├── agent/          # Agent framework and orchestration
├── analysis/       # Data analysis and code generation
├── execution/      # Sandboxed Docker code execution
├── errors/         # Error detection and classification
├── evaluation/     # Agent evaluation framework
├── memory/         # Persistent improvement storage
└── utils/          # Shared utilities
data/               # CSV data files
docker/sandbox/     # Docker sandbox image
improvements/       # Stored improvements (runtime)
e2e_tests/          # End-to-end tests
docs/               # Documentation
tasks/              # Task documentation (used for development)
```

## License

MIT
