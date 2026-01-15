# Self-Improving Data Analysis Agent

A self-improving data analysis chatbot that learns from mistakes and demonstrates cross-session learning.

## Features

- **Natural Language Analysis**: Ask questions about tabular data in plain English
- **Error Detection**: Automatically detects when analysis produces incorrect results
- **Persistent Learning**: Creates and stores improvements that survive across sessions
- **Cross-Session Learning**: Session N+1 is measurably better than Session N

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Anthropic API key

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd ageemo-data-analysis-agent

# Install dependencies with uv
uv sync

# Copy environment file and add your API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### Running the Agent

**Web UI (Streamlit):**

```bash
uv run streamlit run streamlit_app.py
```

**CLI:**

```bash
uv run python -m src.main
```

### Running Tests

```bash
uv run pytest
```

## Project Structure

```text
ageemo-data-analysis-agent/
├── src/
│   ├── agent/          # Agent framework and orchestration
│   ├── analysis/       # Data analysis and code generation
│   ├── execution/      # Sandboxed code execution
│   ├── errors/         # Error detection and classification
│   ├── memory/         # Persistent improvement storage
│   └── utils/          # Shared utilities
├── data/               # CSV data files
├── improvements/       # Stored improvements (runtime)
├── tests/              # Test suite
└── tasks/              # Task documentation
```

## Demo Scenario

1. **Session 1**: Agent makes a mistake (e.g., wrong date filtering)
2. **Learning**: Agent detects error, analyzes it, creates improvement
3. **Session 2**: Fresh start with similar question
4. **Improved**: Agent uses learned improvement, avoids repeat error

## Architecture

See [DESIGN.md](DESIGN.md) for detailed architecture documentation.

## License

MIT
