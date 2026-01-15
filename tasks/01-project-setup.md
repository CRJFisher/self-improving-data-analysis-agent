# Task 01: Project Setup & Foundation

## Objective

Establish project scaffolding with all dependencies, configuration, and basic structure.

## Deliverables

### 1.1 Directory Structure

```
ageemo-data-analysis-agent/
├── src/
│   ├── __init__.py
│   ├── main.py              # Entry point
│   ├── agent/               # Agent framework
│   ├── analysis/            # Data analysis engine
│   ├── execution/           # Code execution
│   ├── errors/              # Error detection
│   ├── memory/              # Persistent improvements
│   └── utils/               # Shared utilities
├── data/
│   └── financial_data.csv   # Sample dataset
├── improvements/            # Stored improvements (runtime)
├── tests/
├── tasks/                   # These task docs
├── pyproject.toml
├── README.md
└── DESIGN.md               # Architecture document
```

### 1.2 Dependencies

**Required:**

- Python 3.12
- `anthropic` - Claude SDK for agent framework
- `pandas` - Data analysis
- `uv` for project management
- `pytest` for testing

**Recommended:**

- `rich` - Terminal output formatting
- `pydantic` - Data validation and settings

### 1.3 Configuration

- `.env` for API keys (ANTHROPIC_API_KEY)
- Settings class for configurable parameters
- Logging setup

## Verification Steps

1. [ ] `uv sync` succeeds
2. [ ] `uv run python -c "from src import main"` imports without error
3. [ ] `uv run pytest` runs (even if no tests yet)
4. [ ] Environment variables load correctly
5. [ ] Sample CSV loads into pandas DataFrame

## Acceptance Criteria

- Clean project structure with proper Python packaging
- All dependencies installable
- Basic logging configured
- README with setup instructions

## Notes

- Keep dependencies minimal - only add what's needed
- Use pyproject.toml (modern Python packaging)
