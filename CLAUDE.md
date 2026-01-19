# Guidelines

- Ask for clarification if there is anything you are unsure about.

## Prompting

- We are creating a general purpose data analysis agent.
- Don't leak domain-specific knowledge into prompts or tool calls. E.g. don't add examples from the financial data set.

## Environment setup

- This project uses `uv` for dependency management and running code. 
- When running scripts, always expose the environment variables in `.env` to the script e.g. `set -a && source .env && set +a && ...`

## Coding style

- Program in a functional style. Don't use OOP. Use frozen dataclasses to hold state.
- Use Test Driven Development (TDD) to write code. The test files should live alongside the code they test and have the `_test.py` suffix.
- Keep functions small and focused on a single responsibility.

## Testing

- Write tests before implementation (TDD).
- Test files live alongside source files with `_test.py` suffix (e.g., `parser.py` → `parser_test.py`).
- Run tests with `uv run pytest`.

## Naming conventions

- File names should be descriptive of the functionality they perform, not the 'class' of processing they perform.
