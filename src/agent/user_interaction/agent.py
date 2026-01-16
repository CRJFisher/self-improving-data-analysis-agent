"""User-Interaction Agent configuration.

The User-Interaction Agent is the main agent that answers user queries about
the data. It has access to the execute_code tool and any learned helper
functions.
"""

from pathlib import Path

import pandas as pd

from src.analysis.schema import extract_schema, format_schema_for_prompt
from src.memory.store import (
    Improvements,
    format_helpers_for_prompt,
    format_knowledge_for_prompt,
    load_knowledge,
)

SYSTEM_PROMPT_TEMPLATE = """You are a data analysis assistant. You have access to a pandas DataFrame called `df`.

Generate and run code to answer the question.

Be precise with calculations. If data doesn't exist, say so clearly.

## Handling Ambiguity

If a question requires information not in the data, ASK for clarification rather than guessing. Examples of when to ask:

- Category groupings: When asked about a group not defined in the data
- Thresholds: When asked to identify items meeting undefined criteria
- External targets: When asked to compare against values not in the dataset
- Time periods: When asked about a period defined by external events

DO NOT guess or make assumptions. Ask the user to clarify.

{schema_section}
{knowledge_section}
{helpers_section}"""


def build_user_interaction_prompt(
    df: pd.DataFrame,
    improvements: Improvements,
    improvements_path: Path,
) -> str:
    """Build the system prompt for the User-Interaction Agent.

    Args:
        df: The DataFrame being analyzed
        improvements: The learned improvements containing helper functions
        improvements_path: Path to improvements directory (for loading knowledge)

    Returns:
        Complete system prompt with schema info, knowledge, and available helpers
    """
    schema = extract_schema(df)
    schema_section = format_schema_for_prompt(schema)
    helpers_section = format_helpers_for_prompt(improvements)

    # Load and format knowledge entries
    knowledge_entries = load_knowledge(improvements_path)
    knowledge_section = format_knowledge_for_prompt(knowledge_entries)

    return SYSTEM_PROMPT_TEMPLATE.format(
        schema_section=schema_section,
        knowledge_section=knowledge_section,
        helpers_section=helpers_section,
    )
