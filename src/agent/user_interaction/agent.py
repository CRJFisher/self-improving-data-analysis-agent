"""User-Interaction Agent configuration.

The User-Interaction Agent is the main agent that answers user queries about
the data. It has access to the execute_code tool and any learned helper
functions.
"""

import pandas as pd

from src.analysis.schema import extract_schema, format_schema_for_prompt
from src.memory.store import Improvements, format_helpers_for_prompt

SYSTEM_PROMPT_TEMPLATE = """You are a data analysis assistant. You have access to a pandas DataFrame called `df`.

Generate and run code to answer the question.

Be precise with calculations. If data doesn't exist, say so clearly.

{schema_section}
{helpers_section}"""


def build_user_interaction_prompt(
    df: pd.DataFrame, improvements: Improvements
) -> str:
    """Build the system prompt for the User-Interaction Agent.

    Args:
        df: The DataFrame being analyzed
        improvements: The learned improvements containing helper functions

    Returns:
        Complete system prompt with schema info and available helpers
    """
    schema = extract_schema(df)
    schema_section = format_schema_for_prompt(schema)
    helpers_section = format_helpers_for_prompt(improvements)

    return SYSTEM_PROMPT_TEMPLATE.format(
        schema_section=schema_section,
        helpers_section=helpers_section,
    )
