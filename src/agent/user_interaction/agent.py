"""User-Interaction Agent configuration.

The User-Interaction Agent is the main agent that answers user queries about
the data. It has access to the execute_code tool and any learned helper
functions.
"""

import pandas as pd

from src.analysis.schema import extract_schema, format_schema_for_prompt
from src.memory.store import (
    KnowledgeEntry,
    format_knowledge_for_prompt,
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
"""


def build_user_interaction_prompt(
    df: pd.DataFrame,
    knowledge: tuple[KnowledgeEntry, ...],
    include_improvements: bool = True,
) -> str:
    """Build the system prompt for the User-Interaction Agent.

    Args:
        df: The DataFrame being analyzed
        knowledge: Knowledge entries to include in the prompt
        include_improvements: If True, include learned knowledge in the prompt.
            Set to False for vanilla/baseline agents.

    Returns:
        Complete system prompt with schema info, and optionally knowledge
    """
    schema = extract_schema(df)
    schema_section = format_schema_for_prompt(schema)

    # Only format knowledge entries when in learning mode
    if include_improvements and knowledge:
        knowledge_section = format_knowledge_for_prompt(knowledge)
    else:
        knowledge_section = ""

    return SYSTEM_PROMPT_TEMPLATE.format(
        schema_section=schema_section,
        knowledge_section=knowledge_section,
    )
