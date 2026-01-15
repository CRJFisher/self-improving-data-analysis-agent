from src.agent.state import AgentState


def handle_analyze_data(state: AgentState, tool_input: dict) -> str:
    """Stub: Will be implemented in Task 03 & 04."""
    question = tool_input.get("question", "no question provided")
    approach = tool_input.get("approach", "no approach provided")
    return f"[STUB] Would analyze: {question}\nApproach: {approach}"


def handle_get_schema(state: AgentState, tool_input: dict) -> str:
    """Return schema information about the dataframe."""
    columns = list(state.df.columns)
    dtypes = {col: str(dtype) for col, dtype in state.df.dtypes.items()}
    sample = state.df.head(3).to_string()
    row_count = len(state.df)

    return (
        f"Row count: {row_count}\n"
        f"Columns: {columns}\n"
        f"Types: {dtypes}\n"
        f"Sample:\n{sample}"
    )


def handle_validate_result(state: AgentState, tool_input: dict) -> str:
    """Stub: Will be implemented in Task 05."""
    result = tool_input.get("result", "no result provided")
    question = tool_input.get("question", "no question provided")
    return f"[STUB] Would validate result: {result}\nFor question: {question}"


def handle_search_improvements(state: AgentState, tool_input: dict) -> str:
    """Search loaded improvements for relevant knowledge."""
    query = tool_input.get("query", "").lower()

    if not state.improvements:
        return "No improvements loaded."

    matches = [imp for imp in state.improvements if query in str(imp).lower()]

    if not matches:
        return f"No improvements found matching '{query}'."
    return f"Found {len(matches)} improvements:\n{matches}"
