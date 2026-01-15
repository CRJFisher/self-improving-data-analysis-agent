# Task 02: Agent Framework

## Objective

Build the core agentic loop using Claude SDK with tool calling support.

## Deliverables

### 2.1 Agent Loop Structure

```
User Question
    ↓
[Agent] Parse intent & plan
    ↓
[Agent] Select tool(s)
    ↓
[Tool] Execute (analysis, validation, etc.)
    ↓
[Agent] Process result
    ↓
[Agent] Detect errors? → Trigger improvement flow
    ↓
Return answer to user
```

### 2.2 Tool Definitions

Define tools the agent can call:

| Tool                  | Purpose                          |
| --------------------- | -------------------------------- |
| `analyze_data`        | Generate and execute pandas code |
| `get_schema`          | Inspect CSV structure            |
| `validate_result`     | Check if result makes sense      |
| `search_improvements` | Find relevant learned knowledge  |

### 2.3 Agent Functions

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class AgentState:
    df: pd.DataFrame
    improvements: list
    client: anthropic.Anthropic

def create_agent(csv_path: str) -> AgentState:
    """Initialize agent state: load data, load improvements, init Claude client"""
    ...

def run_agent(state: AgentState, question: str) -> AgentResponse:
    """Main agentic loop"""
    ...

def process_tool_call(state: AgentState, tool_name: str, tool_input: dict):
    """Route to appropriate handler"""
    ...
```

### 2.4 Conversation Management

- Single-turn only (question → answer)
- Multi-turn is **out of scope** - the task spec focuses on cross-session learning, not within-session clarification
- If a question is ambiguous or references invalid data (e.g., "Product E"), return a clear error message rather than asking for clarification.

## Verification Steps

1. [ ] Agent initializes with Claude client
2. [ ] Agent can process a simple question
3. [ ] Tool calls are correctly routed
4. [ ] Agent returns structured response
5. [ ] Error handling works
   1. [ ] If a question is ambiguous or references invalid data (e.g., "Product E"), return a clear error message rather than asking for clarification.

## Acceptance Criteria

- Functional agentic loop with tool calling
- Clear separation: agent orchestration vs. tool implementation
- Proper logging of agent decisions

## Technical Notes

- Use `anthropic` library directly (not LangChain) for transparency
- Claude's tool_use feature for structured tool calls
- Consider streaming for better UX

## Example Flow

```
User: "What was Gross Revenue for Product A in Q1 2020?"

Agent thinks: Need to filter data by Product, Quarter, Year, and L2 category
Agent calls: analyze_data(
    question="Gross Revenue for Product A in Q1 2020",
    filters={"Product": "Product A", "Quarter": "Q1", "Year": 2020}
)
Tool returns: $X,XXX,XXX.XX
Agent responds: "The Gross Revenue for Product A in Q1 2020 was $X,XXX,XXX.XX"
```
