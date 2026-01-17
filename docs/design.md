# Self-Improving Data Analysis Agent - Design Document

## Executive Summary

[Brief overview of the solution - to be filled in]

## Architecture

### System Diagram

```mermaid
flowchart TB
    subgraph UI["User Interface"]
        REPL["main.py REPL"]
    end

    subgraph AF["Agent Framework"]
        AL["Agent Loop<br/>loop.py"]
        LL["Learning Loop<br/>learning_loop.py"]
        UA["User-Interaction Agent<br/>user_interaction/"]
        TE["Tool-Editor Agent<br/>tool_editor/"]
        EV["Evaluator Agent<br/>evaluator/"]
    end

    subgraph EXE["Execution"]
        SB["Docker Sandbox<br/>execution/"]
    end

    subgraph STORE["Persistence"]
        MS["Memory Store<br/>memory/store.py"]
        DF[("Data Files<br/>CSV")]
    end

    REPL --> AL
    AL --> UA
    UA --> SB
    SB --> DF
    AL --> LL
    LL --> TE
    LL --> EV
    TE --> MS
    EV --> MS
```

### Component Overview

| Component              | Location                      | Responsibility                                         |
| ---------------------- | ----------------------------- | ------------------------------------------------------ |
| Agent Loop             | `src/agent/loop.py`           | Query answering, error detection, reflection injection |
| Learning Loop          | `src/agent/learning_loop.py`  | Orchestrates Tool-Editor → Retry → Evaluator cycle     |
| User-Interaction Agent | `src/agent/user_interaction/` | Answers data questions using available helpers         |
| Tool-Editor Agent      | `src/agent/tool_editor/`      | Creates reusable helper functions from trajectories    |
| Evaluator Agent        | `src/agent/evaluator/`        | Validates if new helpers improve performance           |
| Code Execution         | `src/execution/`              | Docker-sandboxed Python execution                      |
| Memory Store           | `src/memory/store.py`         | Helpers + knowledge persistence (JSON files)           |
| Error Detection        | `src/errors/detection.py`     | Detects empty results and execution errors             |
| Schema Extraction      | `src/analysis/schema.py`      | DataFrame column/type discovery                        |
| Configuration          | `src/config.py`               | Environment-based settings                             |

### Data Flow

#### Query Answering Flow

```mermaid
flowchart LR
    Q["User Question"] --> AL["Agent Loop"]
    AL --> SP["Build System Prompt<br/>(schema + helpers + knowledge)"]
    SP --> LLM["Claude API"]
    LLM --> TC{"Tool Call?"}
    TC -->|execute_code| EX["Docker Sandbox"]
    EX --> RES["Result"]
    RES --> ERR{"Error?"}
    ERR -->|Yes| REF["Inject Reflection"]
    REF --> LLM
    ERR -->|No| TC
    TC -->|end_turn| ANS["Return Answer + Trajectory"]
```

1. User question received via REPL
2. System prompt built with DataFrame schema, available helpers, and domain knowledge
3. Claude called with `execute_code` tool available
4. Tool calls dispatched to Docker sandbox for execution
5. Error detection checks for empty results or execution errors
6. Reflection messages injected on error for retry
7. Answer returned along with full trajectory

#### Learning Flow

```mermaid
flowchart TB
    T["Trajectory<br/>(with optional feedback)"] --> LL["Learning Loop"]
    LL --> TE["Tool-Editor Agent"]
    TE --> PH["Pending Helpers<br/>(in-memory only)"]
    PH --> CHK{"Changes?"}
    CHK -->|No| STOP["Stop"]
    CHK -->|Yes| MERGE["Merge into State"]
    MERGE --> RETRY["Re-run Agent<br/>with Same Question"]
    RETRY --> EV["Evaluator Agent"]
    EV --> DEC{"Decision?"}
    DEC -->|PERSIST_AND_STOP| SAVE["Persist to Disk"]
    DEC -->|RERUN_TOOL_EDITOR| FB["Pass Feedback"]
    FB --> TE
    SAVE --> DONE["Done"]
```

1. Trajectory passed to Learning Loop (with optional user feedback)
2. Tool-Editor reviews trajectory, creates PendingHelpers (not persisted)
3. If no changes, stop early
4. Pending helpers merged into state in-memory
5. User-Interaction Agent re-runs with same question
6. Evaluator compares original vs retry trajectory
7. On `PERSIST_AND_STOP`: helpers saved to disk
8. On `RERUN_TOOL_EDITOR`: iterate with evaluator's feedback (max 5 iterations)

#### Helper Persistence Flow (Two-Stage Validation)

```mermaid
flowchart LR
    TE["Tool-Editor"] --> PH["PendingHelper<br/>(memory)"]
    PH --> TEST["Agent Re-run<br/>(test helper)"]
    TEST --> EV["Evaluator<br/>(validate)"]
    EV -->|Success| DISK["Persist to<br/>improvements.json"]
    EV -->|Failure| DISCARD["Discard +<br/>Iterate"]
```

Helpers are NOT persisted immediately to prevent buggy helpers from polluting the library:

1. Tool-Editor creates `PendingHelper` (in-memory only)
2. Agent re-runs with helper injected (testing)
3. Evaluator compares before/after (validation)
4. Only on `PERSIST_AND_STOP` decision → write to disk

### Key Architectural Decisions

| Decision                                     | Rationale                                                                        |
| -------------------------------------------- | -------------------------------------------------------------------------------- |
| **Functional programming**                   | Frozen dataclasses for state; pure functions enable testing and reasoning        |
| **Two-stage helper validation**              | Prevents buggy or unhelpful helpers from being persisted                         |
| **Trajectory as first-class value**          | Enables learning, debugging, and evaluation from execution history               |
| **Helper categories (discovery/processing)** | Discovery helpers expose data structure; processing helpers perform calculations |
| **Domain-agnostic prompts**                  | No domain-specific knowledge in prompts; dataset schema injected at runtime      |
| **Docker sandboxing**                        | Security isolation with resource limits; no network, read-only filesystem        |

### State Management

The system uses immutable state via frozen dataclasses:

```python
@dataclass(frozen=True)
class AgentState:
    df: pd.DataFrame           # DataFrame being analyzed
    improvements: Improvements  # Loaded helper functions
    improvements_path: Path     # Directory for persistence
    client: Anthropic          # API client
    model: str                 # Model name
```

State is never mutated; new state objects are created when changes occur.

## Self-Improvement Mechanism

### Trigger Conditions

[When does learning happen? - to be filled in]

### Improvement Types

[What can be learned? - to be filled in]

### Storage Design

[Where and how stored? - to be filled in]

### Retrieval & Application

[How used in new sessions? - to be filled in]

## Code Execution

### Chosen Approach

[What and why - to be filled in]

### Safety Measures

[Sandboxing details - to be filled in]

### Tradeoffs

[Pros/cons of choice - to be filled in]

## Evaluation

### Effectiveness Measurement

[How do you know it works? - to be filled in]

### Quality Control

[Preventing bad improvements - to be filled in]

## Production Considerations

### Scaling

[What changes at scale? - to be filled in]

### Security

[Production security needs - to be filled in]

### Monitoring

[Observability needs - to be filled in]

## AI Tool Usage

### Tools Used

[List of AI tools - to be filled in]

### Human vs Generated

[Attribution of work - to be filled in]

## Appendix

### Example Improvements

[Sample stored improvements - to be filled in]

### API Reference

[Key interfaces - to be filled in]
