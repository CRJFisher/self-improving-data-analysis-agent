# Self-Improving Data Analysis Agent - Design Document

## Executive Summary

This project implements a **self-improving data analysis agent** that answers questions about tabular data while learning from its mistakes. The agent executes LLM-generated Python code in a secure Docker sandbox and progressively builds a library of reusable helper functions to improve its performance over time.

**Core Architecture**: A multi-agent system where the **User-Interaction Agent** answers data questions, the **Tool-Editor Agent** extracts reusable helpers from execution trajectories, and the **Evaluator Agent** validates improvements before persisting them. This separation enables focused prompts and two-stage validation that prevents buggy helpers from polluting the library.

**Key Capabilities**:

- Answers natural language questions by generating and executing Python analysis code
- Learns from errors, user corrections, and complex calculations to create reusable helper functions
- Persists learned helpers across sessions, improving accuracy and efficiency over time
- Executes all code in a hardened Docker sandbox with full process isolation, no network access, and strict resource limits

**Evaluation Results**: Testing against a ground-truth question set showed both vanilla and learning agents achieving 93% accuracy on focused evaluation questions (operating margin calculations, trick questions, and very hard multi-formula problems). The underlying Claude model handles these question types well, with the learning mechanism providing infrastructure for capturing domain knowledge and complex calculation patterns.

**Future Additions**: The [Future Architecture](#future-architecture) section documents significant architectural improvements identified during evaluation but deferred due to time constraints. Key insights emerged when initial evaluation showed both agents achieving 100% on questions that were too easy—revealing that learning's value proposition shifts when vanilla succeeds. The proposed enhancements include self-validation in the vanilla agent (making learning an efficiency booster rather than accuracy improver), demand-driven learning triggers based on trajectory signals, and composite helper functions that build layered abstractions. See [07c-evaluation-strategy.md](../tasks/07c-evaluation-strategy.md) for the detailed rationale and implementation roadmap.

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

### Design Rationale

The system focuses on **learned custom tools** (not RAG/retrieval) because:

- Tabular data has an **easy-to-read schema** that fits in a prompt
- Many possible **data analysis computations** (financial calculations, ratios, etc.)
- **No row-level retrieval needed** - no need to search through rows for specific data
- Contrast: A large document corpus would need retrieval-focused implementation (GraphRAG, MemGPT)

**Domain Knowledge** is stored separately because:

- Added for **user clarifications** during conversation (e.g., user defines domain-specific terminology)
- Tabular data typically has a **small number** of these domain definitions
- Simple JSON loaded entirely at runtime is sufficient

**Future Enhancement:** In production, the agent would write test code to verify data assumptions (e.g., column values having expected signs). Given time constraints, the learning loop currently handles calculation error detection.

### Trigger Conditions

Learning runs **unconditionally after every query** (proactive, not just on errors). The learning loop runs up to **5 iterations** before forcing persistence.

**Patterns that trigger helper creation:**

| Pattern              | Description                       | Example                                     |
| -------------------- | --------------------------------- | ------------------------------------------- |
| Error + Recovery     | Agent made mistake and fixed it   | Filtered invalid product → discovery helper |
| Reusable Calculation | Formula/ratio/aggregation pattern | Operating margin → processing helper        |
| Wrong Answer         | Logic errors in trajectory        | Incorrect formula → correct helper          |
| User Feedback        | User corrected the answer         | User clarifies terminology → knowledge      |

### Improvement Types

**Two Categories of Helpers:**

| Category   | Purpose                  | When Called     | Examples                                              |
| ---------- | ------------------------ | --------------- | ----------------------------------------------------- |
| Discovery  | Expose dataset structure | Before analysis | `get_valid_products()`, `get_l1_l2_mapping()`         |
| Processing | Reusable calculations    | During analysis | `calculate_operating_margin()`, `filter_by_quarter()` |

**Plus Domain Knowledge:**

- `KnowledgeEntry` for key-value facts (not code)
- Example: `key="APAC"`, `value="Japan, Australia"`

**Helper Requirements:**

1. **Aggressive parameter validation**: Raise `ValueError` with valid options listed
2. **Aggressive logging**: `print()` with `[function_name]` prefix for debugging
3. **Clear docstrings**: Explain when to use, parameters, return type

### Storage Design

**File Structure:**

```text
improvements/
├── improvements.json   # Helper functions
└── knowledge.json      # Domain facts
```

**Helper Schema:**

```python
@dataclass(frozen=True)
class Helper:
    name: str           # Function identifier (snake_case)
    category: str       # "discovery" | "processing"
    code: str           # Executable Python function
    description: str    # One-line for prompt
    triggered_by: str   # Audit trail (what situation triggered learning)
    created_at: str     # Timestamp
```

**Key Design Decisions:**

| Decision                       | Rationale                                                           |
| ------------------------------ | ------------------------------------------------------------------- |
| JSON format (not Python files) | Easier inspection, simpler debugging                                |
| Overwriting semantics          | Same-name helpers replaced (not duplicated) - iterative improvement |
| Two-stage validation           | `PendingHelper` → test → `PERSIST_AND_STOP` → disk                  |

### Retrieval & Application

**At Session Start:**

1. `load_improvements()` reads from disk
2. All helpers injected into `AgentState`
3. Knowledge entries loaded separately

**At Query Time:**

1. `format_helpers_for_prompt()` lists helpers by category in system prompt
2. Discovery helpers listed first ("call before writing analysis code")
3. Processing helpers listed second ("use during analysis")
4. `exec_helpers()` makes helpers callable in execution namespace

**Prompt Injection Format:**

```text
AVAILABLE HELPERS:

[Discovery]
- get_valid_products(df): List all valid product names
- get_l1_l2_mapping(df): Show L1→L2 financial hierarchy

[Processing]
- calculate_operating_margin(df, product, quarter, year): Calculate operating margin

KNOWN FACTS:
- APAC: Japan, Australia
```

**Strategy:** Load-all (no semantic search). Scalable at demo scale with tens of helpers.

## Code Execution

### Chosen Approach

Docker container-based sandboxing was selected for executing LLM-generated code. Each code execution runs in an isolated container (`ageemo-sandbox:latest`) with the user's code and data mounted as files. The container executes the code and returns results via JSON serialization.

**Alternatives Considered:**

- **In-process `exec()`** - Rejected: no isolation, same process memory space
- **RestrictedPython** - Rejected: AST-based restrictions can be bypassed, no resource limits or network isolation, insufficient for production-grade security
- **Subprocess isolation** - Rejected: weaker isolation than containers, OS-dependent resource limits

**Why Docker:**

- **Strong isolation**: OS-level process isolation that cannot be bypassed from within the container
- **Resource control**: Built-in memory, CPU, and filesystem limits enforced by the kernel
- **Network isolation**: Trivially disabled at container level, preventing data exfiltration
- **Reproducibility**: Consistent execution environment regardless of host system
- **Production-grade**: Meets the security requirements for executing untrusted LLM-generated code

### Safety Measures

| Category      | Measure                 | Configuration                      |
| ------------- | ----------------------- | ---------------------------------- |
| Isolation     | Container per execution | Full process isolation             |
| Privilege     | Non-root user           | `user="nobody"`                    |
| Capabilities  | All dropped             | `cap_drop=["ALL"]`                 |
| Filesystem    | Read-only root          | `read_only=True`                   |
| Network       | Disabled                | `network_disabled=True`            |
| Memory        | Hard limit              | `mem_limit="128m"`                 |
| CPU           | Quota limited           | `cpu_quota=50000` (~50% core)      |
| Temp storage  | Size limited            | `/tmp`: 32 MB                      |
| Timeout       | Execution timeout       | 30 seconds (configurable)          |
| Libraries     | Allowlist only          | pandas, numpy, pyarrow             |
| Serialization | Safe formats            | Parquet for data, JSON for results |

### Tradeoffs

| Aspect           | Docker Sandboxing     | RestrictedPython     | In-Process exec() | Subprocess   |
| ---------------- | --------------------- | -------------------- | ----------------- | ------------ |
| Security         | Strong (OS isolation) | Moderate (AST-level) | Weak (same proc)  | Moderate     |
| Latency          | Higher (~100-500ms)   | Low                  | Lowest            | Medium       |
| Debugging        | Harder                | Medium               | Easiest           | Medium       |
| Dependencies     | Requires Docker       | RestrictedPython pkg | None              | None         |
| Resource limits  | Built-in, robust      | None built-in        | Difficult         | OS-dependent |
| Setup complexity | Higher                | Low                  | Lowest            | Medium       |
| Production-grade | Yes                   | No (bypassable)      | No                | Partial      |

**Why this tradeoff is acceptable**: For a data analysis agent executing LLM-generated code on user data, production-grade security is non-negotiable. Docker provides OS-level isolation that cannot be bypassed from within the container, along with built-in resource controls and network isolation. The latency overhead is acceptable given these security requirements.

## Evaluation

### Effectiveness Measurement

The evaluation framework measures agent effectiveness across two dimensions:

**1. Accuracy Metrics**

- Success rate on correct answer identification
- Question type breakdown (easy/medium/hard/trick)
- Formula-specific success (operating margin is key differentiator)

**2. Comparison Results (Learning vs Vanilla)**

| Metric              | Vanilla    | Learning   | Difference          |
| ------------------- | ---------- | ---------- | ------------------- |
| Success Rate        | 93.3%      | 96.7%      | +3.3%               |
| Time per Question   | 6.44s      | 18.59s     | +12.15s (+188.5%)   |
| Token Usage         | 97         | 102        | +5 (+5.0%)          |

*Results from 30-question evaluation run. The success rate difference is not statistically significant (p=1.0) at this sample size. More examples would be needed to demonstrate the learning effect more clearly.*

**Key Findings:**

- **Learning agent slightly outperforms vanilla** - The learning agent (96.7%) has a marginal edge over vanilla (93.3%), though more runs are needed for statistical significance
- **Learning overhead is substantial** - The learning loop adds ~12s per question due to tool-editor iterations
- **Token usage is comparable** - Both agents use similar tokens for analysis, with learning overhead happening in the loop
- **Vanilla baseline is strong** - The underlying Claude model handles most question types well without learned helpers

**3. Ground Truth Validation**

The evaluation framework uses computed ground truth values to validate agent answers:

| Validation Type | Method                                              |
| --------------- | --------------------------------------------------- |
| Numeric answers | Within 0.5% tolerance of ground truth               |
| Identification  | Must correctly name the entity (product, country)   |
| Comparison      | All expected values must be present                 |
| Trick questions | Must detect and report invalid inputs               |

Ground truth formulas (F1-F14) are implemented in `ground_truth.py` with 57 question mappings covering all standard question types.

**4. Question Categories**

| Difficulty | Schema Pieces | Formula Types | Example                      |
| ---------- | ------------- | ------------- | ---------------------------- |
| Easy       | 1-2           | F1-F2         | Single lookup                |
| Medium     | 3-5           | F3-F6         | Multi-step aggregation       |
| Hard       | 5+            | F7-F11        | Operating margin calculation |
| Very Hard  | 5+            | F12-F14       | Multi-year comparisons       |
| Trick      | N/A           | N/A           | Invalid inputs               |

### Quality Control

**1. Helper Validation Pipeline**

```text
PendingHelper (in-memory)
    → Agent re-run with helper injected
    → Evaluator compares before/after trajectory
    → Only PERSIST_AND_STOP → disk persistence
```

**2. Answer Validation Rules**

| Question Type    | Validation                                 |
| ---------------- | ------------------------------------------ |
| Numeric          | Within 0.5% tolerance                      |
| Operating Margin | Must be negative (OPEX included)           |
| Comparison       | Must identify THE answer, not just mention |
| Trick            | Must contain detection phrase              |

**3. Error Detection**

- Empty results detection
- Execution error detection
- Reflection injection on error for retry
- Parameter validation in helpers

**4. Iteration Controls**

- Learning loop: max 5 iterations per trajectory
- Early termination if no changes detected
- Feedback loop from evaluator to tool-editor

## Future Architecture

> **Status: Planned but deferred due to time constraints**
>
> See [07c-evaluation-strategy.md](../tasks/07c-evaluation-strategy.md) for detailed rationale and implementation roadmap.

### Self-Validation in User-Interaction Agent

The user-interaction agent should validate its own answers before returning them. This includes sanity checks (sign verification, range checks, data existence verification) and exploratory debugging when results seem unexpected.

**Impact on learning economics**: With self-validation, the vanilla agent's accuracy increases while its token usage also increases. Learning then becomes an **efficiency booster** (avoiding repeated validation) rather than an **accuracy improver**.

### Demand-Driven Learning Triggers

Replace always-on learning with demand-driven learning based on trajectory signals:

| Trigger                  | When Set                                        | Learning Action                              |
| ------------------------ | ----------------------------------------------- | -------------------------------------------- |
| `contained_insight=True` | Self-validation discovered something unexpected | Extract insight as validation rule or helper |
| `user_corrected=True`    | User provided clarification/correction          | Encode correction as domain knowledge        |
| Both flags false         | Routine processing                              | No learning needed                           |

This reduces learning overhead while capturing valuable knowledge when it matters.

### Tool-Editor Self-Validation

The tool-editor agent should validate its generated helper functions before proposing them to the evaluator:

1. Generate test cases for the helper function
2. Execute tests in the sandbox
3. Verify expected behavior before proposing

This prevents buggy helpers from entering the evaluation cycle, reducing wasted iterations.

### Composite Custom Functions

Currently, custom helpers are standalone. A natural evolution allows helpers to call each other, building layered abstractions:

```python
# Level 1: Atomic helpers
def get_net_revenue(df, product, country, quarter): ...
def get_total_cogs(df, product, country, quarter): ...
def get_total_opex(df, product, country, quarter): ...

# Level 2: Composite helpers (call Level 1)
def get_operating_income(df, product, country, quarter):
    revenue = get_net_revenue(df, product, country, quarter)
    cogs = get_total_cogs(df, product, country, quarter)
    opex = get_total_opex(df, product, country, quarter)
    return revenue - cogs - opex

# Level 3: Higher-order composites
def get_operating_margin(df, product, country, quarter):
    income = get_operating_income(df, product, country, quarter)
    revenue = get_net_revenue(df, product, country, quarter)
    return income / revenue if revenue != 0 else 0
```

**Benefits:**

- Reduces code duplication in generated scripts
- Makes complex calculations tractable (compose function calls vs. write 50+ line scripts)
- User-interaction agent gains power: can write code that *calls* existing custom functions built in earlier queries
- Vanilla agent must write everything inline; learning agent composes pre-validated building blocks

### Usage Analytics & Routing

In production with usage analytics, route questions based on reuse potential:

| Question Pattern       | Frequency | Routing Decision                     |
| ---------------------- | --------- | ------------------------------------ |
| High-frequency pattern | 30+/day   | Learning agent (amortized cost)      |
| One-off question       | ~1/day    | Vanilla agent (no learning overhead) |

**Economic model:**

```text
Learning Cost = Initial_Learning_Cost + (N * Reuse_Cost)
Vanilla Cost  = N * (Generation_Cost + Validation_Cost)

Breakeven at: N = Initial_Learning_Cost / (Validation_Cost - Reuse_Cost)
```

For high-reuse patterns, learning becomes economically superior because the learning cost is paid once while reuse cost is much lower than repeated validation.

## Production Considerations

### Scaling

- **Multi-tenant storage**: Database-backed helpers/knowledge per org (replace JSON files)
- **Async learning**: Learning loop runs in background, doesn't block query responses
- **Container pooling**: Pre-warmed containers reduce cold-start latency
- **Helper management**: Version, prune, and quality-score helpers as library grows
- **Evaluation diversity**: Test across multiple domains/datasets before deployment
- **Cost controls**: Token budgets per org, query routing by complexity

### Security

- **Tenant isolation**: Separate Docker namespaces; user A's helpers never see user B's data
- **Prompt injection testing**: Adversarial test suite for exfiltration and sandbox bypass attempts
- **Data leakage prevention**: Helpers isolated per user/org; PII detection in stored content
- **Auth & transport**: API keys or OAuth, encrypted transport
- **Audit trail**: Log all code executions and helper modifications

### Monitoring

- **Failure alerting**: Error rate thresholds with alerts, especially important following deployment
- **Usage analytics**: Query patterns → identify learning opportunities, inform prompt evolution
- **Trajectory clustering**: Birds-eye learning agent reviews clusters for cross-cutting insights
- **Helper effectiveness**: Track usage frequency, identify stale or buggy helpers
- **Cost visibility**: Tokens and cost per query, learning cost vs reuse savings

## AI Tool Usage

### Tools Used

- **Claude Code** (claude-opus-4-5-20251101) - Primary development tool running within Cursor IDE
- **Ruff** - Linting via Claude Code hooks
- **Pyright** - Type checking via Claude Code hooks

### Human vs Generated

- **Code**: 100% AI-generated
- **Planning**: Human-directed via task documents (see `tasks/` folder) and Claude Code plan mode
- **Review**: All generated code manually reviewed before acceptance

## Appendix

### Example Improvements

#### Operating Margin Formula Correction

This example demonstrates how the learning loop fixes a common calculation error and prevents it from recurring.

**The Failure:**

The user asks: *"Which product had the highest operating margin in Q3 2023?"*

The non-learning agent produces this incorrect code:

```python
def analyze(df):
    # WRONG: This is Gross Margin, not Operating Margin (missing OPEX)
    results = {}
    for product in ['Product A', 'Product B', 'Product C', 'Product D']:
        mask = (
            (df['Product'] == product) &
            (df['Fiscal Quarter'] == 'Q3') &
            (df['Fiscal Year'] == 2023)
        )
        revenue = df.loc[mask & (df['FSLine Statement L1'] == 'Net Revenue'), 'Amount in USD'].sum()
        cogs = df.loc[mask & (df['FSLine Statement L1'] == 'Cost of Goods Sold'), 'Amount in USD'].sum()
        # Missing OPEX! This calculates Gross Margin, not Operating Margin
        margin = ((revenue - cogs) / revenue) * 100
        results[product] = margin

    best = max(results, key=results.get)
    return f'{best} had the highest operating margin at {results[best]:.2f}%'
```

**Result:** Agent reports "Product B with +28.72% margin" — but all products actually have **negative** operating margins in Q3 2023. Product C has the highest (least negative) at -22.19%.

**Learning Loop Response:**

The Tool-Editor Agent analyzes the trajectory and creates a helper function:

```python
def calculate_operating_margin(df, product: str, fiscal_quarter: str, fiscal_year: int) -> float:
    """Calculate operating margin for a product in a given period.

    LESSON LEARNED: Operating Margin requires THREE components, NOT two:
    - Must INCLUDE: Net Revenue, COGS, and OPEX
    - Common mistake: Using only Net Revenue - COGS (Gross Margin), missing OPEX
    - Operating Margin = (Net Revenue - COGS - OPEX) / Net Revenue

    Args:
        df: The financial dataset
        product: Product name ('Product A', 'Product B', 'Product C', 'Product D')
        fiscal_quarter: Quarter ('Q1', 'Q2', 'Q3', 'Q4')
        fiscal_year: Year (2020-2024)

    Returns:
        Operating margin as a percentage (can be negative)

    Raises:
        ValueError: If product, quarter, or year is invalid
    """
    # Parameter validation
    valid_products = df['Product'].unique().tolist()
    if product not in valid_products:
        raise ValueError(f"Invalid product '{product}'. Valid: {valid_products}")

    mask = (
        (df['Product'] == product) &
        (df['Fiscal Quarter'] == fiscal_quarter) &
        (df['Fiscal Year'] == fiscal_year)
    )

    # Get all THREE components
    net_revenue = df.loc[mask & (df['FSLine Statement L1'] == 'Net Revenue'), 'Amount in USD'].sum()
    cogs = df.loc[mask & (df['FSLine Statement L1'] == 'Cost of Goods Sold'), 'Amount in USD'].sum()
    opex = df.loc[mask & (df['FSLine Statement L1'] == 'OPEX'), 'Amount in USD'].sum()

    if net_revenue == 0:
        raise ValueError(f"No revenue data for {product} in {fiscal_quarter} {fiscal_year}")

    margin = ((net_revenue - cogs - opex) / net_revenue) * 100

    print(f"[calculate_operating_margin] {product} {fiscal_quarter} {fiscal_year}:")
    print(f"  Net Revenue: ${net_revenue:,.2f}")
    print(f"  COGS: ${cogs:,.2f}")
    print(f"  OPEX: ${opex:,.2f}")
    print(f"  Operating Margin: {margin:.2f}%")

    return margin
```

**Stored as:**

```json
{
  "name": "calculate_operating_margin",
  "category": "processing",
  "description": "Calculate operating margin = (Net Revenue - COGS - OPEX) / Net Revenue",
  "triggered_by": "Wrong answer: agent used Gross Margin formula (missing OPEX)",
  "created_at": "2025-01-19T..."
}
```

**Knowledge Transfer Verified:**

After learning, a similar question *"What was the operating margin for Product B in Q3 2023?"* correctly returns a **negative** percentage, demonstrating that:

1. The helper encodes the correct formula
2. The docstring explains the common mistake (educational for the LLM)
3. Parameter validation prevents silent failures
4. Logging aids debugging and transparency

### API Reference

#### Running the Agent

Load environment variables and start the interactive REPL:

```bash
set -a && source .env && set +a && uv run python -m src.main
```

See [README.md](../README.md) for full setup instructions and environment variable reference.
