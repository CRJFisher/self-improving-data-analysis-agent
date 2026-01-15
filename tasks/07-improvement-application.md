# Task 07: Improvement Application & Retrieval

## Objective

Load and apply learned improvements to new sessions and queries.

## Application Points

### 7.1 Session Initialization

When agent starts:

```python
def create_agent(csv_path: str) -> AgentState:
    """Initialize agent with data, improvements, and validation rules"""
    df = pd.read_csv(csv_path)
    improvements = load_all_improvements()
    helpers = inject_helpers(improvements)
    rules = load_validation_rules(improvements)
    return AgentState(df=df, improvements=improvements, helpers=helpers, rules=rules)
```

### 7.2 Query-Time Retrieval

Before generating code:

```python
def prepare_context(state: AgentState, question: str) -> AnalysisContext:
    """Gather relevant improvements for this query"""
    relevant = search_improvements(state.improvements, question)

    return AnalysisContext(
        schema=get_schema(state.df),
        helpers=relevant.helpers,
        rules=relevant.validation_rules,
        knowledge=relevant.domain_knowledge,
        patterns=relevant.code_patterns
    )
```

### 7.3 Prompt Injection

Include improvements in system prompt:

```
You are a data analysis agent. Use these learned helpers and rules:

AVAILABLE HELPERS:
{helpers_list}

VALIDATION RULES:
{rules_list}

KNOWN FACTS:
{knowledge_list}

When generating code, prefer using learned helpers over raw pandas when applicable.
```

### 7.4 Code Generation Integration

```python
def generate_analysis_code(
    state: AgentState,
    question: str,
    context: AnalysisContext
) -> str:
    """Generate code with improvements applied"""
    # Include helpers in execution namespace
    namespace = {
        'df': state.df,
        'pd': pd,
        **context.helpers  # Learned functions
    }

    # Generate code that can use helpers
    code = generate_code_with_llm(
        client=state.client,
        question=question,
        available_helpers=list(context.helpers.keys()),
        validation_rules=context.rules
    )

    return code
```

## Retrieval Strategies

### Strategy A: Load All (Simple)

- Load all improvements at session start
- Include all in every prompt
- Pro: Simple, guaranteed availability
- Con: Context bloat as improvements grow

### Strategy B: Keyword Matching

- Index improvements by keywords
- Match query terms to improvement tags
- Pro: Reduces irrelevant context
- Con: May miss semantic matches

### Strategy C: Semantic Search (Advanced)

- Embed improvements and queries
- Vector similarity retrieval
- Pro: Best relevance matching
- Con: More complex setup

### Recommended: Start with A, evolve to B/C

MVP: Load all improvements (manageable for demo scale)
Future: Add semantic retrieval as improvements grow

## Improvement Application Flow

```
New Session Starts
       │
       ▼
┌──────────────────┐
│ Load Improvements│
│ from storage     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Inject helpers   │
│ into namespace   │
└────────┬─────────┘
         │
         ▼
User asks question
         │
         ▼
┌──────────────────┐
│ Search relevant  │
│ improvements     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Include in prompt│
│ for code gen     │
└────────┬─────────┘
         │
         ▼
Generate & Execute
```

## Verification Steps

1. [ ] Improvements load at session start
2. [ ] Helper functions are callable in execution
3. [ ] Relevant rules appear in code generation prompt
4. [ ] Query that previously failed now succeeds
5. [ ] Evidence that improvement was used (logging)

## Demo Scenario

**Session 1:**

- User asks about Q1 revenue
- Agent makes date filtering error
- Error detected, improvement created: `filter_by_quarter()` helper

**Session 2 (fresh start):**

- Agent loads improvements including `filter_by_quarter()`
- Different user asks about Q2 revenue
- Agent uses learned helper
- Query succeeds without repeating error

## Acceptance Criteria

- Clear before/after demonstration
- Logged evidence of improvement usage
- No manual intervention between sessions
