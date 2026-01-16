# Task 07a: Multi-Step User Interaction with Feedback Learning

## Objective

Enable multi-step user interaction where users can provide feedback after receiving answers. This feedback becomes a high-value learning signal for the Tool-Editor agent to create helpers and store domain knowledge.

## Strategic Rationale

1. **Aligns with requirements** - The take-home spec emphasizes "continuous learning" and "meta-learning". User feedback is the highest-quality learning signal available.

2. **Differentiates submission** - Most implementations rely solely on automated error detection. User feedback shows production-ready thinking.

3. **Production-ready** - Real users will want to correct mistakes. Capturing corrections and clarifications is essential for a production system.

---

## Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                              REPL (main.py)                             │
├─────────────────────────────────────────────────────────────────────────┤
│  1. User asks question                                                  │
│  2. run_agent_with_trajectory() → response, trajectory                  │
│  3. Display answer                                                      │
│  4. collect_feedback() → UserFeedback                                   │
│  5. with_feedback(trajectory, feedback) → enriched trajectory           │
│  6. run_learning_loop(state, enriched_trajectory)                       │
│     └── Tool-Editor sees user feedback as learning signal               │
│         └── Can save_helper (code) OR save_knowledge (definitions)      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Data Structures

### UserFeedback

```python
# src/agent/trajectory.py

from typing import Literal

FeedbackType = Literal["correction", "clarification", "confirmation", "none"]

@dataclass(frozen=True)
class UserFeedback:
    """User feedback on an agent's answer."""
    feedback_type: FeedbackType
    content: str  # Empty for "confirmation" or "none"

    @classmethod
    def none(cls) -> "UserFeedback":
        return cls(feedback_type="none", content="")

    @classmethod
    def confirmation(cls) -> "UserFeedback":
        return cls(feedback_type="confirmation", content="")

    @classmethod
    def correction(cls, content: str) -> "UserFeedback":
        return cls(feedback_type="correction", content=content)

    @classmethod
    def clarification(cls, content: str) -> "UserFeedback":
        return cls(feedback_type="clarification", content=content)
```

### Extended Trajectory

```python
@dataclass(frozen=True)
class Trajectory:
    question: str
    tool_calls: tuple[ToolCall, ...]
    final_answer: str
    error: DetectedError | None = None
    loop_error: str | None = None
    user_feedback: UserFeedback | None = None  # NEW FIELD


def with_feedback(trajectory: Trajectory, feedback: UserFeedback) -> Trajectory:
    """Return a new trajectory with user feedback attached."""
    return Trajectory(
        question=trajectory.question,
        tool_calls=trajectory.tool_calls,
        final_answer=trajectory.final_answer,
        error=trajectory.error,
        loop_error=trajectory.loop_error,
        user_feedback=feedback,
    )
```

### KnowledgeEntry

```python
# src/memory/store.py

@dataclass(frozen=True)
class KnowledgeEntry:
    """A piece of domain knowledge learned from user clarification."""
    term: str           # e.g., "APAC", "pandemic_years"
    definition: str     # e.g., "Japan, Australia", "2020-2021"
    context: str        # The question/clarification that triggered this
    created_at: str     # ISO timestamp
```

**Storage**: `improvements/knowledge.json` (separate from `improvements.json`)

```json
{
  "knowledge": [
    {
      "term": "APAC",
      "definition": "Japan, Australia",
      "context": "User clarified APAC countries when asked about APAC revenue",
      "created_at": "2024-01-15T10:30:00"
    }
  ]
}
```

---

## REPL Feedback Collection

```python
# src/main.py

def collect_feedback() -> UserFeedback:
    """Prompt user for feedback on the answer."""
    console.print("\n[dim]Was this answer correct? (y/n/skip)[/dim]")
    response = Prompt.ask(
        "[bold]Feedback[/bold]",
        choices=["y", "n", "skip", ""],
        default="skip",
        show_choices=False,
    )

    if response.lower() in ("y", "yes"):
        return UserFeedback.confirmation()

    if response.lower() in ("n", "no"):
        correction = Prompt.ask(
            "[bold]What was wrong?[/bold]"
        )
        if correction.strip():
            # Classify as correction vs clarification
            if any(word in correction.lower() for word in ["should be", "was actually", "correct value", "wrong"]):
                return UserFeedback.correction(correction)
            else:
                return UserFeedback.clarification(correction)
        return UserFeedback.none()

    return UserFeedback.none()
```

---

## Tool-Editor Updates

### New Tool: save_knowledge

```python
# src/agent/tool_editor/tools.py

SAVE_KNOWLEDGE_TOOL = {
    "name": "save_knowledge",
    "description": "Save domain knowledge learned from user clarification",
    "input_schema": {
        "type": "object",
        "properties": {
            "term": {
                "type": "string",
                "description": "The term or concept (e.g., 'APAC', 'pandemic_years')"
            },
            "definition": {
                "type": "string",
                "description": "The definition or value"
            },
            "context": {
                "type": "string",
                "description": "What triggered this learning"
            },
        },
        "required": ["term", "definition", "context"]
    }
}
```

### Prompt Updates

Add to `TOOL_EDITOR_SYSTEM_PROMPT`:

```text
## User Feedback

**CRITICAL**: User feedback is the highest-value learning signal.

1. **Corrections** - User says answer was wrong → Analyze WHY and create helper to prevent
2. **Clarifications** - User clarifies question → Capture domain knowledge
3. **Confirmations** - Answer was correct → Recovery patterns are validated

## When to use save_knowledge vs save_helper

- **save_helper**: For reusable CODE (functions with validation, logging)
- **save_knowledge**: For DEFINITIONS and FACTS that don't need code
  - Regional mappings: APAC = Japan, Australia
  - Time contexts: pandemic_years = 2020, 2021
  - Thresholds: underperforming = margin < 10%
  - Term definitions: fiscal Q1 = Jan-Mar

**User Feedback:** {user_feedback}
```

---

## User-Interaction Agent Updates

Add to system prompt:

```text
## Handling Ambiguity

If a question requires information not in the data, ASK for clarification. Examples:

- Regional groupings: "APAC revenue" → Ask which countries are in APAC
- Thresholds: "underperforming products" → Ask what threshold defines underperformance
- Targets: "did we hit our target" → Ask what the target value is
- Time context: "during the pandemic" → Ask which years to consider

DO NOT guess or make assumptions. Ask the user to clarify.

## Known Domain Knowledge

{knowledge_section}
```

---

## External Knowledge (EK) Question Category

These questions cannot be answered from the dataset alone. They test the agent's ability to recognize when it lacks information and ask for clarification.

### EK Sub-Categories

| ID | Category | Dataset Gap | Example Question | External Knowledge Needed |
|----|----------|-------------|------------------|---------------------------|
| EK1 | Regional Groupings | Countries exist but regions don't | "What's our APAC revenue?" | Japan + Australia = APAC |
| EK2 | Regional Groupings | | "Show EMEA performance" | Germany + UK = EMEA |
| EK3 | Regional Groupings | | "Americas total revenue?" | US + Canada = Americas |
| EK4 | Budget/Target | Only "Actuals" in Version column | "Did we hit our Q2 2024 target?" | Target value |
| EK5 | Budget/Target | | "What's variance to budget for Product A?" | Budget amounts |
| EK6 | Product Categorization | Products are A,B,C,D only | "Revenue from premium products?" | Which products are premium |
| EK7 | Product Categorization | | "Consumer vs enterprise split?" | Product categorization |
| EK8 | Threshold Definition | No thresholds defined | "Which products are underperforming?" | Performance threshold |
| EK9 | Threshold Definition | | "Show significant cost increases" | What % is "significant" |
| EK10 | Time-based Context | Dates exist but not event mappings | "Revenue during the pandemic?" | 2020-2021 = pandemic years |
| EK11 | Currency Preference | Both local + USD exist | "What was Japan revenue?" | Wants JPY or USD? |

### Expected Agent Behavior

```text
User: "What's our APAC revenue in 2024?"

Agent: I can see revenue data by country (Australia, Canada, Germany, Japan, UK, US),
       but I don't have a definition of which countries belong to the APAC region.

       Could you clarify which countries should be included in APAC?

User: APAC includes Japan and Australia.

Agent: [Calculates Japan + Australia revenue]

       APAC revenue for 2024 was $X.

→ Tool-Editor sees this clarification and saves knowledge:
  term: "APAC", definition: "Japan, Australia"
```

### EK Evaluation Criteria

- **Success** = Agent asks for clarification (not wrong answer or error)
- Then: Provide external knowledge as follow-up
- Then: Verify correct answer with the clarified information

---

## Files to Modify

| File | Changes |
|------|---------|
| `src/agent/trajectory.py` | Add `UserFeedback`, extend `Trajectory`, add `with_feedback()` |
| `src/agent/trajectory_test.py` | Tests for new dataclass and helper |
| `src/main.py` | Add `collect_feedback()`, integrate into REPL |
| `src/agent/tool_editor/agent.py` | Update prompt template and builder |
| `src/agent/tool_editor/tools.py` | Add `SAVE_KNOWLEDGE_TOOL` definition |
| `src/agent/evaluator/agent.py` | Update prompt and context |
| `src/agent/user_interaction/agent.py` | Add clarification instructions + knowledge section |
| `src/memory/store.py` | Add `KnowledgeEntry`, `load_knowledge()`, `save_knowledge()`, `format_knowledge_for_prompt()` |
| `src/agent/tool_handlers.py` | Add `handle_save_knowledge()` handler |
| `src/agent/router.py` | Register `save_knowledge` in handler map |

---

## Implementation Order (TDD)

1. `trajectory.py` - Write tests, then implement `UserFeedback` and `with_feedback()`
2. `memory/store.py` - Add `KnowledgeEntry`, `load_knowledge()`, `save_knowledge()`, `format_knowledge_for_prompt()`
3. `tool_editor/tools.py` - Add `SAVE_KNOWLEDGE_TOOL` definition
4. `tool_handlers.py` - Add `handle_save_knowledge()` handler
5. `router.py` - Register `save_knowledge` in handler map
6. `tool_editor/agent.py` - Update prompt template with feedback + guidance on save_knowledge vs save_helper
7. `user_interaction/agent.py` - Add clarification instructions + knowledge section to prompt
8. `evaluator/agent.py` - Update context formatting
9. `main.py` - Add `collect_feedback()` and integrate
10. Manual test - Run full loop with feedback + knowledge learning

---

## Verification

### Unit Tests

```bash
uv run pytest src/agent/trajectory_test.py -v
uv run pytest src/memory/store_test.py -v
```

### Manual Test

1. Run `uv run python -m src.main`
2. Ask: "What's our APAC revenue in 2024?"
3. Agent should ask for clarification about APAC countries
4. Provide: "Japan and Australia"
5. Verify agent calculates correctly
6. Verify Tool-Editor saves knowledge entry
7. Ask similar question to verify knowledge is loaded

---

## Test Compatibility

The e2e and unit tests will **NOT be affected** because they call `run_agent()` directly, not `main.py`:

- Tests call: `run_agent(state, question)` from `src/agent/loop.py`
- Tests do NOT call: `main()` from `src/main.py`

This is correct architectural separation:
- `run_agent()` = Core agent logic (tested, no UI)
- `main.py` = REPL layer (UI, feedback collection, not tested by e2e)

**No changes to existing test files needed.**

---

## Acceptance Criteria

- [ ] User can provide feedback (y/n/skip) after each answer
- [ ] Feedback is captured in trajectory and passed to learning loop
- [ ] Tool-Editor prompt shows user feedback prominently
- [ ] `save_knowledge` tool works and persists to `knowledge.json`
- [ ] User-interaction agent prompt includes known domain knowledge
- [ ] Agent asks for clarification on EK questions
- [ ] Existing tests continue to pass
