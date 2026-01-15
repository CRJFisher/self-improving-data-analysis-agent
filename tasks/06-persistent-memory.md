# Task 06: Persistent Memory System

## Objective
Design and implement cross-session storage for learned improvements.

> **Note:** User is researching state-of-the-art agent memory separately. This document provides high-level architecture; detailed implementation approach TBD.

## Core Requirement
Session N+1 must be measurably better than Session N through persistent learning.

## Storage Mechanism Options

| Approach | Pros | Cons |
|----------|------|------|
| **JSON Files** | Simple, version-controllable | No semantic search |
| **SQLite** | Structured queries, single file | Schema rigidity |
| **Vector Store** | Semantic retrieval | More complex setup |
| **Git Commits** | History, diffable | Overkill for MVP |
| **Hybrid** | Best of both | More complexity |

## Improvement Types to Store

### 1. Helper Functions
```python
# Example learned helper
def filter_by_quarter(df, quarter, year):
    """Learned: Always filter by both Quarter AND Year together"""
    return df[(df['Fiscal Quarter'] == quarter) &
              (df['Fiscal Year'] == year)]
```

### 2. Validation Rules
```json
{
    "id": "val_001",
    "trigger": "revenue calculation",
    "rule": "Net Revenue = Gross Revenue + Returns (returns are negative)",
    "created_from_error": "session_001_error_003"
}
```

### 3. Domain Knowledge
```json
{
    "id": "know_001",
    "topic": "product_list",
    "content": "Valid products are: Product A, B, C, D only",
    "usage": "Validate product references before querying"
}
```

### 4. Code Patterns
```json
{
    "id": "pattern_001",
    "pattern_name": "yoy_growth",
    "template": "((current - previous) / previous) * 100",
    "context": "year-over-year percentage calculations"
}
```

## High-Level Architecture

```
┌─────────────────────────────────────────┐
│           Improvement Store             │
├─────────────────────────────────────────┤
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  │
│  │ Helpers │  │  Rules  │  │Knowledge│  │
│  └─────────┘  └─────────┘  └─────────┘  │
├─────────────────────────────────────────┤
│         Retrieval Interface             │
│  • load_all() - session init            │
│  • search(query) - semantic match       │
│  • add(improvement) - persist new       │
├─────────────────────────────────────────┤
│            Storage Backend              │
│  (JSON / SQLite / Vector - TBD)         │
└─────────────────────────────────────────┘
```

## Key Design Questions (for research)

1. **Retrieval Strategy:** How to find relevant improvements for a given query?
2. **Improvement Quality:** How to evaluate if an improvement is actually helpful?
3. **Conflict Resolution:** What if two improvements contradict?
4. **Versioning:** How to track improvement evolution?
5. **Rollback:** How to undo bad improvements?

## MVP Approach (Simple File-Based)

```
improvements/
├── helpers/
│   └── learned_functions.py
├── rules/
│   └── validation_rules.json
├── knowledge/
│   └── domain_facts.json
└── index.json  # Metadata and retrieval hints
```

## Verification Steps
1. [ ] Storage mechanism chosen and implemented
2. [ ] Improvements persist after session ends
3. [ ] Improvements load on new session start
4. [ ] Basic retrieval works
5. [ ] New improvements can be added

## Acceptance Criteria
- Improvements survive process restart
- Clear format for stored improvements
- Evidence visible (can show stored files/entries in demo)
