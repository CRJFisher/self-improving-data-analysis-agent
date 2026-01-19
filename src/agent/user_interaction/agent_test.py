"""Tests for user interaction agent prompt building."""

import pandas as pd
import pytest

from src.agent.user_interaction.agent import build_user_interaction_prompt
from src.memory.store import KnowledgeEntry


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({"Product": ["A", "B"], "Revenue": [100, 200]})


def test_include_improvements_true_includes_knowledge(sample_df: pd.DataFrame) -> None:
    """With include_improvements=True and knowledge exists, it should appear in prompt."""
    knowledge = (
        KnowledgeEntry(key="test_key", value="test_value", context="test"),
    )
    prompt = build_user_interaction_prompt(
        sample_df, knowledge, include_improvements=True
    )

    assert "test_key" in prompt
    assert "test_value" in prompt
    assert "Known Domain Knowledge" in prompt


def test_include_improvements_false_excludes_knowledge(sample_df: pd.DataFrame) -> None:
    """With include_improvements=False, knowledge should NOT appear in prompt."""
    knowledge = (
        KnowledgeEntry(key="test_key", value="test_value", context="test"),
    )
    prompt = build_user_interaction_prompt(
        sample_df, knowledge, include_improvements=False
    )

    assert "test_key" not in prompt
    assert "test_value" not in prompt
    assert "Known Domain Knowledge" not in prompt


def test_empty_knowledge_excludes_section(sample_df: pd.DataFrame) -> None:
    """With empty knowledge tuple, knowledge section should NOT appear in prompt."""
    prompt = build_user_interaction_prompt(
        sample_df, (), include_improvements=True
    )

    assert "Known Domain Knowledge" not in prompt


def test_schema_always_included(sample_df: pd.DataFrame) -> None:
    """Schema should be included regardless of include_improvements."""
    prompt = build_user_interaction_prompt(
        sample_df, (), include_improvements=False
    )

    assert "Dataset Schema" in prompt
    assert "Product" in prompt
    assert "Revenue" in prompt


def test_default_include_improvements_is_true(sample_df: pd.DataFrame) -> None:
    """Default behavior should include improvements."""
    knowledge = (
        KnowledgeEntry(key="default_test", value="default_value", context="test"),
    )
    # Call without specifying include_improvements - should default to True
    prompt = build_user_interaction_prompt(sample_df, knowledge)

    assert "default_test" in prompt
    assert "default_value" in prompt


def test_multiple_knowledge_entries(sample_df: pd.DataFrame) -> None:
    """Multiple knowledge entries should all appear in prompt."""
    knowledge = (
        KnowledgeEntry(key="key1", value="value1", context="test"),
        KnowledgeEntry(key="key2", value="value2", context="test"),
    )
    prompt = build_user_interaction_prompt(sample_df, knowledge)

    assert "key1" in prompt
    assert "value1" in prompt
    assert "key2" in prompt
    assert "value2" in prompt
