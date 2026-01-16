"""Tests for the persistent memory storage module."""

import json
import tempfile
from pathlib import Path

import pytest

from src.memory.store import (
    Helper,
    Improvements,
    KnowledgeEntry,
    delete_helper,
    exec_helpers,
    format_helpers_for_prompt,
    format_knowledge_for_prompt,
    get_helpers_code_block,
    load_improvements,
    load_knowledge,
    save_helper,
    save_knowledge,
)


@pytest.fixture
def temp_improvements_dir():
    """Create a temporary directory for improvements storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_discovery_helper():
    """Create a sample discovery helper."""
    return Helper(
        name="get_valid_products",
        category="discovery",
        code='def get_valid_products(df):\n    """List all valid product names."""\n    return sorted(df["Product"].unique().tolist())',
        description="List all valid product names in the dataset",
        triggered_by="test setup",
    )


@pytest.fixture
def sample_processing_helper():
    """Create a sample processing helper."""
    return Helper(
        name="calculate_total",
        category="processing",
        code='def calculate_total(df, product):\n    """Calculate total amount for a product."""\n    return df[df["Product"] == product]["Amount"].sum()',
        description="Calculate total amount for a product",
        triggered_by="test setup",
    )


class TestHelper:
    """Tests for the Helper dataclass."""

    def test_helper_creation(self):
        """Helper should be created with all required fields."""
        helper = Helper(
            name="test_func",
            category="discovery",
            code="def test_func(df): pass",
            description="A test function",
            triggered_by="unit test",
        )
        assert helper.name == "test_func"
        assert helper.category == "discovery"
        assert helper.code == "def test_func(df): pass"
        assert helper.description == "A test function"
        assert helper.triggered_by == "unit test"
        assert helper.created_at  # Should have a timestamp

    def test_helper_is_frozen(self):
        """Helper should be immutable."""
        helper = Helper(
            name="test",
            category="processing",
            code="def test(df): pass",
            description="test",
            triggered_by="test",
        )
        with pytest.raises((AttributeError, TypeError)):
            # Use setattr to avoid static type checker complaints
            setattr(helper, "name", "changed")


class TestImprovements:
    """Tests for the Improvements dataclass."""

    def test_empty_improvements(self):
        """Empty improvements should have empty helper tuple."""
        improvements = Improvements(helpers=())
        assert improvements.helpers == ()
        assert improvements.discovery_helpers == ()
        assert improvements.processing_helpers == ()

    def test_discovery_helpers_filter(
        self, sample_discovery_helper, sample_processing_helper
    ):
        """Should filter to only discovery helpers."""
        improvements = Improvements(
            helpers=(sample_discovery_helper, sample_processing_helper)
        )
        assert len(improvements.discovery_helpers) == 1
        assert improvements.discovery_helpers[0].name == "get_valid_products"

    def test_processing_helpers_filter(
        self, sample_discovery_helper, sample_processing_helper
    ):
        """Should filter to only processing helpers."""
        improvements = Improvements(
            helpers=(sample_discovery_helper, sample_processing_helper)
        )
        assert len(improvements.processing_helpers) == 1
        assert improvements.processing_helpers[0].name == "calculate_total"


class TestLoadImprovements:
    """Tests for load_improvements function."""

    def test_load_nonexistent_file(self, temp_improvements_dir):
        """Loading from nonexistent file should return empty improvements."""
        improvements = load_improvements(temp_improvements_dir)
        assert improvements.helpers == ()

    def test_load_existing_file(self, temp_improvements_dir):
        """Should load helpers from existing JSON file."""
        json_path = temp_improvements_dir / "improvements.json"
        data = {
            "helpers": [
                {
                    "name": "test_helper",
                    "category": "discovery",
                    "code": "def test_helper(df): return True",
                    "description": "A test helper",
                    "triggered_by": "test",
                    "created_at": "2024-01-01T00:00:00Z",
                }
            ]
        }
        json_path.write_text(json.dumps(data))

        improvements = load_improvements(temp_improvements_dir)

        assert len(improvements.helpers) == 1
        assert improvements.helpers[0].name == "test_helper"
        assert improvements.helpers[0].category == "discovery"

    def test_load_from_json_path(self, temp_improvements_dir):
        """Should load when given direct path to JSON file."""
        json_path = temp_improvements_dir / "improvements.json"
        data = {"helpers": []}
        json_path.write_text(json.dumps(data))

        improvements = load_improvements(json_path)
        assert improvements.helpers == ()


class TestSaveHelper:
    """Tests for save_helper function."""

    def test_save_new_helper(self, temp_improvements_dir, sample_discovery_helper):
        """Should save a new helper to the improvements file."""
        save_helper(sample_discovery_helper, temp_improvements_dir)

        improvements = load_improvements(temp_improvements_dir)
        assert len(improvements.helpers) == 1
        assert improvements.helpers[0].name == "get_valid_products"

    def test_save_creates_directory(self, temp_improvements_dir):
        """Should create directory if it doesn't exist."""
        nested_path = temp_improvements_dir / "nested" / "path"
        helper = Helper(
            name="test",
            category="discovery",
            code="def test(df): pass",
            description="test",
            triggered_by="test",
        )

        save_helper(helper, nested_path)

        assert (nested_path / "improvements.json").exists()

    def test_save_overwrites_existing(self, temp_improvements_dir):
        """Should replace helper with same name instead of duplicating."""
        helper_v1 = Helper(
            name="my_helper",
            category="discovery",
            code="def my_helper(df): return 1",
            description="Version 1",
            triggered_by="initial",
        )
        helper_v2 = Helper(
            name="my_helper",
            category="processing",
            code="def my_helper(df): return 2",
            description="Version 2",
            triggered_by="updated",
        )

        save_helper(helper_v1, temp_improvements_dir)
        save_helper(helper_v2, temp_improvements_dir)

        improvements = load_improvements(temp_improvements_dir)
        assert len(improvements.helpers) == 1
        assert improvements.helpers[0].description == "Version 2"
        assert improvements.helpers[0].category == "processing"

    def test_save_multiple_helpers(
        self, temp_improvements_dir, sample_discovery_helper, sample_processing_helper
    ):
        """Should accumulate multiple different helpers."""
        save_helper(sample_discovery_helper, temp_improvements_dir)
        save_helper(sample_processing_helper, temp_improvements_dir)

        improvements = load_improvements(temp_improvements_dir)
        assert len(improvements.helpers) == 2


class TestDeleteHelper:
    """Tests for delete_helper function."""

    def test_delete_existing_helper(
        self, temp_improvements_dir, sample_discovery_helper
    ):
        """Should delete an existing helper."""
        save_helper(sample_discovery_helper, temp_improvements_dir)

        result = delete_helper("get_valid_products", temp_improvements_dir)

        assert result is True
        improvements = load_improvements(temp_improvements_dir)
        assert len(improvements.helpers) == 0

    def test_delete_nonexistent_helper(self, temp_improvements_dir):
        """Should return False for nonexistent helper."""
        result = delete_helper("nonexistent", temp_improvements_dir)
        assert result is False


class TestExecHelpers:
    """Tests for exec_helpers function."""

    def test_exec_simple_helper(self):
        """Should execute helper code and return callable function."""
        helper = Helper(
            name="double",
            category="processing",
            code="def double(x):\n    return x * 2",
            description="Double a number",
            triggered_by="test",
        )
        improvements = Improvements(helpers=(helper,))

        functions = exec_helpers(improvements)

        assert "double" in functions
        assert functions["double"](5) == 10

    def test_exec_helper_with_pandas(self):
        """Should have pandas available in helper namespace."""
        helper = Helper(
            name="to_dataframe",
            category="processing",
            code="def to_dataframe(data):\n    return pd.DataFrame(data)",
            description="Convert to DataFrame",
            triggered_by="test",
        )
        improvements = Improvements(helpers=(helper,))

        functions = exec_helpers(improvements)

        result = functions["to_dataframe"]({"a": [1, 2], "b": [3, 4]})
        assert len(result) == 2

    def test_exec_helpers_can_call_each_other(self):
        """Helpers should be able to call other helpers."""
        helper1 = Helper(
            name="add_one",
            category="processing",
            code="def add_one(x):\n    return x + 1",
            description="Add one",
            triggered_by="test",
        )
        helper2 = Helper(
            name="add_two",
            category="processing",
            code="def add_two(x):\n    return add_one(add_one(x))",
            description="Add two by calling add_one twice",
            triggered_by="test",
        )
        improvements = Improvements(helpers=(helper1, helper2))

        functions = exec_helpers(improvements)

        assert functions["add_two"](5) == 7

    def test_exec_empty_improvements(self):
        """Should return empty dict for empty improvements."""
        improvements = Improvements(helpers=())
        functions = exec_helpers(improvements)
        assert functions == {}


class TestFormatHelpersForPrompt:
    """Tests for format_helpers_for_prompt function."""

    def test_format_empty(self):
        """Should return empty string for no helpers."""
        improvements = Improvements(helpers=())
        result = format_helpers_for_prompt(improvements)
        assert result == ""

    def test_format_discovery_only(self, sample_discovery_helper):
        """Should format discovery helpers correctly."""
        improvements = Improvements(helpers=(sample_discovery_helper,))

        result = format_helpers_for_prompt(improvements)

        assert "## Available Discovery Helpers" in result
        assert "get_valid_products(df, ...)" in result
        assert "List all valid product names" in result
        assert "Processing Helpers" not in result

    def test_format_processing_only(self, sample_processing_helper):
        """Should format processing helpers correctly."""
        improvements = Improvements(helpers=(sample_processing_helper,))

        result = format_helpers_for_prompt(improvements)

        assert "## Available Processing Helpers" in result
        assert "calculate_total(...)" in result
        assert "Calculate total amount" in result
        assert "Discovery Helpers" not in result

    def test_format_both_categories(
        self, sample_discovery_helper, sample_processing_helper
    ):
        """Should format both categories with proper sections."""
        improvements = Improvements(
            helpers=(sample_discovery_helper, sample_processing_helper)
        )

        result = format_helpers_for_prompt(improvements)

        assert "## Available Discovery Helpers" in result
        assert "## Available Processing Helpers" in result
        # Discovery should come before processing
        disc_pos = result.find("Discovery Helpers")
        proc_pos = result.find("Processing Helpers")
        assert disc_pos < proc_pos


class TestGetHelpersCodeBlock:
    """Tests for get_helpers_code_block function."""

    def test_empty_improvements(self):
        """Should return empty string for empty improvements."""
        improvements = Improvements(helpers=())
        result = get_helpers_code_block(improvements)
        assert result == ""

    def test_single_helper(self, sample_discovery_helper):
        """Should return code for single helper."""
        improvements = Improvements(helpers=(sample_discovery_helper,))

        result = get_helpers_code_block(improvements)

        assert "def get_valid_products(df):" in result

    def test_multiple_helpers(
        self, sample_discovery_helper, sample_processing_helper
    ):
        """Should join multiple helpers with newlines."""
        improvements = Improvements(
            helpers=(sample_discovery_helper, sample_processing_helper)
        )

        result = get_helpers_code_block(improvements)

        assert "def get_valid_products(df):" in result
        assert "def calculate_total(df, product):" in result
        assert "\n\n" in result  # Should be separated by double newlines


class TestKnowledgeEntry:
    """Tests for the KnowledgeEntry dataclass."""

    def test_knowledge_entry_creation(self):
        """KnowledgeEntry should be created with all required fields."""
        entry = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia",
            context="User clarified which countries are in APAC",
        )
        assert entry.key == "region_apac"
        assert entry.value == "Japan, Australia"
        assert entry.context == "User clarified which countries are in APAC"
        assert entry.created_at  # Should have a timestamp

    def test_knowledge_entry_is_frozen(self):
        """KnowledgeEntry should be immutable."""
        entry = KnowledgeEntry(
            key="test",
            value="test value",
            context="test context",
        )
        with pytest.raises((AttributeError, TypeError)):
            setattr(entry, "key", "changed")


class TestLoadKnowledge:
    """Tests for load_knowledge function."""

    def test_load_nonexistent_file(self, temp_improvements_dir):
        """Loading from nonexistent file should return empty tuple."""
        entries = load_knowledge(temp_improvements_dir)
        assert entries == ()

    def test_load_existing_file(self, temp_improvements_dir):
        """Should load knowledge entries from existing JSON file."""
        json_path = temp_improvements_dir / "knowledge.json"
        data = {
            "knowledge": [
                {
                    "key": "test_key",
                    "value": "test_value",
                    "context": "test context",
                    "created_at": "2024-01-01T00:00:00Z",
                }
            ]
        }
        json_path.write_text(json.dumps(data))

        entries = load_knowledge(temp_improvements_dir)

        assert len(entries) == 1
        assert entries[0].key == "test_key"
        assert entries[0].value == "test_value"
        assert entries[0].context == "test context"


class TestSaveKnowledge:
    """Tests for save_knowledge function."""

    def test_save_new_entry(self, temp_improvements_dir):
        """Should save a new knowledge entry."""
        entry = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia",
            context="User clarification",
        )

        save_knowledge(entry, temp_improvements_dir)

        entries = load_knowledge(temp_improvements_dir)
        assert len(entries) == 1
        assert entries[0].key == "region_apac"
        assert entries[0].value == "Japan, Australia"

    def test_save_creates_directory(self, temp_improvements_dir):
        """Should create directory if it doesn't exist."""
        nested_path = temp_improvements_dir / "nested" / "path"
        entry = KnowledgeEntry(
            key="test",
            value="test value",
            context="test",
        )

        save_knowledge(entry, nested_path)

        assert (nested_path / "knowledge.json").exists()

    def test_save_updates_existing_key(self, temp_improvements_dir):
        """Should replace entry with same key instead of duplicating."""
        entry_v1 = KnowledgeEntry(
            key="region_apac",
            value="Japan only",
            context="Initial clarification",
        )
        entry_v2 = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia, Korea",
            context="Updated clarification",
        )

        save_knowledge(entry_v1, temp_improvements_dir)
        save_knowledge(entry_v2, temp_improvements_dir)

        entries = load_knowledge(temp_improvements_dir)
        assert len(entries) == 1
        assert entries[0].value == "Japan, Australia, Korea"
        assert entries[0].context == "Updated clarification"

    def test_save_multiple_entries(self, temp_improvements_dir):
        """Should accumulate multiple different entries."""
        entry1 = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia",
            context="APAC definition",
        )
        entry2 = KnowledgeEntry(
            key="region_emea",
            value="UK, Germany",
            context="EMEA definition",
        )

        save_knowledge(entry1, temp_improvements_dir)
        save_knowledge(entry2, temp_improvements_dir)

        entries = load_knowledge(temp_improvements_dir)
        assert len(entries) == 2


class TestFormatKnowledgeForPrompt:
    """Tests for format_knowledge_for_prompt function."""

    def test_format_empty(self):
        """Should return empty string for no entries."""
        result = format_knowledge_for_prompt(())
        assert result == ""

    def test_format_single_entry(self):
        """Should format single entry correctly."""
        entries = (
            KnowledgeEntry(
                key="region_apac",
                value="Japan, Australia",
                context="User clarification",
            ),
        )

        result = format_knowledge_for_prompt(entries)

        assert "## Known Domain Knowledge" in result
        assert "- **region_apac**: Japan, Australia" in result

    def test_format_multiple_entries(self):
        """Should format multiple entries correctly."""
        entries = (
            KnowledgeEntry(key="region_apac", value="Japan, Australia", context="test"),
            KnowledgeEntry(key="threshold_low", value="< 10%", context="test"),
        )

        result = format_knowledge_for_prompt(entries)

        assert "## Known Domain Knowledge" in result
        assert "- **region_apac**: Japan, Australia" in result
        assert "- **threshold_low**: < 10%" in result
