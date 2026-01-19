"""Tests for the in-memory storage module."""

import pytest

from src.memory.store import (
    Helper,
    Improvements,
    KnowledgeEntry,
    PendingHelper,
    PendingImprovements,
    exec_helpers,
    format_helpers_for_prompt,
    format_knowledge_for_prompt,
    get_helpers_code_block,
    merge_improvements_with_pending,
    merge_knowledge,
)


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


class TestMergeImprovementsWithPending:
    """Tests for merge_improvements_with_pending function."""

    def test_merge_empty_pending(self, sample_discovery_helper):
        """Merging empty pending should return original improvements."""
        improvements = Improvements(helpers=(sample_discovery_helper,))
        pending = PendingImprovements(pending_helpers=())

        result = merge_improvements_with_pending(improvements, pending)

        assert len(result.helpers) == 1
        assert result.helpers[0].name == "get_valid_products"

    def test_merge_adds_new_helper(self, sample_discovery_helper, sample_processing_helper):
        """Merging should add new helpers."""
        improvements = Improvements(helpers=(sample_discovery_helper,))
        pending = PendingImprovements(
            pending_helpers=(PendingHelper(helper=sample_processing_helper, is_update=False),)
        )

        result = merge_improvements_with_pending(improvements, pending)

        assert len(result.helpers) == 2
        names = {h.name for h in result.helpers}
        assert "get_valid_products" in names
        assert "calculate_total" in names

    def test_merge_updates_existing_helper(self):
        """Merging should replace helper with same name."""
        original = Helper(
            name="my_helper",
            category="processing",
            code="def my_helper(): return 1",
            description="Original",
            triggered_by="test",
        )
        updated = Helper(
            name="my_helper",
            category="processing",
            code="def my_helper(): return 2",
            description="Updated",
            triggered_by="test",
        )
        improvements = Improvements(helpers=(original,))
        pending = PendingImprovements(
            pending_helpers=(PendingHelper(helper=updated, is_update=True),)
        )

        result = merge_improvements_with_pending(improvements, pending)

        assert len(result.helpers) == 1
        assert result.helpers[0].description == "Updated"
        assert "return 2" in result.helpers[0].code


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


class TestMergeKnowledge:
    """Tests for merge_knowledge function."""

    def test_merge_into_empty(self):
        """Should add entry to empty tuple."""
        existing: tuple[KnowledgeEntry, ...] = ()
        new_entry = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia",
            context="User clarification",
        )

        result = merge_knowledge(existing, new_entry)

        assert len(result) == 1
        assert result[0].key == "region_apac"

    def test_merge_adds_new_entry(self):
        """Should add new entry with different key."""
        existing = (
            KnowledgeEntry(key="region_apac", value="Japan, Australia", context="test"),
        )
        new_entry = KnowledgeEntry(
            key="region_emea",
            value="UK, Germany",
            context="test",
        )

        result = merge_knowledge(existing, new_entry)

        assert len(result) == 2
        keys = {e.key for e in result}
        assert "region_apac" in keys
        assert "region_emea" in keys

    def test_merge_updates_existing_key(self):
        """Should replace entry with same key."""
        existing = (
            KnowledgeEntry(key="region_apac", value="Japan only", context="initial"),
        )
        new_entry = KnowledgeEntry(
            key="region_apac",
            value="Japan, Australia, Korea",
            context="updated",
        )

        result = merge_knowledge(existing, new_entry)

        assert len(result) == 1
        assert result[0].value == "Japan, Australia, Korea"
        assert result[0].context == "updated"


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


class TestPendingImprovements:
    """Tests for PendingImprovements dataclass."""

    def test_empty_pending(self):
        """Empty pending should report no changes."""
        pending = PendingImprovements(pending_helpers=())
        assert pending.had_changes is False
        assert pending.helpers_created == ()
        assert pending.helpers_updated == ()

    def test_pending_with_new_helper(self, sample_discovery_helper):
        """Should track newly created helper."""
        pending = PendingImprovements(
            pending_helpers=(PendingHelper(helper=sample_discovery_helper, is_update=False),)
        )
        assert pending.had_changes is True
        assert "get_valid_products" in pending.helpers_created
        assert pending.helpers_updated == ()

    def test_pending_with_updated_helper(self, sample_processing_helper):
        """Should track updated helper."""
        pending = PendingImprovements(
            pending_helpers=(PendingHelper(helper=sample_processing_helper, is_update=True),)
        )
        assert pending.had_changes is True
        assert pending.helpers_created == ()
        assert "calculate_total" in pending.helpers_updated

    def test_all_helpers_property(self, sample_discovery_helper, sample_processing_helper):
        """all_helpers should return all helper objects."""
        pending = PendingImprovements(
            pending_helpers=(
                PendingHelper(helper=sample_discovery_helper, is_update=False),
                PendingHelper(helper=sample_processing_helper, is_update=True),
            )
        )
        helpers = pending.all_helpers
        assert len(helpers) == 2
        names = {h.name for h in helpers}
        assert "get_valid_products" in names
        assert "calculate_total" in names
