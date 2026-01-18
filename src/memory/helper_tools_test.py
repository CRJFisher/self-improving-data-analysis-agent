"""Tests for helper-to-tool conversion module."""


from src.memory.helper_tools import (
    HelperParameter,
    HelperSignature,
    build_tool_input_schema,
    create_helper_tool,
    extract_helper_signature,
    find_helper_by_name,
    get_helper_tools,
)
from src.memory.store import Helper, Improvements


def make_helper(
    name: str = "test_helper",
    code: str = "def test_helper(df):\n    return df",
    description: str = "Test helper",
    category: str = "discovery",
) -> Helper:
    """Create a test helper."""
    return Helper(
        name=name,
        category=category,  # type: ignore[arg-type]
        code=code,
        description=description,
        triggered_by="test",
    )


# =============================================================================
# extract_helper_signature tests
# =============================================================================


class TestExtractHelperSignature:
    def test_simple_function_no_params(self) -> None:
        """Should extract signature from helper with only df param."""
        helper = make_helper(
            name="get_products",
            code='def get_products(df):\n    """List all products."""\n    return df["Product"].unique()',
        )
        sig = extract_helper_signature(helper)

        assert sig is not None
        assert sig.name == "get_products"
        assert len(sig.parameters) == 1
        assert sig.parameters[0].name == "df"
        assert sig.docstring == "List all products."

    def test_function_with_extra_params(self) -> None:
        """Should extract all parameters."""
        helper = make_helper(
            name="filter_by_product",
            code="def filter_by_product(df, product, year):\n    return df",
        )
        sig = extract_helper_signature(helper)

        assert sig is not None
        assert len(sig.parameters) == 3
        assert sig.parameters[0].name == "df"
        assert sig.parameters[1].name == "product"
        assert sig.parameters[2].name == "year"

    def test_function_with_type_hints(self) -> None:
        """Should extract type annotations."""
        helper = make_helper(
            name="calc",
            code="def calc(df, threshold: float, name: str) -> float:\n    return 0.0",
        )
        sig = extract_helper_signature(helper)

        assert sig is not None
        assert sig.parameters[1].annotation == "float"
        assert sig.parameters[2].annotation == "str"

    def test_function_with_defaults(self) -> None:
        """Should detect parameters with defaults."""
        helper = make_helper(
            name="filter_data",
            code='def filter_data(df, limit: int = 10, name: str = "default"):\n    return df',
        )
        sig = extract_helper_signature(helper)

        assert sig is not None
        assert sig.parameters[0].has_default is False  # df
        assert sig.parameters[1].has_default is True  # limit
        assert sig.parameters[1].default_value == 10
        assert sig.parameters[2].has_default is True  # name
        assert sig.parameters[2].default_value == "default"

    def test_invalid_code_returns_none(self) -> None:
        """Should return None for invalid Python code."""
        helper = make_helper(code="not valid python {{{")
        sig = extract_helper_signature(helper)

        assert sig is None

    def test_no_function_returns_none(self) -> None:
        """Should return None if no function definition found."""
        helper = make_helper(code="x = 1 + 2")
        sig = extract_helper_signature(helper)

        assert sig is None

    def test_wrong_function_name_returns_none(self) -> None:
        """Should return None if function name doesn't match helper name."""
        helper = make_helper(
            name="expected_name",
            code="def different_name(df):\n    return df",
        )
        sig = extract_helper_signature(helper)

        assert sig is None


# =============================================================================
# build_tool_input_schema tests
# =============================================================================


class TestBuildToolInputSchema:
    def test_skips_df_parameter(self) -> None:
        """Should not include df in schema (provided implicitly)."""
        sig = HelperSignature(
            name="test",
            parameters=(
                HelperParameter("df", None, False, None),
                HelperParameter("product", "str", False, None),
            ),
            docstring=None,
        )
        schema = build_tool_input_schema(sig)

        assert "df" not in schema["properties"]
        assert "product" in schema["properties"]
        assert schema["required"] == ["product"]

    def test_maps_python_types_to_json_schema(self) -> None:
        """Should map Python types to JSON schema types."""
        sig = HelperSignature(
            name="test",
            parameters=(
                HelperParameter("df", None, False, None),
                HelperParameter("count", "int", False, None),
                HelperParameter("ratio", "float", False, None),
                HelperParameter("name", "str", False, None),
                HelperParameter("enabled", "bool", False, None),
            ),
            docstring=None,
        )
        schema = build_tool_input_schema(sig)

        assert schema["properties"]["count"]["type"] == "integer"
        assert schema["properties"]["ratio"]["type"] == "number"
        assert schema["properties"]["name"]["type"] == "string"
        assert schema["properties"]["enabled"]["type"] == "boolean"

    def test_defaults_to_string_for_unknown_types(self) -> None:
        """Parameters without type hints default to string."""
        sig = HelperSignature(
            name="test",
            parameters=(
                HelperParameter("df", None, False, None),
                HelperParameter("value", None, False, None),
            ),
            docstring=None,
        )
        schema = build_tool_input_schema(sig)

        assert schema["properties"]["value"]["type"] == "string"

    def test_optional_params_not_required(self) -> None:
        """Parameters with defaults should not be in required."""
        sig = HelperSignature(
            name="test",
            parameters=(
                HelperParameter("df", None, False, None),
                HelperParameter("required_param", "str", False, None),
                HelperParameter("optional_param", "str", True, "default"),
            ),
            docstring=None,
        )
        schema = build_tool_input_schema(sig)

        assert "required_param" in schema["required"]
        assert "optional_param" not in schema["required"]

    def test_empty_schema_for_df_only(self) -> None:
        """Should produce empty properties if only df param."""
        sig = HelperSignature(
            name="test",
            parameters=(HelperParameter("df", None, False, None),),
            docstring=None,
        )
        schema = build_tool_input_schema(sig)

        assert schema["properties"] == {}
        assert schema["required"] == []


# =============================================================================
# create_helper_tool tests
# =============================================================================


class TestCreateHelperTool:
    def test_creates_tool_with_helper_name(self) -> None:
        """Tool name should match helper name directly."""
        helper = make_helper(
            name="get_items",
            code="def get_items(df):\n    return df",
            description="Get all items",
        )
        tool = create_helper_tool(helper)

        assert tool is not None
        assert tool["name"] == "get_items"

    def test_includes_description(self) -> None:
        """Tool description should include helper description."""
        helper = make_helper(
            name="calc",
            code="def calc(df):\n    return df",
            description="Calculate something important",
        )
        tool = create_helper_tool(helper)

        assert tool is not None
        description = tool.get("description", "")
        assert isinstance(description, str)
        assert "Calculate something important" in description

    def test_includes_input_schema(self) -> None:
        """Tool should have input_schema from signature."""
        helper = make_helper(
            name="filter_by",
            code="def filter_by(df, product: str):\n    return df",
            description="Filter by product",
        )
        tool = create_helper_tool(helper)

        assert tool is not None
        assert "input_schema" in tool
        input_schema = tool["input_schema"]
        assert isinstance(input_schema, dict)
        properties = input_schema.get("properties", {})
        assert isinstance(properties, dict)
        assert "product" in properties

    def test_returns_none_for_invalid_helper(self) -> None:
        """Should return None if signature extraction fails."""
        helper = make_helper(code="invalid {{{ code")
        tool = create_helper_tool(helper)

        assert tool is None


# =============================================================================
# get_helper_tools tests
# =============================================================================


class TestGetHelperTools:
    def test_generates_tools_for_all_helpers(self) -> None:
        """Should generate tool for each valid helper."""
        improvements = Improvements(
            helpers=(
                make_helper(name="helper_a", code="def helper_a(df):\n    return df"),
                make_helper(name="helper_b", code="def helper_b(df):\n    return df"),
            )
        )
        tools = get_helper_tools(improvements)

        assert len(tools) == 2
        names = [t["name"] for t in tools]
        assert "helper_a" in names
        assert "helper_b" in names

    def test_filters_out_invalid_helpers(self) -> None:
        """Should skip helpers with invalid code."""
        improvements = Improvements(
            helpers=(
                make_helper(name="valid", code="def valid(df):\n    return df"),
                make_helper(name="invalid", code="bad code {{{"),
            )
        )
        tools = get_helper_tools(improvements)

        assert len(tools) == 1
        assert tools[0]["name"] == "valid"

    def test_empty_improvements(self) -> None:
        """Should return empty list for no helpers."""
        improvements = Improvements(helpers=())
        tools = get_helper_tools(improvements)

        assert tools == []


# =============================================================================
# find_helper_by_name tests
# =============================================================================


class TestFindHelperByName:
    def test_find_helper_by_name_found(self) -> None:
        """Should find helper by name."""
        helper = make_helper(name="target")
        improvements = Improvements(
            helpers=(
                make_helper(name="other"),
                helper,
            )
        )
        found = find_helper_by_name(improvements, "target")

        assert found is helper

    def test_find_helper_by_name_not_found(self) -> None:
        """Should return None if helper not found."""
        improvements = Improvements(helpers=(make_helper(name="other"),))
        found = find_helper_by_name(improvements, "missing")

        assert found is None
