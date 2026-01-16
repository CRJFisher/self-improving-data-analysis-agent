from src.agent.user_interaction import get_tools, TOOL_NAMES


def test_get_tools_returns_list() -> None:
    """get_tools should return a list of tool definitions."""
    tools = get_tools()

    assert isinstance(tools, list)
    assert len(tools) > 0


def test_each_tool_has_required_fields() -> None:
    """Each tool should have name, description, and input_schema."""
    tools = get_tools()

    for tool in tools:
        assert "name" in tool, f"Tool missing name: {tool}"
        assert "description" in tool, f"Tool {tool.get('name')} missing description"
        assert "input_schema" in tool, f"Tool {tool.get('name')} missing input_schema"


def test_input_schema_is_valid_json_schema() -> None:
    """Each tool's input_schema should be a valid JSON schema object."""
    tools = get_tools()

    for tool in tools:
        schema = tool["input_schema"]
        assert schema.get("type") == "object", f"Tool {tool['name']} schema type must be 'object'"
        assert "properties" in schema, f"Tool {tool['name']} schema missing properties"
        assert "required" in schema, f"Tool {tool['name']} schema missing required"


def test_expected_tools_defined() -> None:
    """All expected tools should be defined."""
    tools = get_tools()
    tool_names = {tool["name"] for tool in tools}

    # Single tool design - only execute_code
    expected = {"execute_code"}
    assert expected == tool_names


def test_execute_code_has_code_property() -> None:
    """execute_code tool should require a code parameter."""
    tools = get_tools()
    execute_code = next(t for t in tools if t["name"] == "execute_code")

    schema = execute_code["input_schema"]
    properties = schema.get("properties")
    required = schema.get("required")
    assert isinstance(properties, dict) and "code" in properties
    assert isinstance(required, list) and "code" in required


def test_tool_names_constant() -> None:
    """TOOL_NAMES constant should list all tool names."""
    tools = get_tools()
    tool_names = {tool["name"] for tool in tools}

    assert set(TOOL_NAMES) == tool_names
