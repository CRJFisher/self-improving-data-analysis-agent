"""Convert helpers to Claude API tool definitions.

This module handles:
- Extracting function signatures from helper code using AST
- Building JSON schemas for tool input parameters
- Creating ToolParam definitions for the Claude API
"""

import ast
from dataclasses import dataclass
from typing import Any

from anthropic.types import ToolParam

from src.memory.store import Helper, Improvements


@dataclass(frozen=True)
class HelperParameter:
    """A parameter extracted from a helper function signature."""

    name: str
    annotation: str | None  # e.g., "str", "int", "float"
    has_default: bool
    default_value: Any


@dataclass(frozen=True)
class HelperSignature:
    """Extracted signature from a helper function."""

    name: str
    parameters: tuple[HelperParameter, ...]
    docstring: str | None


def extract_helper_signature(helper: Helper) -> HelperSignature | None:
    """Extract function signature from helper code using ast.

    Parses the helper code to find the function definition and extract:
    - Function name (must match helper.name)
    - Parameters (names, types, defaults)
    - Docstring

    Returns None if parsing fails or no matching function found.
    """
    try:
        tree = ast.parse(helper.code)
    except SyntaxError:
        return None

    # Find the function definition matching the helper name
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == helper.name:
            return _extract_signature_from_funcdef(node)

    return None


def _extract_signature_from_funcdef(node: ast.FunctionDef) -> HelperSignature:
    """Extract signature from an AST FunctionDef node."""
    params: list[HelperParameter] = []

    # Get default values - they align with the LAST N arguments
    defaults = node.args.defaults
    num_defaults = len(defaults)
    num_args = len(node.args.args)

    for i, arg in enumerate(node.args.args):
        # Get annotation if present
        annotation: str | None = None
        if arg.annotation:
            annotation = _annotation_to_string(arg.annotation)

        # Check if this arg has a default value
        # Defaults align from the right: if 3 args and 1 default, only last has default
        default_index = i - (num_args - num_defaults)
        has_default = default_index >= 0
        default_value: Any = None

        if has_default:
            default_value = _extract_default_value(defaults[default_index])

        params.append(
            HelperParameter(
                name=arg.arg,
                annotation=annotation,
                has_default=has_default,
                default_value=default_value,
            )
        )

    docstring = ast.get_docstring(node)

    return HelperSignature(
        name=node.name,
        parameters=tuple(params),
        docstring=docstring,
    )


def _annotation_to_string(annotation: ast.expr) -> str:
    """Convert an AST annotation to a string."""
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Constant):
        return str(annotation.value)
    # For complex types, just use ast.unparse
    return ast.unparse(annotation)


def _extract_default_value(node: ast.expr) -> Any:
    """Extract a default value from an AST node."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        # Handle None, True, False
        if node.id == "None":
            return None
        if node.id == "True":
            return True
        if node.id == "False":
            return False
    # For complex defaults, return None (we just need to know it has a default)
    return None


# Mapping from Python type names to JSON schema types
PYTHON_TO_JSON_TYPE: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
}


def build_tool_input_schema(signature: HelperSignature) -> dict[str, Any]:
    """Build JSON schema for tool input from helper signature.

    Maps Python types to JSON schema types.
    Skips the 'df' parameter (provided implicitly).
    Parameters with defaults are not required.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param in signature.parameters:
        # Skip df parameter - it's provided implicitly
        if param.name == "df":
            continue

        # Determine JSON type
        json_type = "string"  # default
        if param.annotation:
            json_type = PYTHON_TO_JSON_TYPE.get(param.annotation, "string")

        properties[param.name] = {"type": json_type}

        # Add to required if no default
        if not param.has_default:
            required.append(param.name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def create_helper_tool(helper: Helper) -> ToolParam | None:
    """Create a Claude API tool definition from a Helper.

    Returns None if signature extraction fails.
    The tool name matches the helper function name directly.
    """
    signature = extract_helper_signature(helper)
    if signature is None:
        return None

    input_schema = build_tool_input_schema(signature)

    # Build description from helper description and docstring
    description = helper.description
    if signature.docstring:
        description = f"{description}\n\n{signature.docstring}"

    return {
        "name": helper.name,
        "description": description,
        "input_schema": input_schema,
    }


def get_helper_tools(improvements: Improvements) -> list[ToolParam]:
    """Generate tool definitions for all helpers.

    Filters out helpers that fail signature extraction.
    """
    tools: list[ToolParam] = []

    for helper in improvements.helpers:
        tool = create_helper_tool(helper)
        if tool is not None:
            tools.append(tool)

    return tools


def find_helper_by_name(improvements: Improvements, name: str) -> Helper | None:
    """Find a helper by name in improvements."""
    for helper in improvements.helpers:
        if helper.name == name:
            return helper
    return None
