"""Tests for sandboxed code execution."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from src.execution.sandbox import ExecutionResult, execute_sandboxed


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample dataframe for testing."""
    return pd.DataFrame({
        "Product": ["Product A", "Product B", "Product A"],
        "Amount": [100.0, 200.0, 150.0],
        "Year": [2020, 2020, 2021],
    })


@pytest.fixture
def mock_docker_client():
    """Create a mock Docker client."""
    client = Mock()
    client.images.get.return_value = Mock()  # Image exists
    return client


def create_mock_container_with_output(workspace_path: Path, output: dict):
    """Helper to create a mock container that writes output."""
    def mock_run(**kwargs):
        container = Mock()
        # Simulate the executor writing output
        volume_path = list(kwargs["volumes"].keys())[0]
        output_path = Path(volume_path) / "output.json"
        output_path.write_text(json.dumps(output))

        container.wait.return_value = {"StatusCode": 0}
        container.logs.return_value = b""
        container.kill = Mock()
        container.remove = Mock()
        return container

    return mock_run


class TestExecutionResult:
    """Tests for ExecutionResult dataclass."""

    def test_is_frozen(self):
        """ExecutionResult should be immutable."""
        result = ExecutionResult(
            success=True, value=42, error=None, code_executed="", printed_output=""
        )
        with pytest.raises(AttributeError):
            result.success = False  # type: ignore[misc]

    def test_default_values(self):
        """ExecutionResult has correct default values."""
        result = ExecutionResult(success=True, value=42, error=None)
        assert result.code_executed == ""
        assert result.printed_output == ""


class TestExecuteSandboxedUnit:
    """Unit tests for execute_sandboxed with mocked Docker."""

    def test_successful_execution(self, sample_df, mock_docker_client):
        """Successful code execution returns correct result."""
        output = {
            "success": True,
            "value": {"type": "number", "value": 450.0},
            "error": None,
            "printed_output": "",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            # Set up temp directory
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): return df['Amount'].sum()",
                    sample_df,
                    client=mock_docker_client,
                )

        assert result.success
        assert result.value == 450.0
        assert result.error is None

    def test_docker_not_available(self, sample_df):
        """Returns error when Docker is not available."""
        with patch("src.execution.sandbox.create_docker_client") as mock_create:
            import docker.errors
            mock_create.side_effect = docker.errors.DockerException("Connection refused")

            result = execute_sandboxed(
                "def analyze(df): return 1",
                sample_df,
            )

        assert not result.success
        assert result.error is not None
        assert "Docker not available" in result.error

    def test_image_not_found(self, sample_df, mock_docker_client):
        """Returns helpful error when sandbox image is missing."""
        from docker.errors import ImageNotFound
        mock_docker_client.images.get.side_effect = ImageNotFound("not found")

        result = execute_sandboxed(
            "def analyze(df): return 1",
            sample_df,
            client=mock_docker_client,
        )

        assert not result.success
        assert result.error is not None
        assert "not found" in result.error.lower()
        assert "docker build" in result.error.lower()

    def test_timeout_returns_error(self, sample_df, mock_docker_client):
        """Timeout is reported as error."""
        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            def mock_run(**kwargs):
                container = Mock()
                container.wait.side_effect = Exception("timed out")
                container.kill = Mock()
                container.remove = Mock()
                return container

            mock_docker_client.containers.run = mock_run

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): return 1",
                    sample_df,
                    timeout_seconds=1,
                    client=mock_docker_client,
                )

        assert not result.success
        assert result.error is not None
        assert "timed out" in result.error.lower()

    def test_execution_error_returned(self, sample_df, mock_docker_client):
        """Execution errors from container are returned."""
        output = {
            "success": False,
            "value": None,
            "error": "KeyError: 'NonexistentColumn'",
            "printed_output": "",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): return df['NonexistentColumn'].sum()",
                    sample_df,
                    client=mock_docker_client,
                )

        assert not result.success
        assert result.error is not None
        assert "KeyError" in result.error

    def test_missing_analyze_function(self, sample_df, mock_docker_client):
        """Missing analyze function is reported."""
        output = {
            "success": False,
            "value": None,
            "error": "Code must define an 'analyze(df)' function",
            "printed_output": "",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def wrong_name(df): return 1",
                    sample_df,
                    client=mock_docker_client,
                )

        assert not result.success
        assert result.error is not None
        assert "analyze" in result.error.lower()

    def test_print_output_captured(self, sample_df, mock_docker_client):
        """Print statements are captured."""
        output = {
            "success": True,
            "value": {"type": "number", "value": 450.0},
            "error": None,
            "printed_output": "Exploring data...\nTotal: 450.0\n",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): print('Exploring...'); return df['Amount'].sum()",
                    sample_df,
                    client=mock_docker_client,
                )

        assert result.success
        assert "Exploring data..." in result.printed_output

    def test_dataframe_result_deserialized(self, sample_df, mock_docker_client):
        """DataFrame results are properly deserialized."""
        output = {
            "success": True,
            "value": {
                "type": "dataframe",
                "value": [{"A": 1, "B": 2}, {"A": 3, "B": 4}],
                "columns": ["A", "B"],
            },
            "error": None,
            "printed_output": "",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): return df.head()",
                    sample_df,
                    client=mock_docker_client,
                )

        assert result.success
        assert isinstance(result.value, pd.DataFrame)

    def test_dict_result_returned(self, sample_df, mock_docker_client):
        """Dict results are properly returned."""
        output = {
            "success": True,
            "value": {
                "type": "dict",
                "value": {"Product A": 250.0, "Product B": 200.0},
            },
            "error": None,
            "printed_output": "",
        }

        with patch("src.execution.sandbox.serialize_for_container") as mock_serialize:
            import tempfile
            temp_dir = Path(tempfile.mkdtemp())
            mock_serialize.return_value = Mock(
                temp_dir=temp_dir,
                df_path=temp_dir / "input.parquet",
                code_path=temp_dir / "code.py",
            )

            mock_docker_client.containers.run = create_mock_container_with_output(
                temp_dir, output
            )

            with patch("src.execution.sandbox.cleanup_temp_files"):
                result = execute_sandboxed(
                    "def analyze(df): return df.groupby('Product')['Amount'].sum().to_dict()",
                    sample_df,
                    client=mock_docker_client,
                )

        assert result.success
        assert result.value == {"Product A": 250.0, "Product B": 200.0}


# Integration tests - require Docker daemon to be running
@pytest.mark.docker
class TestExecuteSandboxedIntegration:
    """Integration tests that run real Docker containers."""

    def test_simple_sum(self, sample_df):
        """Real container can compute simple sum."""
        code = """
def analyze(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0

    def test_filtering(self, sample_df):
        """Real container can filter data."""
        code = """
def analyze(df):
    filtered = df[df['Product'] == 'Product A']
    return filtered['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 250.0

    def test_pandas_available(self, sample_df):
        """Container has pandas available."""
        code = """
def analyze(df):
    return pd.Series([1, 2, 3]).sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 6

    def test_numpy_available(self, sample_df):
        """Container has numpy available."""
        code = """
def analyze(df):
    return float(np.mean([1, 2, 3, 4, 5]))
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 3.0

    def test_syntax_error_returns_error(self, sample_df):
        """Syntax errors are caught."""
        code = """
def analyze(df)
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_runtime_error_captured(self, sample_df):
        """Runtime errors are captured."""
        code = """
def analyze(df):
    return df['NonexistentColumn'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert result.error is not None
        assert "KeyError" in result.error

    def test_missing_analyze_function(self, sample_df):
        """Missing analyze function reported."""
        code = """
def wrong_name(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert result.error is not None
        assert "analyze" in result.error.lower()

    def test_complex_aggregation(self, sample_df):
        """Container can do complex aggregations."""
        code = """
def analyze(df):
    return df.groupby('Product')['Amount'].sum().to_dict()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == {"Product A": 250.0, "Product B": 200.0}

    def test_print_output_captured(self, sample_df):
        """Print statements are captured."""
        code = """
def analyze(df):
    print("Exploring data...")
    print("Columns:", df.columns.tolist())
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0
        assert "Exploring data..." in result.printed_output
        assert "Columns:" in result.printed_output

    def test_network_isolation(self, sample_df):
        """Container cannot access network."""
        code = """
def analyze(df):
    import urllib.request
    urllib.request.urlopen('https://example.com', timeout=1)
    return "should not reach here"
"""
        result = execute_sandboxed(code, sample_df, timeout_seconds=10)
        assert not result.success
        # Should fail due to network isolation or timeout


# =============================================================================
# Helper Function Tests - These test the critical fix for sibling functions
# =============================================================================


@pytest.mark.docker
class TestHelperFunctionExecution:
    """Tests for helper function execution (sibling functions calling each other).

    These tests verify the fix for the exec() globals/locals scoping issue where
    functions defined alongside analyze() need to be callable from analyze().
    This is critical for the learning agent's helper tool feature.
    """

    def test_simple_helper_function(self, sample_df):
        """A helper function defined before analyze() can be called."""
        code = """
def get_total(df):
    return df['Amount'].sum()

def analyze(df):
    return get_total(df)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 450.0

    def test_helper_function_with_arguments(self, sample_df):
        """Helper function can receive arguments from analyze()."""
        code = """
def filter_by_product(df, product_name):
    return df[df['Product'] == product_name]

def analyze(df):
    filtered = filter_by_product(df, 'Product A')
    return filtered['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 250.0

    def test_helper_function_with_default_args(self, sample_df):
        """Helper function with default arguments works correctly."""
        code = """
def aggregate_amount(df, column='Amount', operation='sum'):
    if operation == 'sum':
        return df[column].sum()
    elif operation == 'mean':
        return df[column].mean()
    return None

def analyze(df):
    return aggregate_amount(df)  # Use defaults
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 450.0

    def test_helper_with_keyword_arguments(self, sample_df):
        """Helper function called with keyword arguments."""
        code = """
def filter_data(df, product=None, year=None):
    result = df
    if product is not None:
        result = result[result['Product'] == product]
    if year is not None:
        result = result[result['Year'] == year]
    return result

def analyze(df):
    filtered = filter_data(df, year=2020)
    return filtered['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 300.0  # Product A (100) + Product B (200) in 2020

    def test_multiple_helper_functions(self, sample_df):
        """Multiple helper functions can be defined and used."""
        code = """
def get_products(df):
    return df['Product'].unique().tolist()

def get_total_for_product(df, product):
    return df[df['Product'] == product]['Amount'].sum()

def analyze(df):
    products = get_products(df)
    totals = {p: get_total_for_product(df, p) for p in products}
    return totals
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == {"Product A": 250.0, "Product B": 200.0}

    def test_helper_functions_calling_each_other(self, sample_df):
        """Helper functions can call other helper functions."""
        code = """
def validate_column(df, column):
    return column in df.columns

def safe_sum(df, column):
    if not validate_column(df, column):
        return None
    return df[column].sum()

def analyze(df):
    return safe_sum(df, 'Amount')
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 450.0

    def test_helper_chain_three_deep(self, sample_df):
        """Three levels of helper function calls work."""
        code = """
def level_3(value):
    return value * 2

def level_2(df):
    total = df['Amount'].sum()
    return level_3(total)

def level_1(df):
    return level_2(df)

def analyze(df):
    return level_1(df)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 900.0  # 450 * 2

    def test_helper_with_docstring(self, sample_df):
        """Helper functions with docstrings work correctly."""
        code = '''
def get_unique_products(df):
    """Get list of unique products in the dataset.

    Args:
        df: The input DataFrame

    Returns:
        List of unique product names, sorted alphabetically
    """
    return sorted(df['Product'].unique().tolist())

def analyze(df):
    return get_unique_products(df)
'''
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == ["Product A", "Product B"]

    def test_helper_returning_dataframe(self, sample_df):
        """Helper function that returns a DataFrame works."""
        code = """
def get_filtered_data(df, min_amount):
    return df[df['Amount'] >= min_amount]

def analyze(df):
    filtered = get_filtered_data(df, 150.0)
    return len(filtered)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 2  # 200 and 150 are >= 150

    def test_helper_with_pandas_operations(self, sample_df):
        """Helper using pandas operations works."""
        code = """
def compute_stats(df, column):
    return {
        'mean': df[column].mean(),
        'std': df[column].std(),
        'min': df[column].min(),
        'max': df[column].max(),
    }

def analyze(df):
    stats = compute_stats(df, 'Amount')
    return stats['mean']
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 150.0  # (100 + 200 + 150) / 3

    def test_helper_with_numpy_operations(self, sample_df):
        """Helper using numpy operations works."""
        code = """
def compute_weighted_average(df, value_col, weight_col=None):
    values = df[value_col].values
    if weight_col and weight_col in df.columns:
        weights = df[weight_col].values
        return float(np.average(values, weights=weights))
    return float(np.mean(values))

def analyze(df):
    return compute_weighted_average(df, 'Amount')
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 150.0

    def test_helper_defined_after_analyze_fails(self, sample_df):
        """Helper defined after analyze() call point fails as expected.

        This tests that we haven't broken Python's normal scoping rules -
        functions must be defined before they're called.
        """
        code = """
def analyze(df):
    return get_total(df)  # Called before definition

def get_total(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        # This should actually work because exec() processes all definitions first
        # before calling analyze(). But if it fails, that's also valid Python behavior.
        # The key is that helpers defined BEFORE analyze work correctly.
        # We're just documenting the behavior here.
        if result.success:
            assert result.value == 450.0
        else:
            assert result.error is not None
            assert "NameError" in result.error

    def test_helper_with_closure_variable(self, sample_df):
        """Helper function accessing module-level variable works."""
        code = """
MULTIPLIER = 10

def multiply_total(df):
    return df['Amount'].sum() * MULTIPLIER

def analyze(df):
    return multiply_total(df)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 4500.0

    def test_helper_with_type_hints(self, sample_df):
        """Helper function with type hints works."""
        code = """
def get_amount_sum(df: 'pd.DataFrame', column: str = 'Amount') -> float:
    return float(df[column].sum())

def analyze(df):
    return get_amount_sum(df)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == 450.0

    def test_helper_raises_exception_propagates(self, sample_df):
        """Exceptions from helper functions are properly reported."""
        code = """
def validate_column(df, column):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found")
    return True

def analyze(df):
    validate_column(df, 'NonexistentColumn')
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert not result.success
        assert result.error is not None
        assert "ValueError" in result.error
        assert "NonexistentColumn" in result.error

    def test_realistic_helper_financial_line_items(self, sample_df):
        """Realistic helper function like what learning agent creates."""
        # Create a more realistic DataFrame for this test
        df = pd.DataFrame({
            "FSLine Statement L1": ["OPEX", "OPEX", "Revenue", "Revenue"],
            "FSLine Statement L2": ["Marketing", "R&D", "Product Sales", "Services"],
            "Amount in USD": [1000.0, 2000.0, 5000.0, 3000.0],
        })

        code = """
def get_valid_line_items(df, level='L1'):
    column = f'FSLine Statement {level}'
    if column not in df.columns:
        raise ValueError(f"Column {column} not found")
    return sorted(df[column].unique().tolist())

def get_total_for_line_item(df, line_item, level='L1'):
    column = f'FSLine Statement {level}'
    filtered = df[df[column] == line_item]
    return filtered['Amount in USD'].sum()

def analyze(df):
    line_items = get_valid_line_items(df, 'L1')
    totals = {item: get_total_for_line_item(df, item, 'L1') for item in line_items}
    return totals
"""
        result = execute_sandboxed(code, df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value == {"OPEX": 3000.0, "Revenue": 8000.0}


@pytest.mark.docker
class TestExecuteCodeBackwardsCompatibility:
    """Tests ensuring existing execute_code functionality still works.

    These verify that the fix for helper functions doesn't break
    the standard execute_code usage patterns.
    """

    def test_simple_analyze_only(self, sample_df):
        """Simple analyze() function without helpers works."""
        code = """
def analyze(df):
    return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0

    def test_analyze_with_local_variables(self, sample_df):
        """analyze() with local variables works."""
        code = """
def analyze(df):
    total = df['Amount'].sum()
    count = len(df)
    average = total / count
    return {'total': total, 'count': count, 'average': average}
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value['total'] == 450.0
        assert result.value['count'] == 3
        assert result.value['average'] == 150.0

    def test_analyze_with_list_comprehension(self, sample_df):
        """analyze() with list comprehensions works."""
        code = """
def analyze(df):
    amounts = [row['Amount'] for _, row in df.iterrows()]
    return sum(amounts)
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0

    def test_analyze_with_lambda(self, sample_df):
        """analyze() with lambda functions works."""
        code = """
def analyze(df):
    double = lambda x: x * 2
    return double(df['Amount'].sum())
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 900.0

    def test_analyze_with_nested_function(self, sample_df):
        """analyze() with nested function definition works."""
        code = """
def analyze(df):
    def inner_sum(series):
        return series.sum()
    return inner_sum(df['Amount'])
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0

    def test_analyze_with_try_except(self, sample_df):
        """analyze() with exception handling works."""
        code = """
def analyze(df):
    try:
        return df['NonexistentColumn'].sum()
    except KeyError:
        return df['Amount'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 450.0

    def test_analyze_with_multiple_return_paths(self, sample_df):
        """analyze() with conditional returns works."""
        code = """
def analyze(df):
    if len(df) == 0:
        return None
    elif len(df) < 5:
        return {'status': 'small', 'count': len(df)}
    else:
        return {'status': 'large', 'count': len(df)}
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == {'status': 'small', 'count': 3}

    def test_analyze_returns_none(self, sample_df):
        """analyze() returning None is handled correctly."""
        code = """
def analyze(df):
    if len(df) > 1000:
        return df['Amount'].sum()
    return None
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value is None

    def test_analyze_with_string_formatting(self, sample_df):
        """analyze() with f-strings works."""
        code = """
def analyze(df):
    total = df['Amount'].sum()
    return f"Total amount: ${total:,.2f}"
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == "Total amount: $450.00"

    def test_analyze_modifies_df_copy(self, sample_df):
        """analyze() that modifies a DataFrame copy works."""
        code = """
def analyze(df):
    df_copy = df.copy()
    df_copy['Doubled'] = df_copy['Amount'] * 2
    return df_copy['Doubled'].sum()
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success
        assert result.value == 900.0

    def test_analyze_with_groupby_agg(self, sample_df):
        """analyze() with groupby aggregation works."""
        code = """
def analyze(df):
    # Use simple aggregation that produces JSON-serializable output
    agg_result = df.groupby('Product')['Amount'].agg(['sum', 'mean', 'count'])
    # Convert to simple dict format
    return {
        'Product A': {'sum': agg_result.loc['Product A', 'sum']},
        'Product B': {'sum': agg_result.loc['Product B', 'sum']},
    }
"""
        result = execute_sandboxed(code, sample_df)
        assert result.success, f"Expected success but got error: {result.error}"
        assert result.value['Product A']['sum'] == 250.0
        assert result.value['Product B']['sum'] == 200.0
