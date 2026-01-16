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
