"""Pytest configuration for e2e tests directory."""

import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import anthropic
from docker.errors import DockerException
import pytest

# Add project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.execution.docker_runner import create_docker_client  # noqa: E402


def is_docker_available() -> bool:
    """Check if Docker daemon is accessible."""
    try:
        client = create_docker_client()
        client.ping()
        return True
    except (DockerException, Exception):
        return False


# Check Docker availability at collection time
def pytest_collection_modifyitems(config, items):
    """Skip all tests marked with 'docker' if Docker is not available."""
    if is_docker_available():
        return

    skip_docker = pytest.mark.skip(
        reason="Docker daemon not available. Ensure Docker Desktop is running "
        "and DOCKER_HOST is set correctly."
    )
    for item in items:
        if "docker" in item.keywords:
            item.add_marker(skip_docker)


@pytest.fixture
def client() -> anthropic.Anthropic:
    """Create Anthropic client."""
    return anthropic.Anthropic()


@pytest.fixture
def temp_improvements_dir() -> Iterator[Path]:
    """Create a temporary directory for improvements."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)
