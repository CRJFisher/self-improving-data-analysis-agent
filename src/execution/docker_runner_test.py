"""Tests for Docker container lifecycle management."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from src.execution.docker_runner import (
    ContainerConfig,
    ContainerResult,
    DEFAULT_IMAGE,
    ensure_image_exists,
    run_sandboxed_container,
)


class TestContainerConfig:
    """Tests for ContainerConfig dataclass."""

    def test_default_values(self):
        """Has sensible default values."""
        config = ContainerConfig()
        assert config.image == "ageemo-sandbox:latest"
        assert config.mem_limit == "128m"
        assert config.cpu_quota == 50000
        assert config.timeout_seconds == 30

    def test_is_frozen(self):
        """Is immutable (frozen)."""
        config = ContainerConfig()
        with pytest.raises(AttributeError):
            config.image = "other:image"  # type: ignore[misc]

    def test_custom_values(self):
        """Accepts custom configuration values."""
        config = ContainerConfig(
            image="custom:image",
            mem_limit="256m",
            cpu_quota=100000,
            timeout_seconds=60,
        )
        assert config.image == "custom:image"
        assert config.mem_limit == "256m"
        assert config.cpu_quota == 100000
        assert config.timeout_seconds == 60


class TestContainerResult:
    """Tests for ContainerResult dataclass."""

    def test_is_frozen(self):
        """Is immutable (frozen)."""
        result = ContainerResult(exit_code=0, logs="", timed_out=False)
        with pytest.raises(AttributeError):
            result.exit_code = 1  # type: ignore[misc]


class TestEnsureImageExists:
    """Tests for ensure_image_exists function."""

    def test_returns_true_when_image_exists(self):
        """Returns True when image is found."""
        mock_client = Mock()
        mock_client.images.get.return_value = Mock()

        result = ensure_image_exists(mock_client, "test:image")

        assert result is True
        mock_client.images.get.assert_called_once_with("test:image")

    def test_returns_false_when_image_not_found(self):
        """Returns False when image is not found."""
        from docker.errors import ImageNotFound

        mock_client = Mock()
        mock_client.images.get.side_effect = ImageNotFound("not found")

        result = ensure_image_exists(mock_client, "missing:image")

        assert result is False

    def test_uses_default_image(self):
        """Uses default image name when not specified."""
        mock_client = Mock()
        mock_client.images.get.return_value = Mock()

        ensure_image_exists(mock_client)

        mock_client.images.get.assert_called_once_with(DEFAULT_IMAGE)


class TestRunSandboxedContainer:
    """Tests for run_sandboxed_container function."""

    @pytest.fixture
    def mock_client(self):
        """Create a mock Docker client."""
        return Mock()

    @pytest.fixture
    def mock_container(self):
        """Create a mock container."""
        container = Mock()
        container.wait.return_value = {"StatusCode": 0}
        container.logs.return_value = b"Container output"
        return container

    def test_successful_execution(self, mock_client, mock_container, tmp_path: Path):
        """Successful execution returns exit code 0."""
        mock_client.containers.run.return_value = mock_container

        result = run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        assert result.exit_code == 0
        assert result.timed_out is False
        assert "Container output" in result.logs

    def test_container_security_settings(self, mock_client, mock_container, tmp_path: Path):
        """Container is created with proper security settings."""
        mock_client.containers.run.return_value = mock_container

        run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        # Verify containers.run was called with security settings
        call_kwargs = mock_client.containers.run.call_args.kwargs

        assert call_kwargs["network_disabled"] is True
        assert call_kwargs["user"] == "nobody"
        assert call_kwargs["read_only"] is True
        assert call_kwargs["cap_drop"] == ["ALL"]
        assert call_kwargs["mem_limit"] == "128m"
        assert call_kwargs["cpu_quota"] == 50000
        assert "/tmp" in call_kwargs["tmpfs"]

    def test_volume_mounting(self, mock_client, mock_container, tmp_path: Path):
        """Mounts workspace directory correctly."""
        mock_client.containers.run.return_value = mock_container

        run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        call_kwargs = mock_client.containers.run.call_args.kwargs
        expected_volume = {str(tmp_path): {"bind": "/workspace", "mode": "rw"}}
        assert call_kwargs["volumes"] == expected_volume

    def test_timeout_handling(self, mock_client, tmp_path: Path):
        """Handles timeout gracefully."""
        mock_container = Mock()
        mock_container.wait.side_effect = Exception("timed out waiting")
        mock_container.kill = Mock()
        mock_container.remove = Mock()
        mock_client.containers.run.return_value = mock_container

        result = run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(timeout_seconds=1),
        )

        assert result.timed_out is True
        assert "timed out" in result.logs.lower()

    def test_cleanup_on_success(self, mock_client, mock_container, tmp_path: Path):
        """Removes container after successful execution."""
        mock_client.containers.run.return_value = mock_container

        run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        mock_container.remove.assert_called_once_with(force=True)

    def test_cleanup_on_failure(self, mock_client, tmp_path: Path):
        """Removes container even after failure."""
        mock_container = Mock()
        mock_container.wait.side_effect = Exception("some error")
        mock_container.kill = Mock()
        mock_container.remove = Mock()
        mock_client.containers.run.return_value = mock_container

        run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        mock_container.remove.assert_called_once_with(force=True)

    def test_nonzero_exit_code(self, mock_client, tmp_path: Path):
        """Handles non-zero exit codes."""
        mock_container = Mock()
        mock_container.wait.return_value = {"StatusCode": 1}
        mock_container.logs.return_value = b"Error output"
        mock_client.containers.run.return_value = mock_container

        result = run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(),
        )

        assert result.exit_code == 1
        assert result.timed_out is False
        assert "Error output" in result.logs

    def test_uses_config_image(self, mock_client, mock_container, tmp_path: Path):
        """Uses image from config."""
        mock_client.containers.run.return_value = mock_container

        run_sandboxed_container(
            client=mock_client,
            workspace_path=tmp_path,
            config=ContainerConfig(image="custom:image"),
        )

        call_kwargs = mock_client.containers.run.call_args.kwargs
        assert call_kwargs["image"] == "custom:image"
