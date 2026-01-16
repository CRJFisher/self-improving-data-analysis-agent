"""Sandboxed code execution using Docker containers."""

from dataclasses import dataclass
from typing import Any

import docker
from docker.errors import DockerException
import pandas as pd

from src.execution.docker_runner import (
    ContainerConfig,
    create_docker_client,
    ensure_image_exists,
    run_sandboxed_container,
    DEFAULT_IMAGE,
)
from src.execution.serialization import (
    cleanup_temp_files,
    deserialize_result,
    serialize_for_container,
)

DEFAULT_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ExecutionResult:
    """Result of sandboxed code execution."""

    success: bool
    value: Any
    error: str | None
    code_executed: str = ""
    printed_output: str = ""


def execute_sandboxed(
    code: str,
    df: pd.DataFrame,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    client: docker.DockerClient | None = None,
) -> ExecutionResult:
    """Execute code in a sandboxed Docker container.

    The code must define an `analyze(df)` function that takes a DataFrame
    and returns the result.

    Security features:
    - Process isolation via Docker container
    - Memory limit: 128MB
    - CPU quota: 50% of one core
    - Network disabled (no internet access)
    - Read-only filesystem (except /tmp)
    - Runs as non-root user
    - All Linux capabilities dropped

    Args:
        code: Python code defining an analyze(df) function
        df: The DataFrame to pass to the analyze function
        timeout_seconds: Maximum execution time
        client: Optional Docker client (for testing injection)

    Returns:
        ExecutionResult with success status, value or error
    """
    if client is None:
        try:
            client = create_docker_client()
        except DockerException as e:
            return ExecutionResult(
                success=False,
                value=None,
                error=f"Docker not available: {e}",
                code_executed=code,
            )

    # Verify image exists
    if not ensure_image_exists(client):
        return ExecutionResult(
            success=False,
            value=None,
            error=(
                f"Sandbox image '{DEFAULT_IMAGE}' not found. "
                f"Build it with: docker build -t {DEFAULT_IMAGE} docker/sandbox/"
            ),
            code_executed=code,
        )

    # Serialize data for container
    serialized = serialize_for_container(df, code)

    try:
        config = ContainerConfig(timeout_seconds=timeout_seconds)

        # Run container
        container_result = run_sandboxed_container(
            client=client,
            workspace_path=serialized.temp_dir,
            config=config,
        )

        if container_result.timed_out:
            return ExecutionResult(
                success=False,
                value=None,
                error="Code execution timed out",
                code_executed=code,
                printed_output="",
            )

        # Read result from output file
        output_path = serialized.temp_dir / "output.json"
        if not output_path.exists():
            return ExecutionResult(
                success=False,
                value=None,
                error=f"Container failed to produce output. Logs: {container_result.logs}",
                code_executed=code,
            )

        result_data = deserialize_result(output_path)

        return ExecutionResult(
            success=result_data.get("success", False),
            value=result_data.get("value"),
            error=result_data.get("error"),
            code_executed=code,
            printed_output=result_data.get("printed_output", ""),
        )

    finally:
        # Always clean up temp files
        cleanup_temp_files(serialized)
