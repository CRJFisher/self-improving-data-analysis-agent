"""Docker container lifecycle management for sandboxed execution."""

from dataclasses import dataclass
from pathlib import Path

import docker
from docker.errors import APIError, DockerException, ImageNotFound

# Constants for container configuration
DEFAULT_IMAGE = "ageemo-sandbox:latest"
DEFAULT_MEMORY_LIMIT = "128m"
DEFAULT_CPU_QUOTA = 50000
DEFAULT_TMPFS_SIZE = "32m"
DEFAULT_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class ContainerConfig:
    """Configuration for sandbox container."""

    image: str = DEFAULT_IMAGE
    mem_limit: str = DEFAULT_MEMORY_LIMIT
    cpu_quota: int = DEFAULT_CPU_QUOTA
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class ContainerResult:
    """Result from container execution."""

    exit_code: int
    logs: str
    timed_out: bool


def create_docker_client() -> docker.DockerClient:
    """Create a Docker client from environment.

    On macOS with Docker Desktop, the socket may be at ~/.docker/run/docker.sock
    instead of /var/run/docker.sock. This function checks both locations.
    """
    # First try the standard method
    try:
        client = docker.from_env()
        client.ping()
        return client
    except DockerException:
        pass

    # On macOS, try Docker Desktop socket location
    home = Path.home()
    macos_socket = home / ".docker" / "run" / "docker.sock"
    if macos_socket.exists():
        return docker.DockerClient(base_url=f"unix://{macos_socket}")

    # Fall back to standard method (will raise if Docker not available)
    return docker.from_env()


def ensure_image_exists(client: docker.DockerClient, image: str = DEFAULT_IMAGE) -> bool:
    """Check if the sandbox image exists.

    Args:
        client: Docker client instance
        image: Image name to check

    Returns:
        True if image exists, False otherwise
    """
    try:
        client.images.get(image)
        return True
    except ImageNotFound:
        return False


def run_sandboxed_container(
    client: docker.DockerClient,
    workspace_path: Path,
    config: ContainerConfig,
) -> ContainerResult:
    """Run code in a sandboxed Docker container.

    The workspace directory should contain:
    - input.parquet: The DataFrame
    - code.py: The user code

    After execution, workspace will contain:
    - output.json: The execution result

    Args:
        client: Docker client instance
        workspace_path: Path to directory with input files
        config: Container configuration

    Returns:
        ContainerResult with exit code, logs, and timeout status
    """
    container = None
    timed_out = False
    exit_code = -1
    logs = ""

    try:
        container = client.containers.run(
            image=config.image,
            volumes={
                str(workspace_path): {
                    "bind": "/workspace",
                    "mode": "rw",
                }
            },
            # Resource limits (DoS prevention)
            mem_limit=config.mem_limit,
            cpu_quota=config.cpu_quota,
            # Network isolation (prevent data exfiltration)
            network_disabled=True,
            # Security context (prevent privilege escalation)
            user="nobody",
            read_only=True,
            # Drop all Linux capabilities
            cap_drop=["ALL"],
            # Allow writing to /tmp only (required for some Python libs)
            tmpfs={"/tmp": f"rw,size={DEFAULT_TMPFS_SIZE},mode=1777"},
            # Run in background so we can apply timeout
            detach=True,
            # Don't auto-remove so we can get logs
            remove=False,
        )

        # Wait for completion with timeout
        result = container.wait(timeout=config.timeout_seconds)
        exit_code = result.get("StatusCode", -1)
        logs = container.logs().decode("utf-8")

    except APIError as e:
        if "timeout" in str(e).lower():
            timed_out = True
            logs = f"Container timed out after {config.timeout_seconds}s"
        else:
            logs = f"Docker API error: {e}"
    except Exception as e:
        # Timeout from wait() raises a generic exception
        if "timed out" in str(e).lower() or "timeout" in str(e).lower():
            timed_out = True
            logs = f"Container timed out after {config.timeout_seconds}s"
        else:
            logs = f"Container error: {e}"
    finally:
        # Guaranteed cleanup - never leave zombie containers
        if container is not None:
            try:
                container.kill()
            except APIError:
                pass  # Already stopped
            try:
                container.remove(force=True)
            except APIError:
                pass  # Already removed

    return ContainerResult(
        exit_code=exit_code,
        logs=logs,
        timed_out=timed_out,
    )
