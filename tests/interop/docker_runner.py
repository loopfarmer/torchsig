"""Helpers for discovering host RF decoders and running Docker-pinned interop containers."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

DEFAULT_INTEROP_IMAGE = "torchsig-interop:24.04"
_HOST_TOOLS = (
    "docker",
    "ffmpeg",
    "sox",
    "gnuradio-companion",
    "grcc",
    "redsea",
    "tshark",
    "dump1090",
    "gnss-sdr",
    "rtl_433",
    "ais-catcher",
    "ns3",
    "piper",
    "lms",
    "ollama",
)


def docker_available(timeout_s: float = 3.0) -> bool:
    """Return True if the Docker CLI exists and the daemon responds."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0 and bool(proc.stdout.strip())


def image_available(tag: str = DEFAULT_INTEROP_IMAGE, timeout_s: float = 3.0) -> bool:
    """Return True if the requested Docker image tag is present locally."""
    docker_bin = shutil.which("docker")
    if docker_bin is None or not docker_available(timeout_s=timeout_s):
        return False
    try:
        proc = subprocess.run(
            [docker_bin, "image", "inspect", tag],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def get_interop_tool_status(image_tag: str = DEFAULT_INTEROP_IMAGE) -> dict[str, Any]:
    """Return an honest inventory of host CLI tools and Docker interop image readiness."""
    tools = {name: shutil.which(name) for name in _HOST_TOOLS}
    daemon_up = docker_available()
    return {
        "docker_daemon_running": daemon_up,
        "interop_image_tag": image_tag,
        "interop_image_present": image_available(image_tag) if daemon_up else False,
        "host_tools": {k: (v is not None) for k, v in tools.items()},
        "host_tool_paths": {k: v for k, v in tools.items() if v is not None},
    }


def run_in_interop_container(
    command: Sequence[str],
    *,
    workdir_mount: Path,
    image_tag: str = DEFAULT_INTEROP_IMAGE,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a command inside the pinned interop container mounting ``workdir_mount`` at ``/workspace``."""
    if not docker_available():
        raise RuntimeError("Docker daemon is not running; cannot execute interop container")
    if not image_available(image_tag):
        raise RuntimeError(f"Docker image {image_tag!r} is not built locally; build from docker/interop.Dockerfile")
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{workdir_mount.resolve()}:/workspace",
        "-w",
        "/workspace",
        image_tag,
        *command,
    ]
    return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout_s)
