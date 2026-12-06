"""Runtime context helpers for installed MindRoom services."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.constants import subprocess_path_with_prepends

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = ["resolve_service_environment"]

_USER_PATH_ENTRIES = (
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".cargo" / "bin"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
    "/usr/sbin",
    "/sbin",
)


def resolve_service_environment(uv_path: Path, runtime_paths: RuntimePaths) -> dict[str, str]:
    """Resolve the runtime path environment captured by installed services."""
    if not runtime_paths.config_path.exists():
        msg = (
            f"No config.yaml found at {runtime_paths.config_path}. "
            "Run `mindroom config init` to create one before installing the service."
        )
        raise ValueError(msg)

    path = subprocess_path_with_prepends(
        runtime_paths.process_env.get("PATH"),
        prepend_entries=(str(uv_path.parent), *_USER_PATH_ENTRIES),
    )
    if path is None:
        path = ""

    service_environment = {
        "MINDROOM_CONFIG_PATH": str(runtime_paths.config_path),
        "MINDROOM_STORAGE_PATH": str(runtime_paths.storage_root),
        "NO_COLOR": "1",
        "PATH": path,
    }
    # An empty export is intentional even with no writable .env, and contains no secret to put in the unit.
    if runtime_paths.process_env.get("MINDROOM_API_KEY") == "":
        service_environment["MINDROOM_API_KEY"] = ""
    return service_environment
