"""Resolve explicit GitHub Copilot credentials without importing runtime dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = ["COPILOT_GITHUB_TOKEN_ENV", "COPILOT_GITHUB_TOKEN_FILE_ENV", "configured_copilot_token"]

COPILOT_GITHUB_TOKEN_ENV = "COPILOT_GITHUB_TOKEN"  # noqa: S105 - environment variable name
COPILOT_GITHUB_TOKEN_FILE_ENV = f"{COPILOT_GITHUB_TOKEN_ENV}_FILE"


def configured_copilot_token(runtime_paths: RuntimePaths) -> tuple[str | None, str | None]:
    """Return the resolved token or the name of a configured source that couldn't supply one."""
    try:
        if (configured := runtime_paths.first_env_value((COPILOT_GITHUB_TOKEN_ENV,))) is not None:
            return configured[0], None
    except (OSError, RuntimeError, ValueError):
        # Path expansion/resolution can fail before the runtime helper tries to read the file.
        return None, COPILOT_GITHUB_TOKEN_FILE_ENV
    for name in (COPILOT_GITHUB_TOKEN_FILE_ENV, COPILOT_GITHUB_TOKEN_ENV):
        if name in runtime_paths.process_env or name in runtime_paths.env_file_values:
            return None, name
    return None, None
