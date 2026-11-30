"""The GitHub Copilot route's settings, readable without the optional SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

from mindroom.providers.extra_kwargs import SECRET

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "COPILOT_GITHUB_TOKEN_ENV",
    "COPILOT_GITHUB_TOKEN_FILE_ENV",
    "GitHubCopilotEffort",
    "GitHubCopilotSettings",
    "configured_copilot_token",
]

COPILOT_GITHUB_TOKEN_ENV = "COPILOT_GITHUB_TOKEN"  # noqa: S105 - environment variable name
COPILOT_GITHUB_TOKEN_FILE_ENV = f"{COPILOT_GITHUB_TOKEN_ENV}_FILE"

GitHubCopilotEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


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


@dataclass(frozen=True, slots=True, kw_only=True)
class GitHubCopilotSettings:
    """Select the Copilot credential, runtime executable, and reasoning effort."""

    api_key: str | None = field(default=None, repr=False, metadata=SECRET)
    cli_path: str | None = None
    reasoning_effort: GitHubCopilotEffort | None = None

    def __post_init__(self) -> None:
        """Reject malformed credentials, executable paths, and unsupported reasoning efforts."""
        if self.cli_path is not None and (not isinstance(self.cli_path, str) or not self.cli_path.strip()):
            msg = "cli_path must be a non-blank string"
            raise ValueError(msg)
        if self.api_key is not None and not isinstance(self.api_key, str):
            msg = "api_key must be a string"
            raise ValueError(msg)
        efforts = get_args(GitHubCopilotEffort)
        if self.reasoning_effort is not None and self.reasoning_effort not in efforts:
            msg = f"reasoning_effort must be one of {', '.join(efforts)}"
            raise ValueError(msg)
