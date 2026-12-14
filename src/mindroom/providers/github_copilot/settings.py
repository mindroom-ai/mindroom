"""The GitHub Copilot route's settings, readable without the optional SDK."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, get_args

from mindroom.providers.extra_kwargs import SECRET

__all__ = ["GitHubCopilotEffort", "GitHubCopilotSettings"]

GitHubCopilotEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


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
