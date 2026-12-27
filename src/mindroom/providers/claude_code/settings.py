"""The ``extra_kwargs`` a ``claude_code`` model accepts; reading them loads no SDK."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from mindroom.providers.extra_kwargs import SECRET

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["ClaudeCodeEffort", "ClaudeCodeSettings", "ClaudeCodeTarget", "configured_profile"]

ClaudeCodeEffort = Literal["low", "medium", "high", "xhigh", "max"]
_PROFILE_ENV = "CLAUDE_CONFIG_DIR"


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaudeCodeSettings:
    """How one ``claude_code`` model runs Claude Code.

    ``cli_path`` is the ``claude`` executable; unset, the one on ``PATH`` runs.
    ``config_dir`` selects an operator's profile; unset, Claude Code uses its inherited default.
    ``effort`` is Claude Code's effort level.
    """

    # Ignored; see _KEYLESS_ROUTES.
    api_key: str | None = field(default=None, metadata=SECRET)
    cli_path: str | None = None
    config_dir: str | None = field(default=None, repr=False, metadata=SECRET)
    effort: ClaudeCodeEffort | None = None

    def __post_init__(self) -> None:
        """Reject an effort Claude Code does not accept."""
        efforts = get_args(ClaudeCodeEffort)
        if self.effort is not None and self.effort not in efforts:
            msg = f"effort must be one of {', '.join(efforts)}"
            raise ValueError(msg)


def configured_profile(extra_kwargs: Mapping[str, object] | None) -> str | None:
    """Read the authored path verbatim; only omission inherits the default."""
    if extra_kwargs is None or "config_dir" not in extra_kwargs:
        return None
    profile = extra_kwargs["config_dir"]
    if not isinstance(profile, str) or not profile.strip() or "\0" in profile or not Path(profile).is_absolute():
        msg = "extra_kwargs.config_dir must be a nonblank absolute path without NUL characters"
        raise ValueError(msg)
    return profile


@dataclass(frozen=True, slots=True)
class ClaudeCodeTarget:
    """The executable and profile shared by requests, preflight and quota probes."""

    cli_path: str | None
    scope_key: str
    profile: str | None = field(default=None, repr=False)
    explicit: bool = False

    @classmethod
    def resolve(cls, extra_kwargs: Mapping[str, object] | None = None) -> ClaudeCodeTarget:
        """Resolve the executable once and keep the exact profile spelling used by Claude Code."""
        configured = configured_profile(extra_kwargs)
        profile = configured or os.environ.get(_PROFILE_ENV) or None
        cli = (extra_kwargs or {}).get("cli_path")
        resolved = shutil.which(cli or "claude") if cli is None or isinstance(cli, str) else None
        executable = str(Path(resolved).absolute()) if resolved else None
        scope = executable or "default"
        if profile or (cli and not resolved):
            key = json.dumps((executable or (cli if isinstance(cli, str) else None), profile))
            scope = f"profile:{hashlib.sha256(key.encode()).hexdigest()}"
        return cls(executable, scope, profile, explicit=configured is not None)

    @property
    def child_env(self) -> dict[str, str]:
        """Override the child environment only when a profile was explicitly configured."""
        return {_PROFILE_ENV: self.profile} if self.explicit and self.profile is not None else {}

    def profile_available(self) -> bool:
        """Require an explicit profile to already exist, leaving ambient behavior alone."""
        if not self.explicit:
            return True
        assert self.profile is not None
        try:
            return Path(self.profile).is_dir()
        except OSError:
            return False

    @property
    def sign_in_hint(self) -> str:
        """Explain how to sign in without exposing the configured path."""
        if self.explicit:
            return (
                "Run `CLAUDE_CONFIG_DIR=/absolute/profile/path claude auth login` with the configured path "
                "as the user that runs MindRoom."
            )
        return "Run `claude auth login` as the user that runs MindRoom."

    def redact(self, text: str) -> str:
        """Keep profile paths out of CLI diagnostics, even if the CLI normalizes their spelling."""
        if not self.profile or self.profile in {".", os.sep}:
            return text
        text = text.replace(self.profile, "[Claude profile]")
        normalized = os.path.normpath(self.profile)
        return text.replace(normalized, "[Claude profile]") if normalized not in {".", os.sep} else text
