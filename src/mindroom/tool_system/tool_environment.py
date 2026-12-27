"""The environment one tool call gives the shell commands it runs, beyond the shell tool's own.

Plugins' ``tool:environment`` hooks contribute once per call inside the tool-call policy, and the response's CLI grant
goes over them, so a command run by the local shell and one sent to a worker receive the same variables.
Each call keeps its environment in a context variable, so calls in other replies never see it and nothing edits the
process environment.
"""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - Pydantic validates this dataclass in prepared requests
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.agent_cli.shell_contract import current_agent_cli_shell_env
from mindroom.constants import shell_extra_env_values
from mindroom.runtime_env_policy import KUBERNETES_POD_LIMIT_ENV_NAMES

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

__all__ = [
    "ToolEnvironment",
    "collected_primary_shell_broker_environment",
    "collected_tool_environment",
    "current_primary_shell_broker_environment",
    "current_shell_scratch",
    "current_tool_environment",
    "current_worker_env",
    "git_config_env",
    "shell_scratch_scope",
    "worker_env_scope",
]


@dataclass(frozen=True, slots=True)
class ToolEnvironment:
    """Changes to the environment of one tool call's shell commands.

    ``values`` maps a variable to its value, or to None to keep it from the command. ``pass_through`` holds names or
    glob patterns of MindRoom's own variables the command also receives, as the shell tool's ``extra_env_passthrough``
    setting does. ``path_prepend`` holds directories the command finds first on ``PATH``, before the shell tool's
    ``shell_path_prepend`` and a worker's own entries. ``git_config`` holds Git config entries, by key and value,
    appended after the environment-backed Git config (``GIT_CONFIG_COUNT``) the command already gets.
    """

    values: Mapping[str, str | None] = field(default_factory=dict)
    pass_through: tuple[str, ...] = ()
    path_prepend: tuple[str, ...] = ()
    git_config: tuple[tuple[str, str], ...] = ()
    # Apply explicit scratch exports only at command launch, after scrubbing the runner environment.
    scratch_exports: Mapping[str, str] = field(default_factory=dict, repr=False)

    def then(self, later: ToolEnvironment) -> ToolEnvironment:
        """Return this environment with ``later``'s changes applied over it."""
        return ToolEnvironment(
            values={**self.values, **later.values},
            pass_through=(*self.pass_through, *later.pass_through),
            path_prepend=(*later.path_prepend, *self.path_prepend),
            git_config=(*self.git_config, *later.git_config),
            scratch_exports={**self.scratch_exports, **later.scratch_exports},
        )

    @property
    def removed(self) -> frozenset[str]:
        """Return the variables kept from the command, even where its base environment would give them."""
        return frozenset(
            name for name, value in self.values.items() if value is None and name not in KUBERNETES_POD_LIMIT_ENV_NAMES
        )

    def applied(self, env: Mapping[str, str], process_env: Mapping[str, str]) -> dict[str, str]:
        """Return ``env`` with the passed-through variables of ``process_env`` added, then the set and removed ones.

        The ``git_config`` entries then go after the Git config of that result.
        """
        passed = shell_extra_env_values(extra_env_passthrough=",".join(self.pass_through), process_env=process_env)
        explicit = {name: value for name, value in self.values.items() if name not in KUBERNETES_POD_LIMIT_ENV_NAMES}
        merged = {**env, **passed, **explicit}
        applied = {name: value for name, value in merged.items() if value is not None}
        if self.git_config:
            applied.update(git_config_env(applied, self.git_config))
        return applied


def git_config_env(env: Mapping[str, str], entries: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Return the environment-backed Git config of ``env`` with ``entries`` appended.

    A malformed block in ``env`` is discarded, so Git never receives an inconsistent count, key, and value set.
    """
    existing_entries: list[tuple[str, str]] = []
    try:
        existing_count = int(env.get("GIT_CONFIG_COUNT", "0"))
    except ValueError:
        existing_count = 0
    for index in range(existing_count):
        key = env.get(f"GIT_CONFIG_KEY_{index}")
        value = env.get(f"GIT_CONFIG_VALUE_{index}")
        if key is None or value is None:
            existing_entries = []
            break
        existing_entries.append((key, value))
    merged_entries = [*existing_entries, *entries]
    block = {"GIT_CONFIG_COUNT": str(len(merged_entries))}
    for index, (key, value) in enumerate(merged_entries):
        block[f"GIT_CONFIG_KEY_{index}"] = key
        block[f"GIT_CONFIG_VALUE_{index}"] = value
    return block


_PRIMARY_BROKER: ContextVar[ToolEnvironment | None] = ContextVar("primary_shell_broker", default=None)
_COLLECTED: ContextVar[ToolEnvironment | None] = ContextVar("mindroom_tool_environment", default=None)
_SHELL_SCRATCH: ContextVar[Path | None] = ContextVar("mindroom_shell_scratch", default=None)

_CLI_WORKER_ENV: ContextVar[Mapping[str, str] | None] = ContextVar("cli_worker_env", default=None)


@contextmanager
def worker_env_scope(values: Mapping[str, str] | None) -> Iterator[None]:
    """Keep values exported by a calling CLI shell out of tool arguments and hooks."""
    token = _CLI_WORKER_ENV.set(values)
    try:
        yield
    finally:
        _CLI_WORKER_ENV.reset(token)


def current_worker_env() -> Mapping[str, str] | None:
    """Return the calling CLI shell's explicit exports, if supplied."""
    return _CLI_WORKER_ENV.get()


@contextmanager
def shell_scratch_scope(path: Path | None) -> Iterator[None]:
    """Select a child's host-shell scratch path separately from the per-call worker environment."""
    token = _SHELL_SCRATCH.set(path)
    try:
        yield
    finally:
        _SHELL_SCRATCH.reset(token)


def current_shell_scratch() -> Path | None:
    """Return the scratch path for local unsandboxed commands in this child turn, if any."""
    return _SHELL_SCRATCH.get()


@contextmanager
def collected_tool_environment(environment: ToolEnvironment) -> Iterator[None]:
    """Give the shell commands of the tool call run here the environment its hooks collected."""
    token = _COLLECTED.set(environment)
    try:
        yield
    finally:
        _COLLECTED.reset(token)


@contextmanager
def collected_primary_shell_broker_environment(environment: ToolEnvironment) -> Iterator[None]:
    """Keep the broker's trusted overlay separate from the rest of this call's environment."""
    token = _PRIMARY_BROKER.set(environment)
    try:
        yield
    finally:
        _PRIMARY_BROKER.reset(token)


def current_primary_shell_broker_environment() -> ToolEnvironment:
    """Return only the primary egress broker's environment for this call."""
    return _PRIMARY_BROKER.get() or ToolEnvironment()


def current_tool_environment() -> ToolEnvironment:
    """Return the environment of the tool call being run: its hooks' changes, with the response's CLI grant over them."""
    environment = _COLLECTED.get() or ToolEnvironment()
    grant = current_agent_cli_shell_env()
    if grant is None:
        return environment
    # The grant's launcher directory comes first, so an older `mindroom-agent` on the agent's configured PATH cannot
    # shadow this response's CLI; it stays out of the comma-separated setting, which would split a path with a comma.
    path_prepend = () if grant.bin_dir is None else (grant.bin_dir,)
    return environment.then(ToolEnvironment(values=grant.env(), path_prepend=path_prepend))
