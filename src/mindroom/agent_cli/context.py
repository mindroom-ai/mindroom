"""Small explicit bootstrap for the same agent's on-demand context."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

__all__ = ["PYTHON_CLI_NOTE", "minimal_system_message"]

PYTHON_CLI_NOTE = (
    "For 3+ calls or to filter large output, use `mindroom-agent python`: "
    "`tool()`, `foreach(items, fn)`, `parallel([fn1, fn2])` (zero-arg callables, e.g. `lambda: tool(...)`), "
    "`search_tools()`, and `describe_tool()` are pre-imported. "
    'Example: `mindroom-agent python -c \'print(tool("toolkit.function", arg="value"))\'`. '
    "Copy the exact toolkit and function names from discovery. See `mindroom-agent python --help` for more."
)


def _prompt_lines(parts: Sequence[str]) -> str:
    return "\n".join(line for part in parts if (line := part.strip()))


def _skill_index(names: Sequence[str]) -> str:
    prefix = "Skills: "
    read_hint = "; read one with `mindroom-agent context read skill:<name>`."
    displayed = [f"`{name}`" for name in names]
    full_index = prefix + ", ".join(displayed) + read_hint
    if len(full_index) <= 2000:
        return full_index
    length = len(prefix) + len(read_hint)
    best = 0
    for count, name in enumerate(displayed, start=1):
        length += len(name) + (2 if count > 1 else 0)
        more = f"... (+{len(names) - count} more; use `mindroom-agent context list`)"
        if length + 2 + len(more) <= 2000:
            best = count
        elif length >= 2000:
            break
    more = f"... (+{len(names) - best} more; use `mindroom-agent context list`)"
    return prefix + ", ".join([*displayed[:best], more]) + read_hint


def minimal_system_message(
    *,
    agent_name: str,
    display_name: str,
    identity: str | None = None,
    toolkit_names: Sequence[str],
    instructions: Sequence[str],
    context_files: Sequence[str] = (),
    skill_names: Sequence[str] = (),
    memory_root: Path | None = None,
    runtime_context: str = "",
    named_worker_mode: Literal["workspace", "scratch"] | None = None,
    sandbox_note: str | None = None,
    subagent_context: str = "",
) -> str:
    """Identify the same agent's workspace, memory, and discoverable CLI tools.

    An authored subagent's ``identity`` replaces the agent's own identity line. ``named_worker_mode`` describes the
    workers the agent can name, which Bash reaches only through the CLI. When ``sandbox_note`` is
    set, only the identity (or neutral sandbox role) and ``sandbox_note`` are rendered.
    """
    if identity is None and subagent_context:
        identity = ""
    if sandbox_note is not None:
        return _prompt_lines(
            [
                identity if identity is not None else "You are a sandboxed subagent running in minimal mode.",
                subagent_context,
                sandbox_note,
            ],
        )
    names = sorted(set(toolkit_names))
    roster = "Toolkits callable through mindroom-agent: " + ", ".join(names)
    if len(roster) > 2000:
        roster = f"{len(names)} toolkits available; use mindroom-agent tools list."
    guidance = []
    if context_files:
        files = "Context files: " + ", ".join(f"`{path}`" for path in context_files)
        if len(files) > 2000:
            files = f"{len(context_files)} context files available; use mindroom-agent context list."
        guidance.append(files)
    if skill_names:
        guidance.append(_skill_index(skill_names))
    if memory_root is not None:
        guidance.append(
            f"File memory: `{(memory_root / 'MEMORY.md').as_posix()}`, `{(memory_root / 'memory').as_posix()}/`.",
        )
    if named_worker_mode == "scratch":
        guidance.append(
            "Named workers: `mindroom-agent workers run NAME -- COMMAND` runs a command in empty Kubernetes scratch "
            "on first use; ordinary Bash commands stay local. Reuse the name in this run. "
            "Use `--input` for files and `--env` for exported variables. Mounts are unavailable.",
        )
    elif named_worker_mode == "workspace":
        guidance.append(
            "Named workers: `mindroom-agent workers run NAME -- COMMAND` runs a command in a separate worker of its "
            "own on the same workspace (add `--sandbox` or `--mount-dir DIR [--mount-read-only]` to isolate it); "
            "`mindroom-agent tools describe shell.run_worker_command` explains them.",
        )
    return _prompt_lines(
        [
            identity if identity is not None else f"You are {display_name} ({agent_name}) in minimal mode.",
            subagent_context,
            "Bash starts in your workspace.",
            *guidance,
            (
                "Other tools and full agent context: `mindroom-agent --help`; "
                "call a tool with `mindroom-agent tools call TOOLKIT.FUNCTION '<json>'`."
            ),
            PYTHON_CLI_NOTE,
            roster,
            runtime_context,
            *instructions,
        ],
    )
