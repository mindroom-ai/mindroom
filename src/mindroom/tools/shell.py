"""Shell tool configuration with async subprocess execution that stops a command at its runtime limit."""

from __future__ import annotations

import asyncio
import functools
import inspect
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, get_args

from mindroom.agent_cli_launchers import append_agent_cli_path
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.worker_backend import auxiliary_scratch_selected, scratch_workers_enabled
from mindroom.constants import (
    RuntimePaths,
    shell_execution_runtime_env_values,
    shell_extra_env_values,
)
from mindroom.path_confinement import MAX_READ_BYTES, resolve_path_within_root
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY, scrub_active_service_venv_env
from mindroom.shared_directories.tool_roots import no_shared_directory_roots
from mindroom.shell.background_log import BackgroundLogPolicy
from mindroom.shell.background_scope import current_shell_background_scope
from mindroom.shell.environment import shell_subprocess_args, shell_subprocess_env
from mindroom.shell.local_sandbox import (
    LocalSandboxError,
    LocalSandboxMode,
    LocalSandboxNetwork,
    LocalSandboxPolicy,
    local_sandbox_launch_settings,
)
from mindroom.shell.output_capture import ShellOutputDestination, ShellSpillPolicy
from mindroom.shell.policy import (
    default_run_timeout_seconds,
    normalize_shell_args,
    shell_call_timeout,
)
from mindroom.shell.runner import run_foreground
from mindroom.shell.supervisor import (
    SHELL_SUPERVISOR_SOCKET_ENV,
    current_shell_dispatch_context,
    run_command_via_supervisor,
)
from mindroom.terminal.lines import PROMPT_COMMAND
from mindroom.terminal.session import TerminalError, TerminalLaunch
from mindroom.tool_jobs.control import job_owns_execution
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolExecutionTarget,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.output_files import (
    ToolOutputFileHandled,
    active_tool_output_file_request,
    current_tool_workdir,
)
from mindroom.tool_system.progress import report_tool_metadata, report_tool_progress, structured_result_requested
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.tool_environment import (
    current_primary_shell_broker_environment,
    current_shell_scratch,
    current_tool_environment,
)
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, ToolReceiptText
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.shared_directories.tool_roots import SharedDirectoryRoot
    from mindroom.shell.background_scope import ShellBackgroundScope
    from mindroom.shell.runner import ShellRunResult
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["shell_refuses_commands", "shell_tools"]

_WORKSPACE_CWD_NOTE = (
    "CWD is your agent workspace. Always use relative paths or `$MINDROOM_AGENT_WORKSPACE` instead of `~` "
    "(worker-routed execution maps `~` to the workspace; local execution maps it to the host home)."
)
_WORKDIR_CWD_NOTE = (
    "The command runs in the workdir as its working directory (relative paths resolve there). "
    "Use `$MINDROOM_AGENT_WORKSPACE` for workspace files (skills, subagent profiles, saved outputs, delegation records)."
)
# Working method distilled from RRSI harness-search runs on graded terminal tasks, where these habits
# removed the most common silent failures of a shell agent (wrong field matched, merged file boundaries,
# reserialized edits, unverified renames, truncated reads).
_WORKING_METHOD_NOTE = (
    "Working method: sample large inputs first (head/tail/grep/wc) rather than dumping them, but compute over full "
    "input. Filter on the extracted field value, not the whole line, and sanity-check samples. Never raw-concat text "
    "files (missing trailing newlines merge boundary tokens/records): process separately or insert a separator and "
    "test without trailing newlines (except byte-for-byte split chunks). For single-value edits, replace only that "
    "span preserving all other bytes/comments/spacing. Verify outputs back, grep for leftover old names after "
    "renames, run tests, and recheck suspicious results (e.g. zero counts)."
)

_KILL_AFTER_GUIDANCE = "Omit `kill_after` (null) unless the command may hang; setting it hard-kills the command."
_MANAGED_RUN_NOTE = (
    "Waits up to `background_after` (default 120s); if still running, returns a managed job handle (`job_id`). "
    'The command continues until done, `kill_after`, or `job(action="cancel")`. '
    "Use `service=True` only when the running process itself is the deliverable (e.g., a preview server). "
    "Leave it false for tests, builds, migrations, or scripts whose output or exit is the deliverable, even with "
    "`background_after=0`. Services default to `background_after=0` and do not report back automatically on exit. "
    "Run the server in the foreground (no `nohup` or `&`). For Computer previews use the default browser worker, "
    "not a named worker. Before reporting ready, verify it responds (browser or curl) and the job is still running."
)
_UNMANAGED_RUN_NOTE = (
    "Outside a managed shell job, turn-scoped calls wait up to 120s in the foreground. "
    "If still running with `kill_after` omitted or >120s, the command moves to the background with PID/log/wait/stop "
    "commands and stops at `kill_after` (if set) or when the turn ends. "
    f"For these calls: {_KILL_AFTER_GUIDANCE} "
    "Detach servers meant to outlive the turn with `nohup cmd > out.log 2>&1 &`. "
    "With neither a turn scope nor an enclosing job, there is no handoff and omitting `kill_after` stops the command "
    "at 120s; set `kill_after` above 120s for longer calls in this case. "
    "Wait in one command (`until <check>; do sleep 10; done`), not in repeated tool calls."
)
_WORKER_SELECTORS = frozenset({"worker", "resource_profile", "mount_dir"})
_WORKER_FLAGS = ("sandbox", "mount_read_only")
_WORKER_PLACEMENT_ARGUMENTS = _WORKER_SELECTORS.union(_WORKER_FLAGS)
_SAVE_OUTPUT_NOTE = "`mindroom_output_path` saves full output (up to the byte limit, ignoring `tail`) on completion."

# How a call uses the named workers its agent may run, which `workers.named` owns and removes.
_NAMED_WORKERS_NOTE = (
    "Named workers: pass `worker` (short name) for an isolated pod (own processes, ports, `/tmp`; same workspace), "
    "started on first use and reused across calls in this reply. Scripts can call "
    "`mindroom-agent workers run NAME -- COMMAND`. `kill_after` applies inside the worker after boot. "
    "`[worker: NAME, started]` marks MindRoom-recorded startup, not pod restarts. "
    "Removed after the turn's work finishes or several idle minutes—save outputs to workspace "
    "and keep long work in the call itself (not detached). Give each worker its own output dir and git worktree; "
    "pre-install shared deps in workspace (caches start empty). `request_network_access` does not apply to named "
    "workers. Pass `sandbox=true` (scratch only) or `mount_dir` (non-hidden workspace subdir; optional "
    "`mount_read_only=true`) on first call for sandboxed isolation (no shared dirs, KB, credentials, env secrets, "
    "or CLI grants)."
)
_NO_NAMED_WORKERS_ERROR = (
    "Error: `worker` and `resource_profile` need a shell that runs in a worker on the kubernetes worker backend, "
    "and this agent's shell runs in MindRoom's own process."
)

_NO_WORKER_ERROR = (
    "Error: Shell commands run only in a worker, and this agent's shell runs in MindRoom's own process. "
    "Route `shell` to a worker, or set `defaults.allow_shell_without_worker: true` in config.yaml to run them here."
)

# A stopped command registers no handle, so every call shares one namespace.
_SHELL_NAMESPACE = "shell"
_LOCAL_SANDBOX_FIELDS = (
    ConfigField(
        name="local_sandbox",
        label="Local OS Sandbox",
        type="select",
        required=False,
        default="off",
        options=[
            {"value": name, "label": label}
            for name, label in (
                ("off", "Off"),
                ("read_only", "Read-only"),
                ("workspace_write", "Workspace write"),
            )
        ],
        description=(
            "Run host shell commands inside bubblewrap (Linux) or Seatbelt (macOS). "
            "Ignored when this agent runs in a worker."
        ),
    ),
    ConfigField(
        name="local_sandbox_network",
        label="Local Sandbox Network",
        type="select",
        required=False,
        default="off",
        options=[
            {"value": name, "label": label}
            for name, label in (
                ("off", "Off"),
                ("broker_only", "Egress broker only"),
                ("full", "Full"),
            )
        ],
        description=(
            "Network access inside the local OS sandbox. Ignored when this agent runs in a worker; "
            "broker-only needs egress_credentials and a running broker."
        ),
    ),
)


def _not_started(refusal: str) -> ToolOutcome:
    """Answer a call refused before any command ran, and report that, so a caller that stores results can tell."""
    report_tool_metadata(not_started=True)
    return ToolOutcome(content=refusal, is_error=True)


def shell_refuses_commands(runtime_paths: RuntimePaths, *, allow_without_worker: bool) -> bool:
    """Return whether a shell built for ``runtime_paths`` refuses its commands.

    A worker builds the toolkit in runner mode; anywhere else its commands would run in MindRoom's own process, which
    ``defaults.allow_shell_without_worker`` (``allow_without_worker``) must allow.
    """
    return not allow_without_worker and not runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])


def _validate_kill_after(kill_after: object) -> None:
    """Reject a `kill_after` that is not a positive number of seconds."""
    if kill_after is not None and (not isinstance(kill_after, int | float) or kill_after <= 0):
        msg = "kill_after must be a positive number of seconds; omit it for the default limit."
        raise ValueError(msg)


def _terminal_cwd(base_dir: Path | None, cwd: str | None) -> str | None:
    """Return the folder a terminal starts in: ``cwd`` inside the workspace, else the workspace itself."""
    if base_dir is None:
        if cwd:
            raise TerminalError(400, "This shell has no workspace to start a terminal in.")
        return None
    try:
        folder = resolve_path_within_root(base_dir, cwd or "", symlinks="internal", strict=True)
    except (OSError, ValueError):
        folder = None
    if folder is None or not folder.is_dir():
        raise TerminalError(400, "A terminal starts only in a folder inside the workspace.")
    return str(folder)


def _launch_env(env: dict[str, str], cwd: str | None, *, launcher_storage_root: Path | None = None) -> dict[str, str]:
    # Relative entries were left intact when composing the command environment.
    env = scrub_active_service_venv_env(env, cwd=Path(cwd).resolve() if cwd is not None else Path.cwd())
    # Append after scrubbing so an exhausted PATH gets its system fallback first.
    if launcher_storage_root is not None and (path := env.get("PATH")) is not None:
        env["PATH"] = append_agent_cli_path(launcher_storage_root, path)
    return env


def _shell_directory_writable(directory: Path) -> bool:
    """Check whether a directory allows writes without creating anything."""
    try:
        if not directory.is_dir() or not os.access(directory, os.W_OK):
            return False
        return not (hasattr(os, "statvfs") and os.statvfs(directory).f_flag & getattr(os, "ST_RDONLY", 0))
    except OSError:
        return False


def _shell_log_dirs_writable(root: Path) -> bool:
    """Check existing background log directories below a writable workspace."""
    try:
        for directory in (root / ".mindroom", root / ".mindroom" / "shell"):
            if not directory.exists():
                break
            if not _shell_directory_writable(directory):
                return False
    except OSError:
        return False
    return True


def _shell_output_policies(
    *,
    allow_spill: bool,
    workspace: Path | None = None,
) -> tuple[ShellOutputDestination | None, ShellSpillPolicy | None]:
    request = active_tool_output_file_request()
    if request is None:
        return None, None
    policy = request.policy
    root = str(workspace or policy.workspace_root)
    if (path := request.path) is not None:
        return ShellOutputDestination(root, path.requested_path, policy.max_bytes, policy.tools_use_workdir), None
    if allow_spill and not structured_result_requested():
        return None, ShellSpillPolicy(
            root,
            min(policy.max_bytes, MAX_READ_BYTES),
            policy.auto_save_threshold_bytes,
            policy.tools_use_workdir,
        )
    return None, None


@register_tool_with_metadata(
    name="shell",
    display_name="Shell Commands",
    description="Run terminal commands and scripts in the agent workspace",
    category=ToolCategory.DEVELOPMENT,
    file_access=ToolFileAccess.UNCONFINED,
    executes_code=True,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    default_execution_target=ToolExecutionTarget.WORKER,
    consumes_workspace_paths=True,
    icon="Terminal",
    icon_color="text-green-500",
    config_fields=[
        *_LOCAL_SANDBOX_FIELDS,
        ConfigField(
            name="base_dir",
            label="Base Dir",
            type="text",
            required=False,
            default=None,
            authored_override=False,
        ),
        bool_config_field("enable_run_shell_command", "Enable Run Shell Command"),
        bool_config_field("all", "All", default=False),
        ConfigField(
            name="extra_env_passthrough",
            label="Extra Env Passthrough",
            type="text",
            required=False,
            default=None,
            placeholder="MY_SERVICE_URL, MY_SERVICE_*",
            description=(
                "Comma or newline-separated env var names or glob patterns to expose to shell "
                "execution in addition to the committed runtime env."
            ),
        ),
        ConfigField(
            name="shell_path_prepend",
            label="Shell PATH Prepend",
            type="text",
            required=False,
            default=None,
            placeholder="/opt/custom/bin, /run/wrappers/bin",
            description="Comma or newline-separated path entries to prepend to PATH for shell execution.",
        ),
    ],
    agent_override_fields=[
        *_LOCAL_SANDBOX_FIELDS,
        ConfigField(
            name="extra_env_passthrough",
            label="Env Passthrough",
            type="string[]",
            required=False,
            default=None,
            placeholder="GITEA_TOKEN",
            description="Extra env var names or glob patterns exposed to shell execution for this agent only.",
        ),
        ConfigField(
            name="shell_path_prepend",
            label="PATH Prepend",
            type="string[]",
            required=False,
            default=None,
            placeholder="/run/wrappers/bin",
            description="Path entries prepended to PATH for this agent's shell tool only.",
        ),
    ],
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT,
        ToolManagedInitArg.SHARED_DIRECTORY_ROOTS,
        ToolManagedInitArg.IN_SANDBOX_REQUEST,
    ),
    dependencies=[],
    docs_url="https://docs.mindroom.chat/tools/execution-and-coding/#shell",
    function_names=("run_shell_command", "run_unsandboxed_shell_command"),
)
def shell_tools() -> type[Toolkit]:  # noqa: C901 - one toolkit class with its functions and its terminal
    """Return shell tools for command execution."""

    class MindRoomShellTools(Toolkit):
        """MindRoom shell toolkit with async execution that stops a command at its runtime limit."""

        def __init__(
            self,
            base_dir: Path | str | None = None,
            enable_run_shell_command: bool = True,
            all: bool = False,  # noqa: A002
            extra_env_passthrough: str | None = None,
            shell_path_prepend: str | None = None,
            local_sandbox: LocalSandboxMode = "off",
            local_sandbox_network: LocalSandboxNetwork = "off",
            *,
            runtime_paths: RuntimePaths,
            tool_output_workspace_root: Path | None = None,
            allow_without_worker: bool = False,
            named_workers: bool = False,
            in_sandbox_request: bool = False,
            sandbox: bool = False,
            runs_in_worker: bool = False,
            shared_directory_roots: Callable[[], tuple[SharedDirectoryRoot, ...]] = no_shared_directory_roots,
        ) -> None:
            if local_sandbox not in get_args(LocalSandboxMode):
                msg = 'local_sandbox must be "off", "read_only", or "workspace_write".'
                raise ValueError(msg)
            if local_sandbox_network not in get_args(LocalSandboxNetwork):
                msg = 'local_sandbox_network must be "off", "broker_only", or "full".'
                raise ValueError(msg)
            if local_sandbox == "off" and local_sandbox_network != "off":
                msg = 'local_sandbox_network must be "off" when local_sandbox is "off".'
                raise ValueError(msg)
            self.base_dir: Path | None = Path(base_dir) if isinstance(base_dir, str) else base_dir
            # Beside a workdir, ``base_dir`` is the workdir; ``$MINDROOM_AGENT_WORKSPACE`` stays the workspace.
            self._beside_workdir = current_tool_workdir() is not None
            workspace_dir = tool_output_workspace_root if self._beside_workdir else self.base_dir
            self._resolved_base_dir = self.base_dir.expanduser().resolve() if self.base_dir is not None else None
            self._resolved_workspace_dir = (
                self._resolved_base_dir
                if workspace_dir is self.base_dir
                else (workspace_dir.expanduser().resolve() if workspace_dir is not None else None)
            )
            self._refuse_commands = shell_refuses_commands(runtime_paths, allow_without_worker=allow_without_worker)
            # Whether calls may name a worker of their own, which the primary then routes them to.
            self._named_workers = named_workers
            self._auxiliary_scratch = auxiliary_scratch_selected(runtime_paths)
            self._scratch_workers = self._auxiliary_scratch or scratch_workers_enabled(runtime_paths)
            self._in_worker = runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])
            self._in_sandbox_request = in_sandbox_request
            self._sandbox = sandbox
            self._runs_in_worker = runs_in_worker
            self._local_sandbox_active = (local_sandbox != "off") and not self._in_worker and not self._runs_in_worker
            self._local_sandbox = local_sandbox
            self._local_sandbox_network = local_sandbox_network
            self._runtime_paths = runtime_paths
            self._extra_env_passthrough = extra_env_passthrough
            self._shared_directory_roots = shared_directory_roots

            tools: list[Callable[..., object]] = []
            if all or enable_run_shell_command:
                tools.append(self.run_shell_command)
                if self._local_sandbox_active:
                    tools.append(self.run_unsandboxed_shell_command)

            super().__init__(name="shell_tools", tools=tools)

            # Sandbox tool subprocesses (and direct runner-supervised shell calls) delegate execution
            # to the runner's long-lived shell supervisor, which stops the command on client disconnect.
            dispatch = current_shell_dispatch_context()
            self._supervisor_socket = (
                dispatch.socket_path if dispatch is not None else os.environ.get(SHELL_SUPERVISOR_SOCKET_ENV)
            ) or None
            self._process_environ = dispatch.process_environ if dispatch is not None else None
            if in_sandbox_request:
                # The runner's request paths include its authorized execution env and worker overlays.
                self._runtime_env = shell_execution_runtime_env_values(
                    runtime_paths,
                    extra_env_passthrough=extra_env_passthrough,
                    process_env=runtime_paths.process_env,
                    home_dir=self._process_environ.get("HOME") if self._process_environ else None,
                )
            else:
                self._runtime_env = {
                    **shell_extra_env_values(
                        extra_env_passthrough=extra_env_passthrough,
                        process_env={**runtime_paths.env_file_values, **runtime_paths.process_env},
                    ),
                    "MINDROOM_CONFIG_PATH": str(runtime_paths.config_path),
                    "MINDROOM_STORAGE_PATH": str(runtime_paths.storage_root),
                }
            self._base_process_env = dict(runtime_paths.process_env)
            self._shell_path_prepend = shell_path_prepend

        def offered_function(self, function: ToolFunction) -> ToolFunction:
            """Describe ``run_shell_command`` with where and how it runs, offering named workers only where it may."""
            if function.name == "run_unsandboxed_shell_command":
                return replace(
                    function,
                    gate=ToolGate.CONFIRM,
                    require_explicit_approval=True,
                    offer_background_after=False,
                    offer_output_path=False,
                    parameters=closed_parameters(self.run_unsandboxed_shell_command, function.parameters),
                )
            read_only = self._local_sandbox_active and self._local_sandbox == "read_only"
            cwd_note = _WORKDIR_CWD_NOTE if self._beside_workdir else _WORKSPACE_CWD_NOTE
            if self._local_sandbox_active and not self._beside_workdir:
                cwd_note = "CWD is your agent workspace (`$MINDROOM_AGENT_WORKSPACE`)."
            notes = (cwd_note, _WORKING_METHOD_NOTE) if self.base_dir is not None else (_WORKING_METHOD_NOTE,)
            description = function.description or ""
            managed = f"{_MANAGED_RUN_NOTE} {_KILL_AFTER_GUIDANCE}"
            unmanaged = _UNMANAGED_RUN_NOTE
            if self._local_sandbox_active:
                description = (
                    f"Run a command using the local sandbox ({self._local_sandbox}; network: {self._local_sandbox_network}). "
                    "The command stays in the foreground of its call (don't detach)."
                )
                unmanaged = (
                    "Outside a managed shell job, the command stops at `kill_after` if set, otherwise at 120s. "
                    "Set `kill_after` above 120s for commands that need longer in that case."
                )
                if not job_owns_execution():
                    notes = (
                        *notes,
                        "For unsandboxed host access, request run_unsandboxed_shell_command with a justification.",
                    )
            if self._named_workers:
                managed += " Cold pod startup counts toward `background_after`; set `background_after=0` to fan out."
                if self._scratch_workers:
                    notes += (
                        "Omit `worker` to run locally; a named worker starts with empty Kubernetes scratch. "
                        "Reuse its name in this reply; set `resource_profile` on its first call.",
                    )
                    managed += " Use `service=True` only for local calls, without worker placement arguments."
                else:
                    notes += (_NAMED_WORKERS_NOTE,)
            if not read_only:
                managed += f" {_SAVE_OUTPUT_NOTE} Stopped commands save no file."
                unavailable = "Stopped" if self._local_sandbox_active else "Stopped or backgrounded"
                unmanaged += f" {_SAVE_OUTPUT_NOTE} {unavailable} commands save no file."
            hidden = (*_WORKER_FLAGS, "mount_dir") if self._scratch_workers else ()
            if not self._named_workers:
                hidden = _WORKER_PLACEMENT_ARGUMENTS
            properties = {
                name: value for name, value in function.parameters["properties"].items() if name not in hidden
            }
            if self._scratch_workers and self._named_workers:
                properties["worker"] = {
                    **properties["worker"],
                    "description": "Named worker (1-32 lowercase letters/digits/hyphens); omit or set null to run locally.",
                }
            return replace(
                function,
                description="\n\n".join((description, unmanaged, *notes)).strip(),
                managed_description="\n\n".join((description, managed, *notes)).strip(),
                # Hidden selectors are still routing intent, not text that can be coerced to null.
                literal_arguments=_WORKER_SELECTORS if self._scratch_workers else function.literal_arguments,
                strict_boolean_arguments=_WORKER_FLAGS if self._scratch_workers else function.strict_boolean_arguments,
                offer_service=True,
                offer_output_path=not read_only,
                parameters=closed_parameters(self.run_shell_command, {**function.parameters, "properties": properties}),
            )

        def runs_on_primary(self, function_name: str, arguments: Mapping[str, object]) -> bool:
            """Only the hybrid primary shell can keep a call, and only without a placement request."""
            return self._primary_local_execution and (
                function_name == "run_unsandboxed_shell_command"
                or (
                    all(arguments.get(name) is None for name in _WORKER_SELECTORS)
                    and all(
                        (flag := arguments.get(name)) is None or (self._scratch_workers and flag is False)
                        for name in _WORKER_FLAGS
                    )
                )
            )

        @property
        def _primary_local_execution(self) -> bool:
            return not (self._in_worker or self._runs_in_worker or self._in_sandbox_request or self._sandbox)

        @property
        def uses_private_scratch(self) -> bool:
            """Only an unsandboxed default shell on the primary shares the child's private TMPDIR."""
            return self._primary_local_execution and not self._local_sandbox_active

        def _command_env(
            self,
            process_environ: Mapping[str, str] | None = None,
            *,
            interactive: bool = False,
        ) -> dict[str, str]:
            """Return the environment a command runs with, from ``process_environ`` (by default this process's)."""
            env = shell_subprocess_env(
                self._runtime_env,
                # The call's own environment: plugin hooks' changes and the response's CLI grant.
                call_environment=current_tool_environment(),
                base_process_env=self._base_process_env,
                shell_path_prepend=self._shell_path_prepend,
                resolved_workspace_dir=self._resolved_workspace_dir,
                process_environ=process_environ,
                interactive=interactive,
                in_sandbox_request=self._in_sandbox_request,
                sandbox=self._sandbox,
            )
            # Sandboxed commands build their own environment; an approved host call still uses this one.
            if (scratch := current_shell_scratch()) is not None and self._primary_local_execution:
                scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
                env["TMPDIR"] = str(scratch)
            return env

        def _resolve_workdir(self, workdir: str | None, env: Mapping[str, str]) -> str | None:
            """Resolve a command's cwd without restricting it to the workspace."""
            if workdir is None:
                return str(self.base_dir) if self.base_dir else None
            if not workdir.strip() or "\0" in workdir:
                msg = "workdir must be a non-blank path without NUL bytes."
                raise ValueError(msg)
            try:
                if workdir == "~" or workdir.startswith("~/"):
                    home = env.get("HOME") or os.path.expanduser("~")  # noqa: PTH111 - no error if the host home is unknown.
                    # Only the leading tilde expands; extra slashes after it are not a new root.
                    path = Path(home) / workdir[2:].lstrip("/")
                else:
                    path = Path(workdir)
                if not path.is_absolute():
                    path = (self._resolved_base_dir or Path.cwd()) / path
                path = path.resolve(strict=True)
                if not path.is_dir():
                    msg = f"workdir {workdir!r} is not a directory."
                    raise ValueError(msg)
                if not os.access(path, os.X_OK):
                    msg = f"workdir {workdir!r} is not searchable."
                    raise ValueError(msg)
            except OSError as exc:
                # The resolved path may contain the worker's internal workspace or HOME path.
                msg = f"cannot use workdir {workdir!r}: {exc.strerror or type(exc).__name__}"
                raise ValueError(msg) from exc
            return str(path)

        def terminal_launch(
            self,
            cwd: str | None,
            *,
            process_environ: Mapping[str, str] | None,
        ) -> TerminalLaunch:
            """Return an interactive Bash in the environment and workspace this toolkit's commands get.

            Not a function the agent calls: the sandbox runner starts it in a pty beside the commands it runs. It
            reads no startup files or readline settings and skips the non-interactive defaults. It starts with
            Bash's built-in key bindings. ``process_environ`` is the environment of the process a command runs from
            there, None for this one's.
            The shell marks each prompt, which ``terminal_write(action="run")`` waits for (``mindroom.terminal.lines``).
            """
            if self._local_sandbox_active:
                raise TerminalError(400, "A local sandboxed shell cannot start a persistent terminal.")
            env = self._command_env(process_environ, interactive=True)
            env.update(TERM="xterm-256color", PROMPT_COMMAND=PROMPT_COMMAND, INPUTRC="/dev/null")
            launch_cwd = _terminal_cwd(self.base_dir, cwd)
            launcher_storage_root = self._runtime_paths.storage_root if self._in_sandbox_request else None
            return TerminalLaunch(
                argv=("bash", "--noprofile", "--norc", "-i"),
                env=_launch_env(env, launch_cwd, launcher_storage_root=launcher_storage_root),
                cwd=launch_cwd,
            )

        def command_launch(
            self,
            *args: object,
            process_environ: Mapping[str, str] | None,
            **kwargs: object,
        ) -> tuple[TerminalLaunch, float | None]:
            """Return how a ``run_shell_command`` call with these arguments starts its command, and its time limit.

            Not a function the agent calls: the sandbox runner starts the command of a call whose output it streams
            as raw bytes (`mindroom-agent workers run`) on pipes of its own. ``process_environ`` is as for
            ``terminal_launch``. Arguments the call cannot take raise ``ValueError`` or ``TypeError``.
            """
            if self._local_sandbox_active:
                msg = "Use run_shell_command to execute in the local sandbox."
                raise ValueError(msg)
            call = inspect.signature(self.run_shell_command).bind(*args, **kwargs).arguments
            kill_after = call.get("kill_after")
            _validate_kill_after(kill_after)
            workdir = call.get("workdir")
            if workdir is not None and not isinstance(workdir, str):
                msg = "workdir must be a string path."
                raise ValueError(msg)
            env = self._command_env(process_environ)
            cwd = self._resolve_workdir(workdir, env)
            launcher_storage_root = self._runtime_paths.storage_root if self._in_sandbox_request else None
            env = _launch_env(env, cwd, launcher_storage_root=launcher_storage_root)
            argv = shell_subprocess_args(normalize_shell_args(call["args"]), env)
            launch = TerminalLaunch(argv=tuple(argv), env=env, cwd=cwd)
            return launch, shell_call_timeout(kill_after)

        def _refusal(self, *, named_worker: bool) -> str | None:
            """Return why a call cannot run here, where ``named_worker`` says it names a worker of its own."""
            if self._refuse_commands:
                return _NO_WORKER_ERROR
            # The primary routes a call to the worker it names, so one that reaches a shell outside a worker has none.
            if named_worker and not self._in_worker:
                if self._auxiliary_scratch:
                    return "Error: Auxiliary scratch named shells are unavailable in this turn."
                return _NO_NAMED_WORKERS_ERROR
            return None

        def _background_log_policy(self, log_root: Path | None) -> BackgroundLogPolicy:
            if log_root is None or not _shell_log_dirs_writable(log_root):
                temp_root = (
                    self._process_environ.get("TMPDIR") if self._process_environ else None
                ) or tempfile.gettempdir()
                return BackgroundLogPolicy(
                    log_dir=str(Path(temp_root) / f"mindroom-shell-logs-{os.getuid()}"),
                )
            display_root = (
                str(self._resolved_base_dir)
                if self._resolved_base_dir is not None
                and not self._beside_workdir
                and log_root == self._resolved_base_dir
                else None
            )
            return BackgroundLogPolicy(
                log_dir=str(log_root / ".mindroom" / "shell"),
                display_root=display_root,
            )

        def _command_runner(
            self,
            *,
            bg_scope: ShellBackgroundScope | None,
            kill_after: int | None,
            background_log: BackgroundLogPolicy | None,
            local_policy: LocalSandboxPolicy | None,
        ) -> Callable[..., Awaitable[ShellRunResult]]:
            if local_policy is not None:
                return functools.partial(run_foreground, stdin=subprocess.DEVNULL, sandbox=local_policy)
            if self._supervisor_socket is not None:
                return functools.partial(
                    run_command_via_supervisor,
                    self._supervisor_socket,
                    namespace=bg_scope.namespace if bg_scope is not None else _SHELL_NAMESPACE,
                    on_timeout="background" if bg_scope is not None else "kill",
                    max_runtime_seconds=kill_after if bg_scope is not None else None,
                    background_log=background_log,
                )
            if bg_scope is not None:
                return functools.partial(
                    bg_scope.registry.run_or_background,
                    namespace=bg_scope.namespace,
                    # Never the terminal MindRoom runs in, where a prompting command would wait forever.
                    stdin=subprocess.DEVNULL,
                    max_runtime_seconds=kill_after,
                    background_log=background_log,
                )
            return functools.partial(run_foreground, stdin=subprocess.DEVNULL)

        async def run_shell_command(
            self,
            args: str | list[str],
            tail: int | None = None,
            kill_after: int | None = None,
            worker: str | None = None,
            resource_profile: ScriptResourceProfileName | None = None,
            sandbox: bool | None = None,
            mount_dir: str | None = None,
            mount_read_only: bool | None = None,
            workdir: str | None = None,
        ) -> str | ToolOutcome | ToolOutputFileHandled:
            """Run a command via non-login Bash (prepared env; pass ``["bash", "-lc", cmd]`` only if login startup is needed).

            Returns stdout then stderr (all retained stderr on failure).

            Args:
                args: Shell command string (preferred; cd, &&, pipes, redirects), or argv list (no shell syntax).
                tail: Omit (null) to let large output auto-spill to writable storage with a preview.
                    Set only for the last N lines of each stream.
                kill_after: Hard-kill the command and its process group after this many seconds.
                worker: Named worker (1-32 lowercase letters/digits/hyphens); null uses normal worker.
                resource_profile: Named worker size (small/standard/large; set on first call; null = default).
                sandbox: Run named worker in isolated sandbox (scratch only unless mount_dir set; no creds/secrets/CLI grants).
                mount_dir: Non-hidden workspace subdir to mount in sandbox (e.g. "scratch/job1"; "." and dot-segments refused; implies sandbox; writable mounts can still edit repo-local files like .git/hooks).
                mount_read_only: Mount mount_dir read-only (requires mount_dir).
                workdir: Existing directory for this call (absolute or relative to default CWD; ~ uses command HOME).

            Returns:
                The command output or an error message.

            """
            refusal = self._refusal(
                named_worker=(
                    worker is not None
                    or resource_profile is not None
                    or sandbox is True
                    or mount_dir is not None
                    or mount_read_only is True
                    or (
                        self._auxiliary_scratch
                        and not self._named_workers
                        and (sandbox is not None or mount_read_only is not None)
                    )
                ),
            )
            read_only = self._local_sandbox_active and self._local_sandbox == "read_only"
            request = active_tool_output_file_request() if self._local_sandbox_active else None
            if refusal is not None:
                result = _not_started(refusal)
                return ToolOutputFileHandled(result) if request is not None else result
            if read_only and request is not None and request.path is not None:
                return ToolOutputFileHandled(
                    _not_started("Error: mindroom_output_path is not available in read_only mode."),
                )
            try:
                policy = None
                if self._local_sandbox_active:
                    policy, subprocess_env = await asyncio.to_thread(
                        local_sandbox_launch_settings,
                        self._runtime_paths,
                        mode=self._local_sandbox,
                        network=self._local_sandbox_network,
                        workspace=self._resolved_workspace_dir,
                        workdir_root=self._resolved_base_dir if self._beside_workdir else None,
                        shared_roots=self._shared_directory_roots(),
                        broker_env=current_primary_shell_broker_environment().applied({}, {}),
                        extra_env_passthrough=self._extra_env_passthrough,
                        shell_path_prepend=self._shell_path_prepend,
                    )
                else:
                    subprocess_env = await run_blocking_until_complete(self._command_env, self._process_environ)
            except (OSError, LocalSandboxError) as exc:
                result = _not_started(f"Error: {exc}")
                return ToolOutputFileHandled(result) if request is not None else result
            result = await self._run_command(
                args,
                tail,
                kill_after,
                workdir,
                subprocess_env,
                local_policy=policy,
                named_worker=worker is not None,
                mount_read_only=bool(mount_read_only),
                inline_only=False,
            )
            if (
                request is not None
                and not isinstance(result, ToolOutputFileHandled)
                and (read_only or request.path is not None or isinstance(result, ToolOutcome))
            ):
                return ToolOutputFileHandled(result)
            return result

        async def run_unsandboxed_shell_command(
            self,
            args: str | list[str],
            justification: str,
            tail: int | None = None,
            kill_after: int | None = None,
            workdir: str | None = None,
        ) -> str | ToolOutcome | ToolOutputFileHandled:
            """Run one command with host access, only after the user explicitly approves this exact call.

            Args:
                args: Shell command string or argv list.
                justification: Why this exact command needs host access outside the sandbox.
                tail: Omit (null) to let large output auto-spill to writable storage with a preview.
                    Set only for the last N lines of each stream.
                kill_after: Stop after this many seconds, bounded by the foreground limit.
                workdir: Existing directory for this call.

            Returns:
                The command output or an error message.

            """
            if self._refuse_commands:
                return _not_started(_NO_WORKER_ERROR)
            if not self._local_sandbox_active or job_owns_execution():
                return _not_started(
                    "Error: Unsandboxed shell escalation is available only inline with a local sandbox.",
                )
            if not isinstance(justification, str) or not justification.strip():
                return _not_started("Error: Provide a non-blank justification for unsandboxed execution.")
            subprocess_env = await run_blocking_until_complete(self._command_env, self._process_environ)
            return await self._run_command(
                args,
                tail,
                kill_after,
                workdir,
                subprocess_env,
                local_policy=None,
                named_worker=False,
                mount_read_only=False,
                inline_only=True,
            )

        async def _run_command(
            self,
            args: str | list[str],
            tail: int | None,
            kill_after: int | None,
            workdir: str | None,
            subprocess_env: dict[str, str],
            *,
            local_policy: LocalSandboxPolicy | None,
            named_worker: bool,
            mount_read_only: bool,
            inline_only: bool,
        ) -> str | ToolOutcome | ToolOutputFileHandled:
            try:
                command_args = normalize_shell_args(args)
                _validate_kill_after(kill_after)
                # A sandboxed tilde never selects the host HOME as cwd.
                cwd_env = {"HOME": str(local_policy.workspace)} if local_policy else subprocess_env
                cwd = self._resolve_workdir(workdir, cwd_env)
                subprocess_env = (
                    await asyncio.to_thread(
                        _launch_env,
                        subprocess_env,
                        cwd,
                        launcher_storage_root=self._runtime_paths.storage_root,
                    )
                    if self._in_sandbox_request and local_policy is None and "PATH" in subprocess_env
                    else _launch_env(subprocess_env, cwd)
                )
            except (OSError, ValueError) as exc:
                refused = _not_started(f"Error: {exc}")
                # Structured workflow calls need the not-started metadata in the result.
                if isinstance(exc, ValueError) and named_worker and not structured_result_requested():
                    raise
                return refused
            argv = shell_subprocess_args(command_args, subprocess_env)
            log_root = self._resolved_workspace_dir or self._resolved_base_dir
            read_only = (
                (local_policy is not None and local_policy.mode == "read_only")
                or mount_read_only
                or (log_root is not None and not await asyncio.to_thread(_shell_directory_writable, log_root))
            )
            output_destination, spill_policy = _shell_output_policies(
                allow_spill=not read_only,
                workspace=local_policy.workspace if local_policy is not None else None,
            )
            scope = None if inline_only or local_policy is not None else current_shell_background_scope()
            wait_limit = default_run_timeout_seconds()
            bg_scope = scope if scope is not None and (kill_after is None or kill_after > wait_limit) else None
            background_log = (
                await asyncio.to_thread(self._background_log_policy, None if read_only else log_root)
                if bg_scope is not None
                else None
            )
            runner = (
                functools.partial(run_foreground, stdin=subprocess.DEVNULL, kill_group_after_exit=True)
                if inline_only
                else self._command_runner(
                    bg_scope=bg_scope,
                    kill_after=kill_after,
                    background_log=background_log,
                    local_policy=local_policy,
                )
            )
            result = await runner(
                argv=argv,
                env=subprocess_env,
                cwd=cwd,
                tail=tail,
                timeout=(
                    min(kill_after or wait_limit, wait_limit)
                    if inline_only
                    else wait_limit
                    if bg_scope is not None
                    else shell_call_timeout(kill_after)
                ),
                on_progress=report_tool_progress,
                output_destination=output_destination,
                spill_policy=spill_policy,
                launch_failure_exits=named_worker,
            )
            message = result.message
            if bg_scope is not None and result.handle is not None:
                bg_scope.had_backgrounded = True
                message = ToolReceiptText(message)
            if result.not_started:
                report_tool_metadata(not_started=True)
            elif result.return_code is not None:
                report_tool_metadata(exit_code=result.return_code)
            if named_worker and result.execution_error:
                raise ValueError(result.message)
            saved = result.saved_output
            if not result.failed and saved is not None:
                return ToolOutputFileHandled(saved)
            value = (
                ToolOutcome(
                    content=str(saved) if saved is not None else result.message,
                    is_error=True,
                    counts_as_tool_failure=result.execution_error or result.background_rejected,
                    saved_output=saved,
                )
                if result.failed
                else message
            )
            if saved is not None or result.output_file_handled or (spill_policy is not None and result.handle is None):
                return ToolOutputFileHandled(value)
            return value

    return MindRoomShellTools
