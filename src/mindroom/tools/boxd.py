"""boxd tool configuration and native implementation."""

from __future__ import annotations

import hashlib
import posixpath
import re
import shlex
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.logging_config import get_logger
from mindroom.path_confinement import MAX_READ_BYTES
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
)
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.worker_routing import normal_worker_key
from mindroom.tools.native_helpers import prepare_python_code, require_non_empty, status_error_json
from mindroom.tools.string_mapping import parse_string_mapping

if TYPE_CHECKING:
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["boxd_tools"]

logger = get_logger(__name__)

_BoxdRunAction = Literal["code", "shell"]
_BoxdInspectAction = Literal["read_file", "list_files"]
_BoxdFilesAction = Literal["create_file", "delete_file", "change_directory"]
_BoxdSize = Literal["1x4", "2x8", "4x16", "8x32"]
# Pinned so an ambient BOXD_BASE_URL or BOXD_API_URL can never send the API key to another endpoint.
_BASE_URL = "https://boxd.sh:9443"
_HOME = "/home/boxd"
_CREATED_BY_LABEL = ("created-by", "mindroom")
_REUSE_LABEL = "mindroom-worker"
_LANGUAGES = {"python": ("python3", ".py"), "javascript": ("node", ".js"), "typescript": ("node", ".ts")}
_SIZES: dict[str, tuple[int, str]] = {"1x4": (1, "4G"), "2x8": (2, "8G"), "4x16": (4, "16G"), "8x32": (8, "32G")}
_UNUSABLE_STATUSES = frozenset({"destroyed", "failed"})
_NOT_READY_STATUSES = frozenset({"pending", "starting", "stopped"})
# Runs the command in bash with its stdout and stderr kept in files on the machine, and returns at most one byte
# more than MAX_READ_BYTES of each, so a large output is refused without loading it into MindRoom.
_CAPPED_COMMAND = (
    'out=$(mktemp) && err=$(mktemp) || exit 125; bash -c "$1" >"$out" 2>"$err"; status=$?; '
    f'head -c {MAX_READ_BYTES + 1} "$out"; head -c {MAX_READ_BYTES + 1} "$err" >&2; rm -f "$out" "$err"; exit $status'
)
_DEFAULT_INSTRUCTIONS = (
    "You have a boxd cloud machine (Ubuntu with Python, Node.js, Docker, and git) that keeps its files between replies. "
    "Execute code on it and report the actual output."
)


def _normalize_choice(value: str | None, choices: dict[str, Any], field_name: str) -> str | None:
    if value is None or not str(value).strip():
        return None
    normalized = str(value).strip().lower()
    if normalized not in choices:
        msg = f"Unsupported boxd {field_name} {value!r}; expected one of: {', '.join(choices)}"
        raise ValueError(msg)
    return normalized


def _optional_text(value: str | None) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _reuse_key(worker_target: ResolvedWorkerTarget | None) -> str | None:
    """Return the MindRoom worker key a machine serves, so calls that would share a worker share a machine."""
    if worker_target is None:
        return "default"
    return normal_worker_key(worker_target)


def _format_exec_result(result: Any) -> str:  # noqa: ANN401 - optional boxd.models.ExecResult
    stdout, stderr = bytes(result.stdout), bytes(result.stderr)
    if len(stdout) > MAX_READ_BYTES or len(stderr) > MAX_READ_BYTES:
        msg = f"command output exceeds {MAX_READ_BYTES >> 20} MiB"
        raise ValueError(msg)
    out, err = stdout.decode("utf-8", errors="replace"), stderr.decode("utf-8", errors="replace")
    if result.exit_code == 0 and not err:
        return out
    parts = [out] if out else []
    if err:
        parts.append(f"STDERR:\n{err}")
    parts.append(f"Exit code: {result.exit_code}")
    return "\n".join(parts)


class _BoxdTools(Toolkit):
    """Execute code, shell commands, and file operations on a boxd cloud machine."""

    def __init__(
        self,
        api_key: str | None = None,
        org: str | None = None,
        region: str | None = None,
        machine_id: str | None = None,
        from_snapshot: str | None = None,
        size: _BoxdSize | None = None,
        auto_suspend_timeout: int | None = None,
        machine_env_vars: dict[str, str] | str | None = None,
        machine_labels: dict[str, str] | str | None = None,
        machine_name_prefix: str | None = "mindroom",
        language: str | None = None,
        timeout: int = 300,
        instructions: str | None = None,
        *,
        worker_target: ResolvedWorkerTarget | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            msg = "boxd API key is required."
            raise ValueError(msg)

        self.api_key = api_key.strip()
        self.org = _optional_text(org)
        self.region = _optional_text(region)
        self.machine_id = _optional_text(machine_id)
        self.from_snapshot = _optional_text(from_snapshot)
        self.size = _normalize_choice(size, _SIZES, "size")
        self.auto_suspend_timeout = auto_suspend_timeout
        self.machine_env_vars = parse_string_mapping(machine_env_vars, field_name="machine_env_vars")
        self.machine_labels = parse_string_mapping(machine_labels, field_name="machine_labels")
        self.machine_name_prefix = _optional_text(machine_name_prefix) or "mindroom"
        self.language = _normalize_choice(language, _LANGUAGES, "language") or "python"
        self.timeout = timeout
        self._reuse_key = _reuse_key(worker_target)
        self._agent_name = worker_target.routing_agent_name if worker_target is not None else None

        self._client: Any | None = None
        self._ready_machine_id: str | None = None
        self._working_directory = _HOME

        resolved_instructions = (
            instructions.strip() if isinstance(instructions, str) and instructions.strip() else _DEFAULT_INSTRUCTIONS
        )
        super().__init__(
            name="boxd_tools",
            instructions=resolved_instructions,
            tools=[self.boxd_run, self.boxd_inspect, self.boxd_files],
        )

    def _get_client(self) -> Any:  # noqa: ANN401 - optional boxd.Boxd client
        if self._client is None:
            from boxd import Boxd

            self._client = Boxd(api_key=self.api_key, base_url=_BASE_URL, region=self.region)
        return self._client

    def _labels(self) -> dict[str, str]:
        """Labels that find this toolkit's machine again, on top of any configured ones."""
        if self._reuse_key is None:
            msg = "boxd needs a resolved MindRoom worker for this agent, or a configured machine_id"
            raise ValueError(msg)
        digest = hashlib.sha256(self._reuse_key.encode()).hexdigest()[:16]
        return {**(self.machine_labels or {}), _CREATED_BY_LABEL[0]: _CREATED_BY_LABEL[1], _REUSE_LABEL: digest}

    def _machine_name(self, labels: dict[str, str]) -> str:
        agent = re.sub(r"[^a-z0-9-]+", "-", (self._agent_name or "agent").lower()).strip("-") or "agent"
        prefix = re.sub(r"[^a-z0-9-]+", "-", self.machine_name_prefix.lower()).strip("-") or "mindroom"
        return f"{prefix}-{agent}"[:50].rstrip("-") + f"-{labels[_REUSE_LABEL][:8]}"

    def _find_machine(self, labels: dict[str, str]) -> Any | None:  # noqa: ANN401 - optional boxd.Machine
        machines = self._get_client().machines.list(org=self.org, labels=labels, region=self.region)
        usable = [machine for machine in machines if machine.status not in _UNUSABLE_STATUSES]
        return usable[0] if usable else None

    def _create_machine(self, labels: dict[str, str]) -> Any:  # noqa: ANN401 - optional boxd.Machine
        from boxd.errors import ConflictError

        vcpu, memory = _SIZES[self.size] if self.size else (None, None)
        name = self._machine_name(labels)
        machines = self._get_client().machines

        def create(machine_name: str) -> Any:  # noqa: ANN401 - optional boxd.Machine
            return machines.create(
                machine_name,
                org=self.org,
                from_snapshot=self.from_snapshot,
                isolated=True,
                labels=labels,
                vcpu=vcpu,
                memory=memory,
                auto_suspend_timeout=self.auto_suspend_timeout,
                region=self.region,
            )

        try:
            created = create(name)
        except ConflictError:
            created = None
        # A concurrent reply may have created this worker's machine under the same name first; the listed one is used.
        machine = self._find_machine(labels) or created
        if machine is None:
            # The name belongs to a machine this toolkit did not create, such as another MindRoom installation's.
            # A conflict on the new name is not about the name, so it is raised as it is.
            name = f"{name[:43]}-{uuid4().hex[:6]}"
            machine = create(name)
        logger.info("boxd_machine_resolved_after_create", machine_id=machine.id, machine_name=name)
        return machine

    def _get_machine_id(self) -> str:
        """Return the id of a running machine, creating, starting, or waiting for it once per reply."""
        if self._ready_machine_id is not None:
            return self._ready_machine_id
        machines = self._get_client().machines
        if self.machine_id:
            machine = machines.get(self.machine_id)
        else:
            labels = self._labels()
            machine = self._find_machine(labels) or self._create_machine(labels)
        if machine.status == "stopped":
            machines.start(machine.id)
        if machine.status in _NOT_READY_STATUSES:
            machines.wait_until_ready(machine.id, timeout=self.timeout)
        self._ready_machine_id = machine.id
        return machine.id

    def _exec(self, command: str, cwd: str | None = None) -> Any:  # noqa: ANN401 - optional boxd.models.ExecResult
        return self._get_client().machines.exec(
            self._get_machine_id(),
            ["bash", "-c", _CAPPED_COMMAND, "mindroom", command],
            env=self.machine_env_vars,
            cwd=cwd or self._working_directory,
            timeout=self.timeout,
            encoding="buffer",
        )

    def _resolve_path(self, raw_path: str) -> str:
        if raw_path.startswith("/"):
            return posixpath.normpath(raw_path)
        return posixpath.normpath(posixpath.join(self._working_directory, raw_path))

    def _change_dir(self, raw_dir: str) -> str:
        target = self._resolve_path(raw_dir)
        if self._exec(f"test -d {shlex.quote(target)}", cwd="/").exit_code != 0:
            return f"Error: Directory {target} not found"
        self._working_directory = target
        return f"Changed directory to: {target}"

    def _run_code(self, source: str) -> str:
        interpreter, suffix = _LANGUAGES[self.language]
        if self.language == "python":
            source = prepare_python_code(source)
        script = f"/tmp/mindroom-{uuid4().hex}{suffix}"  # noqa: S108 - a path on the remote machine
        self._get_client().machines.fs.write(self._get_machine_id(), script, source.encode())
        quoted = shlex.quote(script)
        return _format_exec_result(self._exec(f"{interpreter} {quoted}; status=$?; rm -f {quoted}; exit $status"))

    def boxd_run(
        self,
        action: _BoxdRunAction,
        code: str | None = None,
        command: str | None = None,
    ) -> str:
        """Run code or a shell command on the boxd machine.

        Actions:
        - `code`: execute `code` in the configured language (default Python).
        - `shell`: execute bash `command` in the current working directory (standalone `cd <dir>` updates cwd).
        """
        try:
            if action == "code":
                return self._run_code(require_non_empty(code, "code"))
            if action == "shell":
                cmd = require_non_empty(command, "command")
                if cmd.startswith("cd ") and "&&" not in cmd and ";" not in cmd and "|" not in cmd:
                    return self._change_dir(cmd[3:].strip())
                return _format_exec_result(self._exec(cmd))
        except Exception as exc:
            return status_error_json(f"Error in boxd_run ({action}): {exc}")
        return status_error_json(f"Unsupported action: {action}")

    def boxd_inspect(
        self,
        action: _BoxdInspectAction,
        path: str | None = None,
    ) -> str:
        """Read-only inspection of files and directories on the boxd machine.

        Actions:
        - `read_file`: read contents of `path` (relative to working directory or absolute).
        - `list_files`: list entries in `path` (defaults to current working directory).
        """
        try:
            if action == "read_file":
                target = self._resolve_path(require_non_empty(path, "path"))
                data = self._get_client().machines.fs.read(self._get_machine_id(), target, length=MAX_READ_BYTES + 1)
                if len(data) > MAX_READ_BYTES:
                    return status_error_json(f"Error reading file: {target} exceeds {MAX_READ_BYTES >> 20} MiB")
                return data.decode("utf-8", errors="replace")
            if action == "list_files":
                target = self._resolve_path(path) if path else self._working_directory
                result = self._exec(f"ls -la {shlex.quote(target)}")
                listing = _format_exec_result(result)
                if result.exit_code != 0:
                    return status_error_json(f"Error listing directory: {listing}")
                return f"Contents of {target}:\n{listing}"
        except Exception as exc:
            return status_error_json(f"Error in boxd_inspect ({action}): {exc}")
        return status_error_json(f"Unsupported action: {action}")

    def boxd_files(
        self,
        action: _BoxdFilesAction,
        path: str,
        content: str | None = None,
    ) -> str:
        """Create/overwrite files, delete files/directories, or change working directory on the boxd machine.

        Actions:
        - `create_file`: write `content` to `path` (creating parent directories as needed).
        - `delete_file`: remove file or directory at `path`.
        - `change_directory`: switch per-reply working directory to `path`.
        """
        try:
            raw_path = require_non_empty(path, "path")
            if action == "change_directory":
                return self._change_dir(raw_path)
            target = self._resolve_path(raw_path)
            fs = self._get_client().machines.fs
            if action == "create_file":
                if content is None:
                    return status_error_json("Error creating file: content is required")
                fs.write(self._get_machine_id(), target, content.encode("utf-8"))
                return f"File created/updated: {target}"
            if action == "delete_file":
                fs.remove(self._get_machine_id(), target, recursive=True)
                return f"Deleted: {target}"
        except Exception as exc:
            return status_error_json(f"Error in boxd_files ({action}): {exc}")
        return status_error_json(f"Unsupported action: {action}")


@register_tool_with_metadata(
    name="boxd",
    file_access=ToolFileAccess.NONE,
    requires_primary_runtime=True,
    display_name="boxd",
    description="Execute code on persistent, isolated boxd cloud machines",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaTerminal",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("BOXD_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            placeholder="bxd_...",
            description="boxd API key",
        ),
        ConfigField(
            name="org",
            env=("BOXD_ORG",),
            label="Organization",
            type="text",
            required=False,
            placeholder="my-org",
            description="boxd organization for the machine. If None, uses the API key's organization",
        ),
        ConfigField(
            name="region",
            label="Region",
            type="text",
            required=False,
            placeholder="fra",
            description="boxd region for the machine (fra, nyc). If None, uses the organization's default",
        ),
        ConfigField(
            name="machine_id",
            label="Machine ID",
            type="text",
            required=False,
            description="Specific machine ID to use. If None, finds or creates one machine per MindRoom worker scope",
        ),
        ConfigField(
            name="from_snapshot",
            label="From Snapshot",
            type="text",
            required=False,
            description="Snapshot to create new machines from",
        ),
        ConfigField(
            name="size",
            label="Size",
            type="select",
            required=False,
            options=[
                {"label": f"{vcpu} vCPU / {memory[:-1]} GiB", "value": key} for key, (vcpu, memory) in _SIZES.items()
            ],
            description="vCPUs x GiB of memory for new machines. If None, uses the organization's default",
        ),
        ConfigField(
            name="auto_suspend_timeout",
            label="Auto Suspend Timeout",
            type="number",
            required=False,
            description="Seconds without network traffic before a new machine goes to standby (0 to disable)",
        ),
        ConfigField(
            name="machine_env_vars",
            label="Machine Environment Variables",
            type="password",
            required=False,
            placeholder='{"ENV_VAR": "value"}',
            description="Environment variables for every command (JSON format)",
        ),
        ConfigField(
            name="machine_labels",
            label="Machine Labels",
            type="text",
            required=False,
            default="{}",
            placeholder='{"label": "value"}',
            description="Labels for new machines, also used to find them again (JSON format)",
        ),
        ConfigField(
            name="machine_name_prefix",
            label="Machine Name Prefix",
            type="text",
            required=False,
            default="mindroom",
            description="Prefix of the names of new machines",
        ),
        ConfigField(
            name="language",
            label="Language",
            type="text",
            required=False,
            default="python",
            placeholder="python",
            description="Language for the code action (python, javascript, typescript)",
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=300,
            description="Timeout for machine operations in seconds",
        ),
        ConfigField(
            name="instructions",
            label="Instructions",
            type="text",
            required=False,
            placeholder="Custom guidelines for the toolkit",
            description="Custom instructions for the toolkit",
        ),
    ],
    managed_init_args=(ToolManagedInitArg.WORKER_TARGET,),
    dependencies=["boxd"],
    docs_url="https://docs.mindroom.chat/tools/automation-and-platforms/#boxd",
    function_names=("boxd_files", "boxd_inspect", "boxd_run"),
    action_scoped_grants=("boxd_files", "boxd_inspect", "boxd_run"),
)
def boxd_tools() -> type[Toolkit]:
    """Return boxd tools for code execution on persistent cloud machines."""
    return _BoxdTools
