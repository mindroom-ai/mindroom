"""boxd tool configuration and native implementation."""

from __future__ import annotations

import hashlib
import posixpath
import re
import shlex
from contextlib import suppress
from threading import Event, Lock, Timer
from time import monotonic
from typing import TYPE_CHECKING, Literal, NamedTuple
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
from mindroom.tool_system.worker_routing import normal_worker_key, worker_key_agent_name
from mindroom.tools.native_helpers import status_error_json, validate_action_params
from mindroom.tools.string_mapping import parse_string_mapping

if TYPE_CHECKING:
    from collections.abc import Collection

    from boxd import Boxd, ExecStream, Machine
    from boxd.resources.machines import Machines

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
_STDIN_CHUNK_CHARS = 1 << 16
_CREATED_BY_LABEL = ("created-by", "mindroom")
_REUSE_LABEL = "mindroom-worker"
_LANGUAGES = {"python": "python3", "javascript": "node"}
_SIZES: dict[str, tuple[int, str]] = {"1x4": (1, "4G"), "2x8": (2, "8G"), "4x16": (4, "16G"), "8x32": (8, "32G")}
_UNUSABLE_STATUSES = frozenset({"destroyed", "failed"})
_NOT_READY_STATUSES = frozenset({"pending", "starting", "migrating"})
# shlex.split does not recognize shell operators or expansions. Only intercept one literal path word.
_LITERAL_CD = re.compile(r"""cd[ \t]+(?:[^\s'"\\;&|<>()$`*?\[~{}#!]|\\[^\n]|'[^']*'|"(?:[^"$`\\]|\\["\\])*")+""")
_RUN_PARAMS = {"code": ("code",), "shell": ("command",)}
_INSPECT_PARAMS = {"read_file": ("path",), "list_files": ("path",)}
_FILES_PARAMS = {"create_file": ("path", "content"), "delete_file": ("path",), "change_directory": ("path",)}
_DEFAULT_INSTRUCTIONS = (
    "You have a boxd cloud machine (Ubuntu with Python, Node.js, Docker, and git) that keeps its files between replies. "
    "Execute code on it and report the actual output."
)


def _normalize_choice(value: str | None, choices: Collection[str], field_name: str) -> str | None:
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
    return normal_worker_key(worker_target) if worker_target is not None else None


class _CommandResult(NamedTuple):
    stdout: str
    stderr: str
    exit_code: int

    def display(self) -> str:
        if not self.stderr and self.exit_code == 0:
            return self.stdout
        err = f"STDERR:\n{self.stderr}" if self.stderr else ""
        return "\n".join(filter(None, (self.stdout, err, f"Exit code: {self.exit_code}")))


def _remaining(deadline: float, message: str) -> float:
    if (remaining := deadline - monotonic()) <= 0:
        raise TimeoutError(message)
    return remaining


def _standalone_cd(command: str) -> str | None:
    if _LITERAL_CD.fullmatch(command):
        try:
            args = shlex.split(command)
        except ValueError:
            return None
        if len(args) == 2 and args[0] == "cd" and args[1] and not args[1].startswith("-"):
            return args[1]
    return None


class _BoxdTools(Toolkit):
    """Execute code, shell commands, and file operations on a boxd cloud machine."""

    requires_connect = True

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
        if timeout <= 0:
            msg = "boxd timeout must be positive"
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

        self._client: Boxd | None = None
        self._ready_machine_id: str | None = None
        self._working_directory = _HOME
        self._lock = Lock()
        self._closed = False
        self._cancel_event = Event()
        self._active_streams: set[ExecStream] = set()

        resolved_instructions = (
            instructions.strip() if isinstance(instructions, str) and instructions.strip() else _DEFAULT_INSTRUCTIONS
        )
        super().__init__(
            name="boxd_tools",
            instructions=resolved_instructions,
            tools=[self.boxd_run, self.boxd_inspect, self.boxd_files],
        )

    def _check_open(self, cancel_event: Event) -> None:
        if self._closed or cancel_event.is_set():
            msg = "boxd toolkit was closed"
            raise RuntimeError(msg)

    def _get_client(self, cancel_event: Event) -> Boxd:
        with self._lock:
            self._check_open(cancel_event)
            if self._client is None:
                from boxd import Boxd

                self._client = Boxd(api_key=self.api_key, base_url=_BASE_URL, region=self.region, timeout=self.timeout)
            return self._client

    def connect(self) -> None:
        """Open a fresh run lifetime; the client still opens only on first use."""
        with self._lock:
            self._closed = False
            self._cancel_event = Event()

    def close(self) -> None:
        """Close the run's client, leaving the persistent machine and working directory intact."""
        with self._lock:
            self._closed = True
            self._cancel_event.set()
            streams = tuple(self._active_streams)
            self._active_streams.clear()
            client, self._client = self._client, None
            self._ready_machine_id = None
        for stream in streams:
            with suppress(Exception):
                stream.close()
        if client is not None:
            client.close()

    def _labels(self) -> dict[str, str]:
        """Labels that find this toolkit's machine again, on top of any configured ones."""
        if self._reuse_key is None:
            msg = "boxd needs a resolved MindRoom worker for this agent, or a configured machine_id"
            raise ValueError(msg)
        digest = hashlib.sha256(f"{self.machine_name_prefix}\0{self._reuse_key}".encode()).hexdigest()[:16]
        return {**(self.machine_labels or {}), _CREATED_BY_LABEL[0]: _CREATED_BY_LABEL[1], _REUSE_LABEL: digest}

    def _machine_name(self, labels: dict[str, str]) -> str:
        agent = worker_key_agent_name(self._reuse_key) if self._reuse_key else None
        name = f"{self.machine_name_prefix}-{agent}" if agent else self.machine_name_prefix
        prefix = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-") or "mindroom"
        return prefix[:50].rstrip("-") + f"-{labels[_REUSE_LABEL][:8]}"

    def _find_machine(self, labels: dict[str, str], cancel_event: Event) -> Machine | None:
        machines = self._get_client(cancel_event).machines.list(org=self.org, labels=labels, region=self.region)
        return next((machine for machine in machines if machine.status not in _UNUSABLE_STATUSES), None)

    def _create_machine(self, labels: dict[str, str], cancel_event: Event) -> Machine:
        from boxd.errors import ConflictError

        vcpu, memory = _SIZES[self.size] if self.size else (None, None)
        name = self._machine_name(labels)

        def create(machine_name: str) -> Machine:
            return self._get_client(cancel_event).machines.create(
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
        except ConflictError as exc:
            if exc.code not in (None, "already_exists"):
                raise
            created = None
        # A concurrent reply may have created this worker's machine under the same name first; the listed one is used.
        machine = self._find_machine(labels, cancel_event) or created
        if machine is None:
            # The name belongs to a machine this toolkit did not create, such as another MindRoom installation's.
            # A conflict on the new name is not about the name, so it is raised as it is.
            name = f"{name[:43]}-{uuid4().hex[:6]}"
            machine = create(name)
        logger.info("boxd_machine_resolved_after_create", machine_id=machine.id, machine_name=name)
        return machine

    def _get_machine_id(self, cancel_event: Event, *, deadline: float) -> str:
        """Resolve the machine once per run, allowing sleeping machines to wake on demand."""
        with self._lock:
            self._check_open(cancel_event)
            if self._ready_machine_id is not None:
                return self._ready_machine_id
        created = False
        if self.machine_id:
            machine = self._get_client(cancel_event).machines.get(self.machine_id)
        else:
            labels = self._labels()
            machine = self._find_machine(labels, cancel_event)
            if machine is None:
                machine = self._create_machine(labels, cancel_event)
                created = True
        was_stopped = machine.status == "stopped"
        if created or was_stopped or machine.status in _NOT_READY_STATUSES:
            machines = self._get_client(cancel_event).machines
            if was_stopped:
                _remaining(deadline, f"machine {machine.id} did not become ready within {self.timeout}s")
                machines.start(machine.id)
            self._wait_until_ready(
                machines,
                machine,
                deadline=deadline,
                cancel_event=cancel_event,
                allow_stopped=was_stopped,
            )
        with self._lock:
            self._check_open(cancel_event)
            self._ready_machine_id = machine.id
        return machine.id

    def _wait_until_ready(
        self,
        machines: Machines,
        machine: Machine,
        *,
        deadline: float,
        cancel_event: Event,
        allow_stopped: bool,
    ) -> None:
        from boxd.errors import BoxdError

        timeout_message = f"machine {machine.id} did not become ready within {self.timeout}s"
        while True:
            self._check_open(cancel_event)
            remaining = _remaining(deadline, timeout_message)
            status = machine.status
            if status in _UNUSABLE_STATUSES or (status == "stopped" and not allow_stopped):
                msg = f"machine {machine.id} entered terminal state {status!r} while waiting"
                raise RuntimeError(msg)
            if status == "running":
                probe = "exit 0" if machine.os == "windows" else "true"
                with suppress(BoxdError):
                    if machines.exec(machine.id, probe, timeout=remaining).exit_code == 0:
                        self._check_open(cancel_event)
                        _remaining(deadline, timeout_message)
                        return
            cancel_event.wait(min(0.5, max(0.0, deadline - monotonic())))
            if status != "running":
                self._check_open(cancel_event)
                _remaining(deadline, timeout_message)
                machine = machines.get(machine.id)

    def _exec(
        self,
        command: list[str],
        cancel_event: Event,
        *,
        cwd: str | None = None,
        source: str | None = None,
    ) -> _CommandResult:
        deadline = monotonic() + self.timeout
        machine_id = self._get_machine_id(cancel_event, deadline=deadline)
        machines = self._get_client(cancel_event).machines
        # exec() collects the whole response. Use the cancellable stream instead, and never replay a command.
        _remaining(deadline, f"command timed out after {self.timeout}s")
        stream = machines.stream_exec(
            machine_id,
            command=command,
            env=self.machine_env_vars,
            cwd=cwd or self._working_directory,
            close_stdin=source is None,
        )
        try:
            with stream:
                with self._lock:
                    self._check_open(cancel_event)
                    self._active_streams.add(stream)
                return self._collect_output(stream, source, deadline=deadline, cancel_event=cancel_event)
        finally:
            with self._lock:
                self._active_streams.discard(stream)

    def _collect_output(
        self,
        stream: ExecStream,
        source: str | None,
        *,
        deadline: float,
        cancel_event: Event,
    ) -> _CommandResult:
        from boxd.errors import BoxdError

        stdout, stderr = bytearray(), bytearray()
        expired = Event()
        timeout_message = f"command timed out after {self.timeout}s"
        self._check_open(cancel_event)

        def cancel() -> None:
            expired.set()
            stream.close()  # Cancels the RPC and the server terminates the remote process group.

        timer = Timer(_remaining(deadline, timeout_message), cancel)
        timer.daemon = True
        timer.start()
        try:
            if source is not None:
                for offset in range(0, len(source), _STDIN_CHUNK_CHARS):
                    stream.write(source[offset : offset + _STDIN_CHUNK_CHARS])
                stream.write_eof()
            for chunk in stream.iter_chunks():
                if len(stdout) + len(stderr) + len(chunk.data) > MAX_READ_BYTES:
                    stream.close()
                    msg = f"command output exceeds {MAX_READ_BYTES >> 20} MiB"
                    raise ValueError(msg)
                (stderr if chunk.is_stderr else stdout).extend(chunk.data)
        except (BoxdError, RuntimeError):
            # Cancellation interrupts the SDK reader (or a pending stdin write).
            self._check_open(cancel_event)
            if not expired.is_set():
                raise
        finally:
            timer.cancel()
            timer.join()
        self._check_open(cancel_event)
        _remaining(deadline, timeout_message)
        if (exit_code := stream.exit_code) is None:
            msg = "command stream ended without an exit code"
            raise RuntimeError(msg)
        return _CommandResult(
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
            exit_code,
        )

    def _resolve_path(self, raw_path: str) -> str:
        return posixpath.join(self._working_directory, raw_path)

    def _change_dir(self, raw_dir: str, cancel_event: Event) -> str:
        target = self._resolve_path(raw_dir)
        result = self._exec(["bash", "-c", 'cd -P -- "$1" && pwd -P', "mindroom", target], cancel_event, cwd="/")
        if result.exit_code != 0:
            return f"Error: Directory {target} not found"
        directory = result.stdout.removesuffix("\n")
        with self._lock:
            self._check_open(cancel_event)
            self._working_directory = directory
        return f"Changed directory to: {directory}"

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
        cancel_event = self._cancel_event
        if error := validate_action_params(
            "boxd_run",
            action,
            _RUN_PARAMS,
            {"code": code, "command": command},
            required_by_action=_RUN_PARAMS,
            reject_blank_required=True,
        ):
            return status_error_json(error)
        try:
            if action == "code":
                assert code is not None
                # Stdin programs resolve imports from cwd and need no script to clean up on cancellation.
                return self._exec([_LANGUAGES[self.language], "-"], cancel_event, source=code).display()
            assert command is not None
            if target := _standalone_cd(command.strip()):
                return self._change_dir(target, cancel_event)
            return self._exec(["bash", "-c", command], cancel_event).display()
        except Exception as exc:
            return status_error_json(f"Error in boxd_run ({action}): {exc}")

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
        cancel_event = self._cancel_event
        if error := validate_action_params(
            "boxd_inspect",
            action,
            _INSPECT_PARAMS,
            {"path": path},
            required_by_action={"read_file": ("path",)},
            reject_blank_required=True,
        ):
            return status_error_json(error)
        try:
            if action == "read_file":
                assert path is not None
                machine_id = self._get_machine_id(cancel_event, deadline=monotonic() + self.timeout)
                target = self._resolve_path(path)
                data = self._get_client(cancel_event).machines.fs.read(machine_id, target, length=MAX_READ_BYTES + 1)
                self._check_open(cancel_event)
                if len(data) > MAX_READ_BYTES:
                    return status_error_json(f"Error reading file: {target} exceeds {MAX_READ_BYTES >> 20} MiB")
                return data.decode("utf-8", errors="replace")
            target = self._resolve_path(path) if path else self._working_directory
            result = self._exec(["ls", "-la", "--", target], cancel_event)
            listing = result.display()
            if result.exit_code != 0:
                return status_error_json(f"Error listing directory: {listing}")
        except Exception as exc:
            return status_error_json(f"Error in boxd_inspect ({action}): {exc}")
        else:
            return f"Contents of {target}:\n{listing}"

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
        - `change_directory`: switch the current working directory to `path`.
        """
        cancel_event = self._cancel_event
        if error := validate_action_params(
            "boxd_files",
            action,
            _FILES_PARAMS,
            {"path": path, "content": content},
            required_by_action=dict.fromkeys(_FILES_PARAMS, ("path",)),
            reject_blank_required=True,
        ):
            return status_error_json(error)
        if action == "create_file" and content is None:
            return status_error_json("Error creating file: content is required")
        try:
            if action == "change_directory":
                return self._change_dir(path, cancel_event)
            target = self._resolve_path(path)
            machine_id = self._get_machine_id(cancel_event, deadline=monotonic() + self.timeout)
            fs = self._get_client(cancel_event).machines.fs
            if action == "create_file":
                assert content is not None
                fs.write(machine_id, target, content.encode("utf-8"))
                self._check_open(cancel_event)
                return f"File created/updated: {target}"
            fs.remove(machine_id, target, recursive=True)
            self._check_open(cancel_event)
        except Exception as exc:
            return status_error_json(f"Error in boxd_files ({action}): {exc}")
        else:
            return f"Deleted: {target}"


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
            env=("BOXD_REGION",),
            label="Region",
            type="text",
            required=False,
            placeholder="fra",
            description="boxd region for the machine (fra, nyc). Defaults to BOXD_REGION, then the home region (fra)",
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
            description="Prefix of new machine names, also used to keep machine lookups separate",
        ),
        ConfigField(
            name="language",
            label="Language",
            type="text",
            required=False,
            default="python",
            placeholder="python",
            description="Language for the code action (python, javascript)",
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
