"""boxd tool configuration and native implementation."""

from __future__ import annotations

import asyncio
import hashlib
import posixpath
import re
from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Literal, cast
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
from mindroom.tools._boxd_io import CommandResult, read_stream_chunks, standalone_cd
from mindroom.tools.native_helpers import status_error_json, validate_action_params
from mindroom.tools.string_mapping import parse_string_mapping

if TYPE_CHECKING:
    from collections.abc import Collection

    from boxd import AsyncBoxd, Machine
    from boxd.resources.machines import AsyncMachines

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
_RESERVED_LABELS = frozenset({_CREATED_BY_LABEL[0], _REUSE_LABEL})
_LANGUAGES = {"python": "python3", "javascript": "node"}
_SIZES: dict[_BoxdSize, tuple[int, str]] = {"1x4": (1, "4G"), "2x8": (2, "8G"), "4x16": (4, "16G"), "8x32": (8, "32G")}
_UNUSABLE_STATUSES = frozenset({"destroyed", "failed"})
_NOT_READY_STATUSES = frozenset({"pending", "starting", "migrating"})
_RUN_PARAMS = {"code": ("code",), "shell": ("command",)}
_INSPECT_PARAMS = {"read_file": ("path",), "list_files": ("path",)}
_READ_PATH = {"read_file": "path"}
_FILES_PARAMS = {"create_file": ("path", "content"), "delete_file": ("path",), "change_directory": ("path",)}
_FILES_REQUIRED = dict.fromkeys(_FILES_PARAMS, "path")
_DEFAULT_INSTRUCTIONS = (
    "You have a boxd cloud machine (Ubuntu with Python, Node.js, Docker, and git) that keeps its files between replies. "
    "Execute code on it and report the actual output."
)
_optional_field = partial(ConfigField, required=False)
_validate_params = partial(validate_action_params, reject_blank_required=True)


def _normalize_choice[T: str](value: str | None, choices: Collection[T], field_name: str) -> T | None:
    normalized = (_optional_text(value) or "").lower()
    if normalized and normalized not in choices:
        msg = f"Unsupported boxd {field_name} {value!r}; expected one of: {', '.join(choices)}"
        raise ValueError(msg)
    return cast("T | None", normalized or None)


def _optional_text(value: str | None) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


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
        if reserved := _RESERVED_LABELS.intersection(self.machine_labels or {}):
            msg = f"boxd machine_labels cannot use reserved keys: {', '.join(sorted(reserved))}"
            raise ValueError(msg)
        self.machine_name_prefix = _optional_text(machine_name_prefix) or "mindroom"
        self.language = _normalize_choice(language, _LANGUAGES, "language") or "python"
        self.timeout = timeout
        self._reuse_key = normal_worker_key(worker_target) if worker_target is not None else None

        self._client: AsyncBoxd | None = None
        self._machine_id: str | None = None
        self._probed_machine_id: str | None = None
        self._working_directory = _HOME

        resolved_instructions = (
            instructions.strip() if isinstance(instructions, str) and instructions.strip() else _DEFAULT_INSTRUCTIONS
        )
        super().__init__(
            name="boxd_tools",
            instructions=resolved_instructions,
            tools=[self.boxd_run, self.boxd_inspect, self.boxd_files],
        )

    def _get_client(self) -> AsyncBoxd:
        if self._client is None:
            from boxd import AsyncBoxd

            self._client = AsyncBoxd(api_key=self.api_key, base_url=_BASE_URL, region=self.region, timeout=self.timeout)
        return self._client

    async def close(self) -> None:  # ty: ignore[incompatible-method-override] - the toolkit lifecycle awaits async close
        """Close the run's client, leaving the persistent machine and working directory intact."""
        client, self._client = self._client, None
        self._probed_machine_id = None
        if client is not None:
            await client.close()

    def _operation_error(self, function: str, action: str, exc: Exception) -> str:
        detail = f"timed out after {self.timeout}s" if isinstance(exc, TimeoutError) else str(exc)
        return status_error_json(f"Error in {function} ({action}): {detail}")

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

    async def _find_machine(self, machines: AsyncMachines, labels: dict[str, str]) -> Machine | None:
        found = await machines.list(org=self.org, labels=labels, region=self.region)
        # Forks can inherit our labels, but MindRoom only creates isolated, non-fork machines.
        eligible = (
            machine
            for machine in found
            if machine.status not in _UNUSABLE_STATUSES
            and machine.networking.isolated
            and (machine.source is None or machine.source.kind != "fork")
        )
        # Prefer private machines, but org service keys can only use the shared fleet.
        return min(eligible, key=attrgetter("shared"), default=None)

    async def _create_machine(self, machines: AsyncMachines, labels: dict[str, str]) -> Machine:
        from boxd.errors import ConflictError

        vcpu, memory = _SIZES[self.size] if self.size else (None, None)
        name = self._machine_name(labels)
        create = partial(
            machines.create,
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
            created = await create(name)
        except ConflictError as exc:
            if exc.code not in (None, "already_exists"):
                raise
            created = None
        # Concurrent replies converge on the machine that the service lists.
        machine = await self._find_machine(machines, labels) or created
        if machine is None:
            # The name belongs to a machine outside this toolkit's lookup filters.
            name = f"{name[:43]}-{uuid4().hex[:6]}"
            machine = await create(name)
        logger.info("boxd_machine_resolved_after_create", machine_id=machine.id, machine_name=name)
        return machine

    async def _get_machine_id(self) -> str:
        """Reuse the machine's identity but check its current status before each operation."""
        from boxd.errors import NotFoundError

        labels = {} if self.machine_id else self._labels()
        machines = self._get_client().machines
        machine = None
        if machine_id := self._machine_id or self.machine_id:
            try:
                machine = await machines.get(machine_id)
            except NotFoundError:
                if self.machine_id is not None:
                    raise
            # A deleted VM can return either a terminal status or NotFoundError.
            if self.machine_id is None and (machine is None or machine.status in _UNUSABLE_STATUSES):
                self._machine_id = self._probed_machine_id = None
                self._working_directory = _HOME
                msg = (
                    f"boxd machine {machine_id} is no longer available; working directory reset to {_HOME}. "
                    "Retry to use a fresh machine."
                )
                raise RuntimeError(msg)
        machine = machine or await self._find_machine(machines, labels)
        created = machine is None
        machine = machine or await self._create_machine(machines, labels)
        status = machine.status
        if status != "running":
            self._probed_machine_id = None
        if status in _UNUSABLE_STATUSES:
            msg = f"machine {machine.id} is {status!r}"
            raise RuntimeError(msg)
        if was_stopped := status == "stopped":
            await machines.start(machine.id)
        needs_probe = created or was_stopped or status in _NOT_READY_STATUSES
        if status not in {"suspended", "hibernated"} and (
            needs_probe or (status == "running" and self._probed_machine_id != machine.id)
        ):
            await self._wait_until_ready(machines, machine, allow_stopped=was_stopped)
            self._probed_machine_id = machine.id
        self._machine_id = machine.id
        return machine.id

    async def _wait_until_ready(self, machines: AsyncMachines, machine: Machine, *, allow_stopped: bool) -> None:
        from boxd.errors import AuthenticationError, BoxdError, NotFoundError, PermissionDeniedError

        while machine.status != "running":
            if machine.status in _UNUSABLE_STATUSES or (machine.status == "stopped" and not allow_stopped):
                msg = f"machine {machine.id} entered terminal state {machine.status!r} while waiting"
                raise RuntimeError(msg)
            await asyncio.sleep(0.5)
            machine = await machines.get(machine.id)
        probe = "exit 0" if machine.os == "windows" else "true"
        while True:
            try:
                async with machines.stream_exec(machine.id, command=probe, close_stdin=True) as stream:
                    await read_stream_chunks(stream, collect=False)
            except BoxdError as exc:
                if isinstance(exc, (AuthenticationError, PermissionDeniedError, NotFoundError)):
                    raise
            else:
                if stream.exit_code == 0:
                    return
            await asyncio.sleep(0.5)

    async def _exec(
        self,
        machine_id: str,
        command: list[str],
        *,
        cwd: str | None = None,
        source: str | None = None,
        include_env: bool = True,
    ) -> CommandResult:
        # The stream cancels the remote process group when we leave early, including on output overflow.
        async with self._get_client().machines.stream_exec(
            machine_id,
            command=command,
            env=self.machine_env_vars if include_env else None,
            cwd=cwd or self._working_directory,
            close_stdin=source is None,
        ) as stream:
            if source is not None:
                for offset in range(0, len(source), _STDIN_CHUNK_CHARS):
                    await stream.write(source[offset : offset + _STDIN_CHUNK_CHARS])
                await stream.write_eof()
            out, err = await read_stream_chunks(stream, collect=True)
        if (exit_code := stream.exit_code) is None:
            msg = "command stream ended without an exit code"
            raise RuntimeError(msg)
        return CommandResult(out, err, exit_code)

    def _resolve_path(self, raw_path: str) -> str:
        return posixpath.join(self._working_directory, raw_path)

    async def _change_dir(self, machine_id: str, raw_dir: str) -> str:
        target = self._resolve_path(raw_dir)
        command = ["/bin/sh", "-c", 'cd -P -- "$1" && pwd -P', "mindroom", target]
        result = await self._exec(machine_id, command, cwd="/", include_env=False)
        if self._machine_id != machine_id:
            msg = (
                f"boxd machine {machine_id} is no longer active; working directory was not updated. "
                "Retry to use the current machine."
            )
            raise RuntimeError(msg)
        if result.exit_code != 0:
            return f"Error: Directory {target} not found"
        directory = result.stdout.removesuffix("\n")
        if not directory.startswith("/") or "\n" in directory:
            return status_error_json("boxd did not return a single absolute working directory")
        self._working_directory = directory
        return f"Changed directory to: {directory}"

    async def boxd_run(self, action: _BoxdRunAction, code: str | None = None, command: str | None = None) -> str:
        """Run code or a shell command on the boxd machine.

        Actions:
        - `code`: execute `code` in the configured language (default Python).
        - `shell`: execute bash `command` in the current working directory (standalone `cd <dir>` updates cwd).
        """
        params = {"code": code, "command": command}
        if error := _validate_params("boxd_run", action, _RUN_PARAMS, params, required_by_action=_RUN_PARAMS):
            return status_error_json(error)
        try:
            async with asyncio.timeout(self.timeout):
                machine_id = await self._get_machine_id()
                if action == "code":
                    assert code is not None
                    # Stdin resolves imports from cwd without leaving a script behind on cancellation.
                    return (await self._exec(machine_id, [_LANGUAGES[self.language], "-"], source=code)).display()
                assert command is not None
                if target := standalone_cd(command.strip()):
                    return await self._change_dir(machine_id, target)
                return (await self._exec(machine_id, ["bash", "-c", command])).display()
        except Exception as exc:
            return self._operation_error("boxd_run", action, exc)

    async def boxd_inspect(self, action: _BoxdInspectAction, path: str | None = None) -> str:
        """Read-only inspection of files and directories on the boxd machine.

        Actions:
        - `read_file`: read contents of `path` (relative to working directory or absolute).
        - `list_files`: list entries in `path` (defaults to current working directory).
        """
        params = {"path": path}
        if error := _validate_params("boxd_inspect", action, _INSPECT_PARAMS, params, required_by_action=_READ_PATH):
            return status_error_json(error)
        try:
            async with asyncio.timeout(self.timeout):
                machine_id = await self._get_machine_id()
                target = self._resolve_path(path) if path else self._working_directory
                if action == "read_file":
                    data = await self._get_client().machines.fs.read(machine_id, target, length=MAX_READ_BYTES + 1)
                    if len(data) > MAX_READ_BYTES:
                        return status_error_json(f"Error reading file: {target} exceeds {MAX_READ_BYTES >> 20} MiB")
                    return data.decode("utf-8", errors="replace")
                result = await self._exec(machine_id, ["ls", "-la", "--", target], cwd="/", include_env=False)
                if result.exit_code != 0:
                    return status_error_json(f"Error listing directory: {result.display()}")
                return f"Contents of {target}:\n{result.display()}"
        except Exception as exc:
            return self._operation_error("boxd_inspect", action, exc)

    async def boxd_files(self, action: _BoxdFilesAction, path: str, content: str | None = None) -> str:
        """Create/overwrite files, delete files/directories, or change working directory on the boxd machine.

        Actions:
        - `create_file`: write `content` to `path` (creating parent directories as needed).
        - `delete_file`: remove file or directory at `path`.
        - `change_directory`: switch the current working directory to `path`.
        """
        params = {"path": path, "content": content}
        if error := _validate_params("boxd_files", action, _FILES_PARAMS, params, required_by_action=_FILES_REQUIRED):
            return status_error_json(error)
        if action == "create_file" and content is None:
            return status_error_json("Error creating file: content is required")
        try:
            async with asyncio.timeout(self.timeout):
                machine_id = await self._get_machine_id()
                if action == "change_directory":
                    return await self._change_dir(machine_id, path)
                target = self._resolve_path(path)
                fs = self._get_client().machines.fs
                if action == "create_file":
                    assert content is not None
                    await fs.write(machine_id, target, content.encode("utf-8"))
                    return f"File created/updated: {target}"
                await fs.remove(machine_id, target, recursive=True)
                return f"Deleted: {target}"
        except Exception as exc:
            return self._operation_error("boxd_files", action, exc)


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
        _optional_field(
            "api_key",
            "API Key",
            env=("BOXD_API_KEY",),
            type="password",
            placeholder="bxd_...",
            description="boxd API key",
        ),
        _optional_field(
            "org",
            "Organization",
            env=("BOXD_ORG",),
            placeholder="my-org",
            description="boxd organization for the machine. If None, uses the API key's organization",
        ),
        _optional_field(
            "region",
            "Region",
            env=("BOXD_REGION",),
            placeholder="fra",
            description="boxd region for the machine (fra, nyc). Defaults to BOXD_REGION, then the home region (fra)",
        ),
        _optional_field(
            "machine_id",
            "Machine ID",
            description="Specific machine ID to use. If None, finds or creates one machine per MindRoom worker scope",
        ),
        _optional_field("from_snapshot", "From Snapshot", description="Snapshot to create new machines from"),
        _optional_field(
            "size",
            "Size",
            type="select",
            options=[
                {"label": f"{vcpu} vCPU / {memory[:-1]} GiB", "value": key} for key, (vcpu, memory) in _SIZES.items()
            ],
            description="vCPUs x GiB of memory for new machines. If None, uses the organization's default",
        ),
        _optional_field(
            "auto_suspend_timeout",
            "Auto Suspend Timeout",
            type="number",
            description="Seconds without network traffic before a new machine goes to standby (0 to disable)",
        ),
        _optional_field(
            "machine_env_vars",
            "Machine Environment Variables",
            type="password",
            placeholder='{"ENV_VAR": "value"}',
            description="Environment variables for code and commands run in Bash (JSON format)",
        ),
        _optional_field(
            "machine_labels",
            "Machine Labels",
            default="{}",
            placeholder='{"label": "value"}',
            description="Labels for new machines, also used to find them again (JSON format)",
        ),
        _optional_field(
            "machine_name_prefix",
            "Machine Name Prefix",
            default="mindroom",
            description="Prefix of new machine names, also used to keep machine lookups separate",
        ),
        _optional_field(
            "language",
            "Language",
            default="python",
            placeholder="python",
            description="Language for the code action (python, javascript)",
        ),
        _optional_field("timeout", "Timeout", type="number", default=300, description="Timeout in seconds"),
        _optional_field(
            "instructions",
            "Instructions",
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
