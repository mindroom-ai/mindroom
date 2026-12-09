"""Daytona tool configuration and native implementation."""

from __future__ import annotations

import base64
import hashlib
import posixpath
import shlex
from threading import Lock
from typing import TYPE_CHECKING, Literal

import httpx

from mindroom.logging_config import get_logger
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.worker_routing import normal_worker_key
from mindroom.tools.native_helpers import (
    UNSET,
    prepare_python_code,
    require_non_blank_text,
    require_non_empty,
    resolve_bool_toggle,
    status_error_json,
    validate_action_params,
)
from mindroom.tools.string_mapping import parse_string_mapping

if TYPE_CHECKING:
    from daytona import Daytona, Sandbox

    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["daytona_tools"]

logger = get_logger(__name__)

_DaytonaRunAction = Literal["code", "shell"]
_DaytonaInspectAction = Literal["read_file", "list_files"]
_DaytonaFilesAction = Literal["create_file", "delete_file"]
_VALID_LANGUAGES = frozenset({"python", "javascript", "typescript"})
_RESERVED_LABELS = frozenset(
    {"code-toolbox-language", "created_by", "mindroom_namespace", "mindroom_worker", "language", "persistent"},
)
_UNUSABLE_STATES = frozenset({"destroyed", "destroying", "error", "build_failed"})
_DEFAULT_API_URL = "https://app.daytona.io/api"
_HOME = "/home/daytona"
_RUN_PARAMS = {"code": ("code",), "shell": ("command", "cwd")}
_RUN_REQUIRED = {"code": "code", "shell": "command"}
_DEFAULT_INSTRUCTIONS = "You have a Daytona remote sandbox. Execute code in the sandbox and report the actual output."


def _normalize_language(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized:
        return None
    if normalized not in _VALID_LANGUAGES:
        msg = f"Unsupported Daytona sandbox_language {value!r}; expected one of: {', '.join(sorted(_VALID_LANGUAGES))}"
        raise ValueError(msg)
    return normalized


def _resolve_sandbox_path(raw_path: str) -> str:
    return posixpath.normpath(posixpath.join(_HOME, raw_path))


class _DaytonaTools(Toolkit):
    """Execute code, shell commands, and file operations in a remote Daytona sandbox."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        sandbox_id: str | None = None,
        sandbox_language: str | None = None,
        sandbox_target: str | None = None,
        sandbox_os: str | None = None,
        auto_stop_interval: int | None = 60,
        sandbox_os_user: str | None = None,
        sandbox_env_vars: dict[str, str] | str | None = None,
        sandbox_labels: dict[str, str] | str | None = None,
        sandbox_public: bool | None = None,
        organization_id: str | None = None,
        timeout: int = 300,
        auto_create_sandbox: bool | None = UNSET,
        verify_ssl: bool | None = True,
        persistent: bool | None = UNSET,
        instructions: str | None = None,
        *,
        sandbox_namespace: str | None = None,
        worker_target: ResolvedWorkerTarget | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            msg = "Daytona API key is required."
            raise ValueError(msg)

        self.api_key = api_key.strip()
        self.api_url = api_url.strip() if isinstance(api_url, str) and api_url.strip() else None
        self.sandbox_id = sandbox_id.strip() if isinstance(sandbox_id, str) and sandbox_id.strip() else None
        self.sandbox_language = _normalize_language(sandbox_language) or "python"
        self.sandbox_target = (
            sandbox_target.strip() if isinstance(sandbox_target, str) and sandbox_target.strip() else None
        )
        self.sandbox_os = sandbox_os
        self.auto_stop_interval = auto_stop_interval
        self.sandbox_os_user = sandbox_os_user
        self.sandbox_env_vars = parse_string_mapping(sandbox_env_vars, field_name="sandbox_env_vars")
        self.sandbox_labels = parse_string_mapping(sandbox_labels, field_name="sandbox_labels")
        if reserved := _RESERVED_LABELS.intersection(self.sandbox_labels or {}):
            msg = f"daytona sandbox_labels cannot use reserved keys: {', '.join(sorted(reserved))}"
            raise ValueError(msg)
        self.sandbox_public = sandbox_public is True
        self.organization_id = (
            organization_id.strip() if isinstance(organization_id, str) and organization_id.strip() else None
        )
        self.timeout = timeout
        self.auto_create_sandbox = resolve_bool_toggle(auto_create_sandbox, default=True)
        # Keep TLS certificate verification enabled unless explicitly disabled with False.
        self.verify_ssl = verify_ssl is not False
        self.persistent = resolve_bool_toggle(persistent, default=True)
        self._reuse_namespace = (
            sandbox_namespace.strip() if self.persistent and isinstance(sandbox_namespace, str) else ""
        )
        if self.persistent and not self._reuse_namespace and self.sandbox_id is None and self.auto_create_sandbox:
            logger.warning(
                "daytona_persistent_reuse_disabled",
                detail="Using a sandbox scoped to the reply or Realtime call; set sandbox_namespace for worker reuse.",
            )
        self._reuse_key = normal_worker_key(worker_target) if worker_target is not None else None

        self._client: Daytona | None = None
        self._sandbox_lock = Lock()
        self._cached_sandbox: tuple[str | None, str] | None = None

        resolved_instructions = (
            instructions.strip() if isinstance(instructions, str) and instructions.strip() else _DEFAULT_INSTRUCTIONS
        )
        super().__init__(
            name="daytona_tools",
            instructions=resolved_instructions,
            tools=[self.daytona_run, self.daytona_inspect, self.daytona_files],
        )

    def _reject_ambient_daytona_env(self) -> None:
        """Fail closed before Daytona() starts if ambient env/.env values would leak into unset fields."""
        from daytona._utils.env import DaytonaEnvReader

        env_reader = DaytonaEnvReader()
        leaked: list[str] = []
        if self.sandbox_target is None and env_reader.get("DAYTONA_TARGET"):
            leaked.append("DAYTONA_TARGET")
        if self.organization_id is None and env_reader.get("DAYTONA_ORGANIZATION_ID"):
            leaked.append("DAYTONA_ORGANIZATION_ID")
        if self.sandbox_target is None and env_reader.get("DAYTONA_JWT_TOKEN"):
            leaked.append("DAYTONA_JWT_TOKEN")
        if leaked:
            msg = (
                f"Ambient {', '.join(leaked)} detected while corresponding Daytona tool config is unset; "
                "configure the field explicitly or unset the ambient variable."
            )
            raise ValueError(msg)

    def _get_client(self) -> Daytona:
        if self._client is None:
            from daytona import Daytona, DaytonaConfig

            self._reject_ambient_daytona_env()
            config = DaytonaConfig(
                api_key=self.api_key,
                api_url=self.api_url or _DEFAULT_API_URL,
                target=self.sandbox_target,
                organization_id=self.organization_id,
                use_deprecated_polling=False,
                otel_enabled=False,
            )
            client = Daytona(config)
            if not self.verify_ssl:
                self._disable_client_tls_verification(client)
            self._client = client
        return self._client

    @staticmethod
    def _disable_client_tls_verification(client: Daytona) -> None:
        """Disable TLS verification on this single Daytona client instance only."""
        from daytona_api_client.rest import RESTClientObject

        api_client = getattr(client, "_api_client", None)
        if api_client is not None:
            api_client.configuration.verify_ssl = False
            api_client.rest_client = RESTClientObject(api_client.configuration)
            if hasattr(client, "_clone_api_client_to_toolbox_api_client"):
                client._toolbox_api_client = client._clone_api_client_to_toolbox_api_client()
        old_http = getattr(client, "_http_client", None)
        if isinstance(old_http, httpx.Client):
            timeout = old_http.timeout
            old_http.close()
            client._http_client = httpx.Client(verify=False, timeout=timeout)  # noqa: S501 - explicit verify_ssl=False

    def _labels(self) -> dict[str, str]:
        labels = {**(self.sandbox_labels or {}), "created_by": "mindroom", "language": self.sandbox_language}
        if self._reuse_namespace:
            if self._reuse_key is None:
                msg = "daytona needs a resolved MindRoom worker for this agent, or a configured sandbox_id"
                raise ValueError(msg)
            worker = hashlib.sha256(f"{self._reuse_namespace}\0{self._reuse_key}".encode()).hexdigest()[:32]
            labels.update(mindroom_namespace=self._reuse_namespace, mindroom_worker=worker, persistent="true")
        return labels

    def _find_sandbox(self, client: Daytona, labels: dict[str, str]) -> Sandbox | None:
        from daytona import ListSandboxesQuery

        query = ListSandboxesQuery(labels=labels, targets=[self.sandbox_target] if self.sandbox_target else None)
        # The SDK iterates all pages. SandboxState is a str enum, so both it and plain strings compare by value.
        sandboxes = client.list(query, request_timeout=self.timeout)
        eligible = (sandbox for sandbox in sandboxes if sandbox.state not in _UNUSABLE_STATES)
        sandbox = min(eligible, key=lambda sandbox: (sandbox.state != "started", sandbox.id), default=None)
        if sandbox is not None:
            # The list response does not include the sandbox environment.
            sandbox.refresh_data(request_timeout=self.timeout)
            if sandbox.state in _UNUSABLE_STATES:
                return None
            self._verify_sandbox_settings(sandbox)
        return sandbox

    def _verify_sandbox_settings(self, sandbox: Sandbox) -> None:
        if (
            sandbox.public != self.sandbox_public
            or sandbox.env != (self.sandbox_env_vars or {})
            or (self.sandbox_os_user is not None and sandbox.user != self.sandbox_os_user)
        ):
            msg = (
                f"daytona sandbox {sandbox.id} does not match sandbox_public, sandbox_env_vars, or sandbox_os_user. "
                "Back up any needed data and remove the old sandbox, or configure a new sandbox_namespace "
                "and retire the old sandbox separately."
            )
            raise RuntimeError(msg)

    def _create_sandbox(self, client: Daytona, labels: dict[str, str]) -> Sandbox:
        from daytona import CodeLanguage, CreateSandboxFromSnapshotParams

        params = CreateSandboxFromSnapshotParams(
            language=CodeLanguage(self.sandbox_language),
            os_user=self.sandbox_os_user,
            env_vars=self.sandbox_env_vars,
            auto_stop_interval=self.auto_stop_interval,
            labels=labels,
            public=self.sandbox_public,
        )
        # The SDK waits for the new sandbox to be started.
        return client.create(params, timeout=self.timeout)

    def _get_existing_sandbox(self, sandbox_id: str) -> Sandbox:
        from daytona import DaytonaNotFoundError

        client = self._get_client()
        sandbox = None
        try:
            sandbox = client.get(sandbox_id, request_timeout=self.timeout)
            if sandbox.state not in _UNUSABLE_STATES:
                if self.sandbox_id is None and self._reuse_namespace:
                    self._verify_sandbox_settings(sandbox)
                if sandbox.state != "started":
                    client.start(sandbox, timeout=self.timeout)
                return sandbox
        except Exception as exc:
            # A cached sandbox can also disappear or enter a terminal state while starting.
            lost = isinstance(exc, DaytonaNotFoundError) or (sandbox is not None and sandbox.state in _UNUSABLE_STATES)
            if self.sandbox_id is not None or not lost:
                raise
        else:
            if self.sandbox_id is not None:
                msg = f"daytona sandbox {sandbox_id} is {getattr(sandbox.state, 'value', sandbox.state)!r}"
                raise RuntimeError(msg)
        self._cached_sandbox = None
        msg = f"daytona sandbox {sandbox_id} is no longer available. Retry to use a fresh sandbox."
        raise RuntimeError(msg)

    def _select_sandbox(self) -> Sandbox:
        if self.persistent and not self._reuse_namespace and not self.auto_create_sandbox:
            msg = "daytona needs a sandbox_namespace or sandbox_id when auto_create_sandbox is disabled"
            raise ValueError(msg)
        labels = self._labels()
        client = self._get_client()
        sandbox = self._find_sandbox(client, labels) if self._reuse_namespace else None
        if sandbox is not None:
            try:
                if sandbox.state != "started":
                    client.start(sandbox, timeout=self.timeout)
            except Exception:
                if not self.auto_create_sandbox:
                    raise
            else:
                return sandbox
        elif self._reuse_namespace and not self.auto_create_sandbox:
            msg = "No matching daytona sandbox found and auto_create_sandbox is disabled."
            raise RuntimeError(msg)
        return self._create_sandbox(client, labels)

    def _get_or_create_sandbox(self) -> Sandbox:
        runtime = get_tool_runtime_context()
        turn_id = runtime.turn_id if runtime is not None else None
        if turn_id is None and (call := current_tool_call()) is not None:
            turn_id = call.context.run_id

        # A batch can enter the toolkit from multiple threads. Only sandbox selection holds the lock.
        with self._sandbox_lock:
            if self.sandbox_id is not None:
                return self._get_existing_sandbox(self.sandbox_id)
            # The Realtime run ID spans the voice call. Keep that scope only when persistence was requested.
            if runtime is not None and runtime.turn_id is None and not self.persistent:
                return self._select_sandbox()
            if self._cached_sandbox is not None and self._cached_sandbox[0] == turn_id:
                return self._get_existing_sandbox(self._cached_sandbox[1])

            sandbox = self._select_sandbox()
            self._cached_sandbox = (turn_id, sandbox.id)
            return sandbox

    def daytona_run(
        self,
        action: _DaytonaRunAction,
        code: str | None = None,
        command: str | None = None,
        cwd: str | None = None,
    ) -> str:
        """Run code or a shell command in the remote Daytona sandbox.

        Actions:
        - `code`: execute `code` in the configured sandbox language (default Python).
        - `shell`: execute a shell `command` with an optional per-call `cwd` (absolute or relative to `/home/daytona`,
          which is also the default).
        """
        params = {"code": code, "command": command, "cwd": cwd}
        if error := validate_action_params(
            "daytona_run",
            action,
            _RUN_PARAMS,
            params,
            required_by_action=_RUN_REQUIRED,
        ):
            return status_error_json(error)
        try:
            if action == "code":
                source = require_non_empty(code, "code")
                if self.sandbox_language == "python":
                    source = prepare_python_code(source)
                return str(self._get_or_create_sandbox().process.code_run(source).result)
            cmd = require_non_empty(command, "command")
            directory = _HOME if cwd is None else _resolve_sandbox_path(require_non_blank_text(cwd, "cwd"))
            return str(self._get_or_create_sandbox().process.exec(cmd, cwd=directory).result)
        except Exception as exc:
            return status_error_json(f"Error in daytona_run ({action}): {exc}")

    def daytona_inspect(
        self,
        action: _DaytonaInspectAction,
        path: str | None = None,
    ) -> str:
        """Read-only inspection of files and directories in the Daytona sandbox.

        Actions:
        - `read_file`: read contents of `path` (relative to `/home/daytona` or absolute).
        - `list_files`: list entries in `path` (defaults to `/home/daytona`).
        """
        try:
            if action == "read_file":
                target = _resolve_sandbox_path(require_non_empty(path, "path"))
                sandbox = self._get_or_create_sandbox()
                result = sandbox.process.exec(f"cat {shlex.quote(target)}")
                if result.exit_code != 0:
                    return status_error_json(f"Error reading file: {result.result}")
                return str(result.result)
            if action == "list_files":
                target = _resolve_sandbox_path(path) if path else _HOME
                sandbox = self._get_or_create_sandbox()
                result = sandbox.process.exec(f"ls -la {shlex.quote(target)}")
                if result.exit_code != 0:
                    return status_error_json(f"Error listing directory: {result.result}")
                return f"Contents of {target}:\n{result.result}"
        except Exception as exc:
            return status_error_json(f"Error in daytona_inspect ({action}): {exc}")
        return status_error_json(f"Unsupported action: {action}")

    def daytona_files(  # noqa: PLR0911
        self,
        action: _DaytonaFilesAction,
        path: str,
        content: str | None = None,
    ) -> str:
        """Create/overwrite files or delete files/directories in the Daytona sandbox.

        Relative paths are resolved against `/home/daytona`.

        Actions:
        - `create_file`: write `content` to `path` (creating parent directories as needed).
        - `delete_file`: remove file or directory at `path`.
        """
        if action not in ("create_file", "delete_file"):
            return status_error_json(f"Unsupported action: {action}")
        if action == "create_file" and content is None:
            return status_error_json("Error creating file: content is required")
        try:
            target = _resolve_sandbox_path(require_non_empty(path, "path"))
            sandbox = self._get_or_create_sandbox()
            if action == "create_file":
                assert content is not None
                parent = posixpath.dirname(target)
                if parent and parent != "/":
                    mkdir_res = sandbox.process.exec(f"mkdir -p {shlex.quote(parent)}")
                    if mkdir_res.exit_code != 0:
                        return status_error_json(f"Failed to create directory: {mkdir_res.result}")
                encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
                write_res = sandbox.process.exec(
                    f"printf %s {shlex.quote(encoded)} | base64 -d > {shlex.quote(target)}",
                )
                if write_res.exit_code != 0:
                    return status_error_json(f"Failed to create file: {write_res.result}")
                return f"File created/updated: {target}"
            check = sandbox.process.exec(
                f"test -d {shlex.quote(target)} && echo 'directory' || echo 'file'",
            )
            flag = "-rf" if "directory" in str(check.result) else "-f"
            rm_res = sandbox.process.exec(f"rm {flag} {shlex.quote(target)}")
            if rm_res.exit_code != 0:
                return status_error_json(f"Failed to delete: {rm_res.result}")
        except Exception as exc:
            return status_error_json(f"Error in daytona_files ({action}): {exc}")
        else:
            return f"Deleted: {target}"


@register_tool_with_metadata(
    name="daytona",
    file_access=ToolFileAccess.NONE,
    requires_primary_runtime=True,
    display_name="Daytona",
    description="Execute code in secure, remote sandbox environments",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaTerminal",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("DAYTONA_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            placeholder="dt_...",
            description="Daytona API key",
        ),
        ConfigField(
            name="api_url",
            env=("DAYTONA_API_URL",),
            label="API URL",
            type="url",
            required=False,
            placeholder="https://api.daytona.io",
            description="Daytona API URL",
        ),
        ConfigField(
            name="sandbox_id",
            label="Sandbox ID",
            type="text",
            required=False,
            placeholder="sandbox-123",
            description="Specific sandbox ID to use instead of finding or creating a sandbox",
        ),
        ConfigField(
            name="sandbox_namespace",
            label="Sandbox Namespace",
            type="text",
            required=False,
            description="Stable identifier unique to this MindRoom installation; required for automatic persistent reuse",
        ),
        ConfigField(
            name="sandbox_language",
            label="Sandbox Language",
            type="text",
            required=False,
            default="python",
            placeholder="python",
            description="Primary language for the sandbox (python, javascript, typescript)",
        ),
        ConfigField(
            name="sandbox_target",
            label="Sandbox Target",
            type="text",
            required=False,
            placeholder="target-config",
            description="Target configuration for the sandbox",
        ),
        ConfigField(
            name="sandbox_os",
            label="Sandbox OS",
            type="text",
            required=False,
            placeholder="ubuntu-20.04",
            description="Operating system for the sandbox",
        ),
        ConfigField(
            name="auto_stop_interval",
            label="Auto Stop Interval",
            type="number",
            required=False,
            default=60,
            description="Auto-stop interval in minutes (0 to disable)",
        ),
        ConfigField(
            name="sandbox_os_user",
            label="Sandbox OS User",
            type="text",
            required=False,
            placeholder="daytona",
            description="OS user for the sandbox",
        ),
        ConfigField(
            name="sandbox_env_vars",
            label="Sandbox Environment Variables",
            type="password",
            required=False,
            placeholder='{"ENV_VAR": "value"}',
            description="Environment variables for the sandbox (JSON format)",
        ),
        ConfigField(
            name="sandbox_labels",
            label="Sandbox Labels",
            type="text",
            required=False,
            default="{}",
            placeholder='{"label": "value"}',
            description="Labels for new sandboxes, also used for persistent lookup (JSON format)",
        ),
        ConfigField(
            name="organization_id",
            label="Organization ID",
            type="text",
            required=False,
            placeholder="org-123",
            description="Organization ID for the sandbox",
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=300,
            description="Timeout for sandbox operations in seconds",
        ),
        bool_config_field(
            "auto_create_sandbox",
            "Auto Create Sandbox",
            description="Create a persistent sandbox if none matches or the selected sandbox fails to start",
        ),
        bool_config_field("verify_ssl", "Verify SSL", description="Whether to verify SSL certificates"),
        bool_config_field(
            "persistent",
            "Persistent",
            description="Reuse a sandbox across replies for the same MindRoom worker when sandbox_namespace is set",
        ),
        bool_config_field(
            "sandbox_public",
            "Sandbox Public",
            default=None,
            description="Whether the sandbox should be public",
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
    dependencies=["daytona"],
    docs_url="https://docs.mindroom.chat/tools/automation-and-platforms/#daytona",
    function_names=("daytona_files", "daytona_inspect", "daytona_run"),
    action_scoped_grants=("daytona_files", "daytona_inspect", "daytona_run"),
)
def daytona_tools() -> type[Toolkit]:
    """Return Daytona tools for secure code execution in remote sandbox environments."""
    return _DaytonaTools
