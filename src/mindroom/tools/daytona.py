"""Daytona tool configuration and native implementation."""

from __future__ import annotations

import base64
import hashlib
import json
import posixpath
import shlex
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, Literal

import httpx

from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.native_helpers import (
    UNSET,
    NativeStatusError,
    prepare_python_code,
    require_non_blank_text,
    require_non_empty,
    resolve_bool_toggle,
    status_error_json,
    validate_action_params,
)
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.worker_routing import normal_worker_key
from mindroom.tools.string_mapping import parse_string_mapping

if TYPE_CHECKING:
    from daytona import Daytona, Sandbox

    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["daytona_tools"]

_DaytonaRunAction = Literal["code", "shell"]
_DaytonaInspectAction = Literal["read_file", "list_files"]
_DaytonaFilesAction = Literal["create_file", "delete_file"]
_VALID_LANGUAGES = frozenset({"python", "javascript", "typescript"})
_RESERVED_LABELS = frozenset({"code-toolbox-language", "created_by", "mindroom_worker", "language", "persistent"})
_UNUSABLE_STATES = frozenset({"destroyed", "destroying", "error", "build_failed"})
_STARTING_STATES = frozenset(
    {"creating", "starting", "restoring", "pending_build", "building_snapshot", "pulling_snapshot", "resuming"},
)
_DEFAULT_API_URL = "https://app.daytona.io/api"
_HOME = "/home/daytona"
_RUN_PARAMS = {"code": ("code",), "shell": ("command", "cwd")}
_RUN_REQUIRED = {"code": "code", "shell": "command"}
_DEFAULT_INSTRUCTIONS = "You have a Daytona remote sandbox. Execute code in the sandbox and report the actual output."
_optional_field = partial(ConfigField, required=False)


def _optional_text(value: str | None) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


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

    audit_failure_type = NativeStatusError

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
        worker_target: ResolvedWorkerTarget | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            msg = "Daytona API key is required."
            raise ValueError(msg)

        self.api_key = api_key.strip()
        self.api_url = _optional_text(api_url)
        self.sandbox_id = _optional_text(sandbox_id)
        self.sandbox_language = _normalize_language(sandbox_language) or "python"
        self.sandbox_target = _optional_text(sandbox_target)
        self.sandbox_os = sandbox_os
        self.auto_stop_interval = auto_stop_interval
        self.sandbox_os_user = _optional_text(sandbox_os_user)
        self.sandbox_env_vars = parse_string_mapping(sandbox_env_vars, field_name="sandbox_env_vars")
        self.sandbox_labels = parse_string_mapping(sandbox_labels, field_name="sandbox_labels")
        self.persistent = resolve_bool_toggle(persistent, default=True)
        if (
            self.persistent
            and self.sandbox_id is None
            and (reserved := _RESERVED_LABELS.intersection(self.sandbox_labels or {}))
        ):
            msg = f"daytona sandbox_labels cannot use reserved keys: {', '.join(sorted(reserved))}"
            raise ValueError(msg)
        self.sandbox_public = sandbox_public is True
        self.organization_id = _optional_text(organization_id)
        self.timeout = timeout
        self.auto_create_sandbox = resolve_bool_toggle(auto_create_sandbox, default=True)
        # Keep TLS certificate verification enabled unless explicitly disabled with False.
        self.verify_ssl = verify_ssl is not False
        self._reuse_key = normal_worker_key(worker_target) if worker_target is not None else None

        self._client: Daytona | None = None
        self._sandbox_lock = Lock()
        self._sandbox_id: str | None = None

        super().__init__(
            name="daytona_tools",
            instructions=_optional_text(instructions) or _DEFAULT_INSTRUCTIONS,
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

    def _persistent_labels(self) -> dict[str, str]:
        if self._reuse_key is None:
            msg = "daytona needs a resolved MindRoom worker for this agent, or a configured sandbox_id"
            raise ValueError(msg)
        worker = hashlib.sha256(self._reuse_key.encode()).hexdigest()[:32]
        return {
            **(self.sandbox_labels or {}),
            "created_by": "mindroom",
            "language": self.sandbox_language,
            "mindroom_worker": worker,
            "persistent": "true",
        }

    def _find_sandbox(self, client: Daytona, labels: dict[str, str], name: str) -> Sandbox | None:
        from daytona import ListSandboxesQuery

        query = ListSandboxesQuery(labels=labels, targets=[self.sandbox_target] if self.sandbox_target else None)
        matches = list(client.list(query, request_timeout=self.timeout))
        eligible = [s for s in matches if s.state not in _UNUSABLE_STATES]
        if not eligible:
            if blocked := next((s for s in matches if s.name == name), None):
                state = getattr(blocked.state, "value", blocked.state)
                msg = (
                    f"daytona sandbox {blocked.id} is {state!r} and still owns the managed name {name!r}. "
                    "Recover it in Daytona, or back up any needed data and remove it before retrying."
                )
                raise RuntimeError(msg)
            return None
        if len(eligible) > 1:
            ids = ", ".join(sorted(s.id for s in eligible))
            msg = f"Multiple matching daytona sandboxes: {ids}. Remove duplicates or configure an explicit sandbox_id."
            raise RuntimeError(msg)
        sandbox = eligible[0]
        # The list response does not include the sandbox environment.
        sandbox.refresh_data(request_timeout=self.timeout)
        if sandbox.state in _UNUSABLE_STATES:
            msg = f"daytona sandbox {sandbox.id} is {getattr(sandbox.state, 'value', sandbox.state)!r}"
            raise RuntimeError(msg)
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
                "Back up any needed data and remove the old sandbox, or configure a distinct sandbox_labels value "
                "and retire the old sandbox separately."
            )
            raise RuntimeError(msg)

    def _create_sandbox(self, client: Daytona, labels: dict[str, str], *, name: str | None = None) -> Sandbox:
        from daytona import CodeLanguage, CreateSandboxFromSnapshotParams

        params = CreateSandboxFromSnapshotParams(
            name=name,
            language=CodeLanguage(self.sandbox_language),
            os_user=self.sandbox_os_user,
            env_vars=self.sandbox_env_vars,
            auto_stop_interval=self.auto_stop_interval,
            labels=labels,
            public=self.sandbox_public,
        )
        # The SDK waits for the new sandbox to be started.
        return client.create(params, timeout=self.timeout)

    def _ensure_started(self, client: Daytona, sandbox: Sandbox) -> None:
        if sandbox.state == "started":
            return
        if sandbox.state in _STARTING_STATES:
            sandbox.wait_for_sandbox_start(timeout=self.timeout)
        else:
            client.start(sandbox, timeout=self.timeout)

    def _get_pinned_sandbox(self, client: Daytona, sandbox_id: str) -> Sandbox:
        from daytona import DaytonaNotFoundError

        sandbox = None
        try:
            sandbox = client.get(sandbox_id, request_timeout=self.timeout)
            if sandbox.state not in _UNUSABLE_STATES:
                self._verify_sandbox_settings(sandbox)
                self._ensure_started(client, sandbox)
                return sandbox
        except Exception as exc:
            # A cached sandbox can also disappear or enter a terminal state while starting.
            lost = isinstance(exc, DaytonaNotFoundError) or (sandbox is not None and sandbox.state in _UNUSABLE_STATES)
            if not lost:
                raise
        self._sandbox_id = None
        msg = f"daytona sandbox {sandbox_id} is no longer available. Retry to select a sandbox."
        raise RuntimeError(msg)

    def _get_or_create_sandbox(self) -> Sandbox:
        from daytona import DaytonaConflictError

        if (sandbox_id := self.sandbox_id) is not None:
            client = self._get_client()
            sandbox = client.get(sandbox_id, request_timeout=self.timeout)
            if sandbox.state in _UNUSABLE_STATES:
                msg = f"daytona sandbox {sandbox_id} is {getattr(sandbox.state, 'value', sandbox.state)!r}"
                raise RuntimeError(msg)
            self._ensure_started(client, sandbox)
            return sandbox
        if not self.persistent:
            if not self.auto_create_sandbox:
                msg = "daytona sandbox creation is disabled (auto_create_sandbox=false) and no sandbox_id is configured"
                raise RuntimeError(msg)
            labels = {
                "created_by": "mindroom_daytona_toolkit",
                "language": self.sandbox_language,
                **(self.sandbox_labels or {}),
            }
            return self._create_sandbox(self._get_client(), labels)

        labels = self._persistent_labels()
        # Serialize selection and pinning, not command or file execution.
        with self._sandbox_lock:
            client = self._get_client()
            if self._sandbox_id is not None:
                return self._get_pinned_sandbox(client, self._sandbox_id)
            identity = json.dumps([labels, self.sandbox_target], sort_keys=True)
            name = f"mindroom-{hashlib.sha256(identity.encode()).hexdigest()[:24]}"
            sandbox = self._find_sandbox(client, labels, name)
            if sandbox is None:
                if not self.auto_create_sandbox:
                    msg = "No matching daytona sandbox found and auto_create_sandbox is disabled."
                    raise RuntimeError(msg)
                try:
                    sandbox = self._create_sandbox(client, labels, name=name)
                except DaytonaConflictError:
                    sandbox = self._find_sandbox(client, labels, name)
                    if sandbox is None:
                        raise
            self._ensure_started(client, sandbox)
            self._sandbox_id = sandbox.id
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
        error = validate_action_params("daytona_run", action, _RUN_PARAMS, params, required_by_action=_RUN_REQUIRED)
        if error:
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
        _optional_field("api_key", "API Key", env=("DAYTONA_API_KEY",), type="password", placeholder="dt_..."),
        _optional_field(
            "api_url",
            "API URL",
            env=("DAYTONA_API_URL",),
            type="url",
            placeholder="https://api.daytona.io",
        ),
        _optional_field(
            "sandbox_id",
            "Sandbox ID",
            placeholder="sandbox-123",
            description="Use this sandbox instead of finding or creating one",
        ),
        _optional_field(
            "sandbox_language",
            "Sandbox Language",
            default="python",
            placeholder="python",
            description="Language for the code action (python, javascript, typescript)",
        ),
        _optional_field("sandbox_target", "Sandbox Target", placeholder="target-config"),
        _optional_field("sandbox_os", "Sandbox OS", description="Accepted but not applied to new sandboxes"),
        _optional_field(
            "auto_stop_interval",
            "Auto Stop Interval",
            type="number",
            default=60,
            description="Auto-stop interval in minutes (0 to disable)",
        ),
        _optional_field("sandbox_os_user", "Sandbox OS User", placeholder="daytona"),
        _optional_field(
            "sandbox_env_vars",
            "Sandbox Environment Variables",
            type="password",
            placeholder='{"ENV_VAR": "value"}',
            description="Environment variables for the sandbox (JSON format)",
        ),
        _optional_field(
            "sandbox_labels",
            "Sandbox Labels",
            default="{}",
            placeholder='{"label": "value"}',
            description="Labels for new sandboxes, also used for persistent lookup (JSON format)",
        ),
        _optional_field("organization_id", "Organization ID", placeholder="org-123"),
        _optional_field("timeout", "Timeout", type="number", default=300, description="Timeout in seconds"),
        bool_config_field(
            "auto_create_sandbox",
            "Auto Create Sandbox",
            description="Create a sandbox on a persistent lookup miss or for each non-persistent call",
        ),
        bool_config_field("verify_ssl", "Verify SSL", description="Whether to verify SSL certificates"),
        bool_config_field(
            "persistent",
            "Persistent",
            description="Reuse a sandbox for the same MindRoom worker instead of creating one per call",
        ),
        bool_config_field("sandbox_public", "Sandbox Public", default=None, description="Allow public previews"),
        _optional_field("instructions", "Instructions", placeholder="Custom guidelines for the toolkit"),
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
