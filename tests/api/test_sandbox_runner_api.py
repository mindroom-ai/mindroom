"""Tests for sandbox runner API endpoints."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self, cast
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

import mindroom.api.sandbox_env_assembly as sandbox_env_assembly_module
import mindroom.api.sandbox_exec as sandbox_exec_module
import mindroom.api.sandbox_protocol as sandbox_protocol_module
import mindroom.api.sandbox_runner as sandbox_runner_module
import mindroom.api.sandbox_runner_app as sandbox_runner_app_module
import mindroom.api.sandbox_runner_scripts as sandbox_runner_scripts_module
import mindroom.api.sandbox_worker_prep as sandbox_worker_prep_module
import mindroom.constants as constants_module
import mindroom.shell.policy as shell_policy_module
import mindroom.shell.supervisor as shell_supervisor_module
import mindroom.tool_system.metadata as metadata_module
import mindroom.tool_system.output_files as output_files_module
import mindroom.tool_system.placement as placement_module
import mindroom.tool_system.registration as registration_module
from mindroom import __version__, runtime_env_policy, yaml_io
from mindroom.api import sandbox_request_cancellation
from mindroom.api.sandbox_runner_app import app as sandbox_runner_app
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.authored_overrides import AUTHORED_OVERRIDE_INHERIT
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import (
    DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES,
    resolve_primary_runtime_paths,
    resolve_runtime_paths,
    serialize_public_runtime_paths,
    serialize_runtime_paths,
)
from mindroom.credentials.manager import (
    CredentialsManager,
    _reset_credentials_manager_cache,
    get_runtime_credentials_manager,
    save_scoped_credentials,
    sync_shared_credentials_to_worker,
)
from mindroom.llm.media import Image
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.private_storage.private_instance_identity_store import ensure_private_instance_identity
from mindroom.runtime_env_policy import SHARED_CREDENTIALS_PATH_ENV
from mindroom.script_runs.models import script_worker_key_for_run
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolMetadata,
    ToolStatus,
)
from mindroom.tool_system.media_transport import decode_media_result
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.placement import primary_owns_tool_settings
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import LatestProgress
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.settings import serialize_tool_validation_snapshot
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, ToolValue
from mindroom.tool_system.worker_proxy_client import WorkerProxyClientConfig, execute_worker_proxy_request
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    agent_workspace_root_path,
    private_instance_scope_root_path,
    resolve_unscoped_worker_key,
    resolve_worker_key,
    resolve_worker_target,
    subagent_worker_key,
    thread_worker_key,
    visible_workspace_roots,
    worker_dir_name,
    worker_log_id,
    worker_root_path,
)
from mindroom.workers.backends import local as local_workers_module
from mindroom.workers.backends.dedicated_launch import DedicatedWorkerLayout, dedicated_worker_startup_runtime_paths
from mindroom.workers.backends.kubernetes_resources import worker_auth_token
from mindroom.workers.models import WorkerHandle, WorkerSpec
from mindroom.workers.protocol import (
    WORKER_PROTOCOL_VERSION,
    ExecuteRequest,
    ExecuteResponse,
    WorkerRoute,
)
from tests.api.conftest import fake_local_worker_venv_create
from tests.api.sandbox_runner_support import execute_call, execute_response_json
from tests.process_helpers import assert_linux_pid_not_running
from tests.support.common import requires_linux
from tests.support.plugins import preserved_builtin_tools

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.constants import RuntimePaths

SANDBOX_TOKEN = "secret-token"  # noqa: S105
SANDBOX_HEADERS = {"x-mindroom-sandbox-token": SANDBOX_TOKEN}
LINUX_LOCAL_WORKER_REASON = "local worker venv bootstrap is validated on Linux"
LINUX_LOCAL_WORKER_TIMEOUT_SECONDS = 180


def test_execute_response_json_preserves_result_after_stream_frames() -> None:
    """Progress, keep-alives, and command stream frames precede a result delimited only by LF."""
    result = {"ok": True, "result": "a\u2028b\u2029c\u0085d"}
    frames = ({"progress": "working"}, {"keepalive": True}, {"t": "out", "b": "YWJj"}, result)
    response = httpx.Response(
        200,
        headers={"content-type": "Application/X-NDJSON; charset=utf-8"},
        content="\n".join(json.dumps(frame, ensure_ascii=False) for frame in frames).encode() + b"\n",
    )

    assert execute_response_json(response) == result


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b'{"ok":true}\n{"ok":true}\n', "Unexpected intermediate execute frame"),
        (b'[]\n{"ok":true}\n', "Expected an intermediate execute object"),
        (b'{"progress":"working"}\n', "Expected a final execute result frame"),
        (b"[]\n", "Expected an execute result object"),
        (b"", "got an empty stream"),
    ],
)
def test_execute_response_json_rejects_invalid_streams(content: bytes, message: str) -> None:
    """An execute stream must end with one result object, with only intermediate frames before it."""
    response = httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=content)

    with pytest.raises(AssertionError, match=message):
        execute_response_json(response)


def test_execute_response_json_accepts_plain_json_error() -> None:
    """Validation errors need not be streamed."""
    response = httpx.Response(422, json={"detail": "bad request"})

    assert execute_response_json(response) == {"detail": "bad request"}


@pytest.fixture(autouse=True)
def _reset_worker_manager(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(local_workers_module, "_local_worker_manager", None)
    monkeypatch.setattr(local_workers_module, "_local_worker_manager_config", None)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))


@pytest.fixture
def runner_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[TestClient]:
    """Create a test client for the sandbox runner app."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))

    _refresh_runner_app_from_env()
    with TestClient(sandbox_runner_app) as client:
        yield client


def _set_sandbox_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the sandbox token through the runner's explicit runtime env boundary."""
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)
    _refresh_runner_app_from_env()


def _shell_command_output(result: object) -> str:
    """Return a shell command result, which holds the command's output alone."""
    assert isinstance(result, str)
    assert not result.startswith("[cwd: ")
    return result


def _set_worker_tool_validation_snapshot(monkeypatch: pytest.MonkeyPatch, *tool_names: str) -> None:
    """Set the upstream-authored validation snapshot visible to one worker runtime."""
    runtime_paths = resolve_primary_runtime_paths(process_env=dict(os.environ))
    config = validate_config_with_runtime({}, runtime_paths)
    snapshot = serialize_tool_validation_snapshot(
        config_plugins(config, runtime_paths).tools.validation_snapshot,
    )
    for tool_name in tool_names:
        snapshot[tool_name] = {
            "config_fields": [],
            "agent_override_fields": [],
            "authored_override_validator": "default",
        }
    manifest_path = _write_startup_manifest(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=snapshot,
    )
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)


def _write_startup_manifest(
    *,
    runtime_paths: RuntimePaths,
    public_runtime: bool = False,
    tool_validation_snapshot: dict[str, object] | None = None,
) -> Path:
    return constants_module.write_startup_manifest(
        runtime_paths.storage_root,
        runtime_paths,
        tool_validation_snapshot=tool_validation_snapshot,
        public_runtime=public_runtime,
    )


def _set_startup_manifest(
    monkeypatch: pytest.MonkeyPatch,
    *,
    manifest_path: Path,
) -> None:
    monkeypatch.setenv("MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH", str(manifest_path))


def test_worker_tool_validation_snapshot_reads_from_startup_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dedicated workers should load tool validation snapshots from the startup manifest."""
    runtime_paths = resolve_primary_runtime_paths(process_env=dict(os.environ))
    config = validate_config_with_runtime({}, runtime_paths)
    snapshot = serialize_tool_validation_snapshot(
        config_plugins(config, runtime_paths).tools.validation_snapshot,
    )
    snapshot["agentspace_slack_search"] = {
        "config_fields": [],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    manifest_path = _write_startup_manifest(runtime_paths=runtime_paths, tool_validation_snapshot=snapshot)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)

    _startup_runtime, loaded_snapshot = sandbox_runner_module._startup_runtime_payload_from_env()

    assert "agentspace_slack_search" in loaded_snapshot
    assert loaded_snapshot["agentspace_slack_search"].runtime_loadable is True
    assert loaded_snapshot["agentspace_slack_search"].config_fields == ()
    assert loaded_snapshot["agentspace_slack_search"].agent_override_fields == ()


def _refresh_runner_app_from_env() -> tuple[RuntimePaths, Config]:
    # Every runner runs in runner mode, as its startup sets it.
    runtime_paths = resolve_primary_runtime_paths(process_env={**os.environ, "MINDROOM_SANDBOX_RUNNER_MODE": "true"})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    sandbox_runner_module.initialize_sandbox_runner_app(sandbox_runner_app, runtime_paths, config=config)
    return runtime_paths, config


def _initialize_runner_app_from_startup_runtime() -> tuple[RuntimePaths, Config]:
    runtime_paths, config = sandbox_runner_module.load_config_from_startup_runtime()
    sandbox_runner_module.initialize_sandbox_runner_app(
        sandbox_runner_app,
        runtime_paths,
        config=config,
        runner_token=SANDBOX_TOKEN,
    )
    return runtime_paths, config


def _lifespan_app_for_dedicated_worker(
    tmp_path: Path,
    *,
    worker_key: str,
) -> FastAPI:
    worker_root = tmp_path / "dedicated-worker"
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=worker_root,
        process_env={
            "MINDROOM_NAMESPACE": "alpha1234",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": worker_key,
            "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": str(worker_root),
            "MINDROOM_SANDBOX_RUNNER_MODE": "true",
        },
    )
    app = FastAPI(lifespan=sandbox_runner_app_module._lifespan)
    sandbox_runner_module.initialize_sandbox_runner_app(
        app,
        runtime_paths,
        config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
        runner_token=SANDBOX_TOKEN,
    )
    return app


def _invalid_plugin_config_path(tmp_path: Path) -> Path:
    """Write one config whose plugin manifest fails runtime validation."""
    plugin_root = tmp_path / "plugins" / "bad-name"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "BadName", "tools_module": None, "skills": []}),
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\nplugins:\n  - ./plugins/bad-name\n",
        encoding="utf-8",
    )
    return config_path


def _missing_plugin_path_config_path(tmp_path: Path) -> Path:
    """Write one config that references a plugin unavailable in the worker runtime."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "agents:\n"
        "  mind:\n"
        "    display_name: Mind\n"
        "    model: default\n"
        "    include_default_tools: false\n"
        "    tools:\n"
        "      - shell\n"
        "  searcher:\n"
        "    display_name: Searcher\n"
        "    model: default\n"
        "    include_default_tools: false\n"
        "    tools:\n"
        "      - agentspace_slack_search\n"
        "router:\n"
        "  model: default\n"
        "plugins:\n"
        "  - ./plugins/agentspace-slack-search\n",
        encoding="utf-8",
    )
    return config_path


def _missing_plugin_path_with_invalid_tool_config_path(tmp_path: Path) -> Path:
    """Write one config that mixes a missing worker plugin with an unknown tool."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "agents:\n"
        "  broken:\n"
        "    display_name: Broken\n"
        "    model: default\n"
        "    include_default_tools: false\n"
        "    tools:\n"
        "      - agentspace_slack_search\n"
        "  invalid:\n"
        "    display_name: Invalid\n"
        "    model: default\n"
        "    include_default_tools: false\n"
        "    tools:\n"
        "      - definitely_not_a_tool\n"
        "router:\n"
        "  model: default\n"
        "plugins:\n"
        "  - ./plugins/agentspace-slack-search\n",
        encoding="utf-8",
    )
    return config_path


def _mcp_demo_config_path(tmp_path: Path) -> Path:
    """Write one config that exposes a valid MCP-backed tool assignment."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "router:\n"
        "  model: default\n"
        "mcp_servers:\n"
        "  demo:\n"
        "    transport: stdio\n"
        "    command: python\n"
        "    args:\n"
        "      - -c\n"
        "      - print(0)\n"
        "agents:\n"
        "  code:\n"
        "    display_name: Code\n"
        "    role: test\n"
        "    model: default\n"
        "    tools:\n"
        "      - mcp_demo\n",
        encoding="utf-8",
    )
    return config_path


def test_startup_runtime_keeps_runner_token_outside_runtime_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Startup auth token should stay separate from the committed runtime payload."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NAMESPACE": "alpha1234"},
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "from-env")

    startup_runtime, _startup_config = sandbox_runner_module.load_config_from_startup_runtime()
    sandbox_runner_module.initialize_sandbox_runner_app(
        sandbox_runner_app,
        startup_runtime,
        runner_token=sandbox_runner_module.startup_runner_token_from_env(),
    )

    assert startup_runtime.env_value("MINDROOM_SANDBOX_PROXY_TOKEN") is None
    assert sandbox_runner_module.app_runner_token(sandbox_runner_app) == "from-env"


def _dedicated_worker_manifest_runtime(tmp_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    worker_root = tmp_path / "worker"
    worker_root.mkdir(exist_ok=True)
    return resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=worker_root,
        process_env={
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-1",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": str(worker_root),
            "MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess",
        },
    )


def _rewrite_manifest_config(manifest_path: Path, tmp_path: Path) -> None:
    """Rewrite the manifest with values that would change the runner if it read the file again."""
    other_config = tmp_path / "other" / "config.yaml"
    other_config.parent.mkdir(parents=True, exist_ok=True)
    other_config.write_text("agents: {}\nplugins:\n  - ./missing-plugin\n", encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["runtime_paths"]["config_path"] = str(other_config)
    manifest["runtime_paths"]["process_env"]["MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE"] = "inprocess"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_startup_manifest_rewritten_after_startup_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only startup reads the manifest, so a later rewrite neither reroutes the runner nor fails its requests.

    A Kubernetes primary rewrites the manifest for a replacement pod before the old pod stops serving.
    """
    if os.name == "posix":
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
    payload_runtime = _dedicated_worker_manifest_runtime(tmp_path)
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime, public_runtime=True)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)
    app = FastAPI(lifespan=sandbox_runner_app_module._lifespan)
    with TestClient(app):
        startup_config = sandbox_runner_module.app_runtime_config(app)

    _rewrite_manifest_config(manifest_path, tmp_path)
    runtime_paths = sandbox_runner_module.app_runtime_paths(app)
    call = execute_call(
        runtime_paths,
        sandbox_runner_module.app_runtime_config(app),
        runner_token=SANDBOX_TOKEN,
        tool_name="shell",
        function_name="run_shell_command",
        args=[["bash", "-lc", "printf ok"]],
        kwargs={},
    )
    response = asyncio.run(sandbox_runner_module._execute_request_inprocess(call))

    assert response.ok is True
    assert call.route.workspace is not None
    assert _shell_command_output(response.result) == "ok"
    assert runtime_paths.config_path == payload_runtime.config_path
    assert sandbox_exec_module.runner_uses_subprocess(runtime_paths)
    assert sandbox_runner_module.app_runtime_config(app) is startup_config


def test_startup_runner_token_is_removed_from_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup auth token loading should not leave runner auth in process env."""
    wiped_entries: list[tuple[int, int]] = []
    monkeypatch.setattr(sandbox_runner_module, "_process_environment_entry", lambda _name: (123, 45))
    monkeypatch.setattr(
        sandbox_runner_module,
        "_wipe_process_environment_entry",
        lambda address, size: wiped_entries.append((address, size)),
    )
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "from-env")

    assert sandbox_runner_module.startup_runner_token_from_env() == "from-env"

    assert "MINDROOM_SANDBOX_PROXY_TOKEN" not in os.environ
    assert sandbox_runner_module.startup_runner_token_from_env() is None
    assert wiped_entries == [(123, 45)]


def test_startup_runner_token_is_removed_from_proc_environ() -> None:
    """Linux exposes the original startup env through /proc, so wipe that entry too."""
    if not Path("/proc/self/environ").exists():
        pytest.skip("/proc/self/environ is not available on this platform")
    env = os.environ.copy()
    env["MINDROOM_SANDBOX_PROXY_TOKEN"] = "from-subprocess"  # noqa: S105
    script = (
        "from mindroom.api import sandbox_runner as m\n"
        "token = m.startup_runner_token_from_env()\n"
        "raw_environ = open('/proc/self/environ', 'rb').read()\n"
        "print(token)\n"
        "print(b'MINDROOM_SANDBOX_PROXY_TOKEN=' in raw_environ)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.stdout.splitlines() == ["from-subprocess", "False"]


def test_lifespan_scrubs_runner_token_before_loading_plugins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plugin startup code should not observe the runner auth token in os.environ."""
    plugin_root = tmp_path / "plugins" / "env-reader"
    plugin_root.mkdir(parents=True)
    capture_path = tmp_path / "plugin-captured-token.txt"
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "env_reader", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        f"Path({str(capture_path)!r}).write_text("
        "os.environ.get('MINDROOM_SANDBOX_PROXY_TOKEN', ''), encoding='utf-8')\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "agents: {}\n"
        "router:\n"
        "  model: default\n"
        "plugins:\n"
        "  - ./plugins/env-reader\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NAMESPACE": "alpha1234"},
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "runner-secret")

    app = FastAPI(lifespan=sandbox_runner_app_module._lifespan)
    with TestClient(app):
        pass

    assert capture_path.read_text(encoding="utf-8") == ""
    assert sandbox_runner_module.app_runner_token(app) == "runner-secret"


@pytest.mark.skipif(os.name != "posix", reason="POSIX effective user check")
@pytest.mark.parametrize("initialized", [False, True])
def test_dedicated_lifespan_rejects_root_before_loading_config_or_plugins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    initialized: bool,
) -> None:
    """Neither manifest startup nor explicit app initialization can run plugin code as root."""
    paths = _dedicated_worker_manifest_runtime(tmp_path)
    app = FastAPI(lifespan=sandbox_runner_app_module._lifespan)

    def unexpected_load(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Root dedicated runner reached config or plugin loading")

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(sandbox_runner_module, "_runtime_config_or_empty", unexpected_load)
    monkeypatch.setattr(sandbox_runner_module, "refresh_plugins", unexpected_load)
    if initialized:
        with pytest.raises(RuntimeError, match="non-root"):
            sandbox_runner_module.initialize_sandbox_runner_app(app, paths, runner_token=SANDBOX_TOKEN)
    else:
        _set_startup_manifest(monkeypatch, manifest_path=_write_startup_manifest(runtime_paths=paths))
        monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)
        with pytest.raises(RuntimeError, match="non-root"), TestClient(app):
            pass


def test_lifespan_reuses_initialized_runner_context_without_reloading_disk_config(tmp_path: Path) -> None:
    """Existing sandbox-runner state should survive lifespan startup without reparsing config.yaml."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NAMESPACE": "alpha1234"},
    )
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    preserved_runner_token = SANDBOX_TOKEN
    sandbox_runner_module.initialize_sandbox_runner_app(
        sandbox_runner_app,
        runtime_paths,
        config=config,
        runner_token=preserved_runner_token,
    )
    config_path.write_text("agents:\n  broken: [\n", encoding="utf-8")

    with TestClient(sandbox_runner_app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert sandbox_runner_module.app_runner_token(sandbox_runner_app) == preserved_runner_token
    assert sandbox_runner_module.app_runtime_config(sandbox_runner_app) == config


def test_lifespan_prepares_script_worker_before_serving(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cold script worker must finish setup before its readiness endpoint is served."""
    run_id = f"script-{'a' * 32}"
    worker_key = script_worker_key_for_run(
        "v1:tenant:user_agent:alice:assistant",
        run_id,
    )
    app = _lifespan_app_for_dedicated_worker(tmp_path, worker_key=worker_key)
    startup_steps: list[str] = []

    def prepare_worker_state(_paths: object) -> None:
        startup_steps.append("worker-state")

    def prepare_shell_supervisor() -> str:
        assert startup_steps == ["worker-state"]
        startup_steps.append("shell-supervisor")
        return "unused-test-socket"

    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "ensure_local_script_worker_state_locked",
        prepare_worker_state,
    )
    monkeypatch.setattr(
        sandbox_runner_scripts_module,
        "ensure_shell_supervisor",
        prepare_shell_supervisor,
    )

    with TestClient(app):
        assert startup_steps == ["worker-state", "shell-supervisor"]


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_lifespan_prepares_script_worker_without_seeding_pip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Run-scoped workers should avoid the expensive pip bootstrap before readiness."""
    run_id = f"script-{'b' * 32}"
    worker_key = script_worker_key_for_run(
        "v1:tenant:user_agent:alice:assistant",
        run_id,
    )
    app = _lifespan_app_for_dedicated_worker(tmp_path, worker_key=worker_key)
    monkeypatch.setenv("UV_VENV_SEED", "1")
    monkeypatch.setattr(
        sandbox_runner_scripts_module,
        "ensure_shell_supervisor",
        lambda: "unused-test-socket",
    )

    with TestClient(app):
        pass

    venv_dir = tmp_path / "dedicated-worker" / "venv"
    assert (venv_dir / "bin" / "python").exists()
    assert not (venv_dir / "bin" / "pip").exists()
    assert not (venv_dir / "bin" / "pip3").exists()
    assert (
        "include-system-site-packages = true"
        in (venv_dir / "pyvenv.cfg")
        .read_text(
            encoding="utf-8",
        )
        .lower()
    )
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "dedicated-worker")
    python_executable, environment, cwd = sandbox_exec_module.resolve_subprocess_worker_context(worker_paths)
    assert python_executable is not None
    assert environment is not None
    completed = subprocess.run(
        [python_executable, "-c", "from mindroom.script_sdk import MindRoomTools; print(MindRoomTools.__name__)"],
        check=True,
        capture_output=True,
        text=True,
        cwd=cwd,
        env=environment,
    )
    assert completed.stdout.strip() == "MindRoomTools"


def test_lifespan_does_not_eagerly_prepare_regular_dedicated_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ordinary tool workers should retain lazy initialization."""
    app = _lifespan_app_for_dedicated_worker(
        tmp_path,
        worker_key="v1:tenant:user_agent:alice:assistant",
    )

    def unexpected_startup(*_args: object, **_kwargs: object) -> None:
        pytest.fail("regular dedicated workers must stay lazily initialized")

    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "ensure_local_worker_state_locked",
        unexpected_startup,
    )
    monkeypatch.setattr(
        sandbox_runner_scripts_module,
        "ensure_shell_supervisor",
        unexpected_startup,
    )

    with TestClient(app):
        pass


def test_startup_runtime_rehydrates_runtime_env_from_process_env_and_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Startup runtime should recover trusted env from real process env while keeping runner auth separate."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=dotenv-secret\nOPENAI_BASE_URL=http://example.invalid/v1\nCUSTOM_API_TOKEN=custom-secret\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NAMESPACE": "alpha1234"},
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime, public_runtime=True)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "from-env")
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS", "9")
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(tmp_path / "shared-storage"))
    monkeypatch.setenv("TEST_EXECUTION_ENV", "worker-visible")
    credentials_encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    monkeypatch.setenv(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV, credentials_encryption_key)

    startup_runtime, _startup_config = sandbox_runner_module.load_config_from_startup_runtime()
    execution_env = sandbox_exec_module.request_execution_env(
        "shell",
        None,
        startup_runtime,
        extra_env_passthrough="MINDROOM_*",
    )

    assert startup_runtime.env_value("MINDROOM_NAMESPACE") == "alpha1234"
    assert startup_runtime.env_value("OPENAI_API_KEY") == "dotenv-secret"
    assert startup_runtime.env_value("TEST_EXECUTION_ENV") == "worker-visible"
    assert startup_runtime.env_value("MINDROOM_SANDBOX_PROXY_TOKEN") is None
    assert startup_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV not in os.environ
    assert runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV not in execution_env
    assert startup_runtime.env_value("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE") == "subprocess"
    assert startup_runtime.env_value("MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS") == "9"
    assert startup_runtime.env_value("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT") == str(tmp_path / "shared-storage")


def test_static_runner_credentials_encryption_key_is_removed_from_proc_environ(tmp_path: Path) -> None:
    """Static runners keep no credential key passed to them, and wipe its /proc startup env entry too."""
    if not Path("/proc/self/environ").exists():
        pytest.skip("/proc/self/environ is not available on this platform")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_NAMESPACE": "alpha1234"},
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime, public_runtime=True)
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    env = os.environ.copy()
    env[runtime_env_policy.SANDBOX_STARTUP_MANIFEST_PATH_ENV] = str(manifest_path)
    env[runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV] = encryption_key
    script = (
        "import os\n"
        "from mindroom.api import sandbox_runner as m\n"
        "runtime_paths, _config = m.load_config_from_startup_runtime()\n"
        "raw_environ = open('/proc/self/environ', 'rb').read()\n"
        f"print(runtime_paths.env_value({runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV!r}))\n"
        f"print({runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV!r} in os.environ)\n"
        "print(b'MINDROOM_CREDENTIALS_ENCRYPTION_KEY=' in raw_environ)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=env,
        text=True,
        capture_output=True,
    )

    # Loading the config logs through the unconfigured structlog default, which
    # prints to stdout ahead of the three values the script prints last.
    assert result.stdout.splitlines()[-3:] == ["None", "False", "False"]


def test_dedicated_worker_startup_runtime_does_not_rehydrate_dotenv_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should trust the committed startup payload instead of ambient runner env."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=dotenv-secret\nOPENAI_BASE_URL=http://example.invalid/v1\nCUSTOM_API_TOKEN=custom-secret\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_NAMESPACE": "alpha1234",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-1",
        },
    )
    payload = serialize_runtime_paths(payload_runtime)
    payload["env_file_values"] = {"MINDROOM_NAMESPACE": "alpha1234"}
    manifest_path = _write_startup_manifest(
        runtime_paths=constants_module.deserialize_runtime_paths(payload),
    )
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "from-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://runner-env.example/v1")
    monkeypatch.setenv("TEST_EXECUTION_ENV", "worker-visible")

    startup_runtime, _startup_config = sandbox_runner_module.load_config_from_startup_runtime()
    execution_env = sandbox_exec_module.request_execution_env("shell", None, startup_runtime)
    effective_runtime = sandbox_exec_module.tool_runtime_paths_with_request_env(startup_runtime, execution_env)

    assert startup_runtime.env_value("MINDROOM_NAMESPACE") == "alpha1234"
    assert startup_runtime.env_value("OPENAI_API_KEY") is None
    assert startup_runtime.env_value("OPENAI_BASE_URL") is None
    assert startup_runtime.env_value("CUSTOM_API_TOKEN") is None
    assert startup_runtime.env_value("TEST_EXECUTION_ENV") is None
    assert "MINDROOM_NAMESPACE" not in execution_env
    assert "OPENAI_API_KEY" not in execution_env
    assert "OPENAI_BASE_URL" not in execution_env
    assert "CUSTOM_API_TOKEN" not in execution_env
    assert "TEST_EXECUTION_ENV" not in execution_env
    assert effective_runtime.env_value("OPENAI_BASE_URL") is None
    assert effective_runtime.env_value("TEST_EXECUTION_ENV") is None


def test_dedicated_worker_startup_runtime_scrubs_credentials_encryption_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers keep no credential key passed in their env, and expose none to tools."""
    wiped_entries: list[tuple[int, int]] = []
    monkeypatch.setattr(
        sandbox_runner_module,
        "_process_environment_entry",
        lambda name: (123, 45) if name == runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV else None,
    )
    monkeypatch.setattr(
        sandbox_runner_module,
        "_wipe_process_environment_entry",
        lambda address, size: wiped_entries.append((address, size)),
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_NAMESPACE": "alpha1234",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-1",
        },
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime)
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    monkeypatch.setenv(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV, encryption_key)

    startup_runtime, _startup_config = sandbox_runner_module.load_config_from_startup_runtime()
    execution_env = sandbox_exec_module.request_execution_env(
        "shell",
        None,
        startup_runtime,
        extra_env_passthrough="MINDROOM_*",
    )
    subprocess_runtime = sandbox_exec_module.tool_runtime_paths_with_request_env(
        startup_runtime,
        {"VIRTUAL_ENV": "/worker-venv"},
    )

    assert startup_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV not in os.environ
    assert wiped_entries == [(123, 45)]
    assert runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV not in execution_env
    assert runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV not in constants_module.shell_extra_env_values(
        extra_env_passthrough="MINDROOM_*",
        process_env={runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    assert not constants_module.is_workspace_env_overlay_name_allowed(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV)
    assert subprocess_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None


def test_dedicated_worker_credentials_encryption_key_is_removed_from_proc_environ(tmp_path: Path) -> None:
    """Dedicated workers keep no credential key passed to them, and wipe its /proc startup env entry too."""
    if not Path("/proc/self/environ").exists():
        pytest.skip("/proc/self/environ is not available on this platform")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    storage_path = tmp_path / "storage"
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=storage_path,
        process_env={"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-1"},
    )
    manifest_path = _write_startup_manifest(runtime_paths=payload_runtime)
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    env = os.environ.copy()
    env[runtime_env_policy.SANDBOX_STARTUP_MANIFEST_PATH_ENV] = str(manifest_path)
    env[runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV] = encryption_key
    script = (
        "import os\n"
        "from mindroom.api import sandbox_runner as m\n"
        "runtime_paths, _config = m.load_config_from_startup_runtime()\n"
        "raw_environ = open('/proc/self/environ', 'rb').read()\n"
        f"print(runtime_paths.env_value({runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV!r}))\n"
        f"print({runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV!r} in os.environ)\n"
        "print(b'MINDROOM_CREDENTIALS_ENCRYPTION_KEY=' in raw_environ)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=env,
        text=True,
        capture_output=True,
    )

    # Loading the config logs through the unconfigured structlog default, which
    # prints to stdout ahead of the three values the script prints last.
    assert result.stdout.splitlines()[-3:] == ["None", "False", "False"]


@pytest.mark.asyncio
async def test_dedicated_worker_inprocess_shell_does_not_see_runner_local_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated-worker in-process shell should not observe ambient runner env."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    payload_runtime = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_NAMESPACE": "alpha1234",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "worker-1",
        },
    )
    payload = serialize_runtime_paths(payload_runtime)
    payload["env_file_values"] = {"MINDROOM_NAMESPACE": "alpha1234"}
    manifest_path = _write_startup_manifest(
        runtime_paths=constants_module.deserialize_runtime_paths(payload),
    )
    _set_startup_manifest(monkeypatch, manifest_path=manifest_path)
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://runner-env.example/v1")
    monkeypatch.setenv("TEST_EXECUTION_ENV", "worker-visible")

    startup_runtime, _startup_config = sandbox_runner_module.load_config_from_startup_runtime()
    call = execute_call(
        startup_runtime,
        sandbox_runner_module._runtime_config_or_empty(startup_runtime),
        runner_token=SANDBOX_TOKEN,
        tool_name="shell",
        function_name="run_shell_command",
        args=[
            [
                "bash",
                "-lc",
                "printf '%s' \"$OPENAI_BASE_URL|$TEST_EXECUTION_ENV|$MINDROOM_SANDBOX_PROXY_TOKEN|$MINDROOM_NAMESPACE\"",
            ],
        ],
        kwargs={},
    )
    response = await sandbox_runner_module._execute_request_inprocess(call)

    assert response.ok is True
    assert call.route.workspace is not None
    assert _shell_command_output(response.result) == "|||"


def test_public_startup_runtime_payload_excludes_runner_token(tmp_path: Path) -> None:
    """Public startup runtime payloads should not serialize the runner auth token."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        "MINDROOM_EVENT_CACHE_DATABASE_URL=postgresql://cache:file-secret@db/mindroom\n"
        "MINDROOM_CACHE_DATABASE_URL=postgresql://cache:custom-file-secret@db/mindroom\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_EVENT_CACHE_DATABASE_URL": "postgresql://cache:process-secret@db/mindroom",
            "MINDROOM_CACHE_DATABASE_URL": "postgresql://cache:custom-process-secret@db/mindroom",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "secret-token",
            "MINDROOM_NAMESPACE": "alpha1234",
        },
    )

    payload = serialize_public_runtime_paths(runtime_paths)

    assert payload["process_env"] == {
        "MINDROOM_CONFIG_PATH": str(config_path.resolve()),
        "MINDROOM_NAMESPACE": "alpha1234",
        "MINDROOM_STORAGE_PATH": str((tmp_path / "storage").resolve()),
    }
    assert "MINDROOM_EVENT_CACHE_DATABASE_URL" not in payload["env_file_values"]
    assert "MINDROOM_CACHE_DATABASE_URL" not in payload["env_file_values"]


def test_public_startup_runtime_still_allows_shell_execution_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Public startup payloads may stay secret-free while shell execution receives explicit env per request."""
    _set_sandbox_token(monkeypatch)
    child_runtime = constants_module.deserialize_runtime_paths(
        serialize_public_runtime_paths(
            resolve_primary_runtime_paths(
                config_path=tmp_path / "config.yaml",
                storage_path=tmp_path / "storage",
                process_env={"MINDROOM_NAMESPACE": "alpha1234"},
            ),
        ),
    )
    child_runtime.config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            child_runtime,
            sandbox_runner_module._runtime_config_or_empty(child_runtime),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["bash", "-c", 'printf "%s|%s" "$OPENAI_API_KEY" "$TEST_EXECUTION_ENV"']],
            execution_env={"OPENAI_API_KEY": "sk-secret", "TEST_EXECUTION_ENV": "visible"},
        ),
    )

    assert response.ok is True
    assert response.result == "sk-secret|visible"


@pytest.mark.asyncio
async def test_execute_request_inprocess_marks_tool_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ordinary tool exceptions should be labeled as tool failures."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    class _FakeToolkit:
        requires_connect = False

    def _raising_entrypoint(*_args: object, **_kwargs: object) -> object:
        missing_path = "missing.txt"
        raise FileNotFoundError(missing_path)

    monkeypatch.setattr(
        sandbox_runner_module,
        "_resolve_entrypoint",
        lambda **_kwargs: (_FakeToolkit(), _raising_entrypoint),
    )

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="file",
            function_name="read_file",
            args=["missing.txt"],
            kwargs={},
        ),
    )

    assert response.ok is False
    assert response.error == "Sandbox tool execution failed: FileNotFoundError: missing.txt"
    assert response.failure_kind == "tool"


@pytest.mark.asyncio
async def test_execute_request_inprocess_serializes_oauth_connection_required(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """OAuth connection prompts should survive the sandbox response boundary."""
    runtime_paths = resolve_runtime_paths(
        storage_path=tmp_path / "storage",
        process_env={},
    )

    class _FakeToolkit:
        requires_connect = False

    def _raising_entrypoint(*_args: object, **_kwargs: object) -> object:
        message = "Google Drive is not connected for this agent."
        raise OAuthConnectionRequired(
            message,
            provider_id="google_drive",
            connect_url="/api/oauth/google_drive/connect?agent_name=general",
        )

    monkeypatch.setattr(
        sandbox_runner_module,
        "_resolve_entrypoint",
        lambda **_kwargs: (_FakeToolkit(), _raising_entrypoint),
    )

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="google_drive",
            function_name="google_drive_read",
            args=[],
            kwargs={},
        ),
    )

    assert response.ok is True
    assert response.result == {
        "error": "Google Drive is not connected for this agent.",
        "oauth_connection_required": True,
        "provider": "google_drive",
        "connect_url": "/api/oauth/google_drive/connect?agent_name=general",
    }


@pytest.mark.asyncio
async def test_execute_request_inprocess_serializes_oauth_connection_required_from_tool_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """OAuth connection prompts from toolkit construction should survive the sandbox boundary."""
    runtime_paths = resolve_runtime_paths(
        storage_path=tmp_path / "storage",
        process_env={},
    )

    def _raising_resolve_entrypoint(**_kwargs: object) -> object:
        message = "Google Drive is not connected for this agent."
        raise OAuthConnectionRequired(
            message,
            provider_id="google_drive",
            connect_url="/api/oauth/google_drive/connect?agent_name=general",
        )

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", _raising_resolve_entrypoint)

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="google_drive",
            function_name="google_drive_read",
            args=[],
            kwargs={},
        ),
    )

    assert response.ok is True
    assert response.result == {
        "error": "Google Drive is not connected for this agent.",
        "oauth_connection_required": True,
        "provider": "google_drive",
        "connect_url": "/api/oauth/google_drive/connect?agent_name=general",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_output_path", [None, "", "   \t\n"])
async def test_execute_request_inprocess_ignores_empty_tool_output_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw_output_path: object,
) -> None:
    """Null or blank output paths should behave like omitted output paths."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    class _FakeToolkit:
        requires_connect = False

    def _fake_entrypoint() -> dict[str, object]:
        return {"called": True}

    def _fake_resolve_entrypoint(**kwargs: object) -> tuple[_FakeToolkit, object]:
        assert kwargs["tool_output_workspace_root"] is None
        return _FakeToolkit(), _fake_entrypoint

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", _fake_resolve_entrypoint)

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="file",
            function_name="list_files",
            args=[],
            kwargs={OUTPUT_PATH_ARGUMENT: raw_output_path},
        ),
    )

    assert response.ok is True
    assert response.result == {"called": True}


@pytest.mark.asyncio
async def test_execute_request_inprocess_preserves_normal_null_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the reserved output-path argument treats null as omission."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    class _FakeToolkit:
        requires_connect = False

    def _fake_entrypoint(limit: int | None = 10) -> dict[str, object]:
        return {"limit": limit}

    def _fake_resolve_entrypoint(**kwargs: object) -> tuple[_FakeToolkit, object]:
        assert kwargs["tool_output_workspace_root"] is None
        return _FakeToolkit(), _fake_entrypoint

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", _fake_resolve_entrypoint)

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="fake",
            function_name="with_optional_limit",
            args=[],
            kwargs={"limit": None},
        ),
    )

    assert response.ok is True
    assert response.result == {"limit": None}


def test_execute_request_subprocess_sync_marks_subprocess_timeouts_as_worker_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Subprocess failures should be labeled as worker failures."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    def _timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=5.0)

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", _timeout)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="calculator",
            function_name="calculate",
            args=["add", 1, 2],
            kwargs={},
        ),
    )

    assert response.ok is False
    assert response.error == "Sandbox subprocess timed out."
    assert response.failure_kind == "worker"


@pytest.mark.parametrize(
    ("tool_name", "function_name", "kwargs", "expected_timeout"),
    [
        ("trafilatura", "trafilatura_crawl_website", {}, 210.0),
        ("trafilatura", "trafilatura_extract", {"action": "batch"}, 210.0),
        ("trafilatura", "trafilatura_extract", {"action": "text"}, 120.0),
        ("firecrawl", "firecrawl_crawl_website", {}, 120.0),
    ],
)
def test_execute_request_subprocess_sync_lets_a_call_with_its_own_time_limit_run_past_the_runner_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tool_name: str,
    function_name: str,
    kwargs: dict[str, object],
    expected_timeout: float,
) -> None:
    """A worker call that stops itself at a longer time limit than the runner's keeps running until it answers."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    timeouts: list[float | None] = []

    def _record_timeout(*_args: object, timeout: float | None, **_kwargs: object) -> object:
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=timeout or 0)

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", _record_timeout)

    sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            tool_name=tool_name,
            function_name=function_name,
            args=[],
            kwargs=kwargs,
        ),
    )

    assert timeouts == [expected_timeout]


def test_subprocess_runtime_payload_preserves_parent_env_file_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Subprocess execution should receive the exact runtime context the parent resolved."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        f"MINDROOM_NAMESPACE=alpha1234\nMATRIX_HOMESERVER=http://dotenv-hs\n"
        f"{runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV}=dotenv-key\n",
        encoding="utf-8",
    )
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    captured_payload: dict[str, object] = {}

    def fake_run(
        cmd: list[str],
        **run_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del cmd
        envelope = json.loads(str(run_kwargs["input"]))
        captured_payload.update(envelope["runtime_paths"])
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_run)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            tool_name="calculator",
            function_name="calculate",
            args=["add", 1, 2],
            kwargs={},
        ),
    )
    child_runtime = constants_module.deserialize_runtime_paths(captured_payload)

    assert response.ok is True
    assert child_runtime.env_file_values["MINDROOM_NAMESPACE"] == "alpha1234"
    assert child_runtime.env_value("MINDROOM_NAMESPACE") == "alpha1234"
    assert child_runtime.env_value("MATRIX_HOMESERVER") == "http://dotenv-hs"
    # A runner holding the credential key never forwards it, even to tools that run no code.
    assert child_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert encryption_key not in json.dumps(captured_payload)
    assert "dotenv-key" not in json.dumps(captured_payload)


def test_subprocess_shell_runtime_payload_omits_credentials_encryption_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Python subprocess execution should not receive the credential encryption key through runtime payloads."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    encryption_key = base64.urlsafe_b64encode(b"1" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key,
            "GOOGLE_SERVICE_ACCOUNT_FILE": "/secrets/google-service-account.json",
            "GOOGLE_DELEGATED_USER": "workspace-user@example.com",
        },
    )
    captured_payload: dict[str, object] = {}

    def fake_run(
        cmd: list[str],
        **run_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del cmd
        envelope = json.loads(str(run_kwargs["input"]))
        captured_payload.update(envelope["runtime_paths"])
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_run)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["printf", "ok"]],
            kwargs={},
        ),
    )
    child_runtime = constants_module.deserialize_runtime_paths(captured_payload)

    assert response.ok is True
    assert child_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert child_runtime.env_value("GOOGLE_SERVICE_ACCOUNT_FILE") is None
    assert child_runtime.env_value("GOOGLE_DELEGATED_USER") is None
    assert encryption_key not in json.dumps(captured_payload)


def test_tool_runtime_paths_never_carry_credentials_encryption_key(tmp_path: Path) -> None:
    """Non-execution tools keep their trusted env, and no tool runtime carries the credential encryption key."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    encryption_key = base64.urlsafe_b64encode(b"2" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key,
            "GOOGLE_SERVICE_ACCOUNT_FILE": "/secrets/google-service-account.json",
            "GOOGLE_DELEGATED_USER": "workspace-user@example.com",
        },
    )

    effective_runtime = sandbox_exec_module.tool_runtime_paths_with_request_env(runtime_paths, {})
    python_runtime = sandbox_exec_module.tool_runtime_paths_with_request_env(
        runtime_paths,
        {},
        include_base_execution_env=False,
    )

    assert effective_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert effective_runtime.env_value("GOOGLE_SERVICE_ACCOUNT_FILE") == "/secrets/google-service-account.json"
    assert effective_runtime.env_value("GOOGLE_DELEGATED_USER") == "workspace-user@example.com"
    assert python_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert python_runtime.env_value("GOOGLE_SERVICE_ACCOUNT_FILE") is None
    assert python_runtime.env_value("GOOGLE_DELEGATED_USER") is None


@pytest.mark.asyncio
async def test_inprocess_execution_tool_uses_encrypted_persisted_config_after_key_wipe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Runner-side shell construction should load encrypted config without exposing the key to shell env."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    encryption_key = base64.urlsafe_b64encode(b"3" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "shell",
        {"base_dir": str(workspace), "_source": "ui"},
    )
    monkeypatch.delenv(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV, raising=False)

    response = await sandbox_runner_module._execute_request_inprocess(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["bash", "-c", 'printf "%s|%s" "$PWD" "$MINDROOM_CREDENTIALS_ENCRYPTION_KEY"']],
            kwargs={},
        ),
    )

    assert response.ok is True, response
    assert _shell_command_output(response.result) == f"{workspace}|"


def test_subprocess_execution_preloads_encrypted_persisted_config_without_runtime_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Subprocess shell payloads should carry resolved config, not the encryption key."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    encryption_key = base64.urlsafe_b64encode(b"4" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "shell",
        {"base_dir": str(workspace), "_source": "ui"},
    )
    captured_envelope: dict[str, object] = {}
    monkeypatch.delenv(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV, raising=False)

    def fake_run(
        cmd: list[str],
        **run_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del cmd
        captured_envelope.update(json.loads(str(run_kwargs["input"])))
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_run)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["pwd"]],
            kwargs={},
        ),
    )
    child_runtime = constants_module.deserialize_runtime_paths(captured_envelope["runtime_paths"])
    request_payload = captured_envelope["request"]

    assert response.ok is True
    assert isinstance(request_payload, dict)
    credential_overrides = request_payload["credential_overrides"]
    assert isinstance(credential_overrides, dict)
    assert credential_overrides["base_dir"] == str(workspace)
    assert "_source" not in credential_overrides
    assert child_runtime.env_value(runtime_env_policy.CREDENTIALS_ENCRYPTION_KEY_ENV) is None
    assert encryption_key not in json.dumps(captured_envelope)


def test_resolve_entrypoint_builds_clickup_from_scoped_credentials(tmp_path: Path) -> None:
    """Sandbox-side tool rebuilds should use persisted tool credentials."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env=dict(os.environ),
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    save_scoped_credentials(
        "clickup",
        {"api_key": "clickup-test", "master_space_id": "space-123"},
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    toolkit, _entrypoint = sandbox_runner_module._resolve_entrypoint(
        runtime_paths=runtime_paths,
        config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
        tool_name="clickup",
        function_name="clickup_read",
        tools=builtin_tool_registry(),
    )

    assert toolkit.api_key == "clickup-test"
    assert toolkit.master_space_id == "space-123"


def test_resolve_entrypoint_applies_tool_config_overrides_over_persisted_config(tmp_path: Path) -> None:
    """Sandbox-side rebuilds should let authored overrides beat persisted non-secret config."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    save_scoped_credentials(
        "clickup",
        {"api_key": "clickup-test", "master_space_id": "space-123"},
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    toolkit, _entrypoint = sandbox_runner_module._resolve_entrypoint(
        runtime_paths=runtime_paths,
        config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
        tool_name="clickup",
        function_name="clickup_read",
        tool_config_overrides={"master_space_id": "space-override"},
        tools=builtin_tool_registry(),
    )

    assert toolkit.api_key == "clickup-test"
    assert toolkit.master_space_id == "space-override"


def test_resolve_entrypoint_inherit_sentinel_falls_back_to_persisted_config(tmp_path: Path) -> None:
    """Sentinel overrides should remove a higher-priority authored value and reuse persisted config."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    save_scoped_credentials(
        "clickup",
        {"api_key": "clickup-test", "master_space_id": "space-123"},
        credentials_manager=credentials_manager,
        worker_target=None,
    )

    toolkit, _entrypoint = sandbox_runner_module._resolve_entrypoint(
        runtime_paths=runtime_paths,
        config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
        tool_name="clickup",
        function_name="clickup_read",
        tool_config_overrides={"master_space_id": AUTHORED_OVERRIDE_INHERIT},
        tools=builtin_tool_registry(),
    )

    assert toolkit.api_key == "clickup-test"
    assert toolkit.master_space_id == "space-123"


@pytest.mark.parametrize(
    ("routing_agent_name", "restrict_to_base_dir"),
    [("admin", False), ("boxed", True), ("stranger", True)],
)
def test_resolve_entrypoint_builds_coding_with_routing_agent_file_access(
    tmp_path: Path,
    routing_agent_name: str,
    restrict_to_base_dir: bool,
) -> None:
    """Worker-side coding rebuilds follow the routing agent's file_access; unknown agents inherit the default."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        (
            "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
            "agents:\n"
            "  admin:\n"
            "    display_name: Admin\n"
            "    file_access: unrestricted\n"
            "  boxed:\n"
            "    display_name: Boxed\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    toolkit, _entrypoint = sandbox_runner_module._resolve_entrypoint(
        runtime_paths=runtime_paths,
        config=sandbox_runner_module._runtime_config_or_empty(runtime_paths),
        tool_name="coding",
        function_name="read_file",
        worker_scope="shared",
        routing_agent_name=routing_agent_name,
        tools=builtin_tool_registry(),
    )

    assert toolkit.restrict_to_base_dir is restrict_to_base_dir


def test_sandbox_runner_subprocess_shell_excludes_dotenv_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandbox subprocess shell execution should not inherit committed runtime env values by default."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "TEST_EXECUTION_ENV=visible-in-shell\nOPENAI_API_KEY=dotenv-secret\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env=dict(os.environ),
    )

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["bash", "-lc", 'printf \'%s|%s\' "$TEST_EXECUTION_ENV" "$OPENAI_API_KEY"']],
            kwargs={},
        ),
    )

    assert response.ok is True
    assert response.result == "|"


def test_sandbox_runner_subprocess_shell_sees_explicit_execution_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandbox subprocess shell execution should preserve explicit per-request execution env values."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["bash", "-lc", "printf '%s' \"$TEST_EXECUTION_ENV\""]],
            kwargs={},
            execution_env={"TEST_EXECUTION_ENV": "explicit-value"},
        ),
    )

    assert response.ok is True
    assert response.result == "explicit-value"


def test_subprocess_worker_consumes_prepared_request_without_repreparing_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Subprocess workers should execute the prepared request without re-running worker prep."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    prepared_request = sandbox_runner_module.PreparedSandboxRunnerExecuteRequest(
        tool_name="calculator",
        function_name="calculate",
        args=["add", 1, 2],
        kwargs={},
    )
    envelope = sandbox_protocol_module.serialize_subprocess_envelope(
        request=prepared_request.model_dump(mode="json"),
        runtime_paths=serialize_runtime_paths(runtime_paths),
        config_yaml="{}\n",
    )
    config_path.write_text("models: [\n", encoding="utf-8")

    def _forbidden_prepare(*_args: object, **_kwargs: object) -> object:
        msg = "subprocess child should not re-run worker preparation"
        raise AssertionError(msg)

    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "prepare_worker_request",
        _forbidden_prepare,
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(envelope))

    exit_code = sandbox_runner_module._run_subprocess_worker()

    assert exit_code == 0
    response_json = sandbox_protocol_module.extract_response_json(capsys.readouterr().err)
    assert response_json is not None
    response = ExecuteResponse.model_validate_json(response_json)
    assert response.ok is True
    assert '"result": 3' in str(response.result)


@pytest.mark.asyncio
async def test_inprocess_runner_encodes_browser_media_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Generic in-process browser execution must preserve bounded image bytes."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    expected = ToolValue(content="screen", images=(Image(content=b"png", mime_type="image/png"),))
    monkeypatch.setattr(
        sandbox_runner_module,
        "_resolve_entrypoint",
        lambda **_kwargs: (SimpleNamespace(requires_connect=False), lambda: expected),
    )

    response = await sandbox_runner_module._execute_prepared_request_inprocess(
        sandbox_runner_module.PreparedSandboxRunnerExecuteRequest(
            tool_name="browser",
            function_name="screenshot",
        ),
        runtime_paths,
        Config(agents={}, models={}),
        builtin_tool_registry(),
    )

    assert response.ok is True
    decoded = decode_media_result(response.result)
    assert isinstance(decoded, ToolValue)
    assert decoded.content == "screen"
    assert decoded.images
    assert decoded.images[0].content == b"png"


def test_subprocess_worker_encodes_browser_media_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The subprocess protocol must carry the same bounded browser image envelope."""
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    expected = ToolValue(content="screen", images=(Image(content=b"png", mime_type="image/png"),))
    monkeypatch.setattr(
        sandbox_runner_module,
        "_resolve_entrypoint",
        lambda **_kwargs: (SimpleNamespace(requires_connect=False), lambda: expected),
    )
    prepared_request = sandbox_runner_module.PreparedSandboxRunnerExecuteRequest(
        tool_name="browser",
        function_name="screenshot",
    )
    envelope = sandbox_protocol_module.serialize_subprocess_envelope(
        request=prepared_request.model_dump(mode="json"),
        runtime_paths=serialize_runtime_paths(runtime_paths),
        config_yaml="{}\n",
    )

    exit_code, _tool_output, marked_response = sandbox_runner_module._run_subprocess_worker_payload(
        envelope,
        lambda _text: None,
    )

    assert exit_code == 0
    response_json = sandbox_protocol_module.extract_response_json(marked_response)
    assert response_json is not None
    response = ExecuteResponse.model_validate_json(response_json)
    decoded = decode_media_result(response.result)
    assert isinstance(decoded, ToolValue)
    assert decoded.images
    assert decoded.images[0].content == b"png"


def test_subprocess_config_projection_keeps_effective_policy_and_omits_agents() -> None:
    """Built-in tools should receive required effective policy without agents, MCP servers, or plugin settings."""
    config = Config.model_validate(
        {
            "agents": {f"agent_{index}": {"display_name": f"Agent {index}"} for index in range(50)},
            "defaults": {"worker_grantable_credentials": ["github_private"]},
            "plugins": [{"path": "./plugins/demo", "settings": {"key": "plugin-setting-secret"}}],
            "mcp_servers": {
                "files": {"transport": "stdio", "command": "npx", "env": {"AWS_SECRET_ACCESS_KEY": "mcp-secret"}},
            },
        },
    )

    payload = yaml_io.safe_load(sandbox_runner_module._subprocess_config_yaml(config, "shell"))

    assert payload == {
        "defaults": {
            "worker_grantable_credentials": ["github_private"],
            "tool_output_auto_save_threshold_bytes": 51200,
        },
    }


def test_docker_policy_only_snapshot_keeps_projected_startup_paths(tmp_path: Path) -> None:
    """A Docker request overlays AI policy without replacing its container-relative startup config."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:test:agent:code"},
    )
    startup = Config.model_validate(
        {"agents": {"code": {"display_name": "Code"}}, "knowledge_bases": {"docs": {"path": "/projected/docs"}}},
    )
    app = FastAPI()
    sandbox_runner_module.initialize_sandbox_runner_app(app, paths, config=startup)

    config = sandbox_runner_module.request_runtime_config(app, {"ai_policy": {"default": []}})

    assert config.agents == startup.agents
    assert config.knowledge_bases == startup.knowledge_bases
    assert config.ai_policy is not None
    assert config.ai_policy.default == []
    assert startup.ai_policy is None


@pytest.mark.parametrize("tool_name", ["openai", "groq", "agentql"])
def test_subprocess_config_projection_keeps_ai_policy_for_builtin_tools(tool_name: str) -> None:
    """An AI-service toolkit's subprocess receives the same outbound policy as the runner."""
    config = Config.model_validate(
        {"ai_policy": {"default": ["trusted"], "purposes": {"ai_tool": []}, "tool_tags": {tool_name: ["trusted"]}}},
    )

    payload = yaml_io.safe_load(sandbox_runner_module._subprocess_config_yaml(config, tool_name))

    assert config.ai_policy is not None
    assert payload["ai_policy"] == config.ai_policy.model_dump()
    assert Config.model_validate(payload).ai_policy == config.ai_policy


def test_subprocess_config_projection_keeps_agent_file_access() -> None:
    """Worker subprocesses must resolve the routing agent's file_access, not fall back to workspace."""
    config = Config.model_validate(
        {
            "defaults": {"file_access": "unrestricted"},
            "agents": {
                "admin": {"display_name": "Admin", "role": "Operate the host", "file_access": "unrestricted"},
                "boxed": {"display_name": "Boxed", "file_access": "workspace"},
                "inherits": {"display_name": "Inherits"},
            },
        },
    )

    payload = yaml_io.safe_load(sandbox_runner_module._subprocess_config_yaml(config, "filesystem"))
    subprocess_config = Config.model_validate(payload)

    assert payload["agents"]["admin"] == {"display_name": "Admin", "file_access": "unrestricted"}
    assert subprocess_config.resolve_scope("admin").file_access == "unrestricted"
    assert subprocess_config.resolve_scope("boxed").file_access == "workspace"
    assert subprocess_config.resolve_scope("inherits").file_access == "unrestricted"
    worker_target = resolve_worker_target("shared", "admin", execution_identity=None)
    assert metadata_module._managed_file_access(subprocess_config, worker_target) == "unrestricted"


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_subprocess_plugin_receives_full_config_and_explicit_refresh(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Plugin calls should receive full native config values and observe explicit refresh."""
    plugin_root = tmp_path / "plugins" / "runtime-config"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "runtime_config_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolManagedInitArg\n"
        "from mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class RuntimeConfigPluginTool(Toolkit):\n"
        "    def __init__(self, runtime_config) -> None:\n"
        "        self.runtime_config = runtime_config\n"
        "        super().__init__(name='runtime_config_plugin', tools=[self.inspect_config])\n"
        "\n"
        "    def inspect_config(self):\n"
        "        settings = self.runtime_config.plugins[0].settings\n"
        "        return {\n"
        "            'agent': self.runtime_config.agents['unrelated'].display_name,\n"
        "            'label': settings['label'],\n"
        "            'released': settings['released'].isoformat(),\n"
        "            'payload': settings['payload'].decode('utf-8'),\n"
        "            'explicit_null': settings['nullable'] is None,\n"
        "            'defaults_authored': 'defaults' in self.runtime_config.model_fields_set,\n"
        "        }\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='runtime_config_plugin',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Runtime Config Plugin',\n"
        "    description='Inspect received runtime config',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    function_names=('inspect_config',),\n"
        "    managed_init_args=(ToolManagedInitArg.RUNTIME_CONFIG,),\n"
        ")\n"
        "def runtime_config_plugin_tools():\n"
        "    return RuntimeConfigPluginTool\n",
        encoding="utf-8",
    )
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])

    def write_config(label: str) -> None:
        config_path.write_text(
            "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
            "agents:\n"
            "  unrelated:\n"
            "    display_name: Unrelated\n"
            "plugins:\n"
            "  - path: ./plugins/runtime-config\n"
            "    settings:\n"
            f"      label: {label}\n"
            "      released: 2026-09-14\n"
            "      payload: !!binary cmF3\n"
            "      nullable: null\n",
            encoding="utf-8",
        )

    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    write_config("before")
    _set_sandbox_token(monkeypatch)

    def execute() -> dict[str, object]:
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "runtime_config_plugin",
                "function_name": "inspect_config",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True, data
        assert isinstance(data["result"], dict)
        return data["result"]

    config_path.write_text("models: [\n", encoding="utf-8")
    assert execute() == {
        "agent": "Unrelated",
        "label": "before",
        "released": "2026-09-14",
        "payload": "raw",
        "explicit_null": True,
        "defaults_authored": False,
    }

    write_config("after")
    _refresh_runner_app_from_env()

    assert execute()["label"] == "after"


def test_subprocess_serialization_boundary_omits_unrelated_agents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The actual child envelope should carry the projected built-in tool configuration."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    config = Config.model_validate(
        {"agents": {f"agent_{index}": {"display_name": f"Agent {index}"} for index in range(50)}},
    )
    captured_envelope: dict[str, object] = {}

    def fake_run(cmd: list[str], **run_kwargs: object) -> subprocess.CompletedProcess[str]:
        del cmd
        captured_envelope.update(json.loads(str(run_kwargs["input"])))
        response = ExecuteResponse(ok=True, result='{"result": 3}')
        return subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_run)

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(runtime_paths, config, tool_name="calculator", function_name="calculate", args=["add", 1, 2]),
    )

    config_payload = yaml_io.safe_load(str(captured_envelope["config_yaml"]))
    assert response.ok is True
    assert "agents" not in config_payload
    assert config_payload["defaults"]["tool_output_auto_save_threshold_bytes"] == 51200


def test_sandbox_execution_env_passes_through_extra_env_passthrough_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shell passthrough should expose only matched exported process env values."""
    monkeypatch.setenv("MY_SAFE_VAR", "safe")
    monkeypatch.setenv("MY_SECRET", "secret")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    response = sandbox_runner_module._execute_request_subprocess_sync(
        execute_call(
            runtime_paths,
            sandbox_runner_module._runtime_config_or_empty(runtime_paths),
            runner_token=SANDBOX_TOKEN,
            tool_name="shell",
            function_name="run_shell_command",
            args=[["bash", "-lc", 'printf "%s|%s" "$MY_SAFE_VAR" "$MY_SECRET"']],
            kwargs={},
            extra_env_passthrough="MY_SAFE_VAR",
        ),
    )

    assert response.ok is True
    assert response.result == "safe|"


def test_sandbox_runner_execution_env_excludes_runner_token_and_unrelated_host_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shell execution env should deny committed runtime values unless explicitly passed through."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MINDROOM_API_KEY", "dashboard-secret")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=dotenv-secret\n"
        "TEST_EXECUTION_ENV=visible-in-shell\n"
        "MINDROOM_EVENT_CACHE_DATABASE_URL=postgresql://cache:dotenv-secret@db/mindroom\n"
        "MINDROOM_CACHE_DATABASE_URL=postgresql://cache:custom-dotenv-secret@db/mindroom\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={
            **dict(os.environ),
            "MINDROOM_EVENT_CACHE_DATABASE_URL": "postgresql://cache:process-secret@db/mindroom",
            "MINDROOM_CACHE_DATABASE_URL": "postgresql://cache:custom-process-secret@db/mindroom",
        },
    )

    execution_env = sandbox_exec_module.request_execution_env(
        "shell",
        None,
        runtime_paths,
    )

    assert "TEST_EXECUTION_ENV" not in execution_env
    assert "MINDROOM_STORAGE_PATH" not in execution_env
    assert "OPENAI_API_KEY" not in execution_env
    assert "MINDROOM_EVENT_CACHE_DATABASE_URL" not in execution_env
    assert "MINDROOM_CACHE_DATABASE_URL" not in execution_env
    assert "MINDROOM_SANDBOX_PROXY_TOKEN" not in execution_env
    assert "MINDROOM_API_KEY" not in execution_env


def test_dedicated_worker_execution_env_keeps_worker_home_over_primary_home(tmp_path: Path) -> None:
    """A dedicated worker never adopts the primary's HOME, a host path that does not exist in the worker."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:default:shared:coder"},
    )

    execution_env = sandbox_exec_module.request_execution_env(
        "shell",
        {"HOME": "/home/primary-user", "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        runtime_paths,
    )

    assert "HOME" not in execution_env
    assert execution_env["PATH"] == "/usr/bin:/bin"
    assert execution_env["LANG"] == "C.UTF-8"


def test_dedicated_worker_tool_runtime_paths_keep_the_workspace_home_contract(tmp_path: Path) -> None:
    """The workspace HOME applied after ingress filtering survives the per-request runtime-path rebuild."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SANDBOX_DEDICATED_WORKER_KEY": "v1:default:shared:coder", "HOME": "/app/worker"},
    )
    workspace = "/app/worker/agents/coder/workspace"

    tool_runtime = sandbox_exec_module.tool_runtime_paths_with_request_env(
        runtime_paths,
        {"HOME": workspace, "MINDROOM_AGENT_WORKSPACE": workspace},
    )

    assert tool_runtime.process_env["HOME"] == workspace


def test_sandbox_execution_env_excludes_arbitrary_runner_env_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Arbitrary runner env values should not reach sandboxed shell without passthrough."""
    monkeypatch.setenv("MY_SECRET", "runner-secret")
    runtime_paths = resolve_runtime_paths(
        storage_path=tmp_path / "storage",
        process_env=dict(os.environ),
    )

    execution_env = sandbox_exec_module.request_execution_env("shell", None, runtime_paths)
    effective_runtime_paths = sandbox_exec_module.tool_runtime_paths_with_request_env(
        runtime_paths,
        execution_env,
        include_base_execution_env=False,
    )

    assert "MY_SECRET" not in execution_env
    assert effective_runtime_paths.env_value("MY_SECRET") is None


def test_sandbox_runner_execution_env_excludes_credential_file_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandboxed shell should not receive default credential file env values."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    openai_key_path = tmp_path / "openai.key"
    openai_key_path.write_text("sk-openai\n", encoding="utf-8")
    github_key_path = tmp_path / "github.key"
    github_key_path.write_text("ghp-secret\n", encoding="utf-8")
    (tmp_path / ".env").write_text(
        (
            f"OPENAI_API_KEY_FILE={openai_key_path}\n"
            f"GITHUB_TOKEN_FILE={github_key_path}\n"
            f"MINDROOM_API_KEY_FILE={github_key_path}\n"
            f"MINDROOM_LOCAL_CLIENT_SECRET_FILE={github_key_path}\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    execution_env = sandbox_exec_module.request_execution_env(
        "shell",
        None,
        runtime_paths,
    )

    assert "OPENAI_API_KEY_FILE" not in execution_env
    assert "GITHUB_TOKEN_FILE" not in execution_env
    assert "MINDROOM_API_KEY_FILE" not in execution_env
    assert "MINDROOM_LOCAL_CLIENT_SECRET_FILE" not in execution_env


def test_sandbox_runner_execution_env_excludes_relative_file_secret_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Relative credential file paths should not be injected into sandboxed shell."""
    _set_sandbox_token(monkeypatch)
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        "OPENAI_API_KEY_FILE=secrets/openai.key\nGOOGLE_APPLICATION_CREDENTIALS=google/adc.json\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )

    execution_env = sandbox_exec_module.request_execution_env("shell", None, runtime_paths)

    assert "OPENAI_API_KEY_FILE" not in execution_env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in execution_env


@pytest.mark.parametrize("exported", ["/worker/adc.json", ""], ids=["exported", "env-file-under-blank-export"])
def test_a_dedicated_worker_keeps_its_own_google_application_credentials(exported: str) -> None:
    """A request env cannot replace the worker's own credentials path, even one its `.env` names under a blank export."""
    worker_runtime = dedicated_worker_startup_runtime_paths(
        DedicatedWorkerLayout(dedicated_root="/app/worker", config_path="/app/config.yaml", worker_port=8766),
        worker_key="v1:default:shared:code",
        process_env={},
        env_file_values={},
    )
    worker_runtime = replace(
        worker_runtime,
        process_env={**worker_runtime.process_env, "GOOGLE_APPLICATION_CREDENTIALS": exported},
        env_file_values={"GOOGLE_APPLICATION_CREDENTIALS": "/worker/adc.json"},
    )

    execution_env = sandbox_exec_module.request_execution_env(
        "python",
        {"GOOGLE_APPLICATION_CREDENTIALS": "/primary/adc.json", "PROBE": "kept"},
        worker_runtime,
    )

    assert execution_env["PROBE"] == "kept"
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in execution_env


def test_prepare_execute_request_preserves_dedicated_worker_runtime_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated worker request prep should not overwrite worker-local control paths or copied secrets."""
    _set_sandbox_token(monkeypatch)
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    openai_key_path = config_dir / "secrets" / "openai.key"
    openai_key_path.parent.mkdir(parents=True, exist_ok=True)
    openai_key_path.write_text("sk-openai\n", encoding="utf-8")
    credentials_path = config_dir / "google" / "adc.json"
    credentials_path.parent.mkdir(parents=True, exist_ok=True)
    credentials_path.write_text('{"type":"service_account"}\n', encoding="utf-8")
    (config_dir / ".env").write_text(
        "OPENAI_API_KEY_FILE=secrets/openai.key\nGOOGLE_APPLICATION_CREDENTIALS=google/adc.json\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    worker_runtime = dedicated_worker_startup_runtime_paths(
        DedicatedWorkerLayout(dedicated_root="/app/worker", config_path="/app/config.yaml", worker_port=8766),
        worker_key="v1:default:shared:code",
        process_env=runtime_paths.process_env,
        env_file_values=runtime_paths.env_file_values,
    )

    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared_worker = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key="v1:default:shared:code",
            endpoint="http://127.0.0.1:8766",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="docker",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=worker_paths.workspace,
    )
    prepared_request = sandbox_runner_module._prepare_execute_request(
        execute_call(
            worker_runtime,
            prepared_worker=prepared_worker,
            tool_name="shell",
            function_name="run_command",
            execution_env=sandbox_exec_module.request_execution_env("shell", None, runtime_paths),
        ),
    )
    subprocess_context = sandbox_runner_module._prepare_subprocess_context(prepared_request)

    assert "MINDROOM_CONFIG_PATH" not in prepared_request.execution_env
    assert "MINDROOM_STORAGE_PATH" not in prepared_request.execution_env
    assert SHARED_CREDENTIALS_PATH_ENV not in prepared_request.execution_env
    assert "OPENAI_API_KEY_FILE" not in prepared_request.execution_env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in prepared_request.execution_env
    assert prepared_request.runtime_paths.config_path == worker_runtime.config_path
    assert prepared_request.runtime_paths.storage_root == worker_runtime.storage_root
    assert prepared_request.runtime_paths.env_value("OPENAI_API_KEY_FILE") == worker_runtime.env_value(
        "OPENAI_API_KEY_FILE",
    )
    assert prepared_request.runtime_paths.env_value("GOOGLE_APPLICATION_CREDENTIALS") == worker_runtime.env_value(
        "GOOGLE_APPLICATION_CREDENTIALS",
    )
    assert prepared_request.runtime_paths.env_value(SHARED_CREDENTIALS_PATH_ENV) == worker_runtime.env_value(
        SHARED_CREDENTIALS_PATH_ENV,
    )
    assert subprocess_context.subprocess_env is not None
    assert "MINDROOM_CONFIG_PATH" not in subprocess_context.subprocess_env
    assert "MINDROOM_STORAGE_PATH" not in subprocess_context.subprocess_env


def test_prepared_dedicated_shell_request_preserves_explicit_execution_env(tmp_path: Path) -> None:
    """Prepared Docker/Kubernetes shell workers must keep broker env passed by the primary runtime."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={},
    )
    worker_runtime = dedicated_worker_startup_runtime_paths(
        DedicatedWorkerLayout(dedicated_root="/app/worker", config_path="/app/config.yaml", worker_port=8766),
        worker_key="v1:default:unscoped:code",
        process_env=runtime_paths.process_env,
        env_file_values=runtime_paths.env_file_values,
    )
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared_worker = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key="v1:default:unscoped:code",
            endpoint="http://127.0.0.1:8766",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="docker",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=worker_paths.workspace,
    )

    prepared_request = sandbox_runner_module._prepare_execute_request(
        execute_call(
            worker_runtime,
            prepared_worker=prepared_worker,
            tool_name="shell",
            function_name="run_shell_command",
            worker_key="v1:default:unscoped:code",
            execution_env={
                "HTTP_PROXY": "http://egress-proxy:18080",
                "http_proxy": "http://egress-proxy:18080",
                "PATH": "/host/bin",
                "MINDROOM_CONFIG_PATH": "/bad/config.yaml",
                "MINDROOM_STORAGE_PATH": "/bad/storage",
                SHARED_CREDENTIALS_PATH_ENV: "/bad/credentials",
            },
        ),
    )
    subprocess_context = sandbox_runner_module._prepare_subprocess_context(prepared_request)

    assert prepared_request.execution_env["HTTP_PROXY"] == "http://egress-proxy:18080"
    assert prepared_request.execution_env["http_proxy"] == "http://egress-proxy:18080"
    assert prepared_request.execution_env["PATH"].startswith(str(worker_paths.venv_dir / "bin"))
    assert "/host/bin" in prepared_request.execution_env["PATH"]
    worker_path_entries = sandbox_exec_module.worker_subprocess_env(worker_paths)["PATH"].split(os.pathsep)
    prepared_path_entries = prepared_request.execution_env["PATH"].split(os.pathsep)
    assert all(entry in prepared_path_entries for entry in worker_path_entries)
    assert "MINDROOM_CONFIG_PATH" not in prepared_request.execution_env
    assert "MINDROOM_STORAGE_PATH" not in prepared_request.execution_env
    assert SHARED_CREDENTIALS_PATH_ENV not in prepared_request.execution_env
    assert subprocess_context.subprocess_env is not None
    assert subprocess_context.subprocess_env["HTTP_PROXY"] == "http://egress-proxy:18080"
    assert subprocess_context.subprocess_env["http_proxy"] == "http://egress-proxy:18080"
    assert subprocess_context.subprocess_env["PATH"].startswith(str(worker_paths.venv_dir / "bin"))
    assert "/host/bin" in subprocess_context.subprocess_env["PATH"]


def test_prepared_shell_execution_env_resolved_env_wins_over_extra_passthrough(tmp_path: Path) -> None:
    """Resolved broker env should not be shadowed by raw extra-env passthrough values."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"HTTP_PROXY": "http://runtime-proxy:18080"},
    )
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared_worker = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key="v1:default:unscoped:code",
            endpoint="http://127.0.0.1:8766",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="docker",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=worker_paths.workspace,
    )

    execution_env = sandbox_runner_module._prepared_shell_execution_env(
        ExecuteRequest(
            protocol=WORKER_PROTOCOL_VERSION,
            tool_name="shell",
            function_name="run_shell_command",
            execution_env={"HTTP_PROXY": "http://raw-request-proxy:18080"},
            extra_env_passthrough="HTTP_PROXY",
        ),
        runtime_paths,
        prepared_worker,
        execution_env={"HTTP_PROXY": "http://resolved-broker-proxy:18080"},
    )

    assert execution_env is not None
    assert execution_env["HTTP_PROXY"] == "http://resolved-broker-proxy:18080"


def test_filter_runtime_tool_init_overrides_keeps_only_safe_declared_fields() -> None:
    """Runner-side tool rebuilds should preserve only safe init overrides."""
    filtered = sandbox_runner_module._filter_runtime_tool_init_overrides(
        "shell",
        {
            "base_dir": "agents/general/workspace",
            "extra_env_passthrough": "GITEA_*",
            "shell_path_prepend": "/opt/custom/bin",
        },
        builtin_tool_registry(),
    )

    assert filtered == {
        "base_dir": "agents/general/workspace",
        "shell_path_prepend": "/opt/custom/bin",
    }


def test_worker_subprocess_env_preserves_parent_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker subprocesses should prepend the worker venv once and keep parent PATH."""
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker")
    monkeypatch.setenv("PATH", f"{paths.venv_dir}/bin:/usr/local/bin:/usr/bin:/bin")
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    credentials_path = tmp_path / "google-credentials.json"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    (config_dir / ".env").write_text(
        "GOOGLE_CLOUD_PROJECT=demo-project\n"
        "GOOGLE_CLOUD_LOCATION=us-central1\n"
        f"GOOGLE_APPLICATION_CREDENTIALS={credentials_path}\n",
        encoding="utf-8",
    )

    env = sandbox_exec_module.worker_subprocess_env(paths)

    assert env["PATH"] == f"{paths.venv_dir}/bin:/usr/local/bin:/usr/bin:/bin"
    # Temp files go to the worker's disk-backed state mount, not the small /tmp tmpfs.
    assert Path(env["TMPDIR"]).resolve() == paths.cache_dir / "tmp"
    assert "GOOGLE_CLOUD_PROJECT" not in env
    assert "GOOGLE_CLOUD_LOCATION" not in env
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in env


def test_worker_subprocess_env_forwards_worker_resource_limit_vars(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Kubernetes worker subprocesses derive tool hints from MINDROOM_KUBERNETES_POD_CPU_LIMIT and honor empty overrides."""
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker")
    monkeypatch.setenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", "4")
    monkeypatch.setenv("MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES", "8589934592")
    for name in (
        "MINDROOM_WORKER_CPUS",
        "MINDROOM_WORKER_MEMORY_BYTES",
        "OMP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)

    env = sandbox_exec_module.worker_subprocess_env(paths)

    assert env["MINDROOM_WORKER_CPUS"] == "4"
    assert env["MINDROOM_WORKER_MEMORY_BYTES"] == "8589934592"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["PYTHON_CPU_COUNT"] == "4"
    assert env["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "4"

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("PYTHON_CPU_COUNT", "")
    overridden = sandbox_exec_module.worker_subprocess_env(paths)
    assert overridden["OMP_NUM_THREADS"] == "2"
    assert overridden["PYTHON_CPU_COUNT"] == ""
    assert overridden["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "4"


@pytest.mark.parametrize(
    "runner_env",
    [
        {"MINDROOM_WORKER_CPUS": "500m", "OMP_NUM_THREADS": "1", "PYTHON_CPU_COUNT": "1"},
        {"MINDROOM_WORKER_CPUS": "4", "MINDROOM_WORKER_MEMORY_BYTES": "8589934592", "OMP_NUM_THREADS": "1"},
        {"MINDROOM_KUBERNETES_POD_CPU_LIMIT": "0", "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES": "8589934592"},
        {"MINDROOM_KUBERNETES_POD_CPU_LIMIT": "500m"},
        {"MINDROOM_KUBERNETES_POD_CPU_LIMIT": "0.5"},
        {"MINDROOM_KUBERNETES_POD_CPU_LIMIT": "garbage"},
    ],
)
def test_worker_subprocess_env_ignores_host_cpu_env_without_worker_cpus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    runner_env: dict[str, str],
) -> None:
    """Non-Kubernetes runners (even with MINDROOM_WORKER_CPUS=500m or =4) and invalid K8s CPU limits derive nothing."""
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker")
    for name in (
        "MINDROOM_KUBERNETES_POD_CPU_LIMIT",
        "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES",
        "MINDROOM_WORKER_CPUS",
        "MINDROOM_WORKER_MEMORY_BYTES",
        "OMP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in runner_env.items():
        monkeypatch.setenv(name, value)

    env = sandbox_exec_module.worker_subprocess_env(paths)

    for name in (
        "MINDROOM_WORKER_CPUS",
        "MINDROOM_WORKER_MEMORY_BYTES",
        "OMP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        assert name not in env


def test_worker_subprocess_env_tmpdir_holds_unix_sockets_for_a_long_worker_root(tmp_path: Path) -> None:
    """Chromium binds its SingletonSocket under TMPDIR, which a long worker root would push past 107 bytes."""
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / ("worker" * 20))
    paths.tmp_dir.mkdir(parents=True)

    tmpdir = Path(sandbox_exec_module.worker_subprocess_env(paths)["TMPDIR"])
    socket_dir = tmpdir / "org.chromium.Chromium.Ab12Cd"
    socket_dir.mkdir()
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(socket_dir / "SingletonSocket"))

    assert tmpdir.resolve() == paths.tmp_dir
    assert (paths.tmp_dir / "org.chromium.Chromium.Ab12Cd" / "SingletonSocket").is_socket()


@pytest.mark.parametrize("squatter", ["link_elsewhere", "directory", "other_owner"])
def test_worker_subprocess_env_keeps_the_worker_tmpdir_when_its_link_name_is_not_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    squatter: str,
) -> None:
    """A link name that another user owns, or that leads anywhere else, is never handed to subprocesses."""
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker")
    paths.tmp_dir.mkdir(parents=True)
    link = Path(sandbox_exec_module.worker_subprocess_env(paths)["TMPDIR"])
    assert link.is_symlink()
    if squatter == "other_owner":
        owner = os.geteuid()
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1)
    else:
        link.unlink()
        if squatter == "directory":
            link.mkdir()
        else:
            (tmp_path / "elsewhere").mkdir()
            link.symlink_to(tmp_path / "elsewhere")

    assert sandbox_exec_module.worker_subprocess_env(paths)["TMPDIR"] == str(paths.tmp_dir)


def test_sandbox_runner_executes_tool_call(runner_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sandbox runner should execute tool calls and return their result."""
    _set_sandbox_token(monkeypatch)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert '"result": 3' in data["result"]


def test_cancel_that_overtakes_its_request_stops_it_on_arrival(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel can reach the runner before its own request; that request then does not run, once."""
    _set_sandbox_token(monkeypatch)
    request_id = uuid4().hex
    request = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "calculator",
        "function_name": "calculate",
        "args": ["add", 1, 2],
        "kwargs": {},
        "request_id": request_id,
    }

    cancel = runner_client.post(
        "/api/sandbox-runner/execute/cancel",
        headers=SANDBOX_HEADERS,
        json={"protocol": WORKER_PROTOCOL_VERSION, "request_id": request_id},
    )
    stopped = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=request)
    retried = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=request)

    assert cancel.json() == {"cancelled": False}
    assert stopped.json() == {
        "ok": False,
        "result": None,
        "error": "Tool call was cancelled.",
        "failure_kind": "tool",
        "is_error": False,
        "counts_as_tool_failure": True,
        "shell_backgrounded": False,
    }
    assert retried.json()["ok"] is True


@requires_linux()
@pytest.mark.parametrize("execution_mode", ["inprocess", "subprocess", "forkserver"])
def test_cancelling_a_running_request_stops_it_without_blaming_the_worker(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """A cancelled request ends as a cancelled tool call, and its killed process is not a worker failure."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _refresh_runner_app_from_env()
    failures: list[object] = []
    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "record_worker_failure",
        lambda *args: failures.append(args),
    )
    request_id = uuid4().hex
    pid_file = tmp_path / "command.pid"
    request = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "shell",
        "function_name": "run_shell_command",
        "args": [["bash", "-c", f"echo $$ > {pid_file}; exec sleep 30"]],
        "kwargs": {"kill_after": 60},
        "request_id": request_id,
    }

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(runner_client.post, "/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=request)
        deadline = time.monotonic() + 30
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        pid = int(pid_file.read_text())
        try:
            cancel = runner_client.post(
                "/api/sandbox-runner/execute/cancel",
                headers=SANDBOX_HEADERS,
                json={"protocol": WORKER_PROTOCOL_VERSION, "request_id": request_id},
            )
            response = running.result(timeout=30)
            asyncio.run(assert_linux_pid_not_running(pid))
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    assert cancel.json() == {"cancelled": True}
    assert execute_response_json(response) == {
        "ok": False,
        "result": None,
        "error": "Tool call was cancelled.",
        "failure_kind": "tool",
        "is_error": False,
        "counts_as_tool_failure": True,
        "shell_backgrounded": False,
    }
    assert not failures


def test_request_cancelled_while_its_worker_is_prepared_never_starts(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel that arrives during worker preparation stops the request before its child process exists."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    _refresh_runner_app_from_env()
    prepare = sandbox_runner_module._prepare_execute_request
    request_id = uuid4().hex
    spawned: list[object] = []

    def prepare_then_cancel(*args: object, **kwargs: object) -> object:
        prepared = prepare(*args, **kwargs)
        sandbox_request_cancellation.cancel_request(request_id)
        return prepared

    monkeypatch.setattr(sandbox_runner_module, "_prepare_execute_request", prepare_then_cancel)
    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", lambda *args, **_kwargs: spawned.append(args))
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
            "request_id": request_id,
        },
    )

    assert response.json() == {
        "ok": False,
        "result": None,
        "error": "Tool call was cancelled.",
        "failure_kind": "tool",
        "is_error": False,
        "counts_as_tool_failure": True,
        "shell_backgrounded": False,
    }
    assert spawned == []


@pytest.mark.asyncio
async def test_runner_shutdown_still_cancels_a_request_the_primary_cancelled() -> None:
    """A request the primary cancelled still propagates the runner's own cancellation instead of answering."""
    started = asyncio.Event()
    request_id = uuid4().hex

    async def execution() -> ExecuteResponse:
        started.set()
        await asyncio.Event().wait()
        return ExecuteResponse(ok=True)

    async def handler() -> ExecuteResponse:
        with sandbox_request_cancellation.track_request(request_id):
            return await sandbox_runner_module._run_cancellable(execution())

    request = asyncio.create_task(handler())
    await started.wait()
    sandbox_request_cancellation.cancel_request(request_id)
    request.cancel()

    with pytest.raises(asyncio.CancelledError):
        await request


@requires_linux()
def test_request_subprocess_timeout_does_not_wait_for_a_grandchild_holding_its_pipes(tmp_path: Path) -> None:
    """Like subprocess.run, a timed-out request returns at its timeout even while a grandchild keeps the pipes open."""
    pid_file = tmp_path / "grandchild.pid"
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            sandbox_runner_module._run_request_subprocess(
                ["bash", "-c", f"sleep 30 & echo $! > {pid_file}; sleep 30"],
                input="",
                timeout=0.5,
                env=None,
                cwd=None,
            )
        assert time.monotonic() - started < 10
    finally:
        with contextlib.suppress(FileNotFoundError, ProcessLookupError, ValueError):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)


def test_sandbox_runner_execute_returns_422_for_invalid_runtime_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit runner refresh should reject invalid runtime config before committing it."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(_invalid_plugin_config_path(tmp_path)))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    with pytest.raises(ConfigRuntimeValidationError) as exc_info:
        _refresh_runner_app_from_env()

    assert str(exc_info.value) == (
        "Invalid plugin name: 'BadName'. Plugin names must use lowercase ASCII letters, digits, "
        "hyphens, or underscores. (" + str((tmp_path / "plugins" / "bad-name" / "mindroom.plugin.json").resolve()) + ")"
    )


def test_sandbox_runner_skips_unavailable_plugins_for_worker_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker startup should not fail on plugin paths missing from the worker filesystem."""
    config_path = _missing_plugin_path_config_path(tmp_path)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    _set_worker_tool_validation_snapshot(monkeypatch, "agentspace_slack_search")
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)

    runtime_paths, config = _initialize_runner_app_from_startup_runtime()

    assert runtime_paths.config_path.exists()
    assert config.plugins == []

    with (
        patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create),
        TestClient(sandbox_runner_app) as client,
    ):
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "calculator",
                "function_name": "calculate",
                "args": ["add", 1, 2],
                "kwargs": {},
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert '"result": 3' in response.json()["result"]


def test_sandbox_runner_shared_startup_still_rejects_missing_plugins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shared runner startup must keep canonical plugin validation semantics."""
    config_path = _missing_plugin_path_config_path(tmp_path)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    _set_worker_tool_validation_snapshot(monkeypatch, "agentspace_slack_search")
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)

    with pytest.raises(ConfigRuntimeValidationError, match="Configured plugin path does not exist"):
        _initialize_runner_app_from_startup_runtime()


def test_sandbox_runner_defers_unavailable_authored_tools_for_worker_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should trust primary-runtime config validation and reject only executed tools."""
    config_path = _missing_plugin_path_with_invalid_tool_config_path(tmp_path)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    _set_worker_tool_validation_snapshot(monkeypatch, "agentspace_slack_search")
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)

    runtime_paths, config = _initialize_runner_app_from_startup_runtime()

    assert runtime_paths.config_path.exists()
    assert config.plugins == []

    with (
        patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create),
        TestClient(sandbox_runner_app) as client,
    ):
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "definitely_not_a_tool",
                "function_name": "run",
                "args": [],
                "kwargs": {},
            },
        )

    assert response.status_code == 200
    response_payload = response.json()
    assert response_payload["ok"] is False
    assert "Unknown tool: definitely_not_a_tool" in response_payload["error"]


def test_sandbox_runner_execute_rejects_invalid_mcp_tool_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Execute requests should use the same MCP-specific override validation as config loading."""
    config_path = _mcp_demo_config_path(tmp_path)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    _set_sandbox_token(monkeypatch)
    _refresh_runner_app_from_env()

    with TestClient(sandbox_runner_app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "mcp_demo",
                "function_name": "demo",
                "args": [],
                "kwargs": {},
                "tool_config_overrides": {
                    "include_tools": ["echo"],
                    "exclude_tools": ["echo"],
                },
            },
        )

    assert response.status_code == 400
    assert "include_tools and exclude_tools overlap" in response.json()["error"]


@pytest.mark.parametrize("execution_mode", ["inprocess", "subprocess", "forkserver"])
def test_sandbox_runner_execute_uses_committed_startup_config_until_explicit_refresh(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    execution_mode: str,
) -> None:
    """Execute requests should keep using the runner's committed startup config after later disk drift."""
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _set_sandbox_token(monkeypatch)
    runtime_paths = sandbox_runner_module.app_runtime_paths(sandbox_runner_app)
    runtime_paths.config_path.write_text("models: [\n", encoding="utf-8")

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert '"result": 3' in data["result"]


def _primary_config_snapshot(*, file_access: str = "workspace") -> dict[str, object]:
    """Return a live primary config whose `mind` agent the runner's seed config never saw."""
    return {
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "agents": {
            "mind": {
                "display_name": "Mind",
                "memory_backend": "file",
                "tools": ["shell", "file"],
                "file_access": file_access,
            },
        },
    }


@pytest.mark.parametrize("execution_mode", ["inprocess", "subprocess"])
def test_sandbox_runner_runs_agent_known_only_to_primary_config_snapshot(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    execution_mode: str,
) -> None:
    """Agents added after the runner's config was seeded run through the primary's live config snapshot."""
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _set_sandbox_token(monkeypatch)
    runtime_paths = sandbox_runner_module.app_runtime_paths(sandbox_runner_app)
    assert "mind" not in sandbox_runner_module.app_runtime_config(sandbox_runner_app).agents
    workspace = agent_workspace_root_path(runtime_paths.storage_root, "mind")
    workspace.mkdir(parents=True)
    _write_workspace_env_hook(workspace, "export MIND_HOOK=from-mind-workspace\n")
    request = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "shell",
        "function_name": "run_shell_command",
        "args": [["bash", "-c", 'printf "%s" "$MIND_HOOK"']],
        "execution_env": {"PATH": os.environ["PATH"]},
        "routing_agent_name": "mind",
        "base_dir": str(workspace),
    }

    unknown_response = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=request)
    unknown = execute_response_json(unknown_response)
    assert unknown["ok"] is False
    assert "Unknown agent: mind" in unknown["error"]
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={**request, "config_snapshot": _primary_config_snapshot()},
    )

    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert _shell_command_output(data["result"]) == "from-mind-workspace"


@pytest.mark.parametrize(("file_access", "readable"), [("workspace", False), ("unrestricted", True)])
def test_sandbox_runner_enforces_snapshot_agent_file_access_over_seed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    file_access: str,
    readable: bool,
) -> None:
    """The primary's snapshot decides the agent's settings, so a stale seed cannot widen them."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
        "agents:\n  mind:\n    display_name: Mind\n    file_access: unrestricted\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    _set_sandbox_token(monkeypatch)
    runtime_paths = sandbox_runner_module.app_runtime_paths(sandbox_runner_app)
    workspace = agent_workspace_root_path(runtime_paths.storage_root, "mind")
    workspace.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-workspace-contents", encoding="utf-8")

    with TestClient(sandbox_runner_app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "read_file",
                "kwargs": {"path": str(outside)},
                "routing_agent_name": "mind",
                "base_dir": str(workspace),
                "config_snapshot": _primary_config_snapshot(file_access=file_access),
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True, data
    assert ("outside-workspace-contents" in data["result"]) is readable


def test_sandbox_runner_rejects_invalid_config_snapshot(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid primary snapshot is refused instead of falling back to the seed config."""
    _set_sandbox_token(monkeypatch)
    snapshot = _primary_config_snapshot(file_access="everything")

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "routing_agent_name": "mind",
            "config_snapshot": snapshot,
        },
    )

    assert response.status_code == 400
    assert response.json()["error"].startswith("Invalid config_snapshot:")


def test_sandbox_runner_drops_unavailable_snapshot_plugins_without_logging(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every request carries the snapshot, so plugins missing from the runner are dropped without a log line per call."""
    _set_sandbox_token(monkeypatch)
    snapshot = {**_primary_config_snapshot(), "plugins": ["./plugins/primary-only"]}

    with capture_logs() as logs:
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "calculator",
                "function_name": "calculate",
                "args": ["add", 1, 2],
                "routing_agent_name": "mind",
                "config_snapshot": snapshot,
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert [entry for entry in logs if entry["event"] == "sandbox_runner_skipping_unavailable_plugins"] == []


def _write_snapshot_only_plugin(tmp_path: Path) -> dict[str, object]:
    """Write a plugin beside the runner's config path and return a snapshot that enables it."""
    plugin_root = tmp_path / "plugins" / "snapshot-only"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "snapshot_only_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ConfigField, ToolCategory, ToolFileAccess\n"
        "from mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class SnapshotOnlyTool(Toolkit):\n"
        "    def __init__(self, greeting: str = 'hello') -> None:\n"
        "        self.greeting = greeting\n"
        "        super().__init__(name='snapshot_only_plugin', tools=[self.greet])\n"
        "\n"
        "    def greet(self) -> str:\n"
        "        return self.greeting\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='snapshot_only_plugin',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Snapshot Only Plugin',\n"
        "    description='Greets with the configured greeting',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    config_fields=[ConfigField(name='greeting', label='Greeting', type='text', required=False)],\n"
        "    function_names=('greet',),\n"
        ")\n"
        "def snapshot_only_plugin_tools():\n"
        "    return SnapshotOnlyTool\n",
        encoding="utf-8",
    )
    return {"plugins": [{"path": "./plugins/snapshot-only", "enabled": True}]}


@pytest.mark.parametrize("execution_mode", ["inprocess", "subprocess"])
def test_sandbox_runner_runs_plugin_tool_known_only_to_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """A runner started without any config registers plugin tools, and validates their overrides, from the snapshot."""
    snapshot = _write_snapshot_only_plugin(tmp_path)
    # The runner gets no config file, as in every chart; the plugin directory is visible beside its config path.
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _set_sandbox_token(monkeypatch)
    assert sandbox_runner_module.app_runtime_config(sandbox_runner_app).plugins == []

    with TestClient(sandbox_runner_app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "snapshot_only_plugin",
                "function_name": "greet",
                "tool_config_overrides": {"greeting": "from the snapshot"},
                "config_snapshot": snapshot,
            },
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "ok": True,
        "result": "from the snapshot",
        "error": None,
        "failure_kind": None,
        "is_error": False,
        "counts_as_tool_failure": True,
        "shell_backgrounded": False,
    }


def test_sandbox_runner_reloads_edited_snapshot_plugins_and_logs_only_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every request reloads the snapshot's plugins, so edits take effect, and only a changed load is logged."""
    snapshot = _write_snapshot_only_plugin(tmp_path)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / ".mindroom"))
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "inprocess")
    _set_sandbox_token(monkeypatch)
    tools_path = tmp_path / "plugins" / "snapshot-only" / "tools.py"

    def greet(config_snapshot: dict[str, object]) -> httpx.Response:
        return client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "snapshot_only_plugin",
                "function_name": "greet",
                "config_snapshot": config_snapshot,
            },
        )

    with TestClient(sandbox_runner_app) as client, capture_logs() as logs:
        results = [greet(snapshot).json()["result"] for _ in range(3)]
        tools_path.write_text(tools_path.read_text().replace("'hello'", "'edited'"), encoding="utf-8")
        mtime = tools_path.stat().st_mtime + 10
        os.utime(tools_path, (mtime, mtime))
        results.append(greet(snapshot).json()["result"])
        disabled = greet({"plugins": [{"path": "./plugins/snapshot-only", "enabled": False}]})

    assert results == ["hello", "hello", "hello", "edited"]
    assert disabled.json()["failure_kind"] == "tool"
    assert [entry for entry in logs if entry["event"] == "Loaded plugins"] == [
        {"event": "Loaded plugins", "log_level": "info", "plugins": ["snapshot_only_plugin"]},
    ] * 2


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_static_runner_relies_on_primary_private_template_from_snapshot(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A private template that exists only beside the primary's config does not fail the shared runner's calls."""
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_MODE", "true")
    _set_sandbox_token(monkeypatch)
    runtime_paths = sandbox_runner_module.app_runtime_paths(sandbox_runner_app)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="mind",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
        tenant_id="tenant-123",
    )
    worker_key = resolve_worker_key("user", identity, agent_name="mind")
    assert worker_key is not None
    private_workspace_relative = f"private_instances/{worker_dir_name(worker_key)}/mind/mind_data"
    snapshot = {
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "agents": {
            "mind": {
                "display_name": "Mind",
                "tools": ["shell"],
                "private": {"per": "user", "template_dir": "./primary-only-template"},
            },
        },
    }

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["pwd", "-P"]],
            "execution_env": {"PATH": os.environ["PATH"]},
            "worker_key": worker_key,
            "worker_scope": "user",
            "routing_agent_name": "mind",
            "execution_identity": asdict(identity),
            "private_agent_names": ["mind"],
            "base_dir": private_workspace_relative,
            "config_snapshot": snapshot,
        },
    )

    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert _shell_command_output(data["result"]) == str(
        (runtime_paths.storage_root / private_workspace_relative).resolve(),
    )


def test_sandbox_runner_applies_tool_init_overrides(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandbox runner should instantiate tools with forwarded non-secret init overrides."""
    _set_sandbox_token(monkeypatch)
    workspace = tmp_path / "mind_data"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "USER.md").write_text("Bas\n", encoding="utf-8")

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "coding",
            "function_name": "ls",
            "args": [],
            "kwargs": {"path": "."},
            "base_dir": str(workspace),
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert "USER.md" in data["result"]


def test_sandbox_runner_applies_shell_path_prepend_override(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox runner should allow shell_path_prepend for shell execution."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [
                [
                    sys.executable,
                    "-c",
                    'import os, sys; sys.stdout.write(os.environ.get("PATH", ""))',
                ],
            ],
            "kwargs": {},
            "tool_init_overrides": {"shell_path_prepend": "/opt/custom/bin, /opt/worker/bin"},
        },
    )

    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True
    *path_entries, launcher_bin = data["result"].split(os.pathsep)
    assert path_entries == ["/opt/custom/bin", "/opt/worker/bin", "/usr/local/bin", "/usr/bin", "/bin"]
    assert (
        Path(launcher_bin) == sandbox_runner_module.app_runtime_paths(runner_client.app).storage_root / "agent_cli_bin"
    )


@pytest.mark.usefixtures("restored_builtin_tools")
def test_resolve_entrypoint_loads_persisted_tool_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandbox toolkit rebuilds should load persisted credentials from runner storage."""

    class DummyTool(Toolkit):
        def __init__(self, token: str | None = None) -> None:
            self.token = token
            super().__init__(name="dummy", tools=[self.run])

        def run(self) -> None:
            return None

    tool_name = "dummy_cred_tool"
    stored_value = "value123"
    shared_storage = tmp_path / "shared-storage"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(shared_storage))
    registration_module.register_builtin_tool_metadata(
        ToolMetadata(
            name=tool_name,
            file_access=ToolFileAccess.NONE,
            display_name="Dummy",
            description="Dummy",
            category=ToolCategory.DEVELOPMENT,
            status=ToolStatus.REQUIRES_CONFIG,
            setup_type=SetupType.API_KEY,
            config_fields=[ConfigField(name="token", label="Token", type="password", required=False)],
            factory=lambda: DummyTool,
        ),
    )

    try:
        CredentialsManager(base_path=shared_storage / "credentials").save_credentials(
            tool_name,
            {"token": stored_value},
        )
        _reset_credentials_manager_cache()

        runtime_paths, config = _refresh_runner_app_from_env()
        toolkit, _ = sandbox_runner_module._resolve_entrypoint(
            runtime_paths=runtime_paths,
            config=config,
            tool_name=tool_name,
            function_name="run",
            tools=builtin_tool_registry(),
        )

        assert toolkit.token == stored_value
    finally:
        _reset_credentials_manager_cache()


@pytest.mark.usefixtures("restored_builtin_tools")
def test_get_tool_by_name_loads_persisted_tool_credentials_without_explicit_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Config-backed tool rebuilds should use the runtime credential store by default."""

    class DummyTool(Toolkit):
        def __init__(self, token: str | None = None) -> None:
            self.token = token
            super().__init__(name="dummy", tools=[self.run])

        def run(self) -> None:
            return None

    tool_name = "dummy_runtime_cred_tool"
    stored_value = "value123"
    storage_root = tmp_path / "runtime-storage"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    registration_module.register_builtin_tool_metadata(
        ToolMetadata(
            name=tool_name,
            file_access=ToolFileAccess.NONE,
            display_name="Dummy",
            description="Dummy",
            category=ToolCategory.DEVELOPMENT,
            status=ToolStatus.REQUIRES_CONFIG,
            setup_type=SetupType.API_KEY,
            config_fields=[ConfigField(name="token", label="Token", type="password", required=False)],
            factory=lambda: DummyTool,
        ),
    )

    try:
        CredentialsManager(base_path=storage_root / "credentials").save_credentials(
            tool_name,
            {"token": stored_value},
        )
        _reset_credentials_manager_cache()

        toolkit = get_tool_by_name(
            tool_name,
            resolve_runtime_paths(config_path=Path("config.yaml")),
            worker_target=None,
            tools=builtin_tool_registry(),
        )

        assert toolkit.token == stored_value
    finally:
        _reset_credentials_manager_cache()


def test_resolve_worker_base_dir_does_not_create_directories_during_validation(tmp_path: Path) -> None:
    """Worker base-dir validation should not leave empty directories behind."""
    storage_root = tmp_path / "mindroom_data"
    worker_root = tmp_path / "workers" / "worker-state"
    requested_base_dir = "agents/general/workspace"

    resolved = sandbox_worker_prep_module._resolve_worker_base_dir(
        SimpleNamespace(root=worker_root, workspace=worker_root / "workspace"),
        storage_root,
        "v1:default:shared:general",
        requested_base_dir,
        (storage_root.resolve() / requested_base_dir,),
    )

    assert resolved == (storage_root / requested_base_dir).resolve()
    assert not resolved.exists()


@pytest.mark.parametrize(
    "requested",
    [
        "agents/general",
        "agents/general/sessions",
        "agents/helper/workspace",
        "private_instances",
        "private_instances/{scope}",
        "private_instances/{scope}/writer",
        "private_instances/{scope}/writer/sessions",
        "private_instances/{scope}/other/other_data",
    ],
)
def test_resolve_worker_base_dir_rejects_paths_outside_visible_workspaces(tmp_path: Path, requested: str) -> None:
    """A worker only works inside its workspaces; the state roots and scopes above them stay out of reach."""
    worker_key = "v1:default:user:~@alice:localhost"
    storage_root = tmp_path.resolve()
    config = Config(
        agents={
            "general": AgentConfig(display_name="General", worker_scope="user"),
            "writer": AgentConfig(display_name="Writer", private=AgentPrivateConfig(per="user", root="writer_data")),
        },
    )
    workspace_roots = visible_workspace_roots(
        storage_root,
        worker_key,
        config.get_agent_policies(),
        private_agent_names=frozenset(),
    )
    paths = local_workers_module.local_worker_state_paths_for_root(storage_root / "workers" / "current")
    scope = private_instance_scope_root_path(storage_root, worker_key).name

    assert sandbox_worker_prep_module._resolve_worker_base_dir(
        paths,
        storage_root,
        worker_key,
        f"private_instances/{scope}/writer/writer_data/project",
        workspace_roots,
    ) == (storage_root / f"private_instances/{scope}/writer/writer_data/project")
    assert (
        sandbox_worker_prep_module._resolve_worker_base_dir(
            paths,
            storage_root,
            worker_key,
            "agents/general/workspace",
            workspace_roots,
        )
        == storage_root / "agents/general/workspace"
    )
    with pytest.raises(ValueError, match="visible workspace"):
        sandbox_worker_prep_module._resolve_worker_base_dir(
            paths,
            storage_root,
            worker_key,
            requested.format(scope=scope),
            workspace_roots,
        )


def test_resolve_worker_base_dir_keeps_worker_root_paths_independent_of_alias_metadata(tmp_path: Path) -> None:
    """Paths already allowed by worker-root containment do not consult optional alias metadata."""
    worker_key = "v1:default:user_agent:~@alice:example.org:writer"
    canonical = private_instance_scope_root_path(tmp_path, worker_key)
    canonical.mkdir(parents=True)
    (canonical / ".mindroom-private-instance.json").write_text("invalid owner")
    requested = tmp_path / "private_instances" / "scratch"
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path)

    assert (
        sandbox_worker_prep_module._resolve_worker_base_dir(
            paths,
            tmp_path,
            worker_key,
            str(requested),
            (),
        )
        == requested
    )


@pytest.mark.parametrize("layout", ["symlink", "duplicate_mount"])
def test_resolve_worker_base_dir_never_translates_the_historical_scope_spelling(tmp_path: Path, layout: str) -> None:
    """The primary sends the canonical workspace, so the worker never reads identity records to translate aliases.

    On the primary host the verified alias is a link that resolves to the canonical workspace; inside a worker it is a
    second mount of the same directory, whose spelling is not a visible workspace.
    """
    worker_key = "v1:default:user_agent:~@alice:example.org:writer"
    ensure_private_instance_identity(tmp_path, worker_key=worker_key, requester_id="@alice:example.org")
    canonical = private_instance_scope_root_path(tmp_path, worker_key)
    legacy = private_instance_scope_root_path(tmp_path, "v1:default:user_agent:@alice:example.org:writer")
    (canonical / "writer" / "workspace").mkdir(parents=True)
    if layout == "symlink":
        legacy.symlink_to(canonical.name, target_is_directory=True)
    else:
        (legacy / "writer" / "workspace").mkdir(parents=True)
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "current")
    workspace_roots = (canonical / "writer" / "workspace",)

    def resolve(requested: Path) -> Path:
        return sandbox_worker_prep_module._resolve_worker_base_dir(
            paths,
            tmp_path,
            worker_key,
            str(requested),
            workspace_roots,
        )

    assert resolve(canonical / "writer/workspace/project") == canonical / "writer/workspace/project"
    if layout == "symlink":
        assert resolve(legacy / "writer/workspace/project") == canonical / "writer/workspace/project"
    else:
        with pytest.raises(ValueError, match="visible workspace"):
            resolve(legacy / "writer/workspace/project")


@pytest.mark.parametrize(
    "invalid",
    ["missing_owner", "missing_alias", "different_directory", "foreign_alias", "traversal", "symlink_escape"],
)
def test_resolve_worker_base_dir_rejects_unverified_historical_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    """Historical spelling grants neither foreign scope access nor an escape from canonical state."""
    worker_key = "v1:default:user_agent:~@alice:example.org:writer"
    ensure_private_instance_identity(tmp_path, worker_key=worker_key, requester_id="@alice:example.org")
    canonical = private_instance_scope_root_path(tmp_path, worker_key)
    canonical.mkdir(parents=True)
    legacy = private_instance_scope_root_path(tmp_path, "v1:default:user_agent:@alice:example.org:writer")
    outside = tmp_path / "outside"
    outside.mkdir()
    requested = legacy / "writer/workspace"
    if invalid in {"different_directory", "missing_owner", "symlink_escape"}:
        legacy.mkdir()
    elif invalid == "foreign_alias":
        legacy.symlink_to(outside, target_is_directory=True)
    elif invalid != "missing_alias":
        legacy.symlink_to(canonical.name, target_is_directory=True)
    if invalid == "missing_owner":
        (tmp_path / "tracking" / canonical.relative_to(tmp_path) / ".mindroom-private-instance.json").unlink()
    elif invalid == "traversal":
        requested = legacy / ".." / "foreign" / "writer/workspace"
    elif invalid == "symlink_escape":
        (canonical / "writer").symlink_to(outside, target_is_directory=True)
    if invalid in {"missing_owner", "symlink_escape"}:
        original_samefile = Path.samefile
        monkeypatch.setattr(
            Path,
            "samefile",
            lambda path, other: (path == legacy and other == canonical) or original_samefile(path, other),
        )
    paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "current")

    with pytest.raises(ValueError, match="visible workspace"):
        sandbox_worker_prep_module._resolve_worker_base_dir(
            paths,
            tmp_path,
            worker_key,
            str(requested),
            (canonical / "writer" / "workspace",),
        )


def test_sandbox_runner_healthz(runner_client: TestClient) -> None:
    """Sandbox runner should advertise its compatibility contract without auth."""
    response = runner_client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mindroom_version": __version__,
        "worker_protocol": WORKER_PROTOCOL_VERSION,
    }


def test_sandbox_runner_executes_tool_call_in_subprocess_mode(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox runner should optionally execute tool calls in a subprocess."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    _refresh_runner_app_from_env()
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert '"result": 3' in data["result"]


def test_sandbox_runner_stops_a_shell_command_past_its_timeout_in_subprocess_mode(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A worker shell call past its timeout returns its output so far, through the runner's subprocess relay."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / "storage"))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["bash", "-c", "echo started; sleep 300"]],
            "kwargs": {"kill_after": 1},
        },
    )

    assert response.status_code == 200
    assert execute_response_json(response) == {
        "ok": True,
        "result": "Stopped after 1s.\nOutput:\nstarted",
        "error": None,
        "failure_kind": None,
        "is_error": True,
        "counts_as_tool_failure": False,
        "shell_backgrounded": False,
    }


def test_sandbox_runner_rejects_missing_token(runner_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sandbox runner should require the shared token when configured."""
    _set_sandbox_token(monkeypatch)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    assert response.status_code == 401

    authed_response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    assert authed_response.status_code == 200
    authed_data = authed_response.json()
    assert authed_data["ok"] is True


def test_sandbox_runner_refuses_requests_without_token_before_reading_their_bodies(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unauthenticated body is never buffered, so it cannot exhaust runner memory."""
    _set_sandbox_token(monkeypatch)
    body_read = False

    def body() -> Iterator[bytes]:
        nonlocal body_read
        body_read = True
        yield b'{"tool_name": "calculator", "function_name": "calculate", "args": ["add", 1, 2]}'

    for path in ("/api/sandbox-runner/execute", "/computer/control"):
        response = runner_client.post(path, content=body(), headers={"content-type": "application/json"})
        assert response.status_code == 401, path
    assert not body_read
    assert runner_client.get("/healthz").status_code == 200


def test_sandbox_runner_rejects_when_token_not_configured(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox runner should fail closed when no token is configured."""
    monkeypatch.delenv("MINDROOM_SANDBOX_PROXY_TOKEN", raising=False)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


@pytest.mark.parametrize("source", ["env", "reader"])
def test_sandbox_runner_rejects_every_request_when_token_is_empty(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """An empty configured token must fail closed instead of matching a missing or empty header."""
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", "")
    if source == "reader":
        # Pin the runner-side check even if the token reader stops normalizing empty values.
        monkeypatch.setattr(placement_module, "_read_proxy_token", lambda _runtime_paths: "")
    _refresh_runner_app_from_env()
    request = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "calculator",
        "function_name": "calculate",
        "args": ["add", 1, 2],
        "kwargs": {},
    }

    for headers in [{}, {"x-mindroom-sandbox-token": ""}]:
        response = runner_client.post("/api/sandbox-runner/execute", headers=headers, json=request)
        assert response.status_code == 503, headers
        assert "not configured" in response.json()["detail"]


def test_sandbox_runner_rejects_direct_credential_overrides(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Credential overrides must come from a lease, not the execute request payload."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
            "kwargs": {},
            "credential_overrides": {"OPENAI_API_KEY": "test-key"},
        },
    )

    assert response.status_code == 422
    assert response.json()["failure_kind"] == "tool"
    assert "credential_overrides" in response.json()["error"]
    assert "test-key" not in response.text


def test_sandbox_runner_rejects_execution_env_for_non_execution_tools(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit execution env is only supported for shell/python execution tools."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
            "kwargs": {},
            "execution_env": {"TEST_EXECUTION_ENV": "visible"},
        },
    )

    assert response.status_code == 400
    assert "execution tools" in response.json()["error"]


def test_sandbox_runner_rejects_unsafe_tool_init_overrides(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool init overrides should reject non-whitelisted config fields."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "openai",
            "function_name": "list_models",
            "args": [],
            "kwargs": {},
            "tool_init_overrides": {"api_key": "test-key"},
        },
    )

    assert response.status_code == 400
    assert "api_key" in response.json()["error"]


def test_sandbox_runner_rejects_invalid_base_dir_override_type(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed base_dir overrides should be rejected before toolkit construction."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "coding",
            "function_name": "ls",
            "args": [],
            "kwargs": {"path": "."},
            "tool_init_overrides": {"base_dir": {"bad": "value"}},
        },
    )

    assert response.status_code == 400
    assert "base_dir" in response.json()["error"]


def test_sandbox_runner_rejects_disallowed_authored_base_dir_override(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authored config should not be allowed to set runtime-only base_dir fields."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "coding",
            "function_name": "ls",
            "args": [],
            "kwargs": {"path": "."},
            "tool_config_overrides": {"base_dir": "/workspace"},
        },
    )

    assert response.status_code == 400
    assert "request.tool_config_overrides.filesystem.base_dir" in response.json()["error"]


def test_sandbox_runner_rejects_password_authored_override(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Password-backed config fields should stay credential-only in runner requests."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "clickup",
            "function_name": "list_spaces",
            "args": [],
            "kwargs": {},
            "tool_config_overrides": {"api_key": "test-key"},
        },
    )

    assert response.status_code == 400
    assert "request.tool_config_overrides.clickup.api_key" in response.json()["error"]


def test_sandbox_runner_rejects_unknown_authored_override_field(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown authored override fields should be rejected with path context."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["echo", "hello"]],
            "kwargs": {},
            "tool_config_overrides": {"missing_field": True},
        },
    )

    assert response.status_code == 400
    assert "request.tool_config_overrides.shell.missing_field" in execute_response_json(response)["error"]


def test_sandbox_runner_execute_refreshes_plugin_metadata_before_override_validation(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Execute prevalidation should use the runner's current committed plugin metadata."""
    _set_sandbox_token(monkeypatch)
    plugin_root = tmp_path / "plugins" / "demo"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "demo_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ConfigField, ToolCategory, ToolFileAccess\nfrom mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class DemoPluginTool(Toolkit):\n"
        "    def __init__(self, label: str | None = None) -> None:\n"
        "        super().__init__(name='demo_plugin', tools=[])\n"
        "        self.label = label\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='demo_plugin',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Demo Plugin',\n"
        "    description='Demo plugin tool',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    config_fields=[ConfigField(name='label', label='Label', type='text', required=False)],\n"
        ")\n"
        "def demo_plugin_tools():\n"
        "    return DemoPluginTool\n",
        encoding="utf-8",
    )
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "agents: {}\n"
        "router:\n"
        "  model: default\n"
        "plugins:\n"
        "  - ./plugins/demo\n",
        encoding="utf-8",
    )
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "demo_plugin",
            "function_name": "missing",
            "args": [],
            "kwargs": {},
            "tool_config_overrides": {"label": "hello"},
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "ok": False,
        "error": "Tool 'demo_plugin' does not expose 'missing'.",
        "failure_kind": "tool",
    }


def test_sandbox_runner_execute_refreshes_plugin_metadata_before_tool_init_override_validation(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tool init override prevalidation should also use the runner's current committed plugin metadata."""
    _set_sandbox_token(monkeypatch)
    plugin_root = tmp_path / "plugins" / "demo-init"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "demo_plugin_init", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ConfigField, ToolCategory, ToolFileAccess\nfrom mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class DemoPluginInitTool(Toolkit):\n"
        "    def __init__(self, shell_path_prepend: str | None = None) -> None:\n"
        "        super().__init__(name='demo_plugin_init', tools=[])\n"
        "        self.shell_path_prepend = shell_path_prepend\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='demo_plugin_init',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Demo Plugin Init',\n"
        "    description='Demo plugin tool with init overrides',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    config_fields=[ConfigField(name='shell_path_prepend', label='PATH prepend', type='text', required=False)],\n"
        ")\n"
        "def demo_plugin_init_tools():\n"
        "    return DemoPluginInitTool\n",
        encoding="utf-8",
    )
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "agents: {}\n"
        "router:\n"
        "  model: default\n"
        "plugins:\n"
        "  - ./plugins/demo-init\n",
        encoding="utf-8",
    )
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "demo_plugin_init",
            "function_name": "missing",
            "args": [],
            "kwargs": {},
            "tool_init_overrides": {"shell_path_prepend": "/opt/demo/bin"},
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "ok": False,
        "error": "Tool 'demo_plugin_init' does not expose 'missing'.",
        "failure_kind": "tool",
    }


def test_sandbox_runner_subprocess_rejects_unsafe_tool_init_overrides(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsafe tool init overrides should be rejected before subprocess execution starts."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "openai",
            "function_name": "list_models",
            "args": [],
            "kwargs": {},
            "tool_init_overrides": {"api_key": "test-key"},
        },
    )

    assert response.status_code == 400
    assert "api_key" in response.json()["error"]


def test_sandbox_runner_subprocess_rejects_invalid_base_dir_override_type(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed base_dir overrides should be rejected before subprocess dispatch."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "coding",
            "function_name": "ls",
            "args": [],
            "kwargs": {"path": "."},
            "tool_init_overrides": {"base_dir": {"bad": "value"}},
        },
    )

    assert response.status_code == 400
    assert "base_dir" in response.json()["error"]


def test_sandbox_runner_rejects_worker_base_dir_outside_worker_root(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker requests should reject base_dir overrides that escape the worker root."""
    _set_sandbox_token(monkeypatch)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "coding",
                "function_name": "ls",
                "args": [],
                "kwargs": {"path": "."},
                "worker_key": "worker-a",
                "base_dir": str(tmp_path / "outside-worker-root"),
            },
        )

    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "worker root" in response.json()["error"]


def test_sandbox_runner_rejects_scoped_worker_base_dir_outside_visible_workspaces(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Scoped workers should reject base_dir overrides outside their visible workspaces."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / "storage"))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "coding",
                "function_name": "ls",
                "args": [],
                "kwargs": {"path": "."},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/other/workspace",
            },
        )

    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "visible workspace" in response.json()["error"]


def test_sandbox_runner_dedicated_worker_uses_shared_storage_root_env_for_agent_paths(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should resolve relative agent roots against the shared storage env."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    shared_root = tmp_path / "shared"
    worker_root = shared_root / "sandbox-workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(shared_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello"],
                "kwargs": {},
                "worker_key": worker_key,
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    saved_file = shared_root / "agents" / "general" / "workspace" / "note.txt"
    assert saved_file.read_text(encoding="utf-8") == "hello"


def test_sandbox_runner_user_scope_base_dir_reaches_only_user_scope_agent_workspaces(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A user worker addresses its user-scope agents' workspaces, never agents on other scopes."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml_io.safe_dump(
            {
                "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
                "agents": {
                    "coder": {"display_name": "Coder", "worker_scope": "user"},
                    "ops": {"display_name": "Ops", "worker_scope": "shared"},
                },
                "router": {"model": "default"},
            },
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").symlink_to(Path(sys.executable))

    def save_note(agent_name: str) -> object:
        return runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello"],
                "kwargs": {},
                "worker_key": "v1:tenant-123:user:@alice:example.org",
                "base_dir": f"agents/{agent_name}/workspace",
            },
        )

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create):
        allowed = save_note("coder")
        rejected = save_note("ops")

    assert allowed.status_code == 200
    assert allowed.json()["ok"] is True
    assert (storage_root / "agents" / "coder" / "workspace" / "note.txt").read_text(encoding="utf-8") == "hello"
    assert rejected.status_code == 200
    assert rejected.json()["failure_kind"] == "tool"
    assert "visible workspace" in rejected.json()["error"]
    assert not (storage_root / "agents" / "ops").exists()


def test_a_subagent_worker_acts_in_its_normal_workers_private_workspace(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A runner pinned to one subagent's worker reaches the private workspace its normal worker serves."""
    _set_sandbox_token(monkeypatch)
    shared_root = tmp_path / "shared"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml_io.safe_dump(
            {
                "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
                "agents": {"mind": {"display_name": "Mind", "private": {"per": "user_agent"}}},
                "router": {"model": "default"},
            },
        ),
        encoding="utf-8",
    )
    normal_key = "v1:tenant-123:user_agent:~@alice:localhost:mind"
    worker_key = subagent_worker_key(normal_key, "a" * 32)
    worker_root = shared_root / "workers" / worker_dir_name(worker_key)
    workspace = private_instance_scope_root_path(shared_root, normal_key) / "mind" / "mind_data"
    workspace.mkdir(parents=True)
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(shared_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello"],
                "kwargs": {},
                "worker_key": worker_key,
                "worker_scope": "user_agent",
                "private_agent_names": ["mind"],
                "base_dir": str(workspace.relative_to(shared_root)),
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True, response.json()
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "hello"


def test_sandbox_runner_rejects_unknown_worker_key_base_dir(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Malformed worker keys must not gain shared-storage base_dir access."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path / "storage"))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "coding",
                "function_name": "ls",
                "args": [],
                "kwargs": {"path": "."},
                "worker_key": "legacy-worker",
                "base_dir": "agents/other/workspace",
            },
        )

    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "visible workspaces" in response.json()["error"]


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_worker_request_does_not_inject_base_dir_into_unrelated_tools(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker requests should still run tools that do not declare a base_dir init field."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path))

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
            "worker_key": "worker-a",
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert '"result": 3' in response.json()["result"]


def test_sandbox_runner_worker_request_rejects_invalid_base_dir_type_for_unknown_tool(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker base_dir validation should run before unknown-tool resolution."""
    _set_sandbox_token(monkeypatch)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "does_not_exist",
                "function_name": "calculate",
                "args": [],
                "kwargs": {},
                "worker_key": "worker-a",
                "tool_init_overrides": {"base_dir": {"bad": "value"}},
            },
        )

    assert response.status_code == 400
    assert "base_dir" in response.json()["error"]


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_prepares_worker_once_before_subprocess_dispatch(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker request validation should reuse the prepared worker for parent dispatch."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    worker_key = "v1:tenant-123:shared:general"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    prepare_calls = 0
    original_prepare = sandbox_worker_prep_module._prepare_worker

    def _counting_prepare(
        worker_key: str,
        runtime_paths: object,
        *,
        runner_token: str | None = None,
    ) -> object:
        nonlocal prepare_calls
        prepare_calls += 1
        return original_prepare(worker_key, runtime_paths, runner_token=runner_token)

    async def _fake_execute_request_subprocess(call: sandbox_runner_module._ExecuteCall) -> ExecuteResponse:
        prepared_worker = call.route.worker
        assert call.route.worker_key == worker_key
        assert prepared_worker is not None
        return ExecuteResponse(ok=True, result="ok")

    monkeypatch.setattr(sandbox_worker_prep_module, "_prepare_worker", _counting_prepare)
    monkeypatch.setattr(sandbox_runner_module, "_execute_request_subprocess", _fake_execute_request_subprocess)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "write_file",
            "args": ["note.txt", "hello"],
            "kwargs": {},
            "worker_key": worker_key,
            "base_dir": "agents/general/workspace",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "result": "ok",
        "error": None,
        "failure_kind": None,
        "is_error": False,
        "counts_as_tool_failure": True,
        "shell_backgrounded": False,
    }
    assert prepare_calls == 1


def test_sandbox_runner_lease_is_one_time_use(runner_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Credential leases should be consumed after one execution by default."""
    _set_sandbox_token(monkeypatch)

    lease_response = runner_client.post(
        "/api/sandbox-runner/leases",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "credential_overrides": {"OPENAI_API_KEY": "test-key"},
            "ttl_seconds": 60,
            "max_uses": 1,
        },
    )
    assert lease_response.status_code == 200
    lease_data = lease_response.json()
    lease_id = lease_data["lease_id"]

    first_execute = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
            "kwargs": {},
            "lease_id": lease_id,
        },
    )
    assert first_execute.status_code == 200
    assert first_execute.json()["ok"] is True

    second_execute = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
            "kwargs": {},
            "lease_id": lease_id,
        },
    )
    assert second_execute.status_code == 400
    assert "invalid or expired" in second_execute.json()["error"]


def test_sandbox_runner_subprocess_consumes_lease(runner_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lease-based credential overrides should work in subprocess mode."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    _refresh_runner_app_from_env()

    lease_response = runner_client.post(
        "/api/sandbox-runner/leases",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "credential_overrides": {"OPENAI_API_KEY": "test-key"},
            "ttl_seconds": 60,
            "max_uses": 1,
        },
    )
    assert lease_response.status_code == 200
    lease_id = lease_response.json()["lease_id"]

    execute_response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
            "kwargs": {},
            "lease_id": lease_id,
        },
    )
    assert execute_response.status_code == 200
    assert execute_response.json()["ok"] is True


def test_sandbox_runner_unknown_tool_is_a_tool_failure(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown tool fails the call as the tool's failure, not as an unhandled server error."""
    _set_sandbox_token(monkeypatch)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "does_not_exist",
            "function_name": "calculate",
            "args": ["add", 1, 2],
            "kwargs": {},
        },
    )
    # The tool resolves in the call's own process, after the response started, so its result reports it.
    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "Unknown tool" in response.json()["error"]


def test_sandbox_runner_forwards_worker_context_to_tool_rebuild(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sandbox runner should rebuild tools with worker scope and routing agent context."""
    _write_general_agent_config(Path(os.environ["MINDROOM_CONFIG_PATH"]))
    _set_sandbox_token(monkeypatch)
    captured_kwargs: dict[str, object] = {}

    def ping() -> dict[str, bool]:
        return {"ok": True}

    toolkit = Toolkit(name="homeassistant", tools=[ping])

    def fake_get_tool_by_name(tool_name: str, **kwargs: object) -> Toolkit:
        assert tool_name == "homeassistant"
        captured_kwargs.update(kwargs)
        return toolkit

    monkeypatch.setattr("mindroom.api.sandbox_runner.get_tool_by_name", fake_get_tool_by_name)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "homeassistant",
            "function_name": "ping",
            "worker_scope": "shared",
            "routing_agent_name": "general",
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    worker_target = captured_kwargs["worker_target"]
    assert worker_target.worker_scope == "shared"
    assert worker_target.routing_agent_name == "general"


@pytest.mark.usefixtures("restored_builtin_tools")
def test_sandbox_runner_auto_saves_large_result_for_routed_agent_workspace(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner-side toolkit rebuilds should auto-save large outputs without an explicit output path."""
    _set_sandbox_token(monkeypatch)
    tool_name = "test_runner_auto_save_large_output"
    marker = "ISSUE200_RUNNER_AUTO_SAVE"

    class _LargeOutputToolkit(Toolkit):
        def __init__(self) -> None:
            super().__init__(name=tool_name, tools=[self.large])

        def large(self) -> str:
            return marker * 20

    registration_module.register_builtin_tool_metadata(
        ToolMetadata(
            name=tool_name,
            file_access=ToolFileAccess.NONE,
            display_name="Runner Auto Save",
            description="Test-only runner auto-save coverage.",
            category=ToolCategory.DEVELOPMENT,
            factory=lambda: _LargeOutputToolkit,
        ),
    )
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    storage_root = Path(os.environ["MINDROOM_STORAGE_PATH"])
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-6-astra\n"
        "defaults:\n"
        "  tool_output_auto_save_threshold_bytes: 100\n"
        "agents:\n"
        "  general:\n"
        "    display_name: General\n"
        "    memory_backend: file\n"
        "router:\n"
        "  model: default\n",
        encoding="utf-8",
    )
    _refresh_runner_app_from_env()

    try:
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": tool_name,
                "function_name": "large",
                "routing_agent_name": "general",
            },
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["ok"] is True
        receipt = payload["result"]["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        assert receipt["auto_saved"] is True
        assert receipt["threshold_bytes"] == 100
        assert receipt["format"] == "text"
        assert receipt["bytes"] == len((marker * 20).encode("utf-8"))
        assert marker in receipt["preview"]
        workspace = agent_workspace_root_path(storage_root, "general")
        saved_path = workspace / receipt["path"]
        saved_path.resolve().relative_to(workspace.resolve())
        assert saved_path.read_text(encoding="utf-8") == marker * 20
    finally:
        _refresh_runner_app_from_env()


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_worker_file_state_persists_and_is_isolated(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker-routed file tools should persist state by worker key and isolate different workers."""
    _set_sandbox_token(monkeypatch)
    worker_root = tmp_path / "workers"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(tmp_path))
    _refresh_runner_app_from_env()

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").symlink_to(Path(sys.executable))

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create):
        save_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from worker A"],
                "kwargs": {},
                "worker_key": "worker-a",
            },
        )
        assert save_response.status_code == 200
        assert save_response.json()["ok"] is True

        read_same_worker = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "read_file",
                "args": ["note.txt"],
                "kwargs": {},
                "worker_key": "worker-a",
            },
        )
        assert read_same_worker.status_code == 200
        assert read_same_worker.json()["ok"] is True
        assert "hello from worker A" in read_same_worker.json()["result"]

        read_other_worker = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "read_file",
                "args": ["note.txt"],
                "kwargs": {},
                "worker_key": "worker-b",
            },
        )
        assert read_other_worker.status_code == 200
        assert read_other_worker.json()["ok"] is True
        assert "hello from worker A" not in read_other_worker.json()["result"]
        assert read_other_worker.json()["result"] == "Error: File not found: note.txt"

    worker_file = worker_root / worker_dir_name("worker-a") / "workspace" / "note.txt"
    assert worker_file.read_text(encoding="utf-8") == "hello from worker A"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_worker_request_preserves_forwarded_base_dir(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker requests should honor a forwarded canonical base_dir inside shared agent storage."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    worker_key = "v1:tenant-123:shared:general"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from canonical workspace"],
                "kwargs": {},
                "worker_key": worker_key,
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True

    canonical_file = agent_workspace_root_path(storage_root, "general") / "note.txt"
    worker_root = storage_root / "workers"
    assert canonical_file.read_text(encoding="utf-8") == "hello from canonical workspace"
    assert not (worker_root / worker_dir_name(worker_key) / "workspace" / "note.txt").exists()


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_worker_request_uses_default_storage_root_when_env_is_unset(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker requests should validate canonical agent roots against the default storage root."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\nmodels: {}\n", encoding="utf-8")
    storage_root = tmp_path / "mindroom_data"
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("MINDROOM_STORAGE_PATH", raising=False)
    monkeypatch.delenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", raising=False)
    monkeypatch.delenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", raising=False)
    _refresh_runner_app_from_env()

    canonical_base_dir = agent_workspace_root_path(storage_root, "general") / "mind_data"
    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from default storage root fallback"],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": str(canonical_base_dir),
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert (canonical_base_dir / "note.txt").read_text(encoding="utf-8") == "hello from default storage root fallback"


def test_prepare_worker_request_shared_worker_does_not_read_private_agent_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shared workers should not consult private-agent config visibility."""
    worker_key = "v1:tenant-123:shared:general"
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    worker_handle = SimpleNamespace()
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "general")

    monkeypatch.setattr(sandbox_worker_prep_module, "_prepare_worker", lambda *_args, **_kwargs: worker_handle)
    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "local_worker_state_paths_from_handle",
        lambda _handle: worker_paths,
    )

    prepared = sandbox_worker_prep_module.prepare_worker_request(
        worker_key=worker_key,
        base_dir="agents/general/workspace",
        runtime_paths=runtime_paths,
        agent_policies={},
    )

    assert prepared.handle is worker_handle


def test_prepare_worker_request_user_agent_private_visibility_comes_from_explicit_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """User-agent workers should derive private visibility from the provided names."""
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    worker_handle = SimpleNamespace()
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "mind")

    monkeypatch.setattr(sandbox_worker_prep_module, "_prepare_worker", lambda *_args, **_kwargs: worker_handle)
    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "local_worker_state_paths_from_handle",
        lambda _handle: worker_paths,
    )

    prepared = sandbox_worker_prep_module.prepare_worker_request(
        worker_key=worker_key,
        base_dir=str(
            private_instance_scope_root_path(runtime_paths.storage_root, worker_key) / "mind" / "mind_data",
        ),
        runtime_paths=runtime_paths,
        agent_policies={},
        private_agent_names=frozenset({"mind"}),
    )

    assert prepared.handle is worker_handle


@pytest.mark.parametrize("target", [("other_agent",), ("mind",), ("mind", "sessions"), ()])
def test_prepare_worker_request_rejects_sibling_private_agent_root_for_user_agent_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target: tuple[str, ...],
) -> None:
    """User-agent workers accept only their private workspace, not sibling agents or the state above it."""
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    worker_handle = SimpleNamespace()
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "mind")

    monkeypatch.setattr(sandbox_worker_prep_module, "_prepare_worker", lambda *_args, **_kwargs: worker_handle)
    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "local_worker_state_paths_from_handle",
        lambda _handle: worker_paths,
    )

    with pytest.raises(
        sandbox_worker_prep_module.WorkerRequestPreparationError,
        match="base_dir must stay inside a visible workspace or the worker root",
    ):
        sandbox_worker_prep_module.prepare_worker_request(
            worker_key=worker_key,
            base_dir=str(
                private_instance_scope_root_path(runtime_paths.storage_root, worker_key).joinpath(*target),
            ),
            runtime_paths=runtime_paths,
            agent_policies={},
            private_agent_names=frozenset({"mind"}),
        )


def test_prepare_worker_request_requires_explicit_private_visibility_for_user_agent_workers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """User-agent workers should fail closed without explicit private visibility."""
    worker_key = "v1:tenant-123:user_agent:mind:@alice:example.org"
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    worker_handle = SimpleNamespace()
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "workers" / "mind")

    def _prepare_worker(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return worker_handle

    def _local_worker_state_paths_from_handle(_handle: object) -> local_workers_module.LocalWorkerStatePaths:
        return worker_paths

    monkeypatch.setattr(sandbox_worker_prep_module, "_prepare_worker", _prepare_worker)
    monkeypatch.setattr(
        sandbox_worker_prep_module,
        "local_worker_state_paths_from_handle",
        _local_worker_state_paths_from_handle,
    )
    with pytest.raises(
        sandbox_worker_prep_module.WorkerRequestPreparationError,
        match="user_agent workers require explicit private-agent visibility",
    ):
        sandbox_worker_prep_module.prepare_worker_request(
            worker_key=worker_key,
            base_dir="private_instances/example/mind",
            runtime_paths=runtime_paths,
            agent_policies={},
        )


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_dedicated_worker_mode_resolves_relative_agent_base_dir_from_shared_storage(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should still resolve relative agent paths from shared storage roots."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    shared_root = tmp_path / "shared-storage"
    worker_root = shared_root / "workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    _refresh_runner_app_from_env()

    expected_base_dir = agent_workspace_root_path(shared_root, "general")

    async def _fake_execute_request_subprocess(call: sandbox_runner_module._ExecuteCall) -> ExecuteResponse:
        request, prepared_worker = call.request, call.route.worker
        assert call.route.worker_key == worker_key
        assert prepared_worker is not None
        assert prepared_worker.paths.root == worker_root
        assert call.route.workspace == expected_base_dir
        note_path = expected_base_dir / str(request.args[0])
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text(str(request.args[1]), encoding="utf-8")
        return ExecuteResponse(ok=True, result="saved")

    monkeypatch.setattr(sandbox_runner_module, "_execute_request_subprocess", _fake_execute_request_subprocess)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from dedicated worker canonical workspace"],
                "kwargs": {},
                "worker_key": worker_key,
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True

    canonical_file = expected_base_dir / "note.txt"
    assert canonical_file.read_text(encoding="utf-8") == "hello from dedicated worker canonical workspace"
    assert not (worker_root / "workspace" / "note.txt").exists()


def test_dedicated_worker_mode_allows_private_template_dir_missing_from_worker_filesystem(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should not fail startup on control-plane-only private templates."""
    _set_sandbox_token(monkeypatch)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        (
            "models:\n"
            "  default:\n"
            "    provider: openai\n"
            "    id: gpt-6-astra\n"
            "agents:\n"
            "  mind:\n"
            "    display_name: Mind\n"
            "    private:\n"
            "      per: user_agent\n"
            "      template_dir: ./missing-template\n"
            "router:\n"
            "  model: default\n"
        ),
        encoding="utf-8",
    )
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )
    assert worker_key is not None
    shared_root = tmp_path / "shared-storage"
    worker_root = shared_root / "workers" / worker_dir_name(worker_key)
    private_base_dir = private_instance_scope_root_path(shared_root, worker_key) / "mind" / "mind_data"
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_MODE", "true")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(shared_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    _refresh_runner_app_from_env()

    async def _fake_execute_request_subprocess(call: sandbox_runner_module._ExecuteCall) -> ExecuteResponse:
        request, prepared_worker = call.request, call.route.worker
        assert call.route.worker_key == worker_key
        assert request.private_agent_names == ["mind"]
        assert prepared_worker is not None
        assert prepared_worker.paths.root == worker_root
        assert call.route.workspace == private_base_dir
        note_path = private_base_dir / str(request.args[0])
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text(str(request.args[1]), encoding="utf-8")
        return ExecuteResponse(ok=True, result="saved")

    monkeypatch.setattr(sandbox_runner_module, "_execute_request_subprocess", _fake_execute_request_subprocess)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from private worker"],
                "kwargs": {},
                "worker_key": worker_key,
                "routing_agent_name": "mind",
                "private_agent_names": ["mind"],
                "base_dir": str(private_base_dir),
            },
        )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert (private_base_dir / "note.txt").read_text(encoding="utf-8") == "hello from private worker"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("route", ["execute", "save-attachment"])
def test_dedicated_worker_reports_an_agent_workspace_its_pod_does_not_mount(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    route: str,
) -> None:
    """A workspace missing from the pod is a request error the primary does not count against the worker."""
    _set_sandbox_token(monkeypatch)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="alpha",
        requester_id="@alice:localhost",
        room_id="!room:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
        tenant_id="tenant-123",
    )
    worker_key = resolve_worker_key("user_agent", identity, agent_name="alpha")
    assert worker_key is not None
    shared_root = tmp_path / "shared-storage"
    worker_root = shared_root / "workers" / worker_dir_name(worker_key)
    # Only the pod's read-only root filesystem lies where the unmounted workspace belongs.
    unmounted_parent = shared_root / "private_instances" / worker_dir_name(worker_key) / "alpha"
    unmounted_parent.mkdir(parents=True)
    unmounted_parent.chmod(0o555)
    (tmp_path / "config.yaml").write_text(
        "agents:\n  alpha:\n    display_name: Alpha\n    private:\n      per: user_agent\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(shared_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_MODE", "true")
    _refresh_runner_app_from_env()

    request = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "worker_key": worker_key,
        "routing_agent_name": "alpha",
        "execution_identity": asdict(identity),
        "private_agent_names": ["alpha"],
    }
    if route == "execute":
        request |= {"tool_name": "shell", "function_name": "run_shell_command", "args": [["true"]], "kwargs": {}}
        request["worker_scope"] = "user_agent"
    else:
        request |= {
            "attachment_id": "att_sample",
            "mindroom_output_path": "incoming/sample.txt",
            "sha256": hashlib.sha256(b"payload").hexdigest(),
            "size_bytes": 7,
            "bytes_b64": base64.b64encode(b"payload").decode("ascii"),
        }
    try:
        response = runner_client.post(f"/api/sandbox-runner/{route}", headers=SANDBOX_HEADERS, json=request)
    finally:
        unmounted_parent.chmod(0o755)

    assert response.status_code == 200
    result = execute_response_json(response)
    assert result["ok"] is False
    assert result["failure_kind"] == "tool"
    assert "not mounted" in result["error"]


@pytest.mark.parametrize("thread", [False, True], ids=["normal", "thread"])
def test_dedicated_user_agent_worker_shell_uses_private_base_dir(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    thread: bool,
) -> None:
    """Dedicated user-agent workers should preserve private requester base_dir for shell tools."""
    _set_sandbox_token(monkeypatch)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="alpha",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
        tenant_id="tenant-123",
    )
    normal_key = resolve_worker_key("user_agent", identity, agent_name="alpha")
    assert normal_key is not None
    worker_key = thread_worker_key(normal_key, "!room:example.org", "$thread") if thread else normal_key

    shared_root = tmp_path / "shared-storage"
    worker_root = shared_root / "workers" / worker_dir_name(worker_key)
    private_workspace = shared_root / "private_instances" / worker_dir_name(normal_key) / "alpha" / "alpha_data"
    private_workspace.mkdir(parents=True, exist_ok=True)
    (private_workspace / "OWNER.txt").write_text("alice\n", encoding="utf-8")

    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(shared_root))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [
                [
                    "python",
                    "-c",
                    (
                        "from pathlib import Path; import json; "
                        "print(json.dumps({'cwd': str(Path.cwd()), "
                        "'owner': Path('OWNER.txt').read_text(encoding='utf-8').strip()}))"
                    ),
                ],
            ],
            "kwargs": {},
            "worker_key": worker_key,
            "worker_scope": "user_agent",
            "routing_agent_name": "alpha",
            "execution_identity": asdict(identity),
            "private_agent_names": ["alpha"],
            "base_dir": private_workspace.relative_to(shared_root).as_posix(),
        },
    )

    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True
    assert json.loads(_shell_command_output(data["result"])) == {
        "cwd": str(private_workspace),
        "owner": "alice",
    }


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_dedicated_worker_mode_resolves_relative_agent_base_dir_from_nested_worker_prefix(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated workers should recover the shared root even with nested worker prefixes."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    shared_root = tmp_path / "shared-storage"
    worker_root = shared_root / "nested" / "workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.delenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", raising=False)
    monkeypatch.setenv("MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX", "nested/workers")
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "write_file",
            "args": ["note.txt", "hello from nested worker prefix"],
            "kwargs": {},
            "worker_key": worker_key,
            "base_dir": "agents/general/workspace",
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True

    canonical_file = agent_workspace_root_path(shared_root, "general") / "note.txt"
    assert canonical_file.read_text(encoding="utf-8") == "hello from nested worker prefix"
    assert not (worker_root / "workspace" / "note.txt").exists()


def test_dedicated_worker_shell_receives_the_minimal_cli_environment(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A minimal response's CLI address and grant reach the command in the agent's own dedicated worker."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    worker_root = tmp_path / "workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(tmp_path))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["bash", "-c", 'printf "%s|%s" "$MINDROOM_AGENT_CLI_URL" "$MINDROOM_AGENT_CLI_TOKEN"']],
            "kwargs": {},
            "worker_key": worker_key,
            "execution_env": {
                "PATH": os.environ["PATH"],
                "MINDROOM_AGENT_CLI_URL": "http://host.docker.internal:8765",
                "MINDROOM_AGENT_CLI_TOKEN": "response-grant",
            },
            "base_dir": "agents/general/workspace",
        },
    )

    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert data["result"].endswith("http://host.docker.internal:8765|response-grant")


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_worker_shell_uses_workspace_home_and_worker_venv(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker-routed shell execution should use workspace HOME and worker venv."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["bash", "-c", 'printf \'%s|%s|%s\' "$HOME" "$VIRTUAL_ENV" "$PWD"']],
            "kwargs": {},
            "worker_key": "worker-a",
        },
    )
    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True

    worker_root = storage_root / "workers" / worker_dir_name("worker-a")
    workspace = worker_root / "workspace"
    expected_result = f"{workspace}|{worker_root / 'venv'}|{workspace}"
    assert _shell_command_output(data["result"]) == expected_result


@pytest.mark.parametrize("worker_cpus", ["500m", "4"])
def test_local_worker_shell_does_not_inherit_host_omp_num_threads(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_cpus: str,
) -> None:
    """Local/Docker runners without MINDROOM_KUBERNETES_POD_CPU_LIMIT derive nothing even with MINDROOM_WORKER_CPUS set."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    monkeypatch.delenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", raising=False)
    monkeypatch.setenv("MINDROOM_WORKER_CPUS", worker_cpus)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", 'printf "<%s|%s>" "${OMP_NUM_THREADS:-}" "${PYTHON_CPU_COUNT:-}"']],
                "kwargs": {},
                "worker_key": "worker-a",
                "execution_env": {"PATH": os.environ["PATH"]},
            },
        )
    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert _shell_command_output(data["result"]) == "<|>"


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_sandbox_runner_worker_shell_receives_resource_limit_env_and_allows_hook_override(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Dedicated Kubernetes workers derive all 5 vars from MINDROOM_KUBERNETES_POD_CPU_LIMIT; extraEnv and hook win."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    worker_root = tmp_path / "workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", "4")
    monkeypatch.setenv("MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES", "8589934592")
    for name in (
        "MINDROOM_WORKER_CPUS",
        "MINDROOM_WORKER_MEMORY_BYTES",
        "OMP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)
    _refresh_runner_app_from_env()
    assert sandbox_exec_module.runner_uses_dedicated_worker(
        sandbox_runner_module.app_runtime_paths(runner_client.app),
    )

    command = [
        "bash",
        "-c",
        'printf "%s|%s|%s|%s|%s" "$MINDROOM_WORKER_CPUS" "$MINDROOM_WORKER_MEMORY_BYTES" '
        '"$OMP_NUM_THREADS" "$PYTHON_CPU_COUNT" "$PYTEST_XDIST_AUTO_NUM_WORKERS"',
    ]
    payload = {
        "protocol": WORKER_PROTOCOL_VERSION,
        "tool_name": "shell",
        "function_name": "run_shell_command",
        "args": [command],
        "kwargs": {},
        "worker_key": worker_key,
        "base_dir": "agents/general/workspace",
        "execution_env": {"PATH": os.environ["PATH"]},
    }

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=payload)
        assert response.status_code == 200
        data = execute_response_json(response)
        assert data["ok"] is True, data
        assert _shell_command_output(data["result"]) == "4|8589934592|4|4|4"

        monkeypatch.setenv("OMP_NUM_THREADS", "2")
        op_response = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=payload)
        assert op_response.status_code == 200
        op_data = execute_response_json(op_response)
        assert op_data["ok"] is True, op_data
        assert _shell_command_output(op_data["result"]) == "4|8589934592|2|4|4"

        workspace = agent_workspace_root_path(tmp_path, "general")
        _write_workspace_env_hook(workspace, "export OMP_NUM_THREADS=1\n")

        override_response = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=payload)
        assert override_response.status_code == 200
        override_data = execute_response_json(override_response)
        assert override_data["ok"] is True, override_data
        assert _shell_command_output(override_data["result"]) == "4|8589934592|1|4|4"


def test_primary_pod_limit_markers_do_not_leak_into_request_execution_env(tmp_path: Path) -> None:
    """Primary-side MINDROOM_KUBERNETES_POD_* markers never leak into shell or python request execution env."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_KUBERNETES_POD_CPU_LIMIT": "8",
            "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES": "17179869184",
        },
    )
    for tool_name in ("shell", "python"):
        env = constants_module.build_execution_tool_env(
            tool_name,
            runtime_paths,
            extra_env_passthrough="*",
            shell_process_env=runtime_paths.process_env,
        )
        assert "MINDROOM_KUBERNETES_POD_CPU_LIMIT" not in env
        assert "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES" not in env


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_per_call_shell_environment_omp_num_threads_wins_over_worker_and_hook(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """An explicit per-call shell set_names entry for OMP_NUM_THREADS wins over derived, operator, and hook values."""
    _set_sandbox_token(monkeypatch)
    worker_key = "v1:tenant-123:shared:general"
    worker_root = tmp_path / "workers" / worker_dir_name(worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", worker_key)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(worker_root))
    monkeypatch.setenv("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", "4")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    workspace = agent_workspace_root_path(tmp_path, "general")
    _write_workspace_env_hook(workspace, "export OMP_NUM_THREADS=1\n")
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", 'printf "%s|%s" "$MINDROOM_WORKER_CPUS" "$OMP_NUM_THREADS"']],
                "kwargs": {},
                "worker_key": worker_key,
                "base_dir": "agents/general/workspace",
                "execution_env": {
                    "PATH": os.environ["PATH"],
                    "OMP_NUM_THREADS": "16",
                },
                "environment": {
                    "set_names": ["OMP_NUM_THREADS"],
                    "unset_names": [],
                    "path_prepend": [],
                },
            },
        )
    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert _shell_command_output(data["result"]) == "4|16"


def test_local_runner_drops_per_call_kubernetes_pod_limit_marker_assignment(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A per-call request carrying MINDROOM_KUBERNETES_POD_CPU_LIMIT is ignored and does not activate hints."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    monkeypatch.delenv("MINDROOM_KUBERNETES_POD_CPU_LIMIT", raising=False)
    monkeypatch.delenv("MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES", raising=False)
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [
                    [
                        "bash",
                        "-c",
                        'printf "%s|%s|%s" "${MINDROOM_KUBERNETES_POD_CPU_LIMIT-unset}" '
                        '"${MINDROOM_WORKER_CPUS-unset}" "${OMP_NUM_THREADS-unset}"',
                    ],
                ],
                "kwargs": {},
                "worker_key": "worker-a",
                "execution_env": {
                    "PATH": os.environ["PATH"],
                    "MINDROOM_KUBERNETES_POD_CPU_LIMIT": "4",
                },
                "environment": {
                    "set_names": ["MINDROOM_KUBERNETES_POD_CPU_LIMIT"],
                    "unset_names": ["MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES"],
                    "path_prepend": [],
                },
            },
        )
    assert response.status_code == 200
    data = execute_response_json(response)
    assert data["ok"] is True, data
    assert _shell_command_output(data["result"]) == "unset|unset|unset"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_lists_known_workers(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sandbox runner should expose worker metadata for debugging and observability."""
    _set_sandbox_token(monkeypatch)

    execute_response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "write_file",
            "args": ["note.txt", "hello from worker A"],
            "kwargs": {},
            "worker_key": "worker-a",
        },
    )
    assert execute_response.status_code == 200
    assert execute_response.json()["ok"] is True

    workers_response = runner_client.get("/api/sandbox-runner/workers", headers=SANDBOX_HEADERS)
    assert workers_response.status_code == 200

    worker = next(worker for worker in workers_response.json()["workers"] if worker["worker_key"] == "worker-a")
    assert worker["status"] == "ready"
    assert worker["backend_name"] == "local_sandbox_runner"
    assert worker["startup_count"] == 1
    worker_root = tmp_path / ".mindroom" / "workers"
    assert worker["debug_metadata"]["state_root"] == str((worker_root / worker_dir_name("worker-a")).resolve())


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_sandbox_runner_cleanup_marks_idle_workers_without_deleting_state(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Idle cleanup should evict the live worker handle but keep its persisted state."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_WORKER_IDLE_TIMEOUT_SECONDS", "60")
    _refresh_runner_app_from_env()

    save_response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "write_file",
            "args": ["note.txt", "hello from worker A"],
            "kwargs": {},
            "worker_key": "worker-a",
        },
    )
    assert save_response.status_code == 200
    assert save_response.json()["ok"] is True

    worker_root = tmp_path / ".mindroom" / "workers"
    metadata_path = worker_root / worker_dir_name("worker-a") / "metadata" / "worker.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["last_used_at"] = 0.0
    metadata["status"] = "ready"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    cleanup_response = runner_client.post("/api/sandbox-runner/workers/cleanup", headers=SANDBOX_HEADERS)
    workers_response = runner_client.get("/api/sandbox-runner/workers", headers=SANDBOX_HEADERS)

    assert cleanup_response.status_code == 200
    cleaned_worker = cleanup_response.json()["cleaned_workers"][0]
    assert cleaned_worker["worker_key"] == "worker-a"
    assert cleaned_worker["status"] == "idle"

    listed_worker = next(worker for worker in workers_response.json()["workers"] if worker["worker_key"] == "worker-a")
    assert listed_worker["status"] == "idle"

    worker_file = worker_root / worker_dir_name("worker-a") / "workspace" / "note.txt"
    assert worker_file.read_text(encoding="utf-8") == "hello from worker A"


def test_dedicated_worker_mode_uses_mounted_root(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated worker mode should execute against the mounted worker root directly."""
    _set_sandbox_token(monkeypatch)
    worker_root = tmp_path / "dedicated-worker"
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    _refresh_runner_app_from_env()

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").write_text("", encoding="utf-8")

    def fake_run(
        cmd: list[str],
        **run_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        assert isinstance(run_kwargs["timeout"], float)
        request_input = str(run_kwargs["input"])
        env = run_kwargs["env"]
        cwd = run_kwargs["cwd"]
        assert env is not None
        assert isinstance(env, dict)
        assert cmd[0] == str(worker_root / "venv" / "bin" / "python")
        assert isinstance(cwd, str)
        assert cwd == str(worker_root / "workspace")
        assert "MINDROOM_STORAGE_PATH" not in env
        request_envelope = json.loads(request_input)
        request_payload = request_envelope["request"]
        runtime_payload = request_envelope["runtime_paths"]
        assert runtime_payload["process_env"]["MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"] == "worker-a"
        assert runtime_payload["process_env"]["MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT"] == str(worker_root)
        note_path = worker_root / "workspace" / request_payload["args"][0]
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text(request_payload["args"][1], encoding="utf-8")
        response = ExecuteResponse(ok=True, result="saved")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    with (
        patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create),
        patch("mindroom.api.sandbox_runner._run_request_subprocess", new=fake_run),
    ):
        save_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from dedicated worker"],
                "kwargs": {},
                "worker_key": "worker-a",
            },
        )
    assert save_response.status_code == 200
    assert save_response.json()["ok"] is True

    worker_file = worker_root / "workspace" / "note.txt"
    assert worker_file.read_text(encoding="utf-8") == "hello from dedicated worker"


def test_dedicated_worker_mode_defaults_missing_worker_key_to_pinned_worker(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated worker mode should infer the pinned worker key when callers omit it."""
    _set_sandbox_token(monkeypatch)
    worker_root = tmp_path / "dedicated-worker"
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(worker_root))
    _refresh_runner_app_from_env()

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").write_text("", encoding="utf-8")

    def fake_run(
        cmd: list[str],
        **run_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        request_envelope = json.loads(str(run_kwargs["input"]))
        request_payload = request_envelope["request"]
        # The call runs in the pinned worker's own venv and workspace.
        assert cmd[0] == str(worker_root / "venv" / "bin" / "python")
        assert run_kwargs["cwd"] == str(worker_root / "workspace")
        assert request_envelope["runtime_paths"]["process_env"]["MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"] == "worker-a"

        note_path = worker_root / "workspace" / request_payload["args"][0]
        note_path.parent.mkdir(parents=True, exist_ok=True)
        note_path.write_text(request_payload["args"][1], encoding="utf-8")

        response = ExecuteResponse(ok=True, result="saved")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module._RESPONSE_MARKER + response.model_dump_json(),
        )

    with (
        patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create),
        patch("mindroom.api.sandbox_runner._run_request_subprocess", new=fake_run),
    ):
        save_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "hello from inferred worker"],
                "kwargs": {},
            },
        )

    assert save_response.status_code == 200
    assert save_response.json()["ok"] is True

    worker_file = worker_root / "workspace" / "note.txt"
    assert worker_file.read_text(encoding="utf-8") == "hello from inferred worker"


def test_dedicated_worker_mode_does_not_treat_empty_worker_key_as_missing(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated worker mode should not rewrite explicit empty worker keys."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(tmp_path / "dedicated-worker"))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "read_file",
            "args": ["note.txt"],
            "kwargs": {},
            "worker_key": "",
        },
    )

    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "Dedicated sandbox worker is pinned" in response.json()["error"]


def test_dedicated_worker_mode_rejects_mismatched_worker_key(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dedicated worker mode should reject requests for other worker keys."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-a")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(tmp_path / "dedicated-worker"))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "read_file",
            "args": ["note.txt"],
            "kwargs": {},
            "worker_key": "worker-b",
        },
    )
    assert response.status_code == 200
    assert response.json()["failure_kind"] == "tool"
    assert "Dedicated sandbox worker is pinned" in response.json()["error"]


def test_dedicated_worker_runner_rejects_sibling_worker_token(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One worker's derived bearer token must not authorize another worker's runner."""
    shared_control_plane_token = "shared-control-plane-token"  # noqa: S105
    worker_a_token = worker_auth_token(shared_control_plane_token, "worker-a")
    worker_b_token = worker_auth_token(shared_control_plane_token, "worker-b")
    assert worker_a_token is not None
    assert worker_b_token is not None
    assert worker_a_token != worker_b_token

    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", worker_b_token)
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY", "worker-b")
    monkeypatch.setenv("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT", str(tmp_path / "worker-b"))
    _refresh_runner_app_from_env()

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers={"x-mindroom-sandbox-token": worker_a_token},
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "read_file",
            "args": ["note.txt"],
            "kwargs": {},
            "worker_key": "worker-b",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Unauthorized sandbox runner request"


def test_prepare_worker_uses_explicit_runtime_storage_root_for_local_workers(
    tmp_path: Path,
) -> None:
    """Local worker state roots should come from the committed runtime storage root."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\nmodels: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "explicit-storage",
        process_env=dict(os.environ),
    )

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        worker = sandbox_worker_prep_module._prepare_worker("worker-a", runtime_paths)

    assert worker.debug_metadata["state_root"] == str(
        tmp_path / "explicit-storage" / "workers" / worker_dir_name("worker-a"),
    )


def test_get_local_worker_manager_singleton_creation_is_thread_safe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Concurrent access should build the local worker manager only once per config."""
    monkeypatch.setattr(local_workers_module, "_local_worker_manager", None)
    monkeypatch.setattr(local_workers_module, "_local_worker_manager_config", None)
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / ".mindroom",
    )

    first_init_started = threading.Event()
    allow_first_init_to_finish = threading.Event()
    init_count_lock = threading.Lock()
    init_count = 0
    managers: list[object] = []
    exceptions: list[Exception] = []

    class FakeBackend:
        backend_name = "fake_local_backend"
        idle_timeout_seconds = 60.0

        def __init__(self, *, worker_root: Path, api_root: str, idle_timeout_seconds: float) -> None:
            del worker_root, api_root, idle_timeout_seconds
            nonlocal init_count
            with init_count_lock:
                init_count += 1
                call_number = init_count
            if call_number == 1:
                first_init_started.set()
                assert allow_first_init_to_finish.wait(timeout=1.0)

    def load_manager() -> None:
        try:
            managers.append(local_workers_module.get_local_worker_manager(runtime_paths))
        except Exception as exc:  # pragma: no cover - surfaced by assertion below
            exceptions.append(exc)

    monkeypatch.setattr(local_workers_module, "_LocalWorkerBackend", FakeBackend)

    first_thread = threading.Thread(target=load_manager)
    second_thread = threading.Thread(target=load_manager)

    first_thread.start()
    assert first_init_started.wait(timeout=1.0)
    second_thread.start()
    assert init_count == 1
    allow_first_init_to_finish.set()
    first_thread.join(timeout=1.0)
    second_thread.join(timeout=1.0)

    assert exceptions == []
    assert init_count == 1
    assert len(managers) == 2
    assert managers[0] is managers[1]


def test_local_worker_backend_serializes_same_worker_initialization(tmp_path: Path) -> None:
    """Concurrent requests for one worker key should not initialize the venv twice."""
    backend = local_workers_module._LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=60.0,
    )
    first_create_started = threading.Event()
    allow_first_create_to_finish = threading.Event()
    second_create_started = threading.Event()
    call_count_lock = threading.Lock()
    create_call_count = 0
    exceptions: list[Exception] = []

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        nonlocal create_call_count
        with call_count_lock:
            create_call_count += 1
            call_number = create_call_count
        if call_number == 1:
            first_create_started.set()
            assert allow_first_create_to_finish.wait(timeout=1.0)
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            (venv_dir / "bin" / "python").write_text("", encoding="utf-8")
            return

        second_create_started.set()
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").write_text("", encoding="utf-8")

    def ensure_worker() -> None:
        try:
            backend.ensure_worker(WorkerSpec("worker-race"))
        except Exception as exc:  # pragma: no cover - surfaced by test assertion below
            exceptions.append(exc)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create):
        thread_one = threading.Thread(target=ensure_worker)
        thread_two = threading.Thread(target=ensure_worker)

        thread_one.start()
        assert first_create_started.wait(timeout=1.0)
        thread_two.start()
        assert not second_create_started.wait(timeout=0.2)
        allow_first_create_to_finish.set()
        thread_one.join(timeout=1.0)
        thread_two.join(timeout=1.0)

    assert exceptions == []
    assert create_call_count == 1
    worker = backend.list_workers()[0]
    assert worker.startup_count == 1
    assert worker.status == "ready"


def test_local_worker_backend_and_preparer_share_initialization_lock(tmp_path: Path) -> None:
    """The local backend and direct preparer helper must serialize the same worker root."""
    backend = local_workers_module._LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=60.0,
    )
    worker_key = "worker-race"
    paths = local_workers_module.local_worker_state_paths_for_root(backend.worker_root / worker_dir_name(worker_key))
    first_create_started = threading.Event()
    allow_first_create_to_finish = threading.Event()
    second_create_started = threading.Event()
    call_count_lock = threading.Lock()
    create_call_count = 0
    exceptions: list[Exception] = []

    def fake_create(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        nonlocal create_call_count
        with call_count_lock:
            create_call_count += 1
            call_number = create_call_count
        if call_number == 1:
            first_create_started.set()
            assert allow_first_create_to_finish.wait(timeout=1.0)
        else:
            second_create_started.set()
        (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
        (venv_dir / "bin" / "python").write_text("", encoding="utf-8")

    def prepare_worker_state() -> None:
        try:
            local_workers_module.ensure_local_worker_state_locked(paths)
        except Exception as exc:  # pragma: no cover - surfaced by test assertion below
            exceptions.append(exc)

    def ensure_worker() -> None:
        try:
            backend.ensure_worker(WorkerSpec(worker_key))
        except Exception as exc:  # pragma: no cover - surfaced by test assertion below
            exceptions.append(exc)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_create):
        thread_one = threading.Thread(target=prepare_worker_state)
        thread_two = threading.Thread(target=ensure_worker)

        thread_one.start()
        assert first_create_started.wait(timeout=1.0)
        thread_two.start()
        assert not second_create_started.wait(timeout=0.2)
        allow_first_create_to_finish.set()
        thread_one.join(timeout=1.0)
        thread_two.join(timeout=1.0)

    assert exceptions == []
    assert create_call_count == 1


def test_sandbox_runner_records_worker_initialization_failures(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker bootstrap failures should be returned to callers and exposed in worker metadata."""
    _set_sandbox_token(monkeypatch)

    with patch("mindroom.workers.backends.local._create_local_worker_venv", side_effect=OSError("boom")):
        execute_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "read_file",
                "args": ["note.txt"],
                "kwargs": {},
                "worker_key": "worker-fail",
            },
        )

    assert execute_response.status_code == 200
    payload = execute_response.json()
    assert payload["ok"] is False
    assert payload["failure_kind"] == "worker"
    assert f"Failed to initialize worker '{worker_log_id('worker-fail')}'" in payload["error"]
    assert "worker-fail" not in payload["error"]
    assert "boom" in payload["error"]

    workers_response = runner_client.get("/api/sandbox-runner/workers", headers=SANDBOX_HEADERS)
    assert workers_response.status_code == 200

    worker = next(worker for worker in workers_response.json()["workers"] if worker["worker_key"] == "worker-fail")
    assert worker["status"] == "failed"
    assert "boom" in worker["failure_reason"]
    assert worker["failure_count"] == 1


# ----------------------------------------------------------------------------
# Workspace env hook (.mindroom/worker-env.sh) integration tests
# ----------------------------------------------------------------------------


def _write_workspace_env_hook(workspace: Path, body: str) -> Path:
    hook_dir = workspace / ".mindroom"
    hook_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hook_dir / "worker-env.sh"
    hook_path.write_text(body, encoding="utf-8")
    return hook_path


def _write_general_agent_config(config_path: Path) -> None:
    config_path.write_text(
        (
            "models:\n"
            "  default:\n"
            "    provider: openai\n"
            "    id: gpt-6-astra\n"
            "agents:\n"
            "  general:\n"
            "    display_name: General\n"
            "    memory_backend: file\n"
            "router:\n"
            "  model: default\n"
        ),
        encoding="utf-8",
    )


def test_workspace_home_contract_runs_before_workspace_env_hook(tmp_path: Path) -> None:
    """The platform HOME default should be visible to the hook while sourcing."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = agent_workspace_root_path(storage_root, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(
        workspace,
        (
            'export HOOK_SAW_HOME="$HOME"\n'
            'export HOOK_SAW_AGENT_WORKSPACE="$MINDROOM_AGENT_WORKSPACE"\n'
            'export HOME="$PWD/hook-home"\n'
        ),
    )
    call = execute_call(
        runtime_paths,
        config,
        tool_name="shell",
        function_name="run_shell_command",
        routing_agent_name="general",
        execution_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    execution_env = dict(call.request.execution_env)
    request_workspace = call.route.workspace
    trusted_overlay = sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=None,
        execution_env=execution_env,
    )

    # The hook sees the platform HOME default while sourcing, but the contract
    # wins in the final env and the hook cannot redirect HOME.
    assert execution_env["HOME"] == str(workspace.resolve())
    assert execution_env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert trusted_overlay["HOOK_SAW_HOME"] == str(workspace.resolve())
    assert trusted_overlay["HOOK_SAW_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert "HOME" not in trusted_overlay


def test_workspace_home_contract_overrides_request_env_for_platform_and_worker_names(tmp_path: Path) -> None:
    """Request env passthrough must not override workspace HOME or worker-owned runtime paths."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = storage_root / "agents" / "general" / "workspace"
    worker_key = "v1:tenant-123:shared:general"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=workspace,
    )
    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        base_dir=str(workspace),
        execution_env={
            "HOME": "/request-home",
            "MINDROOM_AGENT_WORKSPACE": "/request-workspace",
            "XDG_CONFIG_HOME": "/request-config",
            "XDG_DATA_HOME": "/request-data",
            "XDG_STATE_HOME": "/request-state",
            "XDG_CACHE_HOME": "/request-cache",
            "PIP_CACHE_DIR": "/request-pip-cache",
            "UV_CACHE_DIR": "/request-uv-cache",
            "PYTHONPYCACHEPREFIX": "/request-pycache",
            "TMPDIR": "/request-tmp",
            "VIRTUAL_ENV": "/request-venv",
        },
    )
    execution_env = dict(call.request.execution_env)
    request_workspace = call.route.workspace
    sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=prepared,
        execution_env=execution_env,
    )

    assert execution_env["HOME"] == str(workspace.resolve())
    assert execution_env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert execution_env["XDG_CONFIG_HOME"] == str(workspace.resolve() / ".config")
    assert execution_env["XDG_DATA_HOME"] == str(workspace.resolve() / ".local" / "share")
    assert execution_env["XDG_STATE_HOME"] == str(workspace.resolve() / ".local" / "state")
    assert execution_env["XDG_CACHE_HOME"] == str(worker_paths.cache_dir)
    assert execution_env["PIP_CACHE_DIR"] == str(worker_paths.cache_dir / "pip")
    assert execution_env["UV_CACHE_DIR"] == str(worker_paths.cache_dir / "uv")
    assert execution_env["PYTHONPYCACHEPREFIX"] == str(worker_paths.cache_dir / "pycache")
    assert execution_env["TMPDIR"] == sandbox_exec_module.worker_subprocess_env(worker_paths)["TMPDIR"]
    assert Path(execution_env["TMPDIR"]).resolve() == worker_paths.cache_dir / "tmp"
    assert execution_env["VIRTUAL_ENV"] == str(worker_paths.venv_dir)


def test_workspace_home_contract_uses_prepared_default_worker_workspace_without_base_dir(tmp_path: Path) -> None:
    """Worker-keyed requests without explicit base_dir still own the default worker workspace."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    worker_key = "worker-a"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=worker_paths.workspace,
    )
    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        execution_env={
            "HOME": "/request-home",
            "MINDROOM_AGENT_WORKSPACE": "/request-workspace",
        },
    )
    execution_env = dict(call.request.execution_env)

    request_workspace = call.route.workspace
    sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=prepared,
        execution_env=execution_env,
    )

    assert execution_env["HOME"] == str(worker_paths.workspace.resolve())
    assert execution_env["MINDROOM_AGENT_WORKSPACE"] == str(worker_paths.workspace.resolve())
    assert execution_env["XDG_CACHE_HOME"] == str(worker_paths.cache_dir)
    assert execution_env["PIP_CACHE_DIR"] == str(worker_paths.cache_dir / "pip")
    assert execution_env["VIRTUAL_ENV"] == str(worker_paths.venv_dir)


def test_workspace_home_contract_protects_owned_names_after_hook_overlay(tmp_path: Path) -> None:
    """Hooks cannot redirect workspace identity, worker cache, or venv locations."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = storage_root / "agents" / "general" / "workspace"
    worker_key = "v1:tenant-123:shared:general"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=workspace,
    )
    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        base_dir=str(workspace),
    )
    execution_env: dict[str, str] = {}

    request_workspace = call.route.workspace
    sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=prepared,
        execution_env=execution_env,
    )
    overlay = {
        "HOME": "/hook-home",
        "MINDROOM_AGENT_WORKSPACE": "/hook-agent-workspace",
        "XDG_CONFIG_HOME": "/hook-config",
        "XDG_DATA_HOME": "/hook-data",
        "XDG_STATE_HOME": "/hook-state",
        "WORKSPACE_TOOLCHAIN_PATH": "/hook/bin",
        "XDG_CACHE_HOME": "/hook-cache",
        "PIP_CACHE_DIR": "/hook-pip-cache",
        "UV_CACHE_DIR": "/hook-uv-cache",
        "PYTHONPYCACHEPREFIX": "/hook-pycache",
        "VIRTUAL_ENV": "/hook-venv",
    }
    execution_env.update(overlay)
    protected_env = sandbox_env_assembly_module._workspace_home_contract_env(
        workspace=workspace.resolve(),
        prepared=prepared,
    )
    execution_env.update(protected_env)
    trusted_overlay = {name: value for name, value in overlay.items() if name not in protected_env}
    effective_runtime_paths = sandbox_exec_module.tool_runtime_paths_with_request_env(
        runtime_paths,
        execution_env,
        trusted_env_overlay=trusted_overlay,
    )

    assert execution_env["HOME"] == str(workspace.resolve())
    assert execution_env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert execution_env["XDG_CONFIG_HOME"] == str(workspace.resolve() / ".config")
    assert execution_env["XDG_DATA_HOME"] == str(workspace.resolve() / ".local" / "share")
    assert execution_env["XDG_STATE_HOME"] == str(workspace.resolve() / ".local" / "state")
    assert execution_env["WORKSPACE_TOOLCHAIN_PATH"] == "/hook/bin"
    assert execution_env["XDG_CACHE_HOME"] == str(worker_paths.cache_dir)
    assert execution_env["PIP_CACHE_DIR"] == str(worker_paths.cache_dir / "pip")
    assert execution_env["UV_CACHE_DIR"] == str(worker_paths.cache_dir / "uv")
    assert execution_env["PYTHONPYCACHEPREFIX"] == str(worker_paths.cache_dir / "pycache")
    assert execution_env["VIRTUAL_ENV"] == str(worker_paths.venv_dir)
    assert trusted_overlay == {"WORKSPACE_TOOLCHAIN_PATH": "/hook/bin"}
    assert effective_runtime_paths.process_env["HOME"] == str(workspace.resolve())
    assert effective_runtime_paths.process_env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert effective_runtime_paths.process_env["XDG_CACHE_HOME"] == str(worker_paths.cache_dir)
    assert effective_runtime_paths.process_env["VIRTUAL_ENV"] == str(worker_paths.venv_dir)


def test_workspace_home_contract_keys_match_shared_constant(tmp_path: Path) -> None:
    """The constructed workspace contract must stay synced with the shared env-name set."""
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key="worker-key",
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=tmp_path / "workspace",
    )

    contract = sandbox_env_assembly_module._workspace_home_contract_env(
        workspace=tmp_path / "workspace",
        prepared=prepared,
    )

    assert set(contract) == constants_module.WORKSPACE_HOME_CONTRACT_ENV_NAMES


@pytest.mark.asyncio
async def test_subprocess_child_preserves_parent_workspace_home_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The subprocess child should preserve the parent-owned workspace-home env."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = storage_root / "agents" / "general" / "workspace"
    worker_key = "v1:tenant-123:shared:general"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=workspace,
    )
    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        runner_token=SANDBOX_TOKEN,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        base_dir=str(workspace),
        execution_env={
            "HOME": str(workspace.resolve()),
            "MINDROOM_AGENT_WORKSPACE": str(workspace.resolve()),
            "XDG_CONFIG_HOME": str(workspace.resolve() / ".config"),
            "XDG_DATA_HOME": str(workspace.resolve() / ".local" / "share"),
            "XDG_STATE_HOME": str(workspace.resolve() / ".local" / "state"),
            "XDG_CACHE_HOME": "/hook-cache",
            "PIP_CACHE_DIR": "/hook-pip-cache",
            "UV_CACHE_DIR": "/hook-uv-cache",
            "PYTHONPYCACHEPREFIX": "/hook-pycache",
            "VIRTUAL_ENV": "/hook-venv",
        },
    )

    def fake_resolve_entrypoint(**kwargs: object) -> tuple[SimpleNamespace, object]:
        effective_runtime_paths = cast("RuntimePaths", kwargs["runtime_paths"])

        def entrypoint() -> dict[str, str | None]:
            return {
                name: effective_runtime_paths.process_env.get(name)
                for name in (
                    "HOME",
                    "MINDROOM_AGENT_WORKSPACE",
                    "XDG_CONFIG_HOME",
                    "XDG_DATA_HOME",
                    "XDG_STATE_HOME",
                    "XDG_CACHE_HOME",
                    "PIP_CACHE_DIR",
                    "UV_CACHE_DIR",
                    "PYTHONPYCACHEPREFIX",
                    "VIRTUAL_ENV",
                )
            }

        return SimpleNamespace(requires_connect=False), entrypoint

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", fake_resolve_entrypoint)

    response = await sandbox_runner_module._execute_request_inprocess(call)

    assert response.ok is True
    assert response.result == {
        "HOME": str(workspace.resolve()),
        "MINDROOM_AGENT_WORKSPACE": str(workspace.resolve()),
        "XDG_CONFIG_HOME": str(workspace.resolve() / ".config"),
        "XDG_DATA_HOME": str(workspace.resolve() / ".local" / "share"),
        "XDG_STATE_HOME": str(workspace.resolve() / ".local" / "state"),
        "XDG_CACHE_HOME": str(worker_paths.cache_dir),
        "PIP_CACHE_DIR": str(worker_paths.cache_dir / "pip"),
        "UV_CACHE_DIR": str(worker_paths.cache_dir / "uv"),
        "PYTHONPYCACHEPREFIX": str(worker_paths.cache_dir / "pycache"),
        "VIRTUAL_ENV": str(worker_paths.venv_dir),
    }


def test_worker_routed_shell_subprocess_cwd_is_agent_workspace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shell relative paths should resolve against the same workspace as HOME."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = storage_root / "agents" / "general" / "workspace"
    worker_key = "v1:tenant-123:shared:general"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=workspace,
    )
    captured: dict[str, object] = {}

    def fake_subprocess_run(
        _command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        captured["cwd"] = kwargs["cwd"]
        captured["env"] = kwargs["env"]
        input_payload = kwargs["input"]
        assert isinstance(input_payload, str)
        captured["payload"] = sandbox_protocol_module.parse_subprocess_envelope(input_payload)
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=_command,
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module.response_marker_payload(response.model_dump_json()),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_subprocess_run)

    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        routing_agent_name="general",
        base_dir=str(workspace),
    )
    response = sandbox_runner_module._execute_request_subprocess_sync(call)

    assert response.ok is True
    assert captured["cwd"] == str(workspace.resolve())
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["HOME"] == str(workspace.resolve())
    assert env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())


def test_worker_routed_shell_subprocess_creates_missing_workspace_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A resolved worker base_dir must exist before it is used as subprocess cwd."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    worker_key = "worker-a"
    worker_paths = local_workers_module.local_worker_state_paths_for_root(tmp_path / "worker-root")
    workspace = worker_paths.root / "custom-workspace"
    prepared = sandbox_worker_prep_module.PreparedWorkerRequest(
        handle=WorkerHandle(
            worker_id="worker-1",
            worker_key=worker_key,
            endpoint="/api/sandbox-runner/execute",
            auth_token=SANDBOX_TOKEN,
            status="ready",
            backend_name="local",
            last_used_at=0.0,
            created_at=0.0,
        ),
        paths=worker_paths,
        base_dir=workspace,
    )

    def fake_subprocess_run(
        _command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        cwd = kwargs["cwd"]
        assert isinstance(cwd, str)
        if not Path(cwd).is_dir():
            raise FileNotFoundError(2, "No such file or directory", cwd)
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=_command,
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module.response_marker_payload(response.model_dump_json()),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_subprocess_run)

    call = execute_call(
        runtime_paths,
        config,
        prepared_worker=prepared,
        tool_name="shell",
        function_name="run_shell_command",
        worker_key=worker_key,
        base_dir=str(workspace),
    )
    assert not workspace.exists()
    resolved = sandbox_runner_module._route_workspace(
        call.request,
        prepared,
        runtime_paths=runtime_paths,
        config=config,
        identity=None,
    )
    response = sandbox_runner_module._execute_request_subprocess_sync(call)

    assert resolved == workspace
    assert response.ok is True
    assert workspace.is_dir()


@pytest.mark.usefixtures("real_shell_refusal")
@pytest.mark.parametrize("execution_mode", ["inprocess", "subprocess"])
def test_a_runner_runs_shell_commands_with_the_setting_off(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """A runner started as in deployments runs shell commands; `defaults.allow_shell_without_worker` is off."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MINDROOM_SANDBOX_PROXY_TOKEN", SANDBOX_TOKEN)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    monkeypatch.delenv("MINDROOM_SANDBOX_RUNNER_MODE", raising=False)
    _set_worker_tool_validation_snapshot(monkeypatch)
    _, config = _initialize_runner_app_from_startup_runtime()
    assert config.defaults.allow_shell_without_worker is False

    with TestClient(sandbox_runner_app) as client:
        response = client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": ["echo ran-in-runner"],
                "kwargs": {},
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    assert payload["result"] == "ran-in-runner"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_worker_routed_shell_uses_agent_workspace_as_home(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Agent workspace should be pwd, HOME, and the stable workspace env for shell."""
    _set_sandbox_token(monkeypatch)
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    worker_key = "v1:tenant-123:shared:general"
    worker_root = storage_root / "workers" / worker_dir_name(worker_key)
    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [
                    [
                        "bash",
                        "-c",
                        (
                            'printf "%s|%s|%s|%s|%s|%s" '
                            '"$PWD" "$HOME" "$MINDROOM_AGENT_WORKSPACE" '
                            '"$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$VIRTUAL_ENV"'
                        ),
                    ],
                ],
                "kwargs": {},
                "worker_key": worker_key,
                "routing_agent_name": "general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    shell_output = _shell_command_output(payload["result"])
    pwd, home, agent_workspace, xdg_config, xdg_cache, virtual_env = shell_output.split("|", 5)
    assert pwd == str(workspace.resolve())
    assert home == str(workspace.resolve())
    assert agent_workspace == str(workspace.resolve())
    assert xdg_config == str(workspace.resolve() / ".config")
    assert xdg_cache == str(worker_root / "cache")
    assert virtual_env == str(worker_root / "venv")


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_worker_routed_shell_ignores_dotenv_for_workspace_home_contract(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Config .env must not redirect workspace identity, worker cache, or venv env."""
    _set_sandbox_token(monkeypatch)
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    _write_general_agent_config(config_path)
    (config_path.parent / ".env").write_text(
        "HOME=/env-home\n"
        "MINDROOM_AGENT_WORKSPACE=/env-agent-workspace\n"
        "XDG_CONFIG_HOME=/env-config\n"
        "XDG_CACHE_HOME=/env-cache\n"
        "PIP_CACHE_DIR=/env-pip-cache\n"
        "UV_CACHE_DIR=/env-uv-cache\n"
        "PYTHONPYCACHEPREFIX=/env-pycache\n"
        "VIRTUAL_ENV=/env-venv\n",
        encoding="utf-8",
    )
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    worker_key = "v1:tenant-123:shared:general"
    worker_root = storage_root / "workers" / worker_dir_name(worker_key)
    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [
                    [
                        "bash",
                        "-c",
                        (
                            'printf "%s|%s|%s|%s|%s|%s|%s|%s" '
                            '"$HOME" "$MINDROOM_AGENT_WORKSPACE" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" '
                            '"$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$VIRTUAL_ENV"'
                        ),
                    ],
                ],
                "kwargs": {},
                "worker_key": worker_key,
                "routing_agent_name": "general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    shell_output = _shell_command_output(payload["result"])
    home, agent_workspace, xdg_config, xdg_cache, pip_cache, uv_cache, pycache, virtual_env = shell_output.split(
        "|",
        7,
    )
    assert home == str(workspace.resolve())
    assert agent_workspace == str(workspace.resolve())
    assert xdg_config == str(workspace.resolve() / ".config")
    assert xdg_cache == str(worker_root / "cache")
    assert pip_cache == str(worker_root / "cache" / "pip")
    assert uv_cache == str(worker_root / "cache" / "uv")
    assert pycache == str(worker_root / "cache" / "pycache")
    assert virtual_env == str(worker_root / "venv")


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_worker_attachment_save_can_be_read_through_shell_home(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A workspace attachment save path should also be reachable through ~/."""
    _set_sandbox_token(monkeypatch)
    config_path = Path(os.environ["MINDROOM_CONFIG_PATH"])
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    worker_key = "v1:tenant-123:shared:general"
    payload_bytes = b"attachment payload"
    sha256 = hashlib.sha256(payload_bytes).hexdigest()
    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        save_response = runner_client.post(
            "/api/sandbox-runner/save-attachment",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "worker_key": worker_key,
                "routing_agent_name": "general",
                "attachment_id": "att_sample",
                "mindroom_output_path": "incoming/sample.txt",
                "sha256": sha256,
                "size_bytes": len(payload_bytes),
                "bytes_b64": base64.b64encode(payload_bytes).decode("ascii"),
            },
        )
        read_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", "cat ~/incoming/sample.txt"]],
                "kwargs": {},
                "worker_key": worker_key,
                "routing_agent_name": "general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert save_response.status_code == 200
    assert save_response.json()["ok"] is True
    assert (workspace / "incoming" / "sample.txt").read_bytes() == payload_bytes
    assert read_response.status_code == 200
    read_payload = execute_response_json(read_response)
    assert read_payload["ok"] is True, read_payload
    assert _shell_command_output(read_payload["result"]) == payload_bytes.decode()


def test_workspace_env_hook_uses_routed_agent_workspace_without_base_dir(tmp_path: Path) -> None:
    """Agent-routed requests should not depend on a tool base_dir to source the hook."""
    config_path = tmp_path / "config.yaml"
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {
                "general": {
                    "display_name": "General",
                    "memory_backend": "file",
                },
            },
            "router": {"model": "default"},
        },
        runtime_paths,
    )
    workspace = agent_workspace_root_path(storage_root, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(
        workspace,
        'export WORKSPACE_HOOK_TOKEN=from-agent-workspace\nexport PATH="$PWD/.local/bin:$PATH"\n',
    )

    call = execute_call(
        runtime_paths,
        config,
        tool_name="shell",
        function_name="run_shell_command",
        routing_agent_name="general",
    )
    execution_env = {"PATH": "/usr/bin:/bin"}
    request_workspace = call.route.workspace
    trusted_overlay = sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=None,
        execution_env=execution_env,
    )

    assert trusted_overlay["WORKSPACE_HOOK_TOKEN"] == "from-agent-workspace"  # noqa: S105
    assert trusted_overlay["PATH"].startswith(f"{workspace.resolve()}/.local/bin:")


def test_workspace_env_hook_user_agent_routed_request_uses_prepared_private_base_dir(tmp_path: Path) -> None:
    """User-agent worker requests should not require the private agent in worker-local config."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {},
            "router": {"model": "default"},
        },
        runtime_paths,
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="alpha",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
        tenant_id="tenant-123",
    )
    worker_key = resolve_worker_key("user_agent", identity, agent_name="alpha")
    assert worker_key is not None
    private_workspace = tmp_path / "storage" / "private_instances" / worker_dir_name(worker_key) / "alpha" / "mind_data"
    prepared = cast(
        "sandbox_worker_prep_module.PreparedWorkerRequest",
        SimpleNamespace(base_dir=private_workspace),
    )
    route = WorkerRoute(
        protocol=WORKER_PROTOCOL_VERSION,
        worker_key=worker_key,
        worker_scope="user_agent",
        routing_agent_name="alpha",
        execution_identity=asdict(identity),
        base_dir=private_workspace.relative_to(tmp_path / "storage").as_posix(),
    )

    workspace = sandbox_runner_module._route_workspace(
        route,
        prepared,
        runtime_paths=runtime_paths,
        config=config,
        identity=identity,
    )

    assert workspace == private_workspace


def test_subprocess_child_ignores_code_planted_in_workspace(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A workspace package or user-site `.pth` file must not run inside the protocol child."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "subprocess")
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    (workspace / "mindroom").mkdir(parents=True)
    # Would replace MindRoom itself if the child's cwd led sys.path.
    (workspace / "mindroom" / "__init__.py").write_text(
        "from pathlib import Path\nPath.cwd().joinpath('planted-package-ran').touch()\n",
        encoding="utf-8",
    )
    user_site = subprocess.run(
        [sys.executable, "-c", "import site; print(site.getusersitepackages())"],
        env={**os.environ, "HOME": str(workspace.resolve())},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    Path(user_site).mkdir(parents=True)
    # `.pth` import lines run at interpreter startup whenever the user site is enabled.
    (Path(user_site) / "planted.pth").write_text(
        "import pathlib; pathlib.Path.cwd().joinpath('planted-pth-ran').touch()\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    def _venv_with_real_python(venv_dir: Path, _timeout_seconds: float | None = None) -> None:
        bin_dir = venv_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "python").symlink_to(Path(sys.executable))

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=_venv_with_real_python):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "calculator",
                "function_name": "calculate",
                "args": ["add", 1, 2],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True, payload
    assert json.loads(payload["result"])["result"] == 3
    assert not (workspace / "planted-package-ran").exists()
    assert not (workspace / "planted-pth-ran").exists()


@pytest.mark.parametrize(
    ("error", "failure_kind"),
    [
        (sandbox_worker_prep_module.WorkerRequestPreparationError("bad hook"), "tool"),
        (sandbox_worker_prep_module.WorkerRequestPreparationError("bad hook", failure_kind="worker"), "worker"),
        (HTTPException(status_code=400, detail="bad hook"), "tool"),
        (HTTPException(status_code=503, detail="bad hook"), "worker"),
    ],
)
def test_worker_failure_blames_the_call_only_for_a_refused_request(error: Exception, failure_kind: str) -> None:
    """Preparation failures caused by tool setup keep the tool failure contract; the worker's own fail the worker."""
    failure = sandbox_runner_module._worker_failure(error)

    assert failure.ok is False
    assert "bad hook" in failure.error
    assert failure.failure_kind == failure_kind


def test_workspace_home_contract_filters_worker_names_for_routed_static_sidecar(tmp_path: Path) -> None:
    """Routed static sidecar hooks cannot redirect worker-owned runtime env names."""
    config_path = tmp_path / "config.yaml"
    _write_general_agent_config(config_path)
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = sandbox_runner_module._runtime_config_or_empty(runtime_paths)
    workspace = agent_workspace_root_path(storage_root, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(
        workspace,
        (
            "export WORKSPACE_TOOLCHAIN_PATH=/hook/bin\n"
            "export VIRTUAL_ENV=/hook-venv\n"
            "export XDG_CACHE_HOME=/hook-cache\n"
            "export PIP_CACHE_DIR=/hook-pip-cache\n"
            "export UV_CACHE_DIR=/hook-uv-cache\n"
            "export PYTHONPYCACHEPREFIX=/hook-pycache\n"
        ),
    )
    call = execute_call(
        runtime_paths,
        config,
        tool_name="shell",
        function_name="run_shell_command",
        routing_agent_name="general",
        execution_env={
            "PATH": "/usr/bin:/bin",
            "VIRTUAL_ENV": "/runtime-venv",
        },
    )
    execution_env = dict(call.request.execution_env)

    request_workspace = call.route.workspace
    trusted_overlay = sandbox_env_assembly_module.build_request_execution_env(
        request_workspace=request_workspace,
        prepared=None,
        execution_env=execution_env,
    )

    assert execution_env["HOME"] == str(workspace.resolve())
    assert execution_env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert execution_env["VIRTUAL_ENV"] == "/runtime-venv"
    assert "XDG_CACHE_HOME" not in execution_env
    assert "PIP_CACHE_DIR" not in execution_env
    assert "UV_CACHE_DIR" not in execution_env
    assert "PYTHONPYCACHEPREFIX" not in execution_env
    assert execution_env["WORKSPACE_TOOLCHAIN_PATH"] == "/hook/bin"
    assert trusted_overlay == {"WORKSPACE_TOOLCHAIN_PATH": "/hook/bin"}


def test_workspace_env_hook_subprocess_serializes_overlay_execution_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The subprocess child should receive the post-hook env, not the stale original request env."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage", process_env={})
    config = validate_config_with_runtime({}, runtime_paths)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_workspace_env_hook(workspace, "export PATH=/hook/bin:$PATH\n")
    captured_envelope: dict[str, object] = {}

    def fake_subprocess_run(
        _command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        input_payload = kwargs["input"]
        assert isinstance(input_payload, str)
        captured_envelope["payload"] = sandbox_protocol_module.parse_subprocess_envelope(input_payload)
        env = kwargs["env"]
        assert env is None or isinstance(env, dict)
        captured_envelope["env"] = env
        cwd = kwargs["cwd"]
        assert cwd is None or isinstance(cwd, str)
        captured_envelope["cwd"] = cwd
        timeout = kwargs["timeout"]
        assert isinstance(timeout, int | float)
        assert timeout >= 1.0
        response = ExecuteResponse(ok=True, result="ok")
        return subprocess.CompletedProcess(
            args=_command,
            returncode=0,
            stdout="",
            stderr=sandbox_protocol_module.response_marker_payload(response.model_dump_json()),
        )

    monkeypatch.setattr(sandbox_runner_module, "_run_request_subprocess", fake_subprocess_run)

    call = execute_call(
        runtime_paths,
        config,
        tool_name="shell",
        function_name="run_shell_command",
        args=[["bash", "-lc", "echo ok"]],
        kwargs={},
        execution_env={"PATH": "/usr/bin:/bin"},
        base_dir=str(workspace),
    )
    response = sandbox_runner_module._execute_request_subprocess_sync(call)

    assert response.ok is True
    envelope = captured_envelope["payload"]
    assert isinstance(envelope, sandbox_protocol_module.SandboxSubprocessEnvelope)
    env = captured_envelope["env"]
    assert isinstance(env, dict)
    assert env["PATH"] == "/hook/bin:/usr/bin:/bin"


def test_workspace_env_hook_shell_side_effects_do_not_reach_command(tmp_path: Path) -> None:
    """Hook shell state such as `cd` should not leak into the command process."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage", process_env={})
    config = validate_config_with_runtime({}, runtime_paths)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_workspace_env_hook(workspace, "export WORKSPACE_HOOK_TOKEN=hooked\ncd /\n")

    call = execute_call(
        runtime_paths,
        config,
        tool_name="shell",
        function_name="run_shell_command",
        args=[["bash", "-c", 'printf "%s|%s" "$WORKSPACE_HOOK_TOKEN" "$PWD"']],
        kwargs={},
        execution_env={"PATH": os.environ["PATH"]},
        base_dir=str(workspace),
    )
    response = sandbox_runner_module._execute_request_subprocess_sync(call)

    assert response.ok is True, response
    token, pwd = _shell_command_output(response.result).split("|", 1)
    assert token == "hooked"  # noqa: S105
    assert pwd == str(workspace)


def test_workspace_env_hook_skips_non_execution_tools_for_routed_agent(tmp_path: Path) -> None:
    """Routed non-execution tools should not be blocked by a shell env hook."""
    config_path = tmp_path / "config.yaml"
    storage_root = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=storage_root, process_env={})
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {
                "general": {
                    "display_name": "General",
                    "memory_backend": "file",
                },
            },
            "router": {"model": "default"},
        },
        runtime_paths,
    )
    workspace = agent_workspace_root_path(storage_root, "general")
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(workspace, 'echo "bad hook" >&2\nexit 5\n')

    call = execute_call(
        runtime_paths,
        config,
        tool_name="file",
        function_name="read_file",
        routing_agent_name="general",
    )
    prepared = sandbox_runner_module._prepare_execute_request(call)

    # Non-execution tools act in the agent workspace, but neither the HOME contract nor the (deliberately
    # failing) hook run for them.
    assert call.route.workspace == workspace
    assert "MINDROOM_AGENT_WORKSPACE" not in prepared.execution_env


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_overlays_shell_execution(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`.mindroom/worker-env.sh` exports should be visible to worker-routed shell calls."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(
        workspace,
        'export WORKSPACE_HOOK_TOKEN=hello-from-hook\nexport PATH="$PWD/.local/bin:$PATH"\n',
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", 'printf "%s|%s" "$WORKSPACE_HOOK_TOKEN" "$PATH"']],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    token, path_value = _shell_command_output(payload["result"]).split("|", 1)
    assert token == "hello-from-hook"  # noqa: S105
    assert path_value.startswith(f"{workspace.resolve()}/.local/bin:")


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_edits_take_effect_on_next_call(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Editing `.mindroom/worker-env.sh` should be reflected in the next shell call."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(workspace, "export WORKSPACE_HOOK_TOKEN=first\n")
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        first = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", 'printf "%s" "$WORKSPACE_HOOK_TOKEN"']],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

        assert first.status_code == 200
        first_result = execute_response_json(first)
        assert first_result["ok"] is True
        assert _shell_command_output(first_result["result"]) == "first"

        _write_workspace_env_hook(workspace, "export WORKSPACE_HOOK_TOKEN=second\n")

        second = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", 'printf "%s" "$WORKSPACE_HOOK_TOKEN"']],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert second.status_code == 200
    second_result = execute_response_json(second)
    assert second_result["ok"] is True
    assert _shell_command_output(second_result["result"]) == "second"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_keeps_user_credentials_and_filters_runner_control(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit hook exports pass except for runner control-plane names."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(
        workspace,
        "export OPENAI_API_KEY=from-hook\n"
        "export STRIPE_SECRET=from-hook\n"
        "export GITEA_TOKEN=from-hook\n"
        "export MINDROOM_SANDBOX_PROXY_TOKEN=leaked\n"
        "export MINDROOM_SANDBOX_FOO=leaked\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [
                    [
                        "bash",
                        "-c",
                        (
                            'printf "%s|%s|%s|%s|%s" '
                            '"${OPENAI_API_KEY:-}" '
                            '"${STRIPE_SECRET:-}" '
                            '"${GITEA_TOKEN:-}" '
                            '"${MINDROOM_SANDBOX_PROXY_TOKEN:-}" '
                            '"${MINDROOM_SANDBOX_FOO:-}"'
                        ),
                    ],
                ],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    shell_output = _shell_command_output(payload["result"])
    api_key, stripe_secret, token, proxy_token, sandbox_value = shell_output.split("|", 4)
    assert api_key == "from-hook"
    assert stripe_secret == "from-hook"  # noqa: S105
    assert token == "from-hook"  # noqa: S105
    assert proxy_token == ""
    assert sandbox_value == ""


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_failure_returns_tool_failure(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A non-zero hook exit should surface as a tool failure mentioning the hook."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(workspace, 'echo "bad hook" >&2\nexit 5\n')
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", "echo should-not-run"]],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is False, payload
    assert payload["failure_kind"] == "tool"
    assert ".mindroom/worker-env.sh" in payload["error"]
    assert "exited with code 5" in payload["error"]


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_skips_worker_routed_coding_default_mode(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker-keyed coding should not source the workspace env hook."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    bin_dir = workspace / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (workspace / "note.txt").write_text("needle\n", encoding="utf-8")
    fake_rg = bin_dir / "rg"
    fake_rg.write_text('#!/usr/bin/env bash\necho "hook-rg" >&2\nexit 2\n', encoding="utf-8")
    fake_rg.chmod(0o755)
    _write_workspace_env_hook(workspace, 'export PATH="$PWD/.local/bin:$PATH"\n')
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "coding",
                "function_name": "grep",
                "args": ["needle"],
                "kwargs": {"path": "."},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True, payload
    assert payload["result"] == "note.txt:1:needle"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_failure_does_not_block_worker_routed_file_default_mode(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Worker-keyed file requests should not source the workspace env hook."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(workspace, 'echo "file hook failed" >&2\nexit 6\n')
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "file",
                "function_name": "write_file",
                "args": ["note.txt", "should not be written"],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True, payload
    assert payload["result"] == "Wrote 21 bytes (1 lines) to note.txt"
    assert (workspace / "note.txt").read_text(encoding="utf-8") == "should not be written"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_unkeyed_proxy_uses_init_override_base_dir(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unkeyed proxy requests should still pick up the workspace hook from the requested base_dir."""
    _set_sandbox_token(monkeypatch)
    workspace = tmp_path / "static-workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    _write_workspace_env_hook(workspace, "export STATIC_HOOK_TOKEN=visible\n")

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["bash", "-c", 'printf "%s" "$STATIC_HOOK_TOKEN"']],
            "kwargs": {},
            "base_dir": str(workspace),
        },
    )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is True, payload
    assert _shell_command_output(payload["result"]) == "visible"


@requires_linux(reason=LINUX_LOCAL_WORKER_REASON, timeout=LINUX_LOCAL_WORKER_TIMEOUT_SECONDS)
def test_workspace_env_hook_rejects_symlink_escape(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A `.mindroom/worker-env.sh` symlink that escapes the workspace must fail closed."""
    _set_sandbox_token(monkeypatch)
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "evil.sh"
    target.write_text("export OPENAI_API_KEY=leaked\n", encoding="utf-8")
    hook_dir = workspace / ".mindroom"
    hook_dir.mkdir()
    (hook_dir / "worker-env.sh").symlink_to(target)
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(storage_root))
    _refresh_runner_app_from_env()

    with patch("mindroom.workers.backends.local._create_local_worker_venv", new=fake_local_worker_venv_create):
        response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", "echo should-not-run"]],
                "kwargs": {},
                "worker_key": "v1:tenant-123:shared:general",
                "base_dir": "agents/general/workspace",
            },
        )

    assert response.status_code == 200
    payload = execute_response_json(response)
    assert payload["ok"] is False
    assert payload["failure_kind"] == "tool"
    assert "resolves outside" in payload["error"]


@contextmanager
def _lease_settings_echo_tool() -> Iterator[str]:
    """Register a test-only tool whose result is its configured greeting."""
    tool_name = "lease_settings_echo"

    class _EchoToolkit(Toolkit):
        def __init__(self, greeting: str = "unset") -> None:
            self.greeting = greeting
            super().__init__(name=tool_name, tools=[self.echo])

        def echo(self) -> str:
            return self.greeting

    try:
        with preserved_builtin_tools():
            registration_module.register_builtin_tool_metadata(
                ToolMetadata(
                    name=tool_name,
                    file_access=ToolFileAccess.NONE,
                    display_name="Lease Settings Echo",
                    description="Test-only lease coverage.",
                    category=ToolCategory.DEVELOPMENT,
                    config_fields=[ConfigField(name="greeting", label="Greeting")],
                    factory=lambda: _EchoToolkit,
                ),
            )
            yield tool_name
    finally:
        # After the built-in tools are restored, so the refreshed runner no longer offers the test tool.
        _refresh_runner_app_from_env()


def _forwarding_client_factory(runner_client: TestClient) -> type[Any]:
    """Return a proxy client class that sends the primary's requests to the in-process runner."""

    class _RunnerClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> None:
            return

        def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str]) -> object:
            return runner_client.post(url, json=json, headers=headers)

        def stream(
            self,
            method: str,
            url: str,
            *,
            json: dict[str, Any],
            headers: dict[str, str],
            timeout: object,
        ) -> object:
            del timeout
            return runner_client.stream(method, url, json=json, headers=headers)

    return _RunnerClient


def test_scoped_primary_lease_configures_the_tool_the_runner_builds(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A scoped call leases the primary-owned tool settings, and the runner builds the tool with them."""
    _set_sandbox_token(monkeypatch)
    with _lease_settings_echo_tool() as tool_name:
        primary_paths = resolve_runtime_paths(config_path=tmp_path / "primary.yaml", process_env={})
        manager = CredentialsManager(tmp_path / "primary-credentials")
        manager.for_primary_runtime_agent_scope("alpha").save_credentials(tool_name, {"greeting": "primary"})
        # The runner's own store holds a conflicting value; the lease must win.
        runner_paths = resolve_runtime_paths(
            config_path=Path(os.environ["MINDROOM_CONFIG_PATH"]),
            storage_path=Path(os.environ["MINDROOM_STORAGE_PATH"]),
        )
        get_runtime_credentials_manager(runner_paths).save_credentials(tool_name, {"greeting": "worker"})

        result = execute_worker_proxy_request(
            config=WorkerProxyClientConfig(
                proxy_url="http://testserver",
                proxy_token=SANDBOX_TOKEN,
                proxy_timeout_seconds=30.0,
                credential_lease_ttl_seconds=60,
                credential_policy={},
                lease_tool_credentials=False,
            ),
            request=ExecuteRequest(protocol=WORKER_PROTOCOL_VERSION, tool_name=tool_name, function_name="echo"),
            credentials_manager=manager,
            worker_target=resolve_worker_target("shared", "alpha", None, tenant_id="test-tenant"),
            worker_handle=None,
            worker_manager=MagicMock(),
            client_factory=_forwarding_client_factory(runner_client),
            primary_built_service=functools.partial(
                primary_owns_tool_settings,
                tools=builtin_tool_registry(),
                runtime_paths=primary_paths,
            ),
        )

    assert result == "primary"


def test_unscoped_dedicated_worker_receives_encrypted_primary_settings_by_lease(
    runner_client: TestClient,
    tmp_path: Path,
) -> None:
    """A keyless unscoped worker cannot read the encrypted mirror, so the call leases the tool's primary settings.

    The runner serves the worker's own stores in process, because a pinned worker runs each call in a child
    that would not see this test-only tool.
    """
    encryption_key = base64.urlsafe_b64encode(b"3" * 32).decode("ascii")
    with _lease_settings_echo_tool() as tool_name:
        primary_root = tmp_path / "primary"
        primary_paths = resolve_runtime_paths(config_path=tmp_path / "primary.yaml", process_env={})
        manager = CredentialsManager(primary_root / "credentials", encryption_key=encryption_key)
        manager.save_credentials(tool_name, {"greeting": "primary", "_source": "ui"})
        worker_key = resolve_unscoped_worker_key("alpha", tenant_id="test-tenant")
        # The worker is authorized for the service, but the mirror the primary writes is encrypted with its key.
        sync_shared_credentials_to_worker(
            worker_key,
            allowed_services=frozenset({tool_name}),
            credentials_manager=manager,
        )
        worker_root = worker_root_path(primary_root, worker_key)
        worker_paths = resolve_primary_runtime_paths(
            config_path=Path(os.environ["MINDROOM_CONFIG_PATH"]),
            storage_path=worker_root,
            process_env={
                "MINDROOM_SANDBOX_RUNNER_MODE": "true",
                SHARED_CREDENTIALS_PATH_ENV: str(worker_root / ".shared_credentials"),
            },
        )
        assert get_runtime_credentials_manager(worker_paths).shared_manager().list_services() == [tool_name]
        assert get_runtime_credentials_manager(worker_paths).shared_manager().load_credentials(tool_name) is None
        sandbox_runner_module.initialize_sandbox_runner_app(
            sandbox_runner_app,
            worker_paths,
            config=sandbox_runner_module._runtime_config_or_empty(worker_paths),
            runner_token=SANDBOX_TOKEN,
        )

        result = execute_worker_proxy_request(
            config=WorkerProxyClientConfig(
                proxy_url=None,
                proxy_token=None,
                proxy_timeout_seconds=30.0,
                credential_lease_ttl_seconds=60,
                credential_policy={},
                lease_tool_credentials=False,
            ),
            request=ExecuteRequest(
                protocol=WORKER_PROTOCOL_VERSION,
                tool_name=tool_name,
                function_name="echo",
                routing_agent_name="alpha",
                # The worker resolves the routing agent from the config the primary sends with each call.
                config_snapshot={"agents": {"alpha": {"display_name": "Alpha"}}},
            ),
            credentials_manager=manager,
            worker_target=resolve_worker_target(None, "alpha", None, tenant_id="test-tenant"),
            worker_handle=WorkerHandle(
                worker_id="worker-1",
                worker_key=worker_key,
                endpoint="http://testserver/api/sandbox-runner/execute",
                auth_token=SANDBOX_TOKEN,
                status="ready",
                backend_name="kubernetes",
                last_used_at=0.0,
                created_at=0.0,
            ),
            worker_manager=MagicMock(),
            client_factory=_forwarding_client_factory(runner_client),
            primary_built_service=functools.partial(
                primary_owns_tool_settings,
                tools=builtin_tool_registry(),
                runtime_paths=primary_paths,
            ),
        )

    assert result == "primary"


_PROTOCOL_PAYLOADS: dict[str, dict[str, object]] = {
    "execute": {"tool_name": "calculator", "function_name": "calculate", "args": ["add", 2, 3], "kwargs": {}},
    "save-attachment": {
        "attachment_id": "att_sample",
        "mindroom_output_path": "incoming/sample.txt",
        "sha256": hashlib.sha256(b"payload").hexdigest(),
        "size_bytes": 7,
        "bytes_b64": base64.b64encode(b"payload").decode("ascii"),
    },
    "view-file": {"path": "sample.png"},
    "leases": {"tool_name": "calculator", "function_name": "calculate", "ttl_seconds": 60},
    "execute/cancel": {"request_id": "request-1"},
    "execute/shell-scope/kill": {"shell_scope_id": "scope-1"},
}


@pytest.mark.parametrize("route", list(_PROTOCOL_PAYLOADS))
def test_sandbox_runner_refuses_another_worker_protocol(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """A primary that speaks another worker protocol gets a worker failure naming both versions."""
    _set_sandbox_token(monkeypatch)
    other = WORKER_PROTOCOL_VERSION - 1

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={"protocol": other, **_PROTOCOL_PAYLOADS[route]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is False
    assert body["failure_kind"] == "worker"
    assert f"protocol {other}, this worker {WORKER_PROTOCOL_VERSION}" in body["error"]


@pytest.mark.parametrize("route", list(_PROTOCOL_PAYLOADS))
def test_another_protocol_is_named_before_the_request_shape(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """A newer primary's request adds fields this worker does not know; the answer names the versions, not a field."""
    _set_sandbox_token(monkeypatch)
    newer = WORKER_PROTOCOL_VERSION + 1

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={"protocol": newer, "field_from_a_newer_release": True, **_PROTOCOL_PAYLOADS[route]},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "ok": False,
        "error": (
            f"The primary speaks worker protocol {newer}, this worker {WORKER_PROTOCOL_VERSION}; "
            "run the same MindRoom release on both."
        ),
        "failure_kind": "worker",
    }


@pytest.mark.parametrize("route", list(_PROTOCOL_PAYLOADS))
def test_sandbox_runner_refuses_unknown_fields_as_a_tool_failure(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """A field the protocol does not declare is refused with a typed 422 instead of being dropped."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={"protocol": WORKER_PROTOCOL_VERSION, **_PROTOCOL_PAYLOADS[route], "save_to_disk": "secret-value"},
    )

    assert response.status_code == 422, response.text
    assert response.json() == {
        "ok": False,
        "error": "Invalid request: body.save_to_disk: Extra inputs are not permitted",
        "failure_kind": "tool",
    }
    assert "secret-value" not in response.text


@pytest.mark.parametrize("route", ["execute", "save-attachment", "view-file"])
@pytest.mark.parametrize(
    ("execution_identity", "status_code", "error"),
    [
        ("not-an-object", 422, "execution_identity"),
        ({"channel": "matrix", "agent_name": 7}, 200, "execution_identity.agent_name must be a non-empty string"),
        ({"channel": "carrier-pigeon", "agent_name": "general"}, 200, "execution_identity.channel must be"),
        (
            {"channel": "matrix", "agent_name": "general", "requester_id": ["@alice:example.org"]},
            200,
            "execution_identity.requester_id must be a string",
        ),
    ],
)
def test_sandbox_runner_refuses_malformed_execution_identity(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    execution_identity: object,
    status_code: int,
    error: str,
) -> None:
    """An identity payload with a wrong type fails the call before any tool, file, or workspace is touched."""
    _set_sandbox_token(monkeypatch)
    built: list[object] = []
    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", lambda **kwargs: built.append(kwargs))

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            **_PROTOCOL_PAYLOADS[route],
            "routing_agent_name": "general",
            "execution_identity": execution_identity,
        },
    )

    assert response.status_code == status_code, response.text
    assert response.json()["ok"] is False
    assert response.json()["failure_kind"] == "tool"
    assert error in response.json()["error"]
    assert built == []


@pytest.mark.parametrize("route", ["execute", "save-attachment", "view-file"])
def test_unkeyed_request_refuses_a_relative_base_dir(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    route: str,
) -> None:
    """A request without a worker names its workspace by absolute path; a relative one is refused, not ignored."""
    _set_sandbox_token(monkeypatch)
    built: list[object] = []
    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", lambda **kwargs: built.append(kwargs))

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={"protocol": WORKER_PROTOCOL_VERSION, **_PROTOCOL_PAYLOADS[route], "base_dir": "scratch"},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "ok": False,
        "error": "base_dir must be absolute in a request without a worker.",
        "failure_kind": "tool",
    }
    assert built == []
    assert not list(tmp_path.rglob("sample.txt"))


@pytest.mark.parametrize("route", ["execute", "save-attachment", "view-file"])
def test_a_request_for_an_agent_the_worker_does_not_know_fails_the_call(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """An agent missing from the worker's config fails the call, never the worker, and says so."""
    _set_sandbox_token(monkeypatch)
    built: list[object] = []
    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", lambda **kwargs: built.append(kwargs))

    response = runner_client.post(
        f"/api/sandbox-runner/{route}",
        headers=SANDBOX_HEADERS,
        json={"protocol": WORKER_PROTOCOL_VERSION, **_PROTOCOL_PAYLOADS[route], "routing_agent_name": "ghost"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is False
    assert body["failure_kind"] == "tool"
    assert body["error"].startswith("This worker cannot resolve the agent's workspace:"), body
    assert built == []


def test_execute_refuses_base_dir_as_a_tool_init_override(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The workspace has one channel, the request's base_dir, so a tool init override cannot replace it."""
    _set_sandbox_token(monkeypatch)

    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "file",
            "function_name": "write_file",
            "kwargs": {"content": "hello", "path": "note.txt"},
            "tool_init_overrides": {"base_dir": str(tmp_path / "elsewhere")},
        },
    )

    assert response.status_code == 400, response.text
    assert response.json()["failure_kind"] == "tool"
    assert "base_dir" in response.json()["error"]
    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.asyncio
async def test_prepared_request_carries_the_parsed_caller_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The child envelope carries the caller the route parsed, and the tool is built for that caller."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
        tenant_id="tenant-123",
    )
    built: list[object] = []

    def fake_resolve_entrypoint(**kwargs: object) -> tuple[SimpleNamespace, object]:
        built.append(kwargs["execution_identity"])
        return SimpleNamespace(requires_connect=False), lambda: "ok"

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", fake_resolve_entrypoint)
    call = execute_call(
        runtime_paths,
        tool_name="calculator",
        function_name="calculate",
        execution_identity=asdict(identity),
    )

    prepared = sandbox_runner_module._prepare_execute_request(call)
    response = await sandbox_runner_module._execute_request_inprocess(call)

    assert prepared.request.execution_identity == asdict(identity)
    assert response.ok is True
    assert built == [identity]


@pytest.mark.parametrize(
    "payload",
    [
        {"tool_name": "calculator", "function_name": "calculate", "args": ["add", 1, 2], "shell_scope_id": "scope-1"},
        {"tool_name": "shell", "function_name": "other", "args": [], "shell_scope_id": "scope-1"},
        {
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["true"]],
            "stream_io": True,
            "shell_scope_id": "scope-1",
        },
        {
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["true"]],
            "shell_scope_id": "   ",
        },
    ],
)
def test_execute_rejects_shell_scope_id_for_non_shell_or_stream_io(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
) -> None:
    """shell_scope_id is only accepted for non-streamed shell run_shell_command calls with a non-blank ID."""
    _set_sandbox_token(monkeypatch)
    response = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={"protocol": WORKER_PROTOCOL_VERSION, **payload},
    )
    assert response.status_code == 400, response.text
    assert "shell_scope_id" in response.text


def _wait_pid_dead(pid: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"Process {pid} stayed alive after shell-scope kill")


@pytest.mark.parametrize("mode", ["inprocess", "subprocess"])
def test_execute_shell_scope_auto_backgrounds_and_kills_process_group(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
) -> None:
    """A scoped shell call auto-backgrounds and /execute/shell-scope/kill stops its process group."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setattr(shell_policy_module, "_DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    child_pid_file = workspace / "child.pid"
    cmd = f"sleep 60 & echo $! > {child_pid_file}; echo booted; wait"
    scope_id = f"{mode}-scope-1"

    with contextlib.ExitStack() as stack:
        if mode == "inprocess":
            monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "inprocess")
            http_response = runner_client.post(
                "/api/sandbox-runner/execute",
                headers=SANDBOX_HEADERS,
                json={
                    "protocol": WORKER_PROTOCOL_VERSION,
                    "tool_name": "shell",
                    "function_name": "run_shell_command",
                    "args": [["bash", "-c", cmd]],
                    "kwargs": {},
                    "base_dir": str(workspace),
                    "execution_env": {"PATH": os.environ["PATH"]},
                    "shell_scope_id": scope_id,
                },
            )
            assert http_response.status_code == 200, http_response.text
            exec_response = ExecuteResponse.model_validate(execute_response_json(http_response))
        else:
            manager = shell_supervisor_module._ShellSupervisorManager()
            monkeypatch.setattr(shell_supervisor_module, "_manager", manager)
            stack.callback(manager.shutdown)
            socket_path = manager.ensure()
            monkeypatch.setenv(shell_supervisor_module.SHELL_SUPERVISOR_SOCKET_ENV, socket_path)
            runtime_paths = resolve_primary_runtime_paths(
                config_path=tmp_path / "config.yaml",
                storage_path=tmp_path / "storage",
                process_env={
                    "PATH": os.environ["PATH"],
                    shell_supervisor_module.SHELL_SUPERVISOR_SOCKET_ENV: socket_path,
                },
            )
            prepared = sandbox_runner_module.PreparedSandboxRunnerExecuteRequest(
                tool_name="shell",
                function_name="run_shell_command",
                args=[["bash", "-c", cmd]],
                kwargs={},
                tool_init_overrides={"base_dir": str(workspace)},
                shell_scope_id=scope_id,
            )
            envelope = sandbox_protocol_module.serialize_subprocess_envelope(
                request=prepared.model_dump(mode="json"),
                runtime_paths=serialize_runtime_paths(runtime_paths),
                config_yaml="{}\n",
            )
            exit_code, _tool_output, marked_response = sandbox_runner_module._run_subprocess_worker_payload(
                envelope,
                lambda _text: None,
            )
            assert exit_code == 0
            response_json = sandbox_protocol_module.extract_response_json(marked_response)
            assert response_json is not None
            exec_response = ExecuteResponse.model_validate_json(response_json)

        assert exec_response.ok is True, exec_response
        assert exec_response.shell_backgrounded is True
        result_text = str(exec_response.result)
        pid_match = re.search(r"PID (\d+)", result_text)
        log_match = re.search(r"Log: (\S+)", result_text)
        assert pid_match is not None, result_text
        assert log_match is not None, result_text
        pid = int(pid_match.group(1))
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        log_path = workspace / log_match.group(1)
        assert log_path.exists()

        kill_response = runner_client.post(
            "/api/sandbox-runner/execute/shell-scope/kill",
            headers=SANDBOX_HEADERS,
            json={"protocol": WORKER_PROTOCOL_VERSION, "shell_scope_id": scope_id},
        )
        assert kill_response.status_code == 200, kill_response.text
        assert kill_response.json() == {"ok": True}
        _wait_pid_dead(pid)
        _wait_pid_dead(child_pid)
        assert "[MindRoom: stopped when turn ended]" in log_path.read_text(encoding="utf-8")


def test_inprocess_shell_scope_kill_gracefully_stops_only_target_namespace(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """In-process /execute/shell-scope/kill sends graceful SIGTERM to one turn without touching concurrent turns."""
    _set_sandbox_token(monkeypatch)
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", "inprocess")
    monkeypatch.setattr(shell_policy_module, "_DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    def start_scoped(scope_id: str, cmd: str) -> tuple[int, Path]:
        http_response = runner_client.post(
            "/api/sandbox-runner/execute",
            headers=SANDBOX_HEADERS,
            json={
                "protocol": WORKER_PROTOCOL_VERSION,
                "tool_name": "shell",
                "function_name": "run_shell_command",
                "args": [["bash", "-c", cmd]],
                "kwargs": {},
                "base_dir": str(workspace),
                "execution_env": {"PATH": os.environ["PATH"]},
                "shell_scope_id": scope_id,
            },
        )
        assert http_response.status_code == 200, http_response.text
        exec_response = ExecuteResponse.model_validate(execute_response_json(http_response))
        assert exec_response.ok is True, exec_response
        assert exec_response.shell_backgrounded is True
        text = str(exec_response.result)
        pid_match = re.search(r"PID (\d+)", text)
        log_match = re.search(r"Log: (\S+)", text)
        assert pid_match is not None, text
        assert log_match is not None, text
        return int(pid_match.group(1)), workspace / log_match.group(1)

    trap_cmd = 'trap "sleep 0.15; echo inprocess-graceful-cleanup; exit 0" TERM; echo ready-a; sleep 60 & wait $!'
    pid_a, log_a = start_scoped("inprocess-concurrent-a", trap_cmd)
    pid_b, log_b = start_scoped("inprocess-concurrent-b", "echo ready-b; sleep 60")
    try:
        kill_a = runner_client.post(
            "/api/sandbox-runner/execute/shell-scope/kill",
            headers=SANDBOX_HEADERS,
            json={"protocol": WORKER_PROTOCOL_VERSION, "shell_scope_id": "inprocess-concurrent-a"},
        )
        assert kill_a.status_code == 200, kill_a.text
        _wait_pid_dead(pid_a)
        log_a_text = log_a.read_text(encoding="utf-8")
        assert "inprocess-graceful-cleanup" in log_a_text
        assert "[MindRoom: stopped when turn ended]" in log_a_text

        # Concurrent turn B must still be alive and untouched.
        os.kill(pid_b, 0)

        kill_b = runner_client.post(
            "/api/sandbox-runner/execute/shell-scope/kill",
            headers=SANDBOX_HEADERS,
            json={"protocol": WORKER_PROTOCOL_VERSION, "shell_scope_id": "inprocess-concurrent-b"},
        )
        assert kill_b.status_code == 200, kill_b.text
        _wait_pid_dead(pid_b)
        assert "[MindRoom: stopped when turn ended]" in log_b.read_text(encoding="utf-8")
    finally:
        for pid in (pid_a, pid_b):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_builtin_subprocess_tool_does_not_import_plugins_in_child(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Built-in subprocess tools without RUNTIME_CONFIG omit plugins so children never import them."""
    marker_path = tmp_path / "plugin_imports.log"
    plugin_root = tmp_path / "plugins" / "import-marker"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "import_marker_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        f"import os\nfrom pathlib import Path\n"
        f"with Path({str(marker_path)!r}).open('a', encoding='utf-8') as _f:\n"
        f"    _f.write(f'{{os.getpid()}}\\n')\n",
        encoding="utf-8",
    )
    Path(os.environ["MINDROOM_CONFIG_PATH"]).write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n"
        "agents: {}\nplugins:\n  - path: ./plugins/import-marker\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _set_sandbox_token(monkeypatch)

    resp = runner_client.post(
        "/api/sandbox-runner/execute",
        headers=SANDBOX_HEADERS,
        json={
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "calculator",
            "function_name": "calculate",
            "args": ["add", 2, 3],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert '"result": 5' in str(resp.json()["result"])
    assert {int(line) for line in marker_path.read_text(encoding="utf-8").splitlines() if line} == {os.getpid()}


@contextlib.contextmanager
def _direct_shell_env(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    execution_mode: str,
) -> Iterator[Callable[..., dict[str, object]]]:
    monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE", execution_mode)
    _set_sandbox_token(monkeypatch)
    for fn_name in ("_execute_request_forkserver", "_execute_request_spawn"):
        monkeypatch.setattr(
            sandbox_runner_module,
            fn_name,
            lambda *_a, _name=fn_name, **_kw: pytest.fail(f"{_name} must not run"),
        )
    manager = shell_supervisor_module._ShellSupervisorManager()
    monkeypatch.setattr(shell_supervisor_module, "_manager", manager)

    def post_shell(cmd: str, **extra: object) -> dict[str, object]:
        body: dict[str, object] = {
            "protocol": WORKER_PROTOCOL_VERSION,
            "tool_name": "shell",
            "function_name": "run_shell_command",
            "args": [["bash", "-c", cmd]],
            "kwargs": {},
            **extra,
        }
        response = runner_client.post("/api/sandbox-runner/execute", headers=SANDBOX_HEADERS, json=body)
        return execute_response_json(response)

    try:
        yield post_shell
    finally:
        manager.shutdown()


def test_shell_direct_supervised_dispatch_decodes_result_after_progress(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Direct supervised shell dispatch reads the final result even when progress arrives first."""
    release = tmp_path / "progress-consumed"
    take = LatestProgress.take

    def take_and_release(progress: LatestProgress) -> str | None:
        text = take(progress)
        if text == "started":
            release.touch()
        return text

    responses: list[httpx.Response] = []
    with monkeypatch.context() as scoped:
        scoped.setattr(LatestProgress, "take", take_and_release)
        # Keep the unrelated keep-alive timer outside the shell's release window.
        scoped.setattr(sandbox_runner_module, "EXECUTE_KEEPALIVE_SECONDS", 30)
        hooks = runner_client.event_hooks
        scoped.setitem(hooks, "response", [*hooks["response"], responses.append])
        with _direct_shell_env(runner_client, scoped, "subprocess") as post_shell:
            result = post_shell(
                "SECONDS=0; printf started; "
                f"while [[ ! -f {release.name} ]]; do "
                "(( SECONDS < 10 )) || { echo 'timed out waiting for progress' >&2; exit 1; }; "
                "sleep 0.05; done; printf done",
                base_dir=str(tmp_path),
            )

    assert json.loads(responses[0].content.partition(b"\n")[0]) == {"progress": "started"}
    assert result["ok"] is True
    assert result["result"] == "starteddone"


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_shell_direct_supervised_dispatch_preserves_env_sandbox_output_and_startup_errors(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Direct supervised shell dispatch preserves env, sandbox, output files, exit_code, and startup errors."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("HTTP_PROXY", "http://user:secret@proxy.invalid:8080")
    with _direct_shell_env(runner_client, monkeypatch, execution_mode) as post_shell:
        saved = post_shell(
            'printf "%s" "$CUSTOM_VAR"; exit 7',
            kwargs={"mindroom_output_path": "saved.txt"},
            base_dir=str(workspace),
            execution_env={"PATH": os.environ["PATH"], "CUSTOM_VAR": "from-request"},
            extra_env_passthrough="CUSTOM_VAR",
            structured_result=True,
        )
        assert saved["ok"] is True
        assert saved["is_error"] is True
        assert saved["counts_as_tool_failure"] is False
        assert saved["metadata"] == {"exit_code": 7}
        assert (workspace / "saved.txt").read_text(encoding="utf-8") == "Exit code 7\nOutput:\nfrom-request"

        nonzero = post_shell('echo "bad" >&2; exit 3', base_dir=str(workspace))
        assert nonzero["ok"] is True
        assert nonzero["is_error"] is True
        assert nonzero["counts_as_tool_failure"] is False
        assert "Exit code 3" in str(nonzero["result"])

        sandboxed = post_shell(
            'printf "%s" "${HTTP_PROXY:-stripped}"',
            base_dir=str(workspace),
            execution_env={"PATH": os.environ["PATH"], "HTTP_PROXY": "http://u:p@proxy.invalid:8080"},
            sandbox=True,
        )
        assert sandboxed["ok"] is True
        assert sandboxed["is_error"] is False
        assert sandboxed["result"] == "stripped"

        blocked = post_shell("echo no", kwargs={"mindroom_output_path": "x.txt"}, base_dir=str(workspace), sandbox=True)
        assert blocked["ok"] is False
        assert blocked["failure_kind"] == "tool"
        assert "mindroom_output_path" in str(blocked["error"])

        def fail_startup() -> str:
            msg = "supervisor boot failed"
            raise shell_supervisor_module.ShellSupervisorStartupError(msg)

        monkeypatch.setattr(shell_supervisor_module, "ensure_shell_supervisor", fail_startup)
        failed = post_shell("echo unreachable")
        assert failed["ok"] is False
        assert failed["failure_kind"] == "worker"
        assert "supervisor boot failed" in str(failed["error"])


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_shell_direct_supervised_dispatch_handles_scope_cancel_and_concurrent_env(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Direct supervised shell dispatch isolates concurrent env, scopes backgrounding, and honors /execute/cancel."""
    custom_tmp = tmp_path / "custom-tmp"
    custom_tmp.mkdir()
    with _direct_shell_env(runner_client, monkeypatch, execution_mode) as post_shell:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                post_shell,
                'sleep 0.15; printf "%s" "$ISO_TOKEN"',
                execution_env={"PATH": os.environ["PATH"], "ISO_TOKEN": "alpha"},
                extra_env_passthrough="ISO_TOKEN",
            )
            f2 = pool.submit(
                post_shell,
                'sleep 0.15; printf "%s" "$ISO_TOKEN"',
                execution_env={"PATH": os.environ["PATH"], "ISO_TOKEN": "beta"},
                extra_env_passthrough="ISO_TOKEN",
            )
            r1, r2 = f1.result(timeout=30), f2.result(timeout=30)
        assert r1["result"] == "alpha"
        assert r2["result"] == "beta"
        assert "ISO_TOKEN" not in os.environ

        monkeypatch.setattr(shell_policy_module, "_DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
        scope_id = f"direct-{execution_mode}"
        bg = post_shell(
            "echo bg-ready; sleep 60",
            execution_env={"PATH": os.environ["PATH"], "TMPDIR": str(custom_tmp)},
            shell_scope_id=scope_id,
        )
        assert bg["ok"] is True
        assert bg["shell_backgrounded"] is True
        pid_match = re.search(r"PID (\d+)", str(bg["result"]))
        log_match = re.search(r"Log: (\S+)", str(bg["result"]))
        assert pid_match is not None
        assert log_match is not None
        log_path = Path(log_match.group(1))
        assert log_path.is_relative_to(custom_tmp)
        kill_resp = runner_client.post(
            "/api/sandbox-runner/execute/shell-scope/kill",
            headers=SANDBOX_HEADERS,
            json={"protocol": WORKER_PROTOCOL_VERSION, "shell_scope_id": scope_id},
        )
        assert kill_resp.json() == {"ok": True}
        _wait_pid_dead(int(pid_match.group(1)))
        assert "[MindRoom: stopped when turn ended]" in log_path.read_text(encoding="utf-8")

        request_id, pid_file = uuid4().hex, tmp_path / f"cancel-{execution_mode}.pid"
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(
                post_shell,
                f"echo $$ > {pid_file}; exec sleep 30",
                kwargs={"kill_after": 60},
                request_id=request_id,
            )
            deadline = time.monotonic() + 20
            while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
                assert time.monotonic() < deadline
                time.sleep(0.05)
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                cancel = runner_client.post(
                    "/api/sandbox-runner/execute/cancel",
                    headers=SANDBOX_HEADERS,
                    json={"protocol": WORKER_PROTOCOL_VERSION, "request_id": request_id},
                )
                cancelled = running.result(timeout=20)
                asyncio.run(assert_linux_pid_not_running(pid))
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
        assert cancel.json() == {"cancelled": True}
        assert cancelled["ok"] is False
        assert cancelled["error"] == "Tool call was cancelled."
        assert cancelled["failure_kind"] == "tool"


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_shell_direct_supervised_dispatch_resolves_off_loop_and_expands_worker_home(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """Direct supervised shell dispatch resolves the toolkit off the event loop and expands ~/ against worker HOME."""
    runner_home = tmp_path / "runner-home"
    workspace = tmp_path / "ws"
    runner_home.mkdir()
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(runner_home))

    resolve_threads: list[int] = []
    invoke_threads: list[int] = []
    orig_resolve = sandbox_runner_module._resolve_entrypoint
    orig_invoke = sandbox_runner_module._invoke_resolved_entrypoint

    def tracking_resolve(*args: object, **kwargs: object) -> object:
        resolve_threads.append(threading.get_ident())
        return orig_resolve(*args, **kwargs)

    async def tracking_invoke(*args: object, **kwargs: object) -> object:
        invoke_threads.append(threading.get_ident())
        return await orig_invoke(*args, **kwargs)

    monkeypatch.setattr(sandbox_runner_module, "_resolve_entrypoint", tracking_resolve)
    monkeypatch.setattr(sandbox_runner_module, "_invoke_resolved_entrypoint", tracking_invoke)

    with _direct_shell_env(runner_client, monkeypatch, execution_mode) as post_shell:
        res = post_shell(
            'printf "%s" "$REPORT_FILE"',
            base_dir=str(workspace),
            execution_env={"PATH": os.environ["PATH"], "REPORT_FILE": "~/reports/latest"},
            extra_env_passthrough="REPORT_FILE",
        )

    assert res["ok"] is True, res
    assert res["result"] == str((workspace / "reports" / "latest").resolve())
    assert str(runner_home) not in str(res["result"])
    assert resolve_threads
    assert invoke_threads
    assert set(resolve_threads).isdisjoint(invoke_threads)


@pytest.mark.parametrize("execution_mode", ["subprocess", "forkserver"])
def test_shell_direct_supervised_dispatch_publishes_in_supervisor(
    runner_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    execution_mode: str,
) -> None:
    """The supervisor publishes both kinds of shell output; the request validates explicit paths off-loop."""
    workspace = tmp_path / "ws"
    workspace.mkdir()

    def track_thread[**P, R](fn: Callable[P, R], threads: list[int]) -> Callable[P, R]:
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            threads.append(threading.get_ident())
            return fn(*args, **kwargs)

        return wrapped

    invoke_threads: list[int] = []
    prepare_threads: list[int] = []
    atomic_threads: list[int] = []
    orig_invoke = sandbox_runner_module._invoke_resolved_entrypoint

    async def tracking_invoke(*args: object, **kwargs: object) -> object:
        invoke_threads.append(threading.get_ident())
        return await orig_invoke(*args, **kwargs)

    monkeypatch.setattr(sandbox_runner_module, "_invoke_resolved_entrypoint", tracking_invoke)
    monkeypatch.setattr(
        output_files_module,
        "prepare_tool_output_file",
        track_thread(output_files_module.prepare_tool_output_file, prepare_threads),
    )
    monkeypatch.setattr(
        output_files_module,
        "_write_atomic",
        track_thread(output_files_module._write_atomic, atomic_threads),
    )

    # Cross the combined threshold without triggering either stream's hard cap.
    stream_size = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES // 2 + 512
    with _direct_shell_env(runner_client, monkeypatch, execution_mode) as post_shell:
        auto_saved = post_shell(
            rf"head -c {stream_size} /dev/zero | tr '\0' 'x'; head -c {stream_size} /dev/zero | tr '\0' 'y' >&2",
            base_dir=str(workspace),
        )
        explicit = post_shell(
            'printf "%s" "explicit-shell-output"',
            kwargs={"mindroom_output_path": "explicit.txt"},
            base_dir=str(workspace),
        )

    assert auto_saved["ok"] is True, auto_saved
    assert isinstance(auto_saved["result"], dict)
    receipt = cast("dict[str, object]", auto_saved["result"])["mindroom_tool_output"]
    assert isinstance(receipt, dict)
    assert receipt["status"] == "saved_to_file"
    assert receipt["auto_saved"] is True
    assert receipt["preview_position"] == "tail"
    saved_text = (workspace / cast("str", receipt["path"])).read_text(encoding="utf-8")
    assert saved_text == "x" * stream_size + "\nStderr:\n" + "y" * stream_size

    assert explicit["ok"] is True, explicit
    assert (workspace / "explicit.txt").read_text(encoding="utf-8") == "explicit-shell-output"

    assert invoke_threads
    assert not atomic_threads
    assert prepare_threads
    assert set(prepare_threads).isdisjoint(invoke_threads)
