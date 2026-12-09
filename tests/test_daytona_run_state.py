"""Daytona checkpoint and fail-closed reconnect behavior with a fake SDK client."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from mindroom.tool_system.toolkit_run_state import aload_toolkit_run_state, asave_toolkit_run_state
from mindroom.tools.daytona import _DaytonaTools
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


def _tool(client: Mock, **config: object) -> _DaytonaTools:
    tool = _DaytonaTools(api_key="test-api-key", **config)
    tool._client = client
    return tool


def _sandbox(sandbox_id: str = "sandbox-123") -> SimpleNamespace:
    return SimpleNamespace(
        id=sandbox_id,
        state="started",
        process=SimpleNamespace(exec=Mock(return_value=SimpleNamespace(exit_code=0, result="exists"))),
    )


def _checkpoint(**config: object) -> dict[str, Any]:
    original = _tool(Mock(create=Mock(return_value=_sandbox())), **config)
    assert original.daytona_files("change_directory", "project") == "Changed directory to: /home/daytona/project"
    return original.snapshot_run_state()


def test_parallel_first_calls_share_one_persistent_sandbox() -> None:
    """An overlapping first acquisition cannot create a second sandbox before the ID is pinned."""
    sandbox = _sandbox()
    both_ready = Barrier(2)
    duplicate_create = Event()

    def create(*args: object, **kwargs: object) -> SimpleNamespace:  # noqa: ARG001
        if client.create.call_count > 1:
            duplicate_create.set()
        else:
            duplicate_create.wait(timeout=0.3)
        return sandbox

    client = Mock(create=Mock(side_effect=create), get=Mock(return_value=sandbox))
    toolkit = _tool(client, persistent=True)

    def acquire() -> SimpleNamespace:
        both_ready.wait(timeout=5)
        return toolkit._get_or_create_sandbox()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (pool.submit(acquire) for _ in range(2))
        assert first.result(timeout=5) is second.result(timeout=5) is sandbox
    client.create.assert_called_once()
    client.get.assert_called_once_with(sandbox.id)


def test_daytona_untouched_snapshot_round_trip() -> None:
    """Even before the first call, a rebuilt toolkit is bound to the original sandbox configuration."""
    client = Mock()
    original = _tool(client, sandbox_id="sandbox-a")
    saved = original.snapshot_run_state()
    assert saved is not None
    assert saved["version"] == 1
    assert saved["working_directory"] == "/home/daytona"
    assert saved["established_sandbox_id"] is None
    assert saved["config_binding"]["sandbox_id"] == "sandbox-a"
    rebuilt = _tool(client, sandbox_id="sandbox-a")
    rebuilt.restore_run_state(saved)
    assert rebuilt.snapshot_run_state() == saved
    assert client.mock_calls == []


@pytest.mark.parametrize("change", [{"sandbox_id": "sandbox-b"}, {"sandbox_public": True}])
def test_daytona_untouched_snapshot_detects_sandbox_config_change(change: dict[str, object]) -> None:
    """Approving a first call must not authorize it on a different or newly public sandbox."""
    config = {"sandbox_id": "sandbox-a", "sandbox_public": False}
    original = _tool(Mock(), **config)
    _assert_latched(original.snapshot_run_state(), "config_changed", **(config | change))


@pytest.mark.parametrize(("initial_language", "equivalent_language"), [(None, "python"), ("python", None)])
def test_daytona_first_code_call_binds_sandbox_language(
    initial_language: str | None,
    equivalent_language: str | None,
) -> None:
    """Approval binds the first code call to the effective language, not how Python was configured."""
    sandbox = _sandbox()
    sandbox.process.code_run = Mock(return_value=SimpleNamespace(result="approved"))
    client = Mock(create=Mock(return_value=sandbox))
    saved = _tool(client, sandbox_language=initial_language).snapshot_run_state()
    assert saved["established_sandbox_id"] is None

    changed = _tool(client, sandbox_language="javascript")
    changed.restore_run_state(saved)
    code = "print('approved')"
    assert "sandbox configuration changed" in changed.daytona_run("code", code=code)
    assert client.mock_calls == []

    equivalent = _tool(client, sandbox_language=equivalent_language)
    equivalent.restore_run_state(saved)
    assert equivalent.daytona_run("code", code=code) == "approved"


@pytest.mark.parametrize("sandbox_id", [None, "named-sandbox"])
def test_daytona_round_trip_reconnects_to_actual_sandbox_id(sandbox_id: str | None) -> None:
    """A rebuilt toolkit uses the original sandbox ID and cwd, including when config used a name."""
    sandbox = _sandbox()
    client = Mock(get=Mock(return_value=sandbox), create=Mock(return_value=sandbox))
    config = {"sandbox_id": sandbox_id, "persistent": sandbox_id is None}
    original = _tool(client, **config, sandbox_env_vars={"EXAMPLE": "test-env-value"})
    assert original.daytona_files("change_directory", "project") == "Changed directory to: /home/daytona/project"
    if sandbox_id is not None:
        client.get.assert_called_once_with(sandbox_id)
        assert original.daytona_run("shell", command="pwd") == "exists"
        client.get.assert_called_with(sandbox.id)

    saved = json.dumps(original.snapshot_run_state())
    assert "test-api-key" not in saved
    assert "test-env-value" not in saved
    checkpoint = json.loads(saved)
    checkpoint["working_directory"] = "/home/daytona/./project"
    reconnect = Mock(get=Mock(return_value=sandbox))
    rebuilt = _tool(reconnect, **config, api_url="https://app.daytona.io/api")
    rebuilt.restore_run_state(checkpoint)
    assert reconnect.mock_calls == []
    assert rebuilt.snapshot_run_state() == json.loads(saved)
    assert rebuilt.daytona_files("create_file", "state.txt", "example") == (
        "File created/updated: /home/daytona/project/state.txt"
    )
    reconnect.get.assert_called_once_with(sandbox.id)
    assert sandbox.process.exec.call_args.args[0].endswith(" > /home/daytona/project/state.txt")

    replacement = _sandbox("different-id")
    reconnect.get.return_value = replacement
    assert "different sandbox" in rebuilt.daytona_files("delete_file", "state.txt")
    replacement.process.exec.assert_not_called()
    reconnect.create.assert_not_called()


@pytest.mark.parametrize(
    ("sandbox_id", "auto_create_sandbox"),
    [("sandbox-123", True), ("sandbox-123", False), (None, True), (None, False)],
)
@pytest.mark.parametrize("failure", ["missing", "get-error", "start-error"])
def test_daytona_reconnect_failure_never_creates_replacement(
    sandbox_id: str | None,
    *,
    auto_create_sandbox: bool,
    failure: str,
) -> None:
    """Missing, inaccessible, or unstartable configured and restored sandboxes fail closed."""
    sandbox = _sandbox()
    client = Mock()
    client.get.return_value = sandbox if failure == "start-error" else None
    if failure == "get-error":
        client.get.side_effect = RuntimeError("lookup failed")
    sandbox.state = "stopped"
    client.start.side_effect = RuntimeError("start failed")

    tool = _tool(client, sandbox_id=sandbox_id, auto_create_sandbox=auto_create_sandbox)
    if sandbox_id is None:
        tool.restore_run_state(_checkpoint())
    result = json.loads(tool.daytona_files("delete_file", "state.txt"))
    assert result["status"] == "error"
    assert "Cannot reconnect" in result["message"]
    client.get.assert_called_once_with(sandbox.id)
    client.create.assert_not_called()
    sandbox.process.exec.assert_not_called()


def test_daytona_creates_initial_sandbox_with_fallback_disabled() -> None:
    """The auto-create flag only controls fallback, not initial creation when nothing is pinned."""
    sandbox = _sandbox()
    sandbox.state = "stopped"
    client = Mock(create=Mock(return_value=sandbox))
    toolkit = _tool(client, auto_create_sandbox=False)
    assert toolkit._get_or_create_sandbox() is sandbox
    client.create.assert_called_once()
    client.start.assert_called_once_with(sandbox, timeout=toolkit.timeout)
    assert toolkit._established_sandbox_id == sandbox.id


@pytest.mark.parametrize("auto_create_sandbox", [False, True])
def test_daytona_initial_start_failure_honors_fallback_setting(auto_create_sandbox: bool) -> None:
    """An initial start failure permits at most one replacement, and only if configured to do so."""
    initial, replacement = _sandbox("initial"), _sandbox("replacement")
    initial.state = "stopped"
    client = Mock(create=Mock(side_effect=[initial, replacement]), start=Mock(side_effect=RuntimeError("start failed")))
    toolkit = _tool(client, auto_create_sandbox=auto_create_sandbox)

    if auto_create_sandbox:
        assert toolkit._get_or_create_sandbox() is replacement
        assert toolkit._established_sandbox_id == replacement.id
        assert client.create.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="start failed"):
            toolkit._get_or_create_sandbox()
        assert toolkit._established_sandbox_id is None
        client.create.assert_called_once()
    client.start.assert_called_once_with(initial, timeout=toolkit.timeout)


def test_daytona_without_persistence_still_creates_a_sandbox_each_call() -> None:
    """Without a configured ID, this mode restores cwd without pinning an ephemeral sandbox."""
    first, second = _sandbox("first"), _sandbox("second")
    client = Mock(create=Mock(side_effect=[first, second]))
    original = _tool(client, persistent=False)
    assert original.daytona_run("shell", command="cd project") == "Changed directory to: /home/daytona/project"
    rebuilt = _tool(client, persistent=False)
    rebuilt.restore_run_state(original.snapshot_run_state())
    assert rebuilt.daytona_run("shell", command="pwd") == "exists"
    second.process.exec.assert_called_once_with("pwd", cwd="/home/daytona/project")
    assert client.create.call_count == 2
    client.get.assert_not_called()


def _assert_latched(state: dict[str, Any] | None, marker: str, **config: object) -> None:
    client = Mock()
    rebuilt = _tool(client, **config)
    rebuilt.restore_run_state(state)
    latch = rebuilt.snapshot_run_state()
    assert latch == {"version": 1, marker: True}
    chained = _tool(client)
    chained.restore_run_state(json.loads(json.dumps(latch)))
    assert chained.snapshot_run_state() == latch
    for tool in (rebuilt, chained):
        assert "Cannot safely resume Daytona call" in tool.daytona_files("delete_file", "state.txt")
    assert client.mock_calls == []


@pytest.mark.parametrize(
    "config",
    [
        {"sandbox_id": "other-id"},
        {"api_url": "https://daytona.example/api"},
        {"organization_id": "other-org"},
        {"sandbox_target": "other-target"},
        {"persistent": False},
        {"verify_ssl": False},
    ],
)
def test_daytona_latches_config_drift_even_if_config_changes_back(config: dict[str, object]) -> None:
    """Once a resume fails configuration validation, chained pauses cannot re-enable the call."""
    _assert_latched(_checkpoint(), "config_changed", **config)


def test_daytona_rejects_older_binding_without_visibility_and_tls() -> None:
    """An older checkpoint cannot attest to visibility or TLS verification."""
    checkpoint = _checkpoint()
    del checkpoint["config_binding"]["sandbox_public"], checkpoint["config_binding"]["verify_ssl"]
    _assert_latched(checkpoint, "config_changed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://fixture-user:fixture-password@daytona.example/api",
        "https://daytona.example/api?token=fixture-token",
        "https://daytona.example/api#fixture-fragment",
        "https://daytona.example/api?",
        "https://daytona.example/api#",
        "ftp://daytona.example/api",
        "https:///api",
        "https://[daytona.example/api",
    ],
    ids=["userinfo", "query", "fragment", "empty-query", "empty-fragment", "scheme", "no-host", "malformed"],
)
async def test_daytona_rejects_unsupported_checkpoint_endpoints(url: str, tmp_path: Path) -> None:
    """Persist only a refusal marker, without any URL parts, hashes, or credentials."""
    marker = "credential_bearing_url"
    paths = test_runtime_paths(tmp_path)
    paths.storage_root.mkdir(exist_ok=True)
    await asave_toolkit_run_state(
        paths,
        session_id="s",
        run_id="r",
        agent_id="a",
        states={"daytona": _checkpoint(api_url=url)},
    )
    states = await aload_toolkit_run_state(paths, session_id="s", run_id="r", agent_id="a")
    assert states is not None
    assert states == {"daytona": {"version": 1, marker: True}}
    _assert_latched(states["daytona"], marker, api_url=url)
    _assert_latched(states["daytona"], marker)  # Changing to a clean endpoint cannot unlock it.
    _assert_latched(_checkpoint(), marker, api_url=url)  # Nor can changing from one.


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_daytona_clean_endpoint_checkpoints_and_detects_drift(scheme: str) -> None:
    """Clean endpoints round-trip unchanged and still bind the checkpoint to the exact endpoint."""
    url = f"{scheme}://daytona.example/api"
    saved = _checkpoint(api_url=url)
    assert saved["config_binding"]["api_url"] == url
    rebuilt = _tool(Mock(), api_url=url)
    rebuilt.restore_run_state(saved)
    assert rebuilt.snapshot_run_state() == saved
    _assert_latched(saved, "config_changed", api_url=f"{url}/other")


@pytest.mark.parametrize(
    ("override", "marker"),
    [
        (None, "legacy_missing"),
        ({"working_directory": "relative/path"}, "invalid_state"),
        ({"established_sandbox_id": " "}, "invalid_state"),
        pytest.param({"established_sandbox_id": None}, "invalid_state", id="pinned-cwd-without-sandbox"),
        ({"version": True, "untrusted_field": "test-secret-value"}, "invalid_state"),
        ({"config_binding": {"untrusted_field": "test-secret-value"}}, "config_changed"),
    ],
)
def test_daytona_latches_unsafe_state_without_copying_fields(override: dict[str, object] | None, marker: str) -> None:
    """Legacy and malformed checkpoints stay refused without repersisting their data."""
    _assert_latched(None if override is None else {**_checkpoint(), **override}, marker)
