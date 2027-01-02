"""Native desktop host lifecycle tests."""

# Compact fakes keep the wire-level lifecycle assertions readable.
# ruff: noqa: D101, D102, D103, EM101, S106, TRY003

from __future__ import annotations

import asyncio
import io
import json
import os
import shlex
import signal
import socket
import ssl
import stat
import sys
import time
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from pathlib import Path
from threading import Event, Thread, current_thread
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import aiohttp
import nio
import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent

from mindroom.constants import RuntimePaths
from mindroom.desktop import macos_capture, native_host
from mindroom.desktop.account_key import desktop_account_key
from mindroom.desktop.bridge import DesktopBridge
from mindroom.desktop.bridge_session import DesktopBridgeSessionDeps
from mindroom.desktop.browser_contract import PlaywrightBrowserError
from mindroom.desktop.cloudflare_access import CloudflareAccessHeaders
from mindroom.desktop.command_journal import DesktopCommandJournal, DesktopCommandJournalError, controller_journal_key
from mindroom.desktop.file_actions import execute_file
from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError
from mindroom.desktop.login_method import DesktopLoginMethod
from mindroom.desktop.media import download_encrypted_media
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host import (
    _NativeBridgeRuntime,
    _NativeDesktopHost,
    _NativeHostDependencies,
    _serve_native_stream,
)
from mindroom.desktop.native_protocol import (
    NATIVE_PROTOCOL_VERSION,
    NativeProtocolError,
    NativeRequest,
    parse_native_request,
)
from mindroom.desktop.overlay import OverlayHost
from mindroom.desktop.protocol import (
    DESKTOP_COMMAND_EVENT_TYPE,
    DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE,
    DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
    DESKTOP_SHELL_PROTOCOL_VERSION,
    DesktopCommand,
    DesktopPairingAccepted,
    DesktopPairingClaim,
    DesktopResponse,
    EncryptedDesktopMedia,
    desktop_pairing_verification,
)
from mindroom.desktop.session import (
    DesktopMatrixSession,
    desktop_session_path,
    load_desktop_session,
    save_desktop_session,
)
from mindroom.desktop.shell import DesktopShell, DesktopShellError, DesktopShellRequest
from mindroom.desktop.sso import _SsoCallbackHandler
from mindroom.file_locks import advisory_file_lock, file_lock_is_held
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import OlmToDeviceError, OlmToDeviceSendAbortedError
from mindroom.shell.process import ManagedProcess
from tests.desktop_helpers import (
    FailingSource,
    FakeMatrixOwner,
    FakeProvider,
    ManualBridge,
    fake_cloudflare_access,
    offline_session_deps,
    runtime_paths,
)
from tests.desktop_helpers import empty_selected_root as empty_selected_root  # noqa: PLC0414
from tests.desktop_helpers import login_environment as login_environment  # noqa: PLC0414
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_desktop_bridge import _wait_until_gone
from tests.test_desktop_local_browser import _FakeBrowser, _FakeContext, _FakePage, _FakePlaywrightManager

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Buffer, Callable, Iterator
    from typing import BinaryIO

    from mindroom.desktop.local_browser import _LocalPlaywrightDesktopBrowser


@pytest.fixture(scope="module")
def _browser_relay_socket_root() -> object:
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-nh-") as sock_dir:
        yield Path(sock_dir)


@pytest.fixture(autouse=True)
def _isolate_browser_relay_socket(
    _browser_relay_socket_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uuid import uuid4  # noqa: PLC0415

    monkeypatch.setenv(
        "MINDROOM_BROWSER_RELAY_SOCKET",
        str(_browser_relay_socket_root / f"{uuid4().hex[:8]}" / "r.sock"),
    )


def _config_payload() -> dict[str, object]:
    return {
        "v": 1,
        "revision": 0,
        "enabled": True,
        "controller": {"user_id": "@controller:example.org", "device_id": "DEVICE", "ed25519": "key"},
        "allowed_requester_ids": ["@person:example.org"],
        "allowed_agent_names": ["assistant"],
        "allowed_app_ids": ["com.example.Editor"],
        "capture": {"max_screenshot_width": 1568, "jpeg_quality": 80},
        "browser": {
            "enabled": False,
            "executable_path": None,
            "timeout_seconds": 90,
        },
    }


class FakeRuntime:
    def __init__(self) -> None:
        self.running = False
        self.stopped = 0
        self.grants: list[object] = []
        self.revoked = 0
        self.shell_calls: list[tuple[str, dict[str, object]]] = []

    async def start(self) -> None:
        self.running = True

    def fence(self) -> None:
        pass

    async def stop(self) -> None:
        self.running = False
        self.stopped += 1

    def status(self) -> dict[str, object]:
        return {
            "gui_mode": "observe_only" if self.running else "stopped",
            "control_available": False,
            "lease_remaining_seconds": 0,
            "lease_expires_at_ms": None,
            "active_action": None,
        }

    def grant_control(
        self,
        duration_seconds: int | None = None,
        *,
        computer: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        _ = controller_key
        self.grants.append("computer" if computer else duration_seconds)
        return self.status()

    def revoke_control(self, *, controller_key: str | None = None) -> dict[str, object]:
        _ = controller_key
        self.revoked += 1
        return self.status()

    def decide_shell(
        self,
        approval_id: str,
        *,
        approved: bool,
        auto_approve_seconds: int,
        auto_approve_until_revoked: bool = False,
    ) -> dict[str, object]:
        parameters = {
            "approval_id": approval_id,
            "approved": approved,
            "auto_approve_seconds": auto_approve_seconds,
            "auto_approve_until_revoked": auto_approve_until_revoked,
        }
        self.shell_calls.append(("decide_shell", parameters))
        return self.status()

    def grant_shell(
        self,
        duration_seconds: int | None = None,
        *,
        until_revoked: bool = False,
        controller_key: str | None = None,
    ) -> dict[str, object]:
        call: dict[str, object] = {"duration_seconds": duration_seconds, "until_revoked": until_revoked}
        if controller_key is not None:
            call["controller_key"] = controller_key
        self.shell_calls.append(("grant_shell", call))
        return self.status()

    def revoke_shell(self, *, controller_key: str | None = None) -> dict[str, object]:
        call: dict[str, object] = {} if controller_key is None else {"controller_key": controller_key}
        self.shell_calls.append(("revoke_shell", call))
        return self.status()

    def kill_shell_handle(self, handle: str) -> dict[str, object]:
        self.shell_calls.append(("kill_shell_handle", {"handle": handle}))
        return self.status()

    async def verify_controller(self, entry: object) -> None:
        _ = entry

    def require_controller_upsert_allowed(self) -> None:
        pass

    def retire_controller(self, _controller_key: str) -> None:
        pass

    def update_controllers(self, config: NativeDesktopConfig) -> dict[str, object]:
        _ = config
        return self.status()

    async def pair_controller(self, _controller: PinnedMatrixDevice, *, code: str) -> dict[str, str]:
        verification = desktop_pairing_verification(code, "fake-ed25519")
        return {
            "verification": verification,
            "device_id": "FAKE_LOCAL",
            "device_ed25519": "fake-ed25519",
        }

    async def connect_browser(self) -> None:
        pass

    async def disconnect_browser(self) -> None:
        pass


_ACCOUNT_KEY = desktop_account_key("https://example.org", "@desktop:example.org")


def _account_root(root: Path) -> Path:
    return root / "accounts" / _ACCOUNT_KEY


def _seed_config(
    root: Path,
    payload: dict[str, object] | None = None,
    *,
    account_key: str = _ACCOUNT_KEY,
) -> None:
    """Write saved settings for tests that start after setup."""
    config = NativeDesktopConfig.from_payload(_config_payload() if payload is None else payload)
    save_native_config(native_config_path(root / "accounts" / account_key), config, expected_revision=config.revision)


def _device_paths(root: Path) -> RuntimePaths:
    return RuntimePaths(root / "config.yaml", root, root / ".env", root, process_env=dict(os.environ))


def _request(action: str, **parameters: object) -> NativeRequest:
    if action not in {"login", "status", "request_permission", "dashboard_configuration", "check_direct_capture"}:
        parameters.setdefault("account_key", _ACCOUNT_KEY)
    return NativeRequest(str(uuid4()), action, parameters)


def _account_status(host: _NativeDesktopHost) -> dict[str, Any]:
    return cast("dict[str, dict[str, Any]]", host.status()["accounts"])[_ACCOUNT_KEY]


def _device_status(host: _NativeDesktopHost) -> dict[str, Any]:
    return cast("dict[str, Any]", host.status()["device"])


def _result_account(result: dict[str, Any]) -> dict[str, Any]:
    return result["status"]["accounts"][_ACCOUNT_KEY]


def _local_access_request(revision: int, roots: list[str], *, enabled: bool) -> NativeRequest:
    """Build local capability edit without interpreting shell as subprocess execution."""
    request = _request("set_local_access", expected_revision=revision, files={"roots": roots})
    request.parameters["shell"] = {"enabled": enabled}
    return request


def _host(tmp_path: Path, runtime: FakeRuntime | None = None, **dependencies: Any) -> _NativeDesktopHost:  # noqa: ANN401
    _account_root(tmp_path).mkdir(parents=True, exist_ok=True)
    if runtime is not None:
        dependencies["runtime_factory"] = lambda *_: runtime
    return _NativeDesktopHost(
        _device_paths(tmp_path),
        helper_version="1",
        dependencies=_NativeHostDependencies(**dependencies),
    )


def test_hello_advertises_multi_account_capabilities(tmp_path: Path) -> None:
    host = _host(tmp_path)
    capabilities = ["observe", "control", "browser", "files", "shell", "multi_account", "overlay_v1", "live_desktop_v1"]
    assert host.hello()["capabilities"] == capabilities
    assert host.hello()["v"] == host.hello()["protocol_version"] == 2
    assert set(host.status()) == {"device", "accounts"}


def test_stdio_echoes_supported_request_versions_and_correlates_errors(tmp_path: Path) -> None:
    requests = [
        json.loads(_wire_record(action)) | {"v": version}
        for action, version in (("status", 1), ("status", 2), ("configure", 1), ("status", 99))
    ]
    records = b"".join(json.dumps(record).encode() + b"\n" for record in requests)
    output = io.BytesIO()
    asyncio.run(_serve_native_stream(_host(tmp_path), input_stream=io.BytesIO(records), output_stream=output))

    messages = [json.loads(line) for line in output.getvalue().splitlines()]
    assert messages[0]["v"] == messages[0]["protocol_version"] == 2
    responses = [message for message in messages if message["type"] == "response"]
    assert [message["request_id"] for message in responses] == [record["request_id"] for record in requests]
    assert [(message["v"], message["ok"]) for message in responses] == [(1, True), (2, True), (1, False), (2, False)]
    assert responses[-1]["error"]["code"] == "invalid_request"
    assert "protocol version is unsupported" in responses[-1]["error"]["message"]


def test_status_restores_saved_identity_without_exposing_or_changing_session(tmp_path: Path) -> None:
    path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    save_desktop_session(
        path,
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token"),
    )
    original = path.read_bytes()
    host = _host(tmp_path)

    status = _account_status(host)

    assert status["pairing"] == {
        "state": "unpaired",
        "session_state": "ready",
        "homeserver": "https://example.org",
        "user_id": "@desktop:example.org",
        "device_id": "LOCAL",
        "controller_fingerprint": None,
    }
    assert status["bridge"]["state"] == "stopped"
    assert "secret-token" not in repr(status)
    assert path.read_bytes() == original


def test_status_detects_session_created_and_removed_while_helper_runs(tmp_path: Path) -> None:
    host = _host(tmp_path)
    path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    assert _account_status(host)["pairing"]["session_state"] == "missing"

    save_desktop_session(
        path,
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token"),
    )

    assert _account_status(host)["pairing"]["device_id"] == "LOCAL"
    path.unlink()
    assert _account_status(host)["pairing"]["session_state"] == "missing"
    assert _account_status(host)["pairing"]["device_id"] is None


@pytest.mark.parametrize("invalid", ["malformed", "exposed", "directory"])
def test_status_keeps_invalid_saved_session_recoverable_without_trusting_identity(tmp_path: Path, invalid: str) -> None:
    path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    save_desktop_session(
        path,
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token"),
    )
    if invalid == "malformed":
        path.write_text("invalid-secret-json")
    elif invalid == "exposed":
        path.chmod(0o644)
    else:
        path.unlink()
        path.mkdir()
    host = _host(tmp_path)

    status = _account_status(host)

    assert status["pairing"]["session_state"] == "invalid"
    assert status["pairing"]["device_id"] is None
    assert status["pairing"]["user_id"] is None
    assert "secret" not in repr(status)
    assert _device_status(host)["helper"]["state"] == "running"
    assert path.exists()


def test_status_does_not_open_a_fifo_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    path.parent.mkdir(parents=True)
    os.mkfifo(path, 0o600)
    open_file = os.open

    def guarded_open(file: Path, flags: int) -> int:
        if file == path:
            assert flags & os.O_NONBLOCK, "Opening the session FIFO would block all helper requests"
        return open_file(file, flags)

    monkeypatch.setattr(os, "open", guarded_open)
    host = _host(tmp_path)

    assert _account_status(host)["pairing"]["session_state"] == "invalid"


def test_replacing_directory_session_rejects_before_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    path.mkdir(parents=True)
    sentinel = path / "keep.txt"
    sentinel.write_text("keep")
    host = _host(tmp_path)

    async def unexpected_authentication(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Authentication must not start for an unreplaceable session path")

    monkeypatch.setattr("mindroom.desktop.session.resolve_desktop_login_method", unexpected_authentication)

    with pytest.raises(NativeProtocolError, match="regular file"):
        asyncio.run(
            host.handle(
                _request("login", homeserver="https://example.org", user_id="@desktop:example.org", replace=True),
            ),
        )

    assert sentinel.read_text() == "keep"


def test_host_start_control_and_shutdown(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)

    _seed_config(tmp_path)
    config = _account_status(host)["config"]
    assert (config["state"], config["revision"], config["enabled"]) == ("ready", 1, True)
    asyncio.run(host.handle(_request("start")))
    asyncio.run(host.handle(_request("grant_control", duration_seconds=600)))
    asyncio.run(host.handle(_request("revoke_control")))
    asyncio.run(host.shutdown())

    assert runtime.grants == [600]
    assert runtime.revoked == 1
    assert runtime.stopped == 1


def test_host_grants_only_a_timed_saved_apps_lease_or_the_computer_until_revoked(tmp_path: Path) -> None:
    """The native channel offers main's timed lease and the app's one full-control form, and nothing between."""
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path)
    asyncio.run(host.handle(_request("start")))

    asyncio.run(host.handle(_request("grant_control", duration_seconds=60)))
    asyncio.run(host.handle(_request("grant_control", until_revoked=True, scope="computer")))
    for parameters in (
        {},
        {"scope": "computer"},
        {"until_revoked": True},
        {"duration_seconds": 60, "scope": "computer"},
        {"until_revoked": False, "scope": "computer"},
        {"until_revoked": 1, "scope": "computer"},
        {"until_revoked": True, "scope": "computer", "duration_seconds": 60},
        {"until_revoked": True, "scope": "apps"},
        {"until_revoked": True, "scope": None},
        {"duration_seconds": 60, "full_control": True},
    ):
        with pytest.raises(NativeProtocolError, match="missing or unsupported") as refused:
            asyncio.run(host.handle(_request("grant_control", **parameters)))
        assert refused.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError, match="range"):
        asyncio.run(host.handle(_request("grant_control", duration_seconds=3601)))

    assert runtime.grants == [60, "computer"]
    assert _account_status(host)["authority"]["control_scope"] == "saved_apps"
    removed = {
        "v": NATIVE_PROTOCOL_VERSION,
        "request_id": str(uuid4()),
        "action": "reset_emergency_stop",
        "parameters": {},
    }
    with pytest.raises(NativeProtocolError, match="action is unsupported"):
        parse_native_request(json.dumps(removed).encode())


@pytest.mark.parametrize(
    ("cause", "code", "guidance"),
    [
        (ssl.SSLCertVerificationError(1, "certificate verify failed"), "tls_certificate_error", "certificate"),
        (aiohttp.ClientConnectionError("connection closed"), "connection_failed", "network"),
        (TimeoutError(), "connection_failed", "network"),
    ],
)
def test_start_failure_preserves_transport_cause_and_saved_setup(
    tmp_path: Path,
    cause: Exception,
    code: str,
    guidance: str,
) -> None:
    """Nested transport failures must not tell an already paired user to pair again."""

    class FailingRuntime(FakeRuntime):
        async def start(self) -> None:
            try:
                try:
                    raise cause  # noqa: TRY301 - Reproduce the transport's chained exception.
                except Exception as exc:
                    raise nio.LocalProtocolError("durable HTTP connection retries exhausted") from exc
            except nio.LocalProtocolError as exc:
                raise OlmToDeviceError(
                    "Matrix device-key query failed: durable HTTP connection retries exhausted",
                ) from exc

    host = _host(tmp_path, FailingRuntime())
    _seed_config(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()
    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("start")))

    assert caught.value.code == code
    assert guidance in (caught.value.recovery or "").lower()
    assert "pairing" not in (caught.value.recovery or "").lower()
    assert caught.value.retryable
    assert path.read_bytes() == original
    assert _account_status(host)["bridge"]["state"] == "stopped"


@pytest.mark.asyncio
async def test_external_setup_does_not_change_running_authority(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path)
    await host.handle(_request("start"))
    path = native_config_path(_account_root(tmp_path))
    original = load_native_config(path)
    save_native_config(path, original.with_allowed_apps(["com.example.Other"]), expected_revision=original.revision)
    assert _account_status(host)["config"]["allowed_app_ids"] == ["com.example.Editor"]
    await host.handle(_request("stop"))
    assert _account_status(host)["config"]["allowed_app_ids"] == ["com.example.Other"]


def test_host_status_returns_persisted_browser_settings(tmp_path: Path) -> None:
    executable = tmp_path / "browser"
    executable.touch()
    profile = tmp_path / "profile"
    profile.mkdir()
    payload = _config_payload()
    payload["browser"] = {
        "enabled": True,
        "executable_path": str(executable),
        "profile_dir": str(profile),
        "timeout_seconds": 90,
    }
    host = _host(tmp_path, FakeRuntime())

    _seed_config(tmp_path, payload)

    browser = cast("dict[str, object]", _account_status(host)["browser"])
    assert browser["configured"] is True
    assert browser["executable_path"] == str(executable)
    assert browser["profile_dir"] == str(profile)


def test_app_edit_rejects_corrupt_journal_without_altering_config(tmp_path: Path) -> None:
    host = _host(tmp_path)
    config_path = native_config_path(_account_root(tmp_path))
    _seed_config(tmp_path)
    original_config = config_path.read_bytes()
    journal_path = _account_root(tmp_path) / "desktop_bridge" / "commands.sqlite3"
    journal_path.write_bytes(b"corrupt")
    journal_path.chmod(0o600)

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(
            host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=["com.example.Other"])),
        )

    assert caught.value.code == "invalid_request"
    assert config_path.read_bytes() == original_config
    assert _account_status(host)["config"]["revision"] == 1


def test_app_edit_preserves_journal(tmp_path: Path) -> None:
    host = _host(tmp_path)
    _seed_config(tmp_path)
    journal_path = _account_root(tmp_path) / "desktop_bridge" / "commands.sqlite3"
    journal = DesktopCommandJournal.load(
        journal_path,
        controller_key='["@controller:example.org", "DEVICE", "key"]',
    )
    journal.close()
    original_journal = journal_path.read_bytes()

    result = asyncio.run(
        host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=["com.example.Other"])),
    )

    assert _result_account(result)["config"]["revision"] == 2
    assert _result_account(result)["config"]["allowed_app_ids"] == ["com.example.Other"]
    assert journal_path.read_bytes() == original_journal


def test_set_allowed_apps_preserves_connection_and_other_settings(tmp_path: Path) -> None:
    host = _host(tmp_path)
    payload = _config_payload()
    payload["capture"] = {"max_screenshot_width": 1200, "jpeg_quality": 65}
    _seed_config(tmp_path, payload)
    original = load_native_config(native_config_path(_account_root(tmp_path))).to_payload()

    result = asyncio.run(
        host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=["com.example.Other"])),
    )

    saved = load_native_config(native_config_path(_account_root(tmp_path))).to_payload()
    assert saved == original | {"revision": 2, "allowed_app_ids": ["com.example.Other"]}
    assert _result_account(result)["config"]["allowed_app_ids"] == ["com.example.Other"]
    with pytest.raises(NativeProtocolError, match="changed"):
        asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=[])))
    assert load_native_config(native_config_path(_account_root(tmp_path))).to_payload() == saved


def test_local_access_save_is_scoped_and_other_saves_preserve_it(tmp_path: Path, empty_selected_root: Path) -> None:
    host = _host(tmp_path)
    _seed_config(tmp_path)
    before = load_native_config(native_config_path(_account_root(tmp_path))).to_payload()
    response = asyncio.run(host.handle(_local_access_request(1, [str(empty_selected_root)], enabled=True)))
    assert _result_account(response)["config"]["file_roots"] == [str(empty_selected_root.resolve())]
    assert _result_account(response)["config"]["shell_enabled"] is True
    default_controller_key = controller_journal_key(PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"))
    assert _result_account(response)["shell"] == {
        "enabled": True,
        "ready": False,
        "pending": None,
        "auto_approve_remaining_seconds": 0,
        "auto_approve_until_revoked": False,
        "active_request_id": None,
        "handles": [],
        "controllers": {
            default_controller_key: {
                "auto_approve_remaining_seconds": 0,
                "auto_approve_until_revoked": False,
            },
        },
    }
    assert type(_result_account(response)["shell"]["auto_approve_remaining_seconds"]) is int
    assert load_native_config(native_config_path(_account_root(tmp_path))).to_payload() == before | {
        "revision": 2,
        "files": {"roots": [str(empty_selected_root.resolve())]},
        "shell": {"enabled": True},
    }
    # A disappeared saved root must not block unrelated edits.
    empty_selected_root.rmdir()
    asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=2, allowed_app_ids=[])))
    browser = {"enabled": False, "executable_path": None}
    asyncio.run(host.handle(_request("set_browser_config", expected_revision=3, browser=browser)))
    saved = load_native_config(native_config_path(_account_root(tmp_path)))
    assert saved.files.roots == (empty_selected_root.resolve(),)
    assert saved.shell.enabled is True
    unchanged = native_config_path(_account_root(tmp_path)).read_bytes()
    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_local_access_request(3, [], enabled=False)))
    assert caught.value.code == "revision_conflict"
    assert native_config_path(_account_root(tmp_path)).read_bytes() == unchanged


def test_removing_last_controller_clears_local_access_before_new_pairing(
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    host = _host(tmp_path)
    _seed_config(tmp_path)
    asyncio.run(host.handle(_local_access_request(1, [str(empty_selected_root)], enabled=True)))
    key = controller_journal_key(PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"))
    asyncio.run(host.handle(_request("remove_controller", expected_revision=2, controller_key=key)))
    asyncio.run(host.handle(_upsert_request(3, PinnedMatrixDevice("@other:example.org", "OTHER", "other-key"))))
    saved = load_native_config(native_config_path(_account_root(tmp_path)))
    assert [entry.controller.user_id for entry in saved.controllers] == ["@other:example.org"]
    assert saved.files.roots == ()
    assert saved.shell.enabled is False


def test_local_access_edit_validates_only_new_roots(tmp_path: Path) -> None:
    host = _host(tmp_path)
    saved_root = tmp_path / "saved"
    saved_root.mkdir()
    _seed_config(tmp_path)
    asyncio.run(host.handle(_local_access_request(1, [str(saved_root)], enabled=False)))
    saved_root.rmdir()
    asyncio.run(host.handle(_local_access_request(2, [str(saved_root.resolve())], enabled=True)))
    saved = load_native_config(native_config_path(_account_root(tmp_path)))
    assert saved.files.roots == (saved_root.resolve(),)
    assert saved.shell.enabled is True
    with pytest.raises(NativeProtocolError, match="existing directory"):
        asyncio.run(host.handle(_local_access_request(3, [str(tmp_path / "missing")], enabled=True)))
    assert load_native_config(native_config_path(_account_root(tmp_path))) == saved


def test_set_local_access_requires_saved_config_stopped_bridge_and_exact_fields(tmp_path: Path) -> None:
    host = _host(tmp_path)
    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_local_access_request(0, [], enabled=True)))
    assert caught.value.code == "configuration_missing"
    _seed_config(tmp_path)
    unchanged = native_config_path(_account_root(tmp_path)).read_bytes()
    for request in (
        _request("set_local_access", expected_revision=1, files={"roots": []}),
        _local_access_request(1, [], enabled="yes"),
        _local_access_request(1, ["relative"], enabled=False),
    ):
        with pytest.raises(NativeProtocolError) as caught:
            asyncio.run(host.handle(request))
        assert caught.value.code == "invalid_request"
    extra = _local_access_request(1, [], enabled=True)
    extra.parameters["allowed_app_ids"] = []
    with pytest.raises(NativeProtocolError, match="missing or unsupported"):
        asyncio.run(host.handle(extra))
    host._slots.accounts[_ACCOUNT_KEY].runtime = FakeRuntime()
    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_local_access_request(1, [], enabled=True)))
    assert caught.value.code == "busy"
    assert native_config_path(_account_root(tmp_path)).read_bytes() == unchanged


def test_folder_only_config_starts_without_app_selection(tmp_path: Path, empty_selected_root: Path) -> None:
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    assert _result_account(asyncio.run(host.handle(_request("start"))))["bridge"]["state"] == "observe_only"


@pytest.fixture
def bridge_transport(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Accept the pinned controller and capture encrypted bridge responses."""
    monkeypatch.setattr("mindroom.desktop.bridge.authenticated_sender_matches", lambda *_args: True)
    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", AsyncMock())
    send = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.bridge.send_encrypted_to_device", send)
    return send


@dataclass
class _OfflineMatrix:
    """The fake owner every offline run opens, and the session deps that open it."""

    owner: FakeMatrixOwner
    deps: DesktopBridgeSessionDeps

    def runtime(self, runtime_paths: RuntimePaths, config: NativeDesktopConfig) -> _NativeBridgeRuntime:
        return _NativeBridgeRuntime(runtime_paths, config, self.deps)

    def bridge(self) -> DesktopBridge:
        """Return the started bridge from its one registered admission callback."""
        [admit] = self.owner.client.to_device_callbacks
        return admit.func.__self__


@pytest.fixture
def offline_runtime_session(
    monkeypatch: pytest.MonkeyPatch,
    login_environment: AsyncMock,  # noqa: ARG001 - its capture replaces the login shell for every offline run
) -> _OfflineMatrix:
    """Start the native runtime without Matrix, and fail if it builds the GUI provider."""
    owner = FakeMatrixOwner()

    def forbidden_gui_provider(**_kwargs: object) -> None:
        pytest.fail("GUI provider constructed without application access")

    session = DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token")
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", lambda _path: session)
    monkeypatch.setattr("mindroom.desktop.bridge_session.LocalDesktopProvider", forbidden_gui_provider)
    return _OfflineMatrix(owner, offline_session_deps(owner))


@pytest.mark.asyncio
async def test_running_bridge_reports_the_session_it_opened_not_a_later_saved_login(
    tmp_path: Path,
    offline_runtime_session: _OfflineMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A login saved while access runs names nobody the running bridge serves, so status keeps naming the opened one."""
    host, _bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch)
    replaced = DesktopMatrixSession("https://other.example.org", "@other:example.org", "REPLACED", "secret-token")
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", lambda _path: replaced)

    def identity() -> tuple[object, ...]:
        pairing = cast("dict[str, object]", _account_status(host)["pairing"])
        return pairing["session_state"], pairing["homeserver"], pairing["user_id"], pairing["device_id"]

    assert identity() == ("ready", "https://example.org", "@desktop:example.org", "LOCAL")
    await host.handle(_request("stop"))
    assert identity() == ("invalid", None, None, None)
    assert _account_status(host)["bridge"]["last_error"]["code"] == "session_conflict"


def _offline_host(tmp_path: Path, offline: _OfflineMatrix) -> _NativeDesktopHost:
    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub  # noqa: PLC0415

    hub = BrowserExtensionHub()
    return _NativeDesktopHost(
        _device_paths(tmp_path),
        helper_version="1.2.3",
        dependencies=_NativeHostDependencies(
            runtime_factory=lambda paths, config: _NativeBridgeRuntime(
                paths,
                config,
                offline.deps,
                extension_hub=hub,
            ),
            extension_hub=hub,
        ),
    )


@pytest.mark.asyncio
async def test_native_status_matches_v2_golden(
    tmp_path: Path,
    offline_runtime_session: _OfflineMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mindroom.desktop.native_protocol.socket.gethostname", lambda: "fixture-computer.local")
    monkeypatch.setattr("mindroom.desktop.native_protocol.sys.platform", "darwin")
    monkeypatch.setattr("platform.mac_ver", lambda: ("13.6", ("", "", ""), ""))
    monkeypatch.setattr("mindroom.desktop.browser_extension_hub.bundled_browser_extension_version", lambda: "1.2.3")
    monkeypatch.setattr("mindroom.desktop.native_host._browser_runtime_available", lambda _: True)
    perms = _mock_macos_permissions(monkeypatch)
    perms["ax"] = True
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", load_desktop_session)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopShell", partial(DesktopShell, clock=lambda: 1_000.0))
    fixed_uuid = UUID("00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr("mindroom.desktop.shell.uuid", SimpleNamespace(uuid4=lambda: fixed_uuid))

    scenarios = {"zero_accounts": _offline_host(tmp_path, offline_runtime_session).status()}
    running = _config_payload() | {"allowed_app_ids": [], "files": {"roots": []}, "shell": {"enabled": True}}
    _seed_config(tmp_path, running | {"pairing_id": "fixture-pairing"})
    _seed_config(
        tmp_path,
        _config_payload() | {"enabled": False},
        account_key=desktop_account_key(
            "https://example.org",
            "@other:example.org",
        ),
    )
    save_desktop_session(
        _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "fixture-token"),
    )
    host = _offline_host(tmp_path, offline_runtime_session)
    try:
        bridge = await _start_shell_bridge(host, offline_runtime_session)
        scenarios["multiple_accounts"] = host.status()
        assert bridge.shell is not None
        request = DesktopShellRequest(
            "fixture-request",
            "@person:example.org",
            "assistant",
            "pwd",
            "/fixture-home/work",
            1_060_000,
            controller_key=controller_journal_key(PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")),
        )
        execution = asyncio.create_task(bridge.shell.execute(request))
        try:
            await _wait_for_native_pending(host)
            scenarios["pending_shell_approval"] = host.status()
        finally:
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)
    finally:
        await host.shutdown()

    fixture = Path(__file__).parent / "fixtures" / "desktop_native_status_v2.json"
    actual = {"protocol_version": host.hello()["protocol_version"], "scenarios": scenarios}
    assert actual == json.loads(fixture.read_text(encoding="utf-8"))


async def _shell_host(
    tmp_path: Path,
    offline: _OfflineMatrix,
    monkeypatch: pytest.MonkeyPatch,
    *,
    browser: bool = False,
) -> tuple[_NativeDesktopHost, DesktopBridge]:
    """Configure and start a real shell session, returning the host and its hand-driven bridge."""
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    payload = _config_payload() | {"allowed_app_ids": [], "files": {"roots": []}, "shell": {"enabled": True}}
    cast("dict[str, object]", payload["browser"])["enabled"] = browser
    _seed_config(tmp_path, payload)
    host = _offline_host(tmp_path, offline)
    return host, await _start_shell_bridge(host, offline)


async def _start_shell_bridge(host: _NativeDesktopHost, offline: _OfflineMatrix) -> DesktopBridge:
    """Start the configured shell session through the native channel and return its hand-driven bridge."""
    await host.handle(_request("start"))
    return offline.bridge()


def _bridge_event(
    action: str,
    parameters: dict[str, object],
    *,
    request_id: str,
    sequence: int,
) -> AuthenticatedToDeviceEvent:
    now_ms = round(time.time() * 1000)
    content = DesktopCommand(
        request_id,
        "session",
        sequence,
        now_ms,
        now_ms + 60_000,
        action,
        "@person:example.org",
        "assistant",
        parameters,
    ).to_content()
    return AuthenticatedToDeviceEvent(
        source={"content": content},
        sender="@controller:example.org",
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice("@controller:example.org", "DEVICE", "curve-key", "key"),
    )


def _shell_event(
    command: str,
    cwd: Path,
    *,
    request_id: str = "shell-1",
    sequence: int = 1,
    timeout_seconds: int = 30,
) -> AuthenticatedToDeviceEvent:
    return _bridge_event(
        "run_shell",
        {
            "command": command,
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "shell_protocol": DESKTOP_SHELL_PROTOCOL_VERSION,
        },
        request_id=request_id,
        sequence=sequence,
    )


async def _wait_for_native_pending(host: _NativeDesktopHost) -> dict[str, object]:
    # Allow the journal and shell lane a few seconds to reach approval on a loaded test machine.
    for _ in range(1000):
        pending = _account_status(host)["shell"]["pending"]
        if pending is not None:
            return pending
        await asyncio.sleep(0.005)
    pytest.fail("shell approval never reached native status")


@pytest.mark.asyncio
async def test_native_decision_runs_exact_pending_shell_command_once(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch)
    event = _shell_event("printf ran >> marker", tmp_path)
    await bridge.on_to_device_event(event)
    execution = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    pending = await _wait_for_native_pending(host)
    assert {key: pending[key] for key in ("request_id", "requester_id", "agent_name", "command", "cwd")} == {
        "request_id": "shell-1",
        "requester_id": "@person:example.org",
        "agent_name": "assistant",
        "command": "printf ran >> marker",
        "cwd": str(tmp_path),
    }
    approval_id = pending["approval_id"]
    options = {"approved": True, "auto_approve_seconds": 0}
    decision = {"approval_id": approval_id, **options}
    for key in ("approval_id", "command_id"):
        with pytest.raises(NativeProtocolError, match=r"^No matching pending shell command\.$") as caught:
            await host.handle(_request("decide_shell", **(options | {key: pending["request_id"]})))
        assert caught.value.code == "shell_denied"
    for parameters in (
        options,
        decision | {"command_id": approval_id},
        decision | {"approval_id": ""},
        options | {"command_id": " "},
        decision | {"approved": "true"},
        decision | {"auto_approve_seconds": 30},
        decision | {"auto_approve_seconds": True},
        decision | {"approved": False, "auto_approve_seconds": 60},
        {"approval_id": approval_id, "approved": True},
        decision | {"auto_approve_seconds": 60, "auto_approve_until_revoked": True},
        decision | {"approved": False, "auto_approve_until_revoked": True},
        decision | {"auto_approve_until_revoked": 1},
        decision | {"extra": True},
    ):
        with pytest.raises(NativeProtocolError) as caught:
            await host.handle(_request("decide_shell", **parameters))
        assert caught.value.code == "invalid_request"
    assert _account_status(host)["shell"]["pending"] == pending
    assert not (tmp_path / "marker").exists()

    await host.handle(_request("decide_shell", **decision))
    await execution
    await bridge._deliver_pending()
    assert (tmp_path / "marker").read_text() == "ran"
    completed = bridge_transport.await_args.kwargs["content"]
    assert completed["result"]["exit_code"] == 0
    with pytest.raises(NativeProtocolError) as caught:
        await host.handle(_request("decide_shell", **decision))
    assert caught.value.code == "shell_denied"
    assert _account_status(host)["shell"]["auto_approve_remaining_seconds"] == 0

    stopped = await host.handle(_request("stop"))
    assert _result_account(stopped)["bridge"]["state"] == "stopped"
    assert _result_account(stopped)["shell"]["pending"] is None
    with pytest.raises(NativeProtocolError) as caught:
        await host.handle(_request("decide_shell", **decision))
    assert caught.value.code == "not_running"

    restarted = await _start_shell_bridge(host, offline_runtime_session)
    await restarted.on_to_device_event(event)
    await restarted._execute_pending(shell_starts=True)
    await restarted._deliver_pending()
    assert bridge_transport.await_args.kwargs["content"] == completed
    assert (tmp_path / "marker").read_text() == "ran"
    await host.shutdown()


@pytest.mark.asyncio
async def test_native_shell_grant_is_local_bounded_and_revocable(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch)
    for parameters in (
        {"duration_seconds": 59},
        {"duration_seconds": 3601},
        {"duration_seconds": True},
        {"duration_seconds": "900"},
        {"until_revoked": False},
        {"until_revoked": 1},
        {"duration_seconds": 900, "until_revoked": True},
        {},
    ):
        with pytest.raises(NativeProtocolError) as caught:
            await host.handle(_request("grant_shell", **parameters))
        assert caught.value.code == "invalid_request"
    granted = await host.handle(_request("grant_shell", duration_seconds=900))
    assert _result_account(granted)["shell"]["auto_approve_remaining_seconds"] == 900
    await bridge.on_to_device_event(_shell_event("printf granted > granted", tmp_path))
    await bridge._execute_pending(shell_starts=True)
    assert (tmp_path / "granted").read_text() == "granted"

    revoked = await host.handle(_request("revoke_shell"))
    assert _result_account(revoked)["shell"]["auto_approve_remaining_seconds"] == 0
    await bridge.on_to_device_event(_shell_event("touch after-revoke", tmp_path, request_id="shell-2", sequence=2))
    execution = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    await _wait_for_native_pending(host)
    assert not (tmp_path / "after-revoke").exists()
    await host.handle(_request("revoke_shell"))
    await execution
    await bridge._deliver_pending()
    assert "did not run" in bridge_transport.await_args.kwargs["content"]["error"]
    assert not (tmp_path / "after-revoke").exists()

    forever = await host.handle(_request("grant_shell", until_revoked=True))
    assert _result_account(forever)["shell"]["auto_approve_until_revoked"] is True
    assert _result_account(forever)["shell"]["auto_approve_remaining_seconds"] == 0
    await bridge.on_to_device_event(_shell_event("printf kept > kept", tmp_path, request_id="shell-3", sequence=3))
    await bridge._execute_pending(shell_starts=True)
    assert (tmp_path / "kept").read_text() == "kept"
    revoked = await host.handle(_request("revoke_shell"))
    assert _result_account(revoked)["shell"]["auto_approve_until_revoked"] is False
    await host.shutdown()


@pytest.mark.asyncio
async def test_native_status_lists_handles_and_can_kill_one(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch)
    await host.handle(_request("grant_shell", duration_seconds=60))
    pid_file = tmp_path / "leader.pid"
    command = f"echo $$ > {pid_file}; sleep 30"
    event = _shell_event(command, tmp_path, timeout_seconds=1)
    try:
        await bridge.on_to_device_event(event)
        await bridge._execute_pending(shell_starts=True)
        await bridge._deliver_pending()
        handle = bridge_transport.await_args.kwargs["content"]["result"]["handle"]
        [entry] = _account_status(host)["shell"]["handles"]
        assert {key: entry[key] for key in ("handle", "requester_id", "agent_name", "command_preview", "state")} == {
            "handle": handle,
            "requester_id": "@person:example.org",
            "agent_name": "assistant",
            "command_preview": command,
            "state": "running",
        }
        assert entry["elapsed_seconds"] >= 1
        for parameters, code in (({}, "invalid_request"), ({"handle": ""}, "invalid_request")):
            with pytest.raises(NativeProtocolError) as caught:
                await host.handle(_request("kill_shell_handle", **parameters))
            assert caught.value.code == code
        with pytest.raises(NativeProtocolError) as caught:
            await host.handle(_request("kill_shell_handle", handle="shell:missing"))
        assert caught.value.code == "shell_denied"

        killed = await host.handle(_request("kill_shell_handle", handle=handle))
        assert [entry["handle"] for entry in _result_account(killed)["shell"]["handles"]] == [handle]
        leader = int(pid_file.read_text())
        for _ in range(400):
            try:
                os.kill(leader, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.005)
        else:
            pytest.fail("locally killed handle kept running")
        # The handle stays, so the agent's next check learns the person at the computer killed it.
        for _ in range(400):
            [entry] = _account_status(host)["shell"]["handles"]
            if entry["state"] != "running":
                break
            await asyncio.sleep(0.005)
        assert entry["state"] == "killed"
    finally:
        if pid_file.exists() and pid_file.read_text().strip():
            with suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
    await host.shutdown()


@pytest.mark.asyncio
async def test_native_status_reports_a_remotely_started_browser_session_as_connected(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Status follows the provider's live session and extension hub state."""
    host, bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch, browser=True)
    browser = cast("_LocalPlaywrightDesktopBrowser", bridge.browser_provider)
    running = False

    async def fake_execute(action: str, _parameters: dict[str, object]) -> object:
        nonlocal running
        if action == "start":
            running = True
        elif action == "stop":
            running = False
        return SimpleNamespace(payload={"running": running, "status": "ok"}, image=None)

    monkeypatch.setattr(browser, "execute", fake_execute)
    monkeypatch.setattr(type(browser), "running", property(lambda _self: running))
    assert _account_status(host)["browser"]["extension"] == "disconnected"
    assert _account_status(host)["browser"]["stable_targeting"] is True

    # A lease holder's remote browser start runs on the bridge's provider, not through connect_browser.
    await browser.execute("start", {})
    assert _account_status(host)["browser"]["extension"] == "connected"

    await browser.execute("stop", {})
    assert _account_status(host)["browser"]["extension"] == "disconnected"
    await host.shutdown()
    await host._extension_hub.stop()


class _RecordingOutput(io.BytesIO):
    """Record each native response with the shell's active command at the moment it is written."""

    def __init__(self, shell: DesktopShell) -> None:
        super().__init__()
        self.shell = shell
        self.responses: list[tuple[dict[str, object], object]] = []
        self.two_replies_written = asyncio.Event()

    def write(self, data: Buffer, /) -> int:
        for line in bytes(data).splitlines():
            message = json.loads(line)
            if message["type"] == "response":
                self.responses.append((message, self.shell.status()["active_request_id"]))
                if len(self.responses) == 2:
                    self.two_replies_written.set()
        return super().write(data)


@pytest.mark.asyncio
async def test_revoke_shell_keeps_native_channel_responsive_while_command_stops(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, bridge = await _shell_host(tmp_path, offline_runtime_session, monkeypatch)
    shell = cast("DesktopShell", bridge.shell)
    await host.handle(_request("grant_shell", duration_seconds=60))
    script = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path('child.pid').write_text(str(os.getpid())); "
        "time.sleep(3600)"
    )
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} >/dev/null 2>&1 & wait"
    event = _shell_event(command, tmp_path)
    await bridge.on_to_device_event(event)
    execution = asyncio.create_task(bridge._execute_pending(shell_starts=True))
    pid_file = tmp_path / "child.pid"
    output = _RecordingOutput(shell)
    terminate = ManagedProcess.terminate_tree

    async def terminate_after_two_replies(
        self: ManagedProcess,
        *,
        grace_period: float = 0.5,
        whole_group: bool = False,
    ) -> bool:
        # Termination may only finish once revoke and status replied, however slowly they are written.
        # A revoke that waited for the command to stop would never reply; the stream's deadline then
        # fails the test, and the bound lets termination still run so cleanup stops the child.
        with suppress(TimeoutError):
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await output.two_replies_written.wait()
        return await terminate(self, grace_period=grace_period, whole_group=whole_group)

    monkeypatch.setattr(ManagedProcess, "terminate_tree", terminate_after_two_replies)
    try:
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while not (pid_file.exists() and pid_file.read_text()):  # noqa: ASYNC110 - a real child writes it
                await asyncio.sleep(0.005)
        child = int(pid_file.read_text())
        records = b"".join(_wire_record(action) for action in ("revoke_shell", "status", "stop"))
        await asyncio.wait_for(
            _serve_native_stream(host, input_stream=io.BytesIO(records), output_stream=output),
            timeout=SETTLE_TIMEOUT_SECONDS,
        )
        await asyncio.wait_for(execution, timeout=SETTLE_TIMEOUT_SECONDS)
        (revoked, revoke_active), (status, status_active), (stopped, _) = output.responses
        # Both replies precede the end of termination, so the command is still active when each is written.
        assert (revoke_active, status_active) == ("shell-1", "shell-1")
        assert revoked["ok"] is True
        assert _result_account(status["result"])["shell"]["auto_approve_remaining_seconds"] == 0
        assert stopped["ok"] is True
        assert _result_account(stopped["result"])["bridge"]["state"] == "stopped"
        restarted = await _start_shell_bridge(host, offline_runtime_session)
        await restarted.on_to_device_event(event)
        await restarted._deliver_pending()
        assert "was stopped" in bridge_transport.await_args.kwargs["content"]["error"]
        await host.shutdown()
        await _wait_until_gone(child)
    finally:
        if pid_file.exists() and pid_file.read_text():
            with suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


@pytest.mark.parametrize(
    ("action", "parameters", "call"),
    [
        (
            "decide_shell",
            {"approval_id": "approval:1", "approved": False, "auto_approve_seconds": 0},
            {
                "approval_id": "approval:1",
                "approved": False,
                "auto_approve_seconds": 0,
                "auto_approve_until_revoked": False,
            },
        ),
        (
            "decide_shell",
            {
                "command_id": "approval:1",
                "approved": True,
                "auto_approve_seconds": 0,
                "auto_approve_until_revoked": True,
            },
            {
                "approval_id": "approval:1",
                "approved": True,
                "auto_approve_seconds": 0,
                "auto_approve_until_revoked": True,
            },
        ),
        ("grant_shell", {"duration_seconds": 60}, {"duration_seconds": 60, "until_revoked": False}),
        ("grant_shell", {"until_revoked": True}, {"duration_seconds": None, "until_revoked": True}),
        ("revoke_shell", {}, {}),
        ("kill_shell_handle", {"handle": "shell:0123abcd"}, {"handle": "shell:0123abcd"}),
    ],
)
def test_shell_controls_bypass_lifecycle_lock_and_require_running_bridge(
    tmp_path: Path,
    action: str,
    parameters: dict[str, object],
    call: dict[str, object],
) -> None:
    async def scenario() -> list[tuple[str, dict[str, object]]]:
        runtime = FakeRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        with pytest.raises(NativeProtocolError) as caught:
            await host.handle(_request(action, **parameters))
        assert caught.value.code == "not_running"
        await host.handle(_request("start"))
        await host._setup_lock.acquire()
        try:
            await asyncio.wait_for(host.handle(_request(action, **parameters)), timeout=0.1)
        finally:
            host._setup_lock.release()
        await host.shutdown()
        return runtime.shell_calls

    assert asyncio.run(scenario()) == [(action, call)]


def _folder_config(root: Path, *, shell_enabled: bool = False) -> NativeDesktopConfig:
    payload = _config_payload() | {
        "allowed_app_ids": [],
        "files": {"roots": [str(root)]},
        "shell": {"enabled": shell_enabled},
    }
    return NativeDesktopConfig.from_payload(payload)


@pytest.mark.asyncio
async def test_runtime_starts_folder_and_shell_access_without_gui_provider(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    config = _folder_config(empty_selected_root, shell_enabled=True)
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), config)
    await runtime.start()
    status = runtime.status()
    assert status["gui_available"] is False
    assert [folder["path"] for folder in status["file_roots"]] == [str(empty_selected_root)]
    assert status["shell"]["enabled"] is True
    await runtime.stop()
    assert offline_runtime_session.owner.closes == 1
    assert runtime.status()["gui_mode"] == "stopped"


@pytest.mark.asyncio
async def test_local_cdp_disconnect_does_not_reconnect_for_remote_observation(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native Disconnect is not an agent Stop; only native Connect lifts it."""
    config = _folder_config(empty_selected_root).with_browser_config(
        {"enabled": True, "mode": "cdp", "cdp_url": "ws://127.0.0.1:9222"},
    )
    page = _FakePage(url="https://example.org/user")
    context = _FakeContext([page])
    manager = _FakePlaywrightManager(cdp_browser=_FakeBrowser([context]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), config)
    await runtime.start()

    async def observe(action: str, sequence: int, **params: object) -> DesktopResponse:
        request_id = f"cdp-read-{sequence}"
        await offline_runtime_session.bridge().on_to_device_event(
            _bridge_event(
                "browser_observe",
                {"browser_action": action, "browser_parameters": params},
                request_id=request_id,
                sequence=sequence,
            ),
        )
        return await _reply(bridge_transport, request_id)

    try:
        await runtime.connect_browser()
        [tab] = (await observe("tabs", 1)).result["tabs"]
        await runtime.disconnect_browser()
        manager.cdp_browser = _FakeBrowser([context])
        offline = await observe("tabs", 2)
        assert offline.ok
        assert offline.result["running"] is False
        assert offline.result["tabs"] == []
        assert not (await observe("snapshot", 3, targetId=tab["targetId"])).ok
        assert len(manager.cdp_calls) == 1
        assert not page.is_closed()
        await runtime.connect_browser()
        [tab] = (await observe("tabs", 4)).result["tabs"]
        assert (await observe("snapshot", 5, targetId=tab["targetId"])).ok
        assert len(manager.cdp_calls) == 2
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_native_access_restart_keeps_local_cdp_refusal(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing the native provider cannot make a surviving quarantined Chrome tab readable."""
    config = _folder_config(empty_selected_root).with_browser_config(
        {"enabled": True, "mode": "cdp", "cdp_url": "ws://127.0.0.1:9222/devtools/browser/stable"},
    )
    _seed_config(tmp_path, config.to_payload())
    page = _FakePage(url="https://example.org/user")
    context = _FakeContext([page])
    manager = _FakePlaywrightManager(cdp_browser=_FakeBrowser([context]))
    monkeypatch.setattr("mindroom.desktop.local_browser._async_playwright", lambda: manager)
    monkeypatch.setattr(
        "mindroom.desktop.native_host._NativeBridgeRuntime",
        partial(_NativeBridgeRuntime, deps=offline_runtime_session.deps),
    )
    host = _host(tmp_path)

    async def commit_without_blanking(url: str, **_kwargs: object) -> None:
        if url == "about:blank":
            msg = "Could not blank the tab"
            raise RuntimeError(msg)
        page.url = "http://127.0.0.1/refused"

    monkeypatch.setattr(page, "goto", commit_without_blanking)
    try:
        await host.handle(_request("start"))
        await host.handle(_request("browser_connect"))
        browser = cast("_LocalPlaywrightDesktopBrowser", offline_runtime_session.bridge().browser_provider)
        [entry] = (await browser.execute("tabs", {})).payload["tabs"]
        with pytest.raises(PlaywrightBrowserError, match="redirected to a destination blocked"):
            await browser.execute(
                "navigate",
                {"targetId": entry["targetId"], "targetUrl": "https://93.184.216.34/redirect", "settleMs": 0},
            )
        await host.handle(_request("stop"))
        manager.cdp_browser = _FakeBrowser([context])
        await host.handle(_request("start"))
        await host.handle(_request("browser_connect"))
        replacement = cast("_LocalPlaywrightDesktopBrowser", offline_runtime_session.bridge().browser_provider)
        assert replacement is not browser
        inventory = await replacement.execute("tabs", {})
        assert inventory.payload["tabs"] == []
        assert not inventory.authoritative_empty_tabs
        assert not page.is_closed()
    finally:
        await host.handle(_request("stop"))


@pytest.mark.asyncio
async def test_runtime_start_failure_releases_the_matrix_owner(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    (tmp_path / "desktop_bridge" / "commands.sqlite3").mkdir(parents=True)
    config = _folder_config(empty_selected_root, shell_enabled=True)
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), config)
    with pytest.raises(DesktopCommandJournalError):
        await runtime.start()
    assert offline_runtime_session.owner.closes == 1
    assert runtime.status()["gui_mode"] == "stopped"


@pytest.mark.asyncio
@pytest.mark.parametrize("access", [False, True])
async def test_runtime_start_uses_the_saved_cloudflare_access_choice(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    access: bool,
) -> None:
    """A bridge started from the app authenticates through Access only when the saved login chose it."""
    session = DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token", access)
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", lambda _path: session)
    applications = fake_cloudflare_access(monkeypatch)
    open_client = AsyncMock(return_value=offline_runtime_session.owner)
    deps = DesktopBridgeSessionDeps(open_client=open_client, prepare_client=AsyncMock())
    runtime = _NativeBridgeRuntime(runtime_paths(tmp_path), _folder_config(empty_selected_root), deps)
    await runtime.start()
    try:
        [(_, _, headers)] = [call.args for call in open_client.await_args_list]
        if access:
            assert isinstance(headers, CloudflareAccessHeaders)
            assert applications == ["https://example.org"]
        else:
            assert headers is None
            assert applications == []
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_worker_failure_faults_the_runtime_and_releases_its_session(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """A failed worker leaves a faulted status for the app and releases Matrix, folders, and the shell."""
    owner = offline_runtime_session.owner
    owner.source = source = FailingSource()
    config = _folder_config(empty_selected_root, shell_enabled=True)
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), config)
    await runtime.start()
    bridge = offline_runtime_session.bridge()
    source.fail.set()
    await asyncio.wait_for(owner.closed.wait(), SETTLE_TIMEOUT_SECONDS)

    status = runtime.status()
    assert status["gui_mode"] == "faulted"
    assert status["last_error"] == {
        "code": "internal_error",
        "message": "transport failed",
        "recovery": "Stop and restart the desktop bridge.",
        "retryable": True,
    }
    assert owner.client.to_device_callbacks == []
    with pytest.raises(DesktopFilesystemError, match="closed"):
        cast("DesktopFilesystem", bridge.filesystem).list_folders()
    with pytest.raises(DesktopShellError, match="closed"):
        cast("DesktopShell", bridge.shell).grant(60)
    with pytest.raises(ValueError, match="not running"):
        runtime.grant_shell(60)
    await runtime.stop()
    assert runtime.status()["gui_mode"] == "faulted"


def _wire_record(action: str, parameters: dict[str, object] | None = None, *, request_id: str | None = None) -> bytes:
    """Encode one native request record as the app writes it to the helper's private channel."""
    parameters = dict(parameters or {})
    if parameters.get("all") is not True:
        parameters = _request(action, **parameters).parameters
    record = {
        "v": NATIVE_PROTOCOL_VERSION,
        "request_id": request_id or str(uuid4()),
        "action": action,
        "parameters": parameters,
    }
    return json.dumps(record).encode() + b"\n"


async def _native(
    host: _NativeDesktopHost,
    action: str,
    parameters: dict[str, object] | None = None,
) -> dict[str, object]:
    """Send one request through the helper's wire parser, as the app does over its private channel."""
    return await host.handle(parse_native_request(_wire_record(action, parameters)))


def _reply_content(send: AsyncMock, request_id: str) -> dict[str, object] | None:
    for call in send.await_args_list:
        if call.kwargs["content"]["request_id"] == request_id:
            return call.kwargs["content"]
    return None


def _replied(send: AsyncMock, request_id: str) -> bool:
    return _reply_content(send, request_id) is not None


async def _reply(send: AsyncMock, request_id: str) -> DesktopResponse:
    """Wait for the bridge's encrypted reply to one request."""
    for _ in range(1000):
        if (content := _reply_content(send, request_id)) is not None:
            return DesktopResponse.from_content(content)
        await asyncio.sleep(0.01)
    pytest.fail(f"the bridge never answered {request_id}")


@pytest.mark.asyncio
async def test_saved_folder_and_shell_access_run_end_to_end_through_the_native_runtime(  # noqa: PLR0915
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saved access drives the real helper runtime, providers, journal, and shell engine; only Matrix is faked."""
    # A real private session file and loader; only opening Matrix and its sync source stay fake.
    save_desktop_session(
        _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token"),
    )
    monkeypatch.setattr("mindroom.desktop.session.load_desktop_session", load_desktop_session)
    monotonic = [1_000.0]
    monkeypatch.setattr(
        "mindroom.desktop.bridge_session.DesktopShell",
        partial(DesktopShell, monotonic_clock=lambda: monotonic[0]),
    )
    uploaded: list[bytes] = []

    async def upload(_client: object, content: bytes, *, content_type: str, filename: str) -> nio.UploadResponse:
        del content_type, filename
        uploaded.append(content)
        return nio.UploadResponse("mxc://example.org/shell-output")

    monkeypatch.setattr("mindroom.desktop.media.upload_media_bytes", upload)
    root = tmp_path / "selected"
    root.mkdir()
    (root / "note.txt").write_text("known text\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside secret", encoding="utf-8")
    (root / "link").symlink_to(tmp_path / "outside.txt")
    work = tmp_path / "work"
    work.mkdir()
    marker, pids = work / "marker", work / "pids"
    host = _offline_host(tmp_path, offline_runtime_session)
    sequences = count(1)

    async def send(action: str, **parameters: object) -> str:
        sequence = next(sequences)
        request_id = f"{action}-{sequence}"
        await offline_runtime_session.bridge().on_to_device_event(
            _bridge_event(action, parameters, request_id=request_id, sequence=sequence),
        )
        return request_id

    async def call(action: str, **parameters: object) -> DesktopResponse:
        return await _reply(bridge_transport, await send(action, **parameters))

    try:
        await _native(
            host,
            "upsert_controller",
            {"expected_revision": 0}
            | {key: _config_payload()[key] for key in ("controller", "allowed_requester_ids", "allowed_agent_names")},
        )
        access = {"expected_revision": 1, "files": {"roots": [str(root)]}, "shell": {"enabled": True}}
        saved = await _native(host, "set_local_access", access)
        assert _result_account(saved)["config"]["file_roots"] == [str(root.resolve())]
        await _native(
            host,
            "finish_setup",
            {
                "expected_revision": 2,
                "expected_session": {
                    "homeserver": "https://example.org",
                    "user_id": "@desktop:example.org",
                    "device_id": "LOCAL",
                },
            },
        )
        assert _result_account(await _native(host, "start"))["bridge"]["state"] == "observe_only"

        [folder] = (await call("list_folders")).result["folders"]
        assert folder["path"] == str(root.resolve())
        read = await call("read_file", root_id=folder["id"], path="note.txt")
        assert (read.result["text"], read.result["eof"]) == ("known text\n", True)
        for outside in ("../outside.txt", str(tmp_path / "outside.txt"), "link"):
            denied = await call("read_file", root_id=folder["id"], path=outside)
            assert not denied.ok
            assert "outside secret" not in json.dumps(denied.to_content())

        # Nothing runs until the person at the computer approves this exact request.
        once = await send(
            "run_shell",
            command='echo $$ >> pids; printf once >> marker; printf "$MINDROOM_CAPTURED"',
            cwd=str(work),
            shell_protocol=DESKTOP_SHELL_PROTOCOL_VERSION,
        )
        pending = await _wait_for_native_pending(host)
        assert (pending["request_id"], pending["cwd"]) == (once, str(work))
        assert not marker.exists()
        assert not _replied(bridge_transport, once)
        await _native(
            host,
            "decide_shell",
            {"approval_id": pending["approval_id"], "approved": True, "auto_approve_seconds": 0},
        )
        ran = await _reply(bridge_transport, once)
        assert (ran.result["state"], ran.result["exit_code"], ran.result["output"]) == (
            "completed",
            0,
            "from-login-shell",
        )
        assert marker.read_text() == "once"
        receipt = await call("request_status", request_id=once)
        assert (receipt.result["state"], receipt.result["response"]) == ("completed", ran.to_content())

        # Approving once is single use: the next request waits again, and its decision grants a timed lease.
        leased = await send(
            "run_shell",
            command="echo $$ >> pids; printf leased >> marker",
            cwd=str(work),
            shell_protocol=DESKTOP_SHELL_PROTOCOL_VERSION,
        )
        pending = await _wait_for_native_pending(host)
        assert pending["request_id"] == leased
        assert marker.read_text() == "once"
        assert not _replied(bridge_transport, leased)
        await _native(
            host,
            "decide_shell",
            {"command_id": pending["approval_id"], "approved": True, "auto_approve_seconds": 300},
        )
        assert (await _reply(bridge_transport, leased)).result["exit_code"] == 0
        assert marker.read_text() == "onceleased"
        assert _account_status(host)["shell"]["auto_approve_remaining_seconds"] == 300

        # Under the lease, a command that outlives its inline wait becomes a handle whose large output arrives encrypted.
        expected = b"attachment\n" * 8_000
        running = await call(
            "run_shell",
            command="echo $$ >> pids; while [ ! -f release ]; do sleep 0.05; done; yes attachment | head -n 8000",
            cwd=str(work),
            timeout_seconds=1,
            shell_protocol=DESKTOP_SHELL_PROTOCOL_VERSION,
        )
        assert (running.result["state"], running.result["exit_code"]) == ("running", None)
        handle = running.result["handle"]
        (work / "release").touch()
        for _ in range(500):
            checked = await call("check_shell", handle=handle)
            if checked.result["state"] == "completed":
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("shell handle never completed")
        assert (checked.result["exit_code"], checked.result["output"], checked.result["output_bytes"]) == (
            0,
            "",
            len(expected),
        )
        media = EncryptedDesktopMedia.from_content(checked.result["output_attachment"], kind="output_attachment")
        [ciphertext] = uploaded
        assert expected not in ciphertext
        client = AsyncMock(spec=nio.AsyncClient)
        client.download.return_value = nio.DownloadResponse(ciphertext, "application/octet-stream", None)
        assert await download_encrypted_media(client, media, timeout_seconds=1) == expected
        assert (await call("check_shell", handle=handle)).error == "Unknown shell handle."

        # The lease ends on the monotonic clock, and revoking rejects the request waiting after it.
        monotonic[0] += 301
        assert _account_status(host)["shell"]["auto_approve_remaining_seconds"] == 0
        expired = await send(
            "run_shell",
            command="echo $$ >> pids; printf expired >> marker",
            cwd=str(work),
            shell_protocol=DESKTOP_SHELL_PROTOCOL_VERSION,
        )
        assert (await _wait_for_native_pending(host))["request_id"] == expired
        await _native(host, "revoke_shell")
        assert "did not run" in str((await _reply(bridge_transport, expired)).error)
        assert marker.read_text() == "onceleased"

        # Stopping the bridge kills a background handle and its children and removes the private output spool.
        granted = await _native(host, "grant_shell", {"duration_seconds": 60})
        assert _result_account(granted)["shell"]["auto_approve_remaining_seconds"] == 60
        background = await call(
            "run_shell",
            command="sleep 3600 & echo $! >> pids; echo $$ >> pids; wait",
            cwd=str(work),
            timeout_seconds=1,
            shell_protocol=DESKTOP_SHELL_PROTOCOL_VERSION,
        )
        assert background.result["state"] == "running"
        assert [entry["handle"] for entry in _account_status(host)["shell"]["handles"]] == [background.result["handle"]]
        spool = Path(cast("DesktopShell", offline_runtime_session.bridge().shell)._directory)
        assert spool.is_dir()
        stopped = await _native(host, "stop")
        assert _result_account(stopped)["bridge"]["state"] == "stopped"
        assert _result_account(stopped)["shell"]["handles"] == []
        recorded = [int(pid) for pid in pids.read_text().split()]
        assert len(recorded) == 5
        for pid in recorded:
            await _wait_until_gone(pid)
        assert not spool.exists()
    finally:
        try:
            await host.shutdown()
        finally:
            # A failed shutdown must not leak a recorded child such as the background sleep.
            if pids.exists():
                for pid in pids.read_text().split():
                    with suppress(ProcessLookupError):
                        os.kill(int(pid), signal.SIGKILL)


@pytest.mark.asyncio
async def test_stop_fences_a_command_admitted_just_before_it(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """A command admitted in the same step as stop is never executed or answered."""
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), _folder_config(empty_selected_root))
    await runtime.start()
    bridge = offline_runtime_session.bridge()
    # An answered first command proves the real workers are running and waiting for more.
    await bridge.on_to_device_event(_bridge_event("list_folders", {}, request_id="early", sequence=1))
    assert (await _reply(bridge_transport, "early")).ok

    await bridge.on_to_device_event(_bridge_event("list_folders", {}, request_id="late", sequence=2))
    await runtime.stop()

    assert not _replied(bridge_transport, "late")
    assert runtime.status()["gui_mode"] == "stopped"


@pytest.mark.asyncio
async def test_stop_ends_shell_access_before_a_verified_auto_approved_command_can_start(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shell command whose controller check finishes in the same step as stop is refused, even when auto-approved."""
    verifying, verified = asyncio.Event(), asyncio.Event()

    async def held_controller_check(*_args: object) -> None:
        verifying.set()
        await verified.wait()

    monkeypatch.setattr("mindroom.desktop.bridge.resolve_pinned_device", held_controller_check)
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), _folder_config(tmp_path, shell_enabled=True))
    await runtime.start()
    runtime.grant_shell(600)
    marker = tmp_path / "marker"
    await offline_runtime_session.bridge().on_to_device_event(_shell_event(f"printf ran > {marker}", tmp_path))
    await asyncio.wait_for(verifying.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    # The check completes and stop starts before the shell lane resumes.
    verified.set()
    await runtime.stop()

    assert (await _reply(bridge_transport, "shell-1")).error == "Local shell is closed."
    assert not marker.exists()
    assert runtime.status()["gui_mode"] == "stopped"


@pytest.mark.asyncio
async def test_fault_status_reports_the_draining_action_until_the_bridge_has_stopped(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a transport failure, the app sees the action still finishing, then the fault once it has drained."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold_action(files: DesktopFilesystem | None, command: DesktopCommand) -> dict[str, object]:
        entered.set()
        await release.wait()
        return await execute_file(files, command)

    monkeypatch.setattr("mindroom.desktop.bridge.execute_file", hold_action)
    owner = offline_runtime_session.owner
    owner.source = source = FailingSource()
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), _folder_config(empty_selected_root))
    await runtime.start()
    await offline_runtime_session.bridge().on_to_device_event(
        _bridge_event("list_folders", {}, request_id="held", sequence=1),
    )
    await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    source.fail.set()
    for _ in range(500):
        if runtime.status()["gui_mode"] != "observe_only":
            break
        await asyncio.sleep(0.01)
    status = runtime.status()
    assert (status["gui_mode"], status["active_action"]) == ("stopped", "list_folders")
    assert owner.closes == 0

    release.set()
    await asyncio.wait_for(owner.closed.wait(), SETTLE_TIMEOUT_SECONDS)
    status = runtime.status()
    assert (status["gui_mode"], status["active_action"]) == ("faulted", None)
    assert status["last_error"]["message"] == "transport failed"
    assert (await _reply(bridge_transport, "held")).ok
    await runtime.stop()


@pytest.mark.asyncio
async def test_stop_during_a_fault_close_waits_for_that_close(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A requested stop that arrives while a failed session is closing returns only after that one close."""
    stop_entered, release_stop = asyncio.Event(), asyncio.Event()

    class HeldStopBridge(DesktopBridge):
        async def stop(self) -> None:
            stop_entered.set()
            await release_stop.wait()
            await super().stop()

    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", HeldStopBridge)
    owner = offline_runtime_session.owner
    owner.source = source = FailingSource()
    runtime = offline_runtime_session.runtime(runtime_paths(tmp_path), _folder_config(empty_selected_root))
    await runtime.start()
    source.fail.set()
    await asyncio.wait_for(stop_entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    stopping = asyncio.create_task(runtime.stop())
    for _ in range(20):
        await asyncio.sleep(0)
    assert not stopping.done()
    assert owner.closes == 0

    release_stop.set()
    await asyncio.wait_for(stopping, timeout=SETTLE_TIMEOUT_SECONDS)
    assert owner.closes == 1
    status = runtime.status()
    assert status["gui_mode"] == "faulted"
    assert status["last_error"]["message"] == "transport failed"


@pytest.mark.asyncio
async def test_host_stop_during_real_startup_releases_the_session(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """Stopping while the controller is being verified rolls the half-started session back and allows a new start."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_prepare(*_args: object) -> None:
        entered.set()
        await release.wait()

    owner = offline_runtime_session.owner
    offline_runtime_session.deps = offline_session_deps(owner, held_prepare)
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    host = _offline_host(tmp_path, offline_runtime_session)
    starting = asyncio.create_task(host.handle(_request("start")))
    await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    stopped = await host.handle(_request("stop"))

    with pytest.raises(NativeProtocolError) as caught:
        await starting
    assert caught.value.code == "not_running"
    assert owner.closes == 1
    assert owner.client.to_device_callbacks == []
    assert _result_account(stopped)["bridge"]["state"] == "stopped"
    assert _account_status(host)["bridge"]["state"] == "stopped"

    release.set()
    assert _result_account(await host.handle(_request("start")))["bridge"]["state"] == "observe_only"
    await host.shutdown()
    assert owner.closes == 2


@pytest.mark.asyncio
async def test_host_stop_waits_for_extension_staging_before_releasing_slot(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A staging worker may still publish files after cancellation is requested."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    published = tmp_path / "published-extension"

    def stage() -> None:
        loop.call_soon_threadsafe(entered.set)
        if release.wait(timeout=SETTLE_TIMEOUT_SECONDS):
            published.touch()

    monkeypatch.setattr("mindroom.desktop.browser_extension_install.sync_installed_browser_extension", stage)
    config = replace(_folder_config(empty_selected_root), browser=NativeBrowserConfig(enabled=True))
    _seed_config(tmp_path, config.to_payload())
    host = _offline_host(tmp_path, offline_runtime_session)
    starting = asyncio.create_task(host.handle(_request("start")))
    try:
        await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        stopping = asyncio.create_task(host.handle(_request("stop")))
        try:
            done, _ = await asyncio.wait((stopping,), timeout=0.1)
            assert not done
            assert offline_runtime_session.owner.closes == 0
            assert not published.exists()
            with pytest.raises(NativeProtocolError) as caught:
                await host.handle(_request("start"))
            assert caught.value.code == "already_running"
        finally:
            release.set()
            stopped = await stopping
        assert published.exists()
        assert _result_account(stopped)["bridge"]["state"] == "stopped"
        with pytest.raises(NativeProtocolError) as caught:
            await starting
        assert caught.value.code == "not_running"
    finally:
        release.set()
        await host.shutdown()
        await asyncio.gather(starting, return_exceptions=True)


@pytest.mark.asyncio
async def test_host_stop_reports_a_failed_release_and_still_retires_the_runtime(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
) -> None:
    """A release failure is the stop's error, yet the bridge counts as stopped and can start again."""
    owner = offline_runtime_session.owner
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    host = _offline_host(tmp_path, offline_runtime_session)
    await host.handle(_request("start"))
    owner.close_error = RuntimeError("lease release failed")

    with pytest.raises(NativeProtocolError) as caught:
        await host.handle(_request("stop"))

    assert caught.value.code == "internal_error"
    assert "lease release failed" in str(caught.value)
    status = _account_status(host)
    assert (status["bridge"]["state"], _device_status(host)["helper"]["state"]) == ("stopped", "running")
    assert status["bridge"]["last_error"] == caught.value.to_payload()
    owner.close_error = None
    assert _result_account(await host.handle(_request("start")))["bridge"]["state"] == "observe_only"
    await host.shutdown()


def test_set_allowed_apps_requires_saved_configuration_and_stopped_access(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    with pytest.raises(NativeProtocolError, match="setup"):
        asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=0, allowed_app_ids=[])))
    _seed_config(tmp_path)
    asyncio.run(host.handle(_request("start")))
    with pytest.raises(NativeProtocolError, match="Stop"):
        asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=[])))
    asyncio.run(host.handle(_request("stop")))
    result = asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=[])))
    assert _result_account(result)["config"]["allowed_app_ids"] == []
    assert _result_account(result)["bridge"]["state"] == "stopped"
    with pytest.raises(NativeProtocolError, match="at least one local capability"):
        asyncio.run(host.handle(_request("start")))


def test_start_refuses_a_saved_browser_without_apps_folders_or_shell(tmp_path: Path) -> None:
    """Browser control needs a saved app, so a browser alone is not a capability the helper starts with."""
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    payload = _config_payload()
    payload.update(allowed_app_ids=[], browser={**cast("dict[str, object]", payload["browser"]), "enabled": True})
    _seed_config(tmp_path, payload)

    with pytest.raises(NativeProtocolError, match="at least one local capability") as caught:
        asyncio.run(host.handle(_request("start")))

    assert caught.value.code == "configuration_missing"
    assert not runtime.running


@pytest.mark.parametrize(
    "app_ids",
    [
        "com.example.Editor",
        [""],
        [123],
        ["com.example.Editor", "chat.mindroom.menubar"],
        ["chat.mindroom.desktophelper"],
    ],
)
def test_set_allowed_apps_validates_app_ids(tmp_path: Path, app_ids: object) -> None:
    host = _host(tmp_path)
    _seed_config(tmp_path)
    with pytest.raises(NativeProtocolError):
        asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=app_ids)))
    assert _account_status(host)["config"]["revision"] == 1


def test_app_only_save_preserves_browser_config_when_paths_disappear(tmp_path: Path) -> None:
    host = _host(tmp_path)
    executable = tmp_path / "browser"
    executable.touch()
    profile = tmp_path / "profile"
    profile.mkdir()
    payload = _config_payload()
    payload["browser"] = {
        "enabled": True,
        "executable_path": str(executable),
        "profile_dir": str(profile),
        "timeout_seconds": 45,
        "user_data_dir": None,
    }
    _seed_config(tmp_path, payload)
    executable.unlink()
    profile.rmdir()

    asyncio.run(host.handle(_request("set_allowed_apps", expected_revision=1, allowed_app_ids=[])))

    saved = load_native_config(native_config_path(_account_root(tmp_path)))
    assert saved.allowed_app_ids == ()
    assert saved.to_payload()["browser"] == payload["browser"]


def _setup_edit_host(tmp_path: Path) -> _NativeDesktopHost:
    payload = _config_payload()
    payload.update(enabled=False, capture={"max_screenshot_width": 1200, "jpeg_quality": 65}, pairing_id="reviewed-id")
    payload["browser"] = {
        "enabled": True,
        "executable_path": str(tmp_path / "removed-browser"),
        "profile_dir": str(tmp_path / "removed-profile"),
        "timeout_seconds": 45,
    }
    save_native_config(
        native_config_path(_account_root(tmp_path)),
        NativeDesktopConfig.from_payload(payload, validate_browser_paths=False),
        expected_revision=0,
    )
    save_desktop_session(
        _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json",
        DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "secret-token"),
    )
    return _host(tmp_path)


def _setup_edit_parameters(action: str) -> dict[str, object]:
    if action == "finish_setup":
        return {
            "expected_revision": 1,
            "expected_session": {
                "homeserver": "https://example.org",
                "user_id": "@desktop:example.org",
                "device_id": "LOCAL",
            },
        }
    return {"expected_revision": 1, "browser": {"enabled": False, "executable_path": None}}


def test_finish_setup_enables_only_reviewed_config_under_session_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = load_native_config(path).to_payload()
    session_path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    original_session = session_path.read_bytes()
    published = False

    def save_with_session_lock(
        path: Path,
        config: NativeDesktopConfig,
        *,
        expected_revision: int,
    ) -> NativeDesktopConfig:
        nonlocal published
        assert file_lock_is_held(session_path.with_suffix(".lock")), "Session replacement must be excluded during save"
        saved = save_native_config(path, config, expected_revision=expected_revision)
        assert file_lock_is_held(session_path.with_suffix(".lock")), "Keep the session locked through publication"
        published = True
        return saved

    monkeypatch.setattr("mindroom.desktop.native_host.save_native_config", save_with_session_lock)
    result = asyncio.run(_native(host, "finish_setup", _setup_edit_parameters("finish_setup")))

    assert published
    assert load_native_config(path).to_payload() == original | {"revision": 2, "enabled": True}
    assert session_path.read_bytes() == original_session
    assert _result_account(result)["config"]["enabled"] is True
    assert _result_account(result)["config"]["controllers"][0]["pairing_id"] == "reviewed-id"


@pytest.mark.parametrize("field", ["homeserver", "user_id", "device_id"])
def test_finish_setup_rejects_changed_session_without_enabling(tmp_path: Path, field: str) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()
    parameters = _setup_edit_parameters("finish_setup")
    cast("dict[str, str]", parameters["expected_session"])[field] = "different"

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("finish_setup", **parameters)))

    assert caught.value.code == "session_conflict"
    assert path.read_bytes() == original


def test_finish_setup_rechecks_identity_after_waiting_for_session_replacement(tmp_path: Path) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()
    session_path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"

    async def replace_while_finishing() -> None:
        with advisory_file_lock(session_path.with_suffix(".lock")):
            finish = asyncio.create_task(
                host.handle(_request("finish_setup", **_setup_edit_parameters("finish_setup"))),
            )
            await asyncio.sleep(0)
            assert not finish.done(), "Finishing setup must wait for the in-progress session replacement"
            replacement = DesktopMatrixSession("https://example.org", "@desktop:example.org", "REPLACED", "new-token")
            session_path.write_text(json.dumps(replacement.to_payload()))
        with pytest.raises(NativeProtocolError) as caught:
            await asyncio.wait_for(finish, timeout=2)
        assert caught.value.code == "session_conflict"

    asyncio.run(replace_while_finishing())

    assert path.read_bytes() == original


@pytest.mark.parametrize("kind", ["missing", "invalid"])
def test_finish_setup_requires_valid_saved_session(tmp_path: Path, kind: str) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()
    session_path = _account_root(tmp_path) / "desktop_bridge" / "matrix_session.json"
    if kind == "missing":
        session_path.unlink()
    else:
        session_path.write_text("invalid session")

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("finish_setup", **_setup_edit_parameters("finish_setup"))))

    assert caught.value.code == "session_missing"
    assert path.read_bytes() == original


@pytest.mark.parametrize("identity", [None, {}, {"homeserver": "https://example.org"}, "LOCAL"])
def test_finish_setup_requires_exact_session_identity(tmp_path: Path, identity: object) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("finish_setup", expected_revision=1, expected_session=identity)))

    assert caught.value.code == "invalid_request"
    assert path.read_bytes() == original


@pytest.mark.parametrize("invalid", [None, "", "  ", 123])
def test_finish_setup_requires_nonempty_session_identity_fields(tmp_path: Path, invalid: object) -> None:
    host = _setup_edit_host(tmp_path)
    parameters = _setup_edit_parameters("finish_setup")
    cast("dict[str, object]", parameters["expected_session"])["device_id"] = invalid

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("finish_setup", **parameters)))

    assert caught.value.code == "invalid_request"
    assert load_native_config(native_config_path(_account_root(tmp_path))).enabled is False


@pytest.mark.parametrize("action", ["finish_setup", "set_browser_config"])
def test_setup_edits_reject_stale_revision_without_mutating_config(tmp_path: Path, action: str) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    current = load_native_config(path)
    save_native_config(path, replace(current, allowed_app_ids=("com.example.Other",)), expected_revision=1)
    original = path.read_bytes()

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request(action, **_setup_edit_parameters(action))))

    assert caught.value.code == "revision_conflict"
    assert path.read_bytes() == original


def test_finish_setup_rejects_config_changed_during_session_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = load_native_config(path)

    def save_after_external_edit(
        path: Path,
        config: NativeDesktopConfig,
        *,
        expected_revision: int,
    ) -> NativeDesktopConfig:
        save_native_config(path, replace(original, allowed_app_ids=()), expected_revision=original.revision)
        return save_native_config(path, config, expected_revision=expected_revision)

    monkeypatch.setattr("mindroom.desktop.native_host.save_native_config", save_after_external_edit)

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("finish_setup", **_setup_edit_parameters("finish_setup"))))

    assert caught.value.code == "revision_conflict"
    assert load_native_config(path) == replace(original, revision=2, allowed_app_ids=())


def test_browser_save_preserves_disabled_setup_and_all_unedited_settings(tmp_path: Path) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = load_native_config(path).to_payload()
    executable = tmp_path / "browser"
    executable.touch()
    profile = tmp_path / "profile"
    profile.mkdir()
    browser = {"enabled": True, "executable_path": str(executable), "profile_dir": str(profile)}
    result = asyncio.run(_native(host, "set_browser_config", {"expected_revision": 1, "browser": browser}))

    assert load_native_config(path).to_payload() == original | {
        "revision": 2,
        "browser": browser | {"timeout_seconds": 45, "user_data_dir": None},
    }
    assert _result_account(result)["config"]["enabled"] is False


def test_browser_save_allows_disabling_unchanged_missing_paths(tmp_path: Path) -> None:
    host = _setup_edit_host(tmp_path)
    config = load_native_config(native_config_path(_account_root(tmp_path)))
    browser = cast("dict[str, object]", config.to_payload()["browser"])
    browser.pop("timeout_seconds")
    browser["enabled"] = False

    asyncio.run(host.handle(_request("set_browser_config", expected_revision=1, browser=browser)))

    assert load_native_config(native_config_path(_account_root(tmp_path))) == replace(
        config,
        revision=2,
        browser=replace(config.browser, enabled=False),
    )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("executable_path", "missing"),
        ("executable_path", "wrong_kind"),
        ("executable_path", "relative"),
        ("profile_dir", "wrong_kind"),
        ("profile_dir", "relative"),
    ],
)
def test_browser_save_validates_changed_paths(tmp_path: Path, field: str, invalid: str) -> None:
    host = _setup_edit_host(tmp_path)
    path = native_config_path(_account_root(tmp_path))
    original = path.read_bytes()
    changed = tmp_path / "changed"
    if invalid == "wrong_kind":
        if field == "executable_path":
            changed.mkdir()
        else:
            changed.touch()
    browser = {"enabled": False, "executable_path": None}
    browser[field] = "relative" if invalid == "relative" else str(changed)

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request("set_browser_config", expected_revision=1, browser=browser)))

    assert caught.value.code == "invalid_request"
    assert path.read_bytes() == original


@pytest.mark.parametrize("action", ["finish_setup", "set_browser_config"])
def test_setup_edits_require_saved_configuration_and_stopped_runtime(tmp_path: Path, action: str) -> None:
    host = _host(tmp_path)
    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request(action, **_setup_edit_parameters(action))))
    assert caught.value.code == "configuration_missing"
    host = _setup_edit_host(tmp_path)
    original = native_config_path(_account_root(tmp_path)).read_bytes()
    host._slots.accounts[_ACCOUNT_KEY].runtime = FakeRuntime()

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_request(action, **_setup_edit_parameters(action))))

    assert caught.value.code == "busy"
    assert native_config_path(_account_root(tmp_path)).read_bytes() == original


@pytest.mark.parametrize("journal_kind", ["malformed", "directory", "symlink"])
def test_upsert_rejects_unreadable_journal_without_creating_configuration(tmp_path: Path, journal_kind: str) -> None:
    journal_path = _account_root(tmp_path) / "desktop_bridge" / "commands.sqlite3"
    journal_path.parent.mkdir(parents=True)
    if journal_kind == "directory":
        journal_path.mkdir(mode=0o700)
    elif journal_kind == "symlink":
        journal_path.symlink_to(tmp_path / "missing.sqlite3")
    else:
        journal_path.write_bytes(b"broken journal")
        journal_path.chmod(0o600)
    host = _host(tmp_path)

    with pytest.raises(NativeProtocolError) as caught:
        asyncio.run(host.handle(_upsert_request(0, PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"))))

    assert caught.value.code == "invalid_request"
    assert not (journal_path.parent / "native_config.json").exists()
    if journal_kind == "malformed":
        assert journal_path.read_bytes() == b"broken journal"
    if journal_kind == "symlink":
        assert journal_path.is_symlink()
        assert not (tmp_path / "missing.sqlite3").exists()


def test_upsert_repairs_malformed_json_using_reported_revision(tmp_path: Path) -> None:
    path = native_config_path(_account_root(tmp_path))
    path.parent.mkdir(parents=True)
    path.write_text("{broken json")
    path.chmod(0o600)
    host = _host(tmp_path)
    status = _account_status(host)
    assert status["config"]["state"] == "invalid"
    assert status["config"]["revision"] == 0

    controller = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    result = asyncio.run(host.handle(_upsert_request(0, controller)))

    assert _result_account(result)["config"]["state"] == "ready"
    assert _result_account(result)["config"]["revision"] == 1


@pytest.mark.asyncio
async def test_upsert_preserves_exposed_config_with_multiple_controllers(tmp_path: Path) -> None:
    _seed_config(tmp_path, _config_payload() | {"files": {"roots": []}, "shell": {"enabled": True}})
    host = _host(tmp_path)
    sibling = PinnedMatrixDevice("@sibling:example.org", "SIBLING", "sibling-key")
    await host.handle(_upsert_request(1, sibling))
    path = native_config_path(_account_root(tmp_path))
    before = load_native_config(path)
    original = path.read_bytes()
    path.chmod(0o644)
    status = _account_status(host)["config"]
    assert status["state"] == "invalid"
    assert status["revision"] == before.revision
    request = _upsert_request(status["revision"], before.controller)

    with pytest.raises(NativeProtocolError, match="chmod 600") as caught:
        await host.handle(request)

    assert caught.value.code == "configuration_permissions"
    assert path.read_bytes() == original
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    path.chmod(0o600)
    await host.handle(request)
    saved = load_native_config(path)
    assert saved.revision == before.revision + 1
    assert saved.controllers[1] == before.controllers[1]
    assert saved.allowed_app_ids == before.allowed_app_ids
    assert saved.shell.enabled


def test_host_login_and_pair_never_echo_secrets(tmp_path: Path) -> None:
    calls: list[str] = []

    async def login(
        _paths: RuntimePaths,
        _parameters: dict[str, object],
        *,
        select_paths: Callable[[str, str], RuntimePaths],
        cloudflare_access: bool,
    ) -> dict[str, object]:
        assert not cloudflare_access
        calls.append("login")
        session = DesktopMatrixSession("https://example.org", "@desktop:example.org", "LOCAL", "fixture-token")
        paths = select_paths(session.homeserver, session.user_id)
        save_desktop_session(desktop_session_path(paths), session)
        return {
            "homeserver": session.homeserver,
            "user_id": session.user_id,
            "device_id": session.device_id,
            "access_token": session.access_token,
        }

    async def pair(_paths: object, config: NativeDesktopConfig, _parameters: dict[str, object]) -> dict[str, object]:
        calls.append("pair")
        assert config.controller.device_id == "DEVICE"
        return {"verification": "ABCD-EFGH", "confirmation_command": "!desktop confirm code ABCD-EFGH"}

    host = _host(tmp_path, FakeRuntime(), login=login, pair=pair)
    login_result = asyncio.run(
        host.handle(
            _request(
                "login",
                homeserver="https://example.org",
                user_id="@desktop:example.org",
                method="password",
                password="secret-value",
            ),
        ),
    )
    _seed_config(tmp_path)
    reviewed = _account_status(host)["config"]
    path = native_config_path(_account_root(tmp_path))
    before_pair = path.read_bytes()
    pair_result = asyncio.run(host.handle(_request("pair", code="code", expected_revision=reviewed["revision"])))
    assert _result_account(pair_result)["config"] == reviewed
    assert path.read_bytes() == before_pair
    rendered = repr((login_result, pair_result, host.status()))
    assert "secret-value" not in rendered
    assert "fixture-token" not in rendered
    assert str(pair_result["confirmation_command"]).startswith("!desktop confirm")
    assert calls == ["login", "pair"]


def test_stream_emits_correlated_error_and_stops_on_eof(tmp_path: Path) -> None:
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    output_stream = io.BytesIO()
    asyncio.run(_serve_native_stream(host, input_stream=io.BytesIO(_wire_record("start")), output_stream=output_stream))
    messages = output_stream.getvalue().decode().splitlines()
    assert '"type":"hello"' in messages[0]
    assert any('"code":"configuration_missing"' in line for line in messages)
    assert _account_status(host)["authority"]["control_available"] is False


def test_stream_drains_one_oversized_record_before_next_request(tmp_path: Path) -> None:
    host = _host(tmp_path, FakeRuntime())
    request_id = str(uuid4())
    input_stream = io.BytesIO(b"{" + b"x" * 70_000 + b"}\n" + _wire_record("status", request_id=request_id))
    output_stream = io.BytesIO()
    asyncio.run(_serve_native_stream(host, input_stream=input_stream, output_stream=output_stream))
    output = output_stream.getvalue().decode()
    assert output.count('"code":"request_too_large"') == 1
    assert f'"request_id":"{request_id}"' in output


@contextmanager
def _native_pipe() -> Iterator[tuple[BinaryIO, BinaryIO]]:
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=0) as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
        yield reader, writer


@pytest.fixture
def full_native_pipe() -> Iterator[tuple[BinaryIO, BinaryIO, int]]:
    if os.name == "nt":
        pytest.skip("Native pipe backpressure handling requires a POSIX event loop")
    with _native_pipe() as (reader, writer):
        fd = writer.fileno()
        os.set_blocking(fd, False)
        prefill_bytes = 0
        for filler in (bytes(4096), b"\0"):
            with suppress(BlockingIOError):
                while True:
                    prefill_bytes += os.write(fd, filler)
        os.set_blocking(fd, True)
        yield reader, writer, prefill_bytes


@asynccontextmanager
async def _read_native_pipe(reader: BinaryIO, *, prefill_bytes: int) -> AsyncIterator[asyncio.StreamReader]:
    stream = asyncio.StreamReader(limit=1024 * 1024)
    loop = asyncio.get_running_loop()
    transport, _ = await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stream), reader)
    try:
        # The filler is not a protocol line and can be larger than the reader's line limit.
        await stream.readexactly(prefill_bytes)
        yield stream
    finally:
        transport.close()


def _assert_stalled_output(host: _NativeDesktopHost, fd: int, status: Mock) -> None:
    """Keep the loop responsive: neither status snapshots nor new presentations can pile up."""
    status.assert_not_called()
    assert not os.get_blocking(fd)
    assert not host._overlays.send(_ACCOUNT_KEY, {"type": "draw"})
    assert not host._overlays.send(_ACCOUNT_KEY, {"type": "confirm_show"})


@pytest.mark.asyncio
async def test_full_stdout_pipe_keeps_serving_and_coalesces_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_native_pipe: tuple[BinaryIO, BinaryIO, int],
) -> None:
    reader, output, prefill_bytes = full_native_pipe
    host = _host(tmp_path)
    revision = 0
    handled = asyncio.Event()
    large_result: dict[str, object] = {"text": "line\n" * 40_000}
    request_ids = [str(uuid4()) for _ in range(3)]

    async def handle(request: NativeRequest) -> dict[str, object]:
        nonlocal revision
        revision += 1
        host._extension_hub._notify_status()
        handled.set()
        return large_result if request.request_id == request_ids[1] else {"revision": revision}

    status = Mock(side_effect=lambda: {"revision": revision})
    monkeypatch.setattr(host, "handle", handle)
    monkeypatch.setattr(host, "status", status)

    raw_write, fd = os.write, output.fileno()
    short_write = asyncio.Event()

    def record_write(out_fd: int, data: Buffer) -> int:
        if out_fd == fd and not short_write.is_set():
            # Write a real prefix without depending on the kernel's pipe capacity or page size.
            view = memoryview(data)
            if len(view) > 1:
                written = raw_write(out_fd, view[: len(view) // 2])
                short_write.set()
                return written
        return raw_write(out_fd, data)

    monkeypatch.setattr(os, "write", record_write)
    with _native_pipe() as (stdin, commands):
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
            serving = tasks.create_task(_serve_native_stream(host, input_stream=stdin, output_stream=output))
            for request_id in request_ids:
                commands.write(_wire_record("revoke_shell", request_id=request_id))
                await handled.wait()
                handled.clear()
            heartbeat = asyncio.Event()
            asyncio.get_running_loop().call_soon(heartbeat.set)
            await heartbeat.wait()
            _assert_stalled_output(host, fd, status)

            async with _read_native_pipe(reader, prefill_bytes=prefill_bytes) as stream:
                await short_write.wait()
                assert json.loads(await stream.readline()) == host.hello()
                responses = [json.loads(await stream.readline()) for _ in request_ids]
                assert [(item["type"], item["request_id"], item["ok"]) for item in responses] == [
                    ("response", request_id, True) for request_id in request_ids
                ]
                assert [item["result"] for item in responses] == [{"revision": 1}, large_result, {"revision": 3}]
                first = json.loads(await stream.readline())
                assert first == {"v": NATIVE_PROTOCOL_VERSION, "type": "status", "sequence": 1, "status": host.status()}
                revision += 1
                host._extension_hub._notify_status()
                latest = json.loads(await stream.readline())
                assert latest == {**first, "sequence": 2, "status": host.status()}

                commands.close()
                await serving
                output.close()
                assert await stream.read() == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["writable", "stalled", "broken"])
async def test_full_stdout_pipe_cleans_up_on_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_native_pipe: tuple[BinaryIO, BinaryIO, int],
    mode: str,
) -> None:
    reader, output, prefill_bytes = full_native_pipe
    host = _host(tmp_path)
    stopped = asyncio.Event()
    shutdown = host.shutdown

    async def notify_shutdown() -> None:
        await shutdown()
        stopped.set()

    monkeypatch.setattr(host, "shutdown", notify_shutdown)
    if mode == "stalled":
        monkeypatch.setattr(native_host, "_OUTPUT_DRAIN_TIMEOUT_SECONDS", 0.05)

    fd = output.fileno()
    request_ids = [str(uuid4()) for _ in range(2)]
    records = b"".join(_wire_record("status", request_id=request_id) for request_id in request_ids)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        serving = tasks.create_task(_serve_native_stream(host, input_stream=io.BytesIO(records), output_stream=output))
        await stopped.wait()
        assert not os.get_blocking(fd)
        assert not serving.done()

        if mode == "writable":
            async with _read_native_pipe(reader, prefill_bytes=prefill_bytes) as stream:
                await serving  # The helper cannot return while its response bytes are still queued.
                assert os.get_blocking(fd)
                assert not asyncio.get_running_loop().remove_writer(fd)
                output.close()
                frames = [json.loads(line) for line in (await stream.read()).splitlines()]
            assert frames[0]["type"] == "hello"
            assert [(frame["type"], frame["request_id"], frame["ok"]) for frame in frames[1:]] == [
                ("response", request_id, True) for request_id in request_ids
            ]
        else:
            if mode == "broken":
                reader.close()
            await asyncio.wait_for(serving, timeout=0.5)
            assert os.get_blocking(fd)
            assert not asyncio.get_running_loop().remove_writer(fd)


@pytest.mark.asyncio
async def test_full_stdout_pipe_skips_drain_when_cancelled_after_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_native_pipe: tuple[BinaryIO, BinaryIO, int],
) -> None:
    _, output, _ = full_native_pipe
    fd = output.fileno()
    host = _host(tmp_path)
    shutdown = host.shutdown
    shutdown_pending = asyncio.Event()
    release_shutdown = asyncio.Event()

    async def pause_shutdown() -> None:
        await shutdown()
        shutdown_pending.set()
        await release_shutdown.wait()

    monkeypatch.setattr(host, "shutdown", pause_shutdown)
    monkeypatch.setattr(native_host, "_OUTPUT_DRAIN_TIMEOUT_SECONDS", SETTLE_TIMEOUT_SECONDS)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
        serving = tasks.create_task(_serve_native_stream(host, input_stream=io.BytesIO(), output_stream=output))
        try:
            await shutdown_pending.wait()
            assert not os.get_blocking(fd)
            serving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(asyncio.shield(serving), timeout=1)
        finally:
            release_shutdown.set()

    assert os.get_blocking(fd)
    assert not asyncio.get_running_loop().remove_writer(fd)


@pytest.mark.parametrize("immediate_action", ["grant_control", "revoke_control", "decide_shell", "revoke_shell"])
def test_stream_caps_regular_requests_and_preserves_revoke_lane(immediate_action: str) -> None:
    class SaturatedHost:
        def __init__(self) -> None:
            self.release = asyncio.Event()
            self.active = 0
            self.maximum_active = 0
            self._overlays = OverlayHost()
            self.revoked = False

        def hello(self) -> dict[str, object]:
            return {"v": NATIVE_PROTOCOL_VERSION, "type": "hello"}

        def status(self) -> dict[str, object]:
            return {"revoked": self.revoked}

        async def handle(self, request: NativeRequest) -> dict[str, object]:
            if request.action == immediate_action:
                self.revoked = True
                self.release.set()
                return {"status": self.status()}
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            try:
                await self.release.wait()
                return {}
            finally:
                self.active -= 1

        def _add_status_change_listener(self, _callback: object) -> object:
            return lambda: None

        async def _start_extension_hub(self) -> None:
            return None

        async def shutdown(self) -> None:
            self.release.set()

    host = SaturatedHost()
    login_ids = [str(uuid4()) for _ in range(5)]
    records = [_wire_record("login", request_id=request_id) for request_id in login_ids]
    input_stream = io.BytesIO(b"".join([*records, b"not json\n", _wire_record(immediate_action)]))
    output_stream = io.BytesIO()
    asyncio.run(_serve_native_stream(host, input_stream=input_stream, output_stream=output_stream))  # type: ignore[arg-type]
    messages = [json.loads(line) for line in output_stream.getvalue().splitlines()]

    assert host.maximum_active == 4
    assert host.revoked is True
    errors = [
        (message["v"], message["request_id"], message["ok"], message["error"]["code"])
        for message in messages
        if "error" in message
    ]
    assert errors == [
        (NATIVE_PROTOCOL_VERSION, login_ids[4], False, "busy"),
        (NATIVE_PROTOCOL_VERSION, None, False, "invalid_json"),
    ]


@pytest.mark.asyncio
async def test_dashboard_owner_lookup_does_not_block_stop_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    entered, fenced, eof = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = Event()

    class Runtime(FakeRuntime):
        def fence(self) -> None:
            fenced.set()

    def slow_dashboard(_paths: RuntimePaths) -> dict[str, object]:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=10)
        return {"available": False}

    records = iter((_wire_record("dashboard_configuration"), _wire_record("stop")))

    async def read(_stream: object) -> bytes:
        if line := next(records, b""):
            if b'"stop"' in line:
                await entered.wait()
            return line
        await eof.wait()
        return b""

    runtime = Runtime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path)
    await host.handle(_request("start"))
    monkeypatch.setattr("mindroom.desktop.native_host.local_dashboard_configuration", slow_dashboard)
    monkeypatch.setattr("mindroom.desktop.native_host._read_native_line", read)
    serving = asyncio.create_task(_serve_native_stream(host, input_stream=io.BytesIO(), output_stream=io.BytesIO()))
    try:
        await asyncio.wait_for(fenced.wait(), timeout=2)
        assert entered.is_set()
        assert not release.is_set()
    finally:
        release.set()
        eof.set()
        await serving


@pytest.mark.asyncio
async def test_stop_during_sso_with_reverse_dns_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()
    browser_started: asyncio.Future[None] = loop.create_future()

    def open_browser(_url: str) -> bool:
        loop.call_soon_threadsafe(browser_started.set_result, None)
        return True

    # Reject any reverse lookup instead of risking a blocked event loop in the test itself.
    resolver = Mock(side_effect=OSError("Reverse DNS unavailable"))
    monkeypatch.setattr(socket, "getfqdn", resolver)
    monkeypatch.setattr("mindroom.desktop.sso.webbrowser.open", open_browser)
    monkeypatch.setattr(
        "mindroom.desktop.session.resolve_desktop_login_method",
        AsyncMock(return_value=DesktopLoginMethod.SSO),
    )
    runtime = FakeRuntime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path)
    await host.handle(_request("start"))
    login = asyncio.create_task(host.handle(_request("login", homeserver="https://example.org", method="sso")))
    try:
        async with asyncio.timeout(3):
            await asyncio.wait((browser_started, login), return_when=asyncio.FIRST_COMPLETED)
            resolver.assert_not_called()
            assert browser_started.done()
            assert not login.done()
            await host.handle(_request("stop"))
            assert runtime.stopped == 1
            assert not login.done()
    finally:
        await host.shutdown()
        await asyncio.gather(login, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["abandoned", "shutdown", "deadline", "stalled_opener"])
async def test_cancel_native_sso_closes_loopback_listener(  # noqa: PLR0915 - exercise real sockets across deadline and shutdown
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    loop = asyncio.get_running_loop()
    callback_url: asyncio.Future[str] = loop.create_future()
    reading_headers = asyncio.Event()
    release_opener = Event()
    parse_request = _SsoCallbackHandler.parse_request

    def capture_redirect(url: str) -> bool:
        loop.call_soon_threadsafe(callback_url.set_result, parse_qs(urlsplit(url).query)["redirectUrl"][0])
        return end != "stalled_opener" or release_opener.wait(timeout=10)

    def read_partial_request(handler: _SsoCallbackHandler) -> bool:
        # A per-read timeout must not be what releases this incomplete request.
        handler.connection.settimeout(10)
        loop.call_soon_threadsafe(reading_headers.set)
        return parse_request(handler)

    monkeypatch.setattr("mindroom.desktop.sso.webbrowser.open", capture_redirect)
    monkeypatch.setattr(_SsoCallbackHandler, "parse_request", read_partial_request)
    monkeypatch.setattr(
        "mindroom.desktop.session.resolve_desktop_login_method",
        AsyncMock(return_value=DesktopLoginMethod.SSO),
    )
    deadline = end in {"deadline", "stalled_opener"}
    if deadline:
        monkeypatch.setattr("mindroom.desktop.native_host._SSO_CALLBACK_TIMEOUT_SECONDS", 1)
    host = _host(tmp_path)
    login = asyncio.create_task(host.handle(_request("login", homeserver="https://example.org", method="sso")))
    shutdown = None
    try:
        async with asyncio.timeout(4):
            callback = urlsplit(await callback_url)
            assert callback.hostname is not None
            assert callback.port is not None
            address = (callback.hostname, callback.port)
            with socket.create_connection(address, timeout=1) as connection:
                connection.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\nUser-Agent: incomplete")
                await reading_headers.wait()
                assert host._setup_lock.locked()
                if end == "shutdown":
                    shutdown = asyncio.create_task(host.shutdown())
                elif end == "abandoned":
                    login.cancel()
                await asyncio.wait((login,))
                if deadline:
                    with pytest.raises(NativeProtocolError, match="sign-in timed out") as caught:
                        login.result()
                    assert caught.value.code == "login_failed"
                    controller = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
                    await host.handle(_upsert_request(0, controller))
                else:
                    assert login.cancelled()
                assert connection.recv(1) == b""
                with pytest.raises(ConnectionRefusedError):
                    socket.create_connection(address, timeout=1).close()
            if shutdown is not None:
                await shutdown
            assert not host._setup_lock.locked()
    finally:
        release_opener.set()
        if not login.done():
            login.cancel()
        await asyncio.gather(login, return_exceptions=True)
        if shutdown is not None:
            await shutdown


def test_eof_waits_for_inflight_stop_and_retains_runtime_ownership(tmp_path: Path) -> None:
    class SlowStopRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.stop_started = asyncio.Event()
            self.release_stop = asyncio.Event()
            self.stop_cancelled = False
            self.stop_drained = False

        async def stop(self) -> None:
            self.stop_started.set()
            try:
                await self.release_stop.wait()
            except asyncio.CancelledError:
                self.stop_cancelled = True
                raise
            self.stop_drained = True
            await super().stop()

    async def scenario() -> tuple[bool, bool, bool, bool, str]:
        runtime = SlowStopRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        await host.handle(_request("start"))
        input_stream = io.BytesIO(_wire_record("stop"))
        stream = asyncio.create_task(_serve_native_stream(host, input_stream=input_stream, output_stream=io.BytesIO()))
        await runtime.stop_started.wait()
        await asyncio.sleep(0)
        pending_at_eof = not stream.done()
        ownership_retained = host._slots.accounts[_ACCOUNT_KEY].runtime is runtime
        bridge_state = str(_account_status(host)["bridge"]["state"])
        runtime.release_stop.set()
        await stream
        return pending_at_eof, ownership_retained, runtime.stop_cancelled, runtime.stop_drained, bridge_state

    assert asyncio.run(scenario()) == (True, True, False, True, "stopping")


def test_revoke_bypasses_slow_lifecycle_operation(tmp_path: Path) -> None:
    async def scenario() -> int:
        runtime = FakeRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        await host.handle(_request("start"))
        await host._setup_lock.acquire()
        try:
            await asyncio.wait_for(host.handle(_request("revoke_control")), timeout=0.1)
        finally:
            host._setup_lock.release()
        await host.shutdown()
        return runtime.revoked

    assert asyncio.run(scenario()) == 1


def test_grant_does_not_queue_behind_slow_lifecycle_operation(tmp_path: Path) -> None:
    """A grant that waited on the lock could land after a later revoke; it must run at once, in order."""

    async def scenario() -> list[object]:
        runtime = FakeRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        await host.handle(_request("start"))
        await host._setup_lock.acquire()
        try:
            await asyncio.wait_for(
                host.handle(_request("grant_control", until_revoked=True, scope="computer")),
                timeout=0.1,
            )
        finally:
            host._setup_lock.release()
        await host.shutdown()
        return runtime.grants

    assert asyncio.run(scenario()) == ["computer"]


def test_host_remains_available_when_config_path_is_a_directory(tmp_path: Path) -> None:
    path = native_config_path(_account_root(tmp_path))
    path.mkdir(parents=True, mode=0o700)
    host = _host(tmp_path)
    status = _account_status(host)
    assert status["config"]["state"] == "invalid"
    assert status["bridge"]["last_error"] == {
        "code": "invalid_request",
        "message": "Native desktop configuration must be a regular file owned by this user.",
        "recovery": None,
        "retryable": False,
    }


def test_stop_cancels_pending_start_before_it_can_publish_running(tmp_path: Path) -> None:
    class SlowStartRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def start(self) -> None:
            self.entered.set()
            await self.release.wait()
            await super().start()

    async def scenario() -> None:
        runtime = SlowStartRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        starting = asyncio.create_task(host.handle(_request("start")))
        await runtime.entered.wait()
        stopping = asyncio.create_task(host.handle(_request("stop")))
        await asyncio.sleep(0)
        runtime.release.set()
        stopped, start_result = await asyncio.gather(stopping, starting, return_exceptions=True)
        assert isinstance(stopped, dict)
        assert _result_account(stopped)["bridge"]["state"] == "stopped"
        assert isinstance(start_result, NativeProtocolError)
        assert start_result.code == "not_running"
        assert not runtime.running
        # A cancelled start must release ownership for a subsequent explicit start.
        await host.handle(_request("start"))
        assert runtime.running
        await host.shutdown()

    asyncio.run(scenario())


def test_start_refuses_when_host_lock_is_held(tmp_path: Path) -> None:
    """Only one host bridge may hold <storage>/desktop_bridge/host.lock at a time."""
    lock_path = tmp_path / "desktop_bridge" / "host.lock"

    async def scenario() -> None:
        runtime = FakeRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)

        with advisory_file_lock(lock_path):
            with pytest.raises(NativeProtocolError) as locked_error:
                await host.handle(_request("start"))
            assert locked_error.value.code == "already_running"
            assert "Another MindRoom app" in str(locked_error.value)
            assert locked_error.value.recovery is not None
            assert not runtime.running

        await host.handle(_request("start"))
        assert runtime.running
        assert file_lock_is_held(lock_path)
        if os.name != "nt":
            assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(lock_path.parent.stat().st_mode) == 0o700

        other_runtime = FakeRuntime()
        other_host = _host(tmp_path, other_runtime)
        with pytest.raises(NativeProtocolError) as second_error:
            await other_host.handle(_request("start"))
        assert second_error.value.code == "already_running"
        assert not other_runtime.running

        await host.handle(_request("stop"))
        assert not file_lock_is_held(lock_path)

        class FailingStopRuntime(FakeRuntime):
            async def stop(self) -> None:
                raise RuntimeError("stop failed")

        failing_stop_host = _host(tmp_path, FailingStopRuntime())
        await failing_stop_host.handle(_request("start"))
        assert file_lock_is_held(lock_path)
        with pytest.raises(NativeProtocolError):
            await failing_stop_host.handle(_request("stop"))
        assert not file_lock_is_held(lock_path)

        await other_host.handle(_request("start"))
        assert file_lock_is_held(lock_path)
        await other_host.shutdown()
        assert not file_lock_is_held(lock_path)

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_start_validates_config_under_host_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start reads the authoritative config under the root lock and releases it if validation fails."""
    lock_path = tmp_path / "desktop_bridge" / "host.lock"
    host = _host(tmp_path)
    disabled = {**_config_payload(), "enabled": False}
    _seed_config(tmp_path, disabled)
    locked_reads: list[bool] = []

    def load_under_lock(path: Path) -> NativeDesktopConfig:
        locked_reads.append(file_lock_is_held(lock_path))
        return load_native_config(path)

    monkeypatch.setattr("mindroom.desktop.native_host_slots.load_native_config", load_under_lock)
    with pytest.raises(NativeProtocolError, match="Enable Desktop Control") as rejected:
        await host.handle(_request("start"))
    assert rejected.value.code == "configuration_missing"
    assert locked_reads == [True]
    assert not file_lock_is_held(lock_path)


def test_start_releases_host_lock_on_startup_failure_and_cancellation(tmp_path: Path) -> None:
    """Failed or cancelled startup never leaves host.lock stuck."""
    lock_path = tmp_path / "desktop_bridge" / "host.lock"

    class FailingStartRuntime(FakeRuntime):
        async def start(self) -> None:
            raise RuntimeError("boom")

    class SlowStartRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.entered = asyncio.Event()

        async def start(self) -> None:
            self.entered.set()
            await asyncio.Event().wait()

    async def scenario() -> None:
        failing_host = _host(tmp_path, FailingStartRuntime())
        _seed_config(tmp_path)
        with pytest.raises(NativeProtocolError):
            await failing_host.handle(_request("start"))
        assert not file_lock_is_held(lock_path)

        slow_runtime = SlowStartRuntime()
        cancelling_host = _host(tmp_path, slow_runtime)
        starting = asyncio.create_task(cancelling_host.handle(_request("start")))
        await slow_runtime.entered.wait()
        assert file_lock_is_held(lock_path)
        await cancelling_host.handle(_request("stop"))
        with pytest.raises(NativeProtocolError) as cancelled:
            await starting
        assert cancelled.value.code == "not_running"
        assert not file_lock_is_held(lock_path)

    asyncio.run(scenario())


def _upsert_request(
    revision: int,
    controller: PinnedMatrixDevice,
    *,
    requester_ids: list[str] | None = None,
    agent_names: list[str] | None = None,
) -> NativeRequest:
    return _request(
        "upsert_controller",
        expected_revision=revision,
        controller={
            "user_id": controller.user_id,
            "device_id": controller.device_id,
            "ed25519": controller.ed25519,
        },
        allowed_requester_ids=requester_ids or ["@bob:example.org"],
        allowed_agent_names=agent_names or ["helper"],
    )


@pytest.mark.asyncio
async def test_upsert_rotates_only_target_pairing_id(tmp_path: Path) -> None:
    host = _host(tmp_path)
    first = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    second = PinnedMatrixDevice("@other:example.org", "OTHER", "other-key")
    initial = await host.handle(_upsert_request(0, first))
    first_status = _result_account(initial)["config"]["controllers"][0]
    assert first_status["pairing_id"] is not None

    added = await host.handle(_upsert_request(1, second))
    saved_first, saved_second = _result_account(added)["config"]["controllers"]
    assert saved_first == first_status
    assert saved_second["pairing_id"] not in {None, first_status["pairing_id"]}

    edit = _upsert_request(2, second)
    with pytest.raises(NativeProtocolError) as caught:
        await host.handle(_request(edit.action, **edit.parameters, pairing_id=saved_second["pairing_id"]))
    assert caught.value.code == "invalid_request"

    rotated = await host.handle(edit)
    unchanged, updated = _result_account(rotated)["config"]["controllers"]
    assert unchanged == saved_first
    assert updated["pairing_id"] not in {None, first_status["pairing_id"], saved_second["pairing_id"]}
    removed = await host.handle(
        _request("remove_controller", expected_revision=3, controller_key=first_status["controller_key"]),
    )
    assert _result_account(removed)["config"]["controllers"] == [updated]


def _enable_primary_screen_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    monkeypatch.setattr("mindroom.desktop.bridge_session.LocalDesktopProvider", lambda **_kw: FakeProvider())
    monkeypatch.setattr("mindroom.desktop.bridge._run_macos_application_events", asyncio.Event().wait)


def _mock_macos_permissions(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    monkeypatch.setattr("mindroom.desktop.native_host.sys.platform", "darwin")
    perms = {"ax": False, "sr": False}
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: perms["ax"]))
    monkeypatch.setitem(sys.modules, "Quartz", SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: perms["sr"]))
    monkeypatch.setattr(
        "mindroom.desktop.bridge.authenticated_sender_matches",
        lambda _c, ev, exp: (
            (
                ev.authenticated_sender.user_id,
                ev.authenticated_sender.device_id,
                ev.authenticated_sender.ed25519,
            )
            == (exp.user_id, exp.device_id, exp.ed25519)
        ),
    )
    return perms


@pytest.fixture
def direct_capture_framework(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, bool], Mock]:
    perms = _mock_macos_permissions(monkeypatch)
    perms["ax"] = perms["sr"] = True
    monkeypatch.setattr("platform.mac_ver", lambda: ("14.0", ("", "", ""), ""))
    shared = Mock(side_effect=lambda _exclude, _on_screen, complete: complete(object(), None))
    shareable = SimpleNamespace(
        getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_=shared,
    )
    monkeypatch.setitem(sys.modules, "ScreenCaptureKit", SimpleNamespace(SCShareableContent=shareable))
    monkeypatch.setitem(sys.modules, "objc", SimpleNamespace(autorelease_pool=nullcontext))
    return perms, shared


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("os_name", "version", "supported"),
    [("darwin", "14.0", True), ("darwin", "13.6", False), ("linux", "14.0", False)],
)
async def test_direct_capture_capability_is_inert_on_launch_and_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    direct_capture_framework: tuple[dict[str, bool], Mock],
    os_name: str,
    version: str,
    *,
    supported: bool,
) -> None:
    _, shared = direct_capture_framework
    frameworks = Mock(side_effect=AssertionError("Status must not load ScreenCaptureKit"))
    monkeypatch.setattr(macos_capture, "_frameworks", frameworks)
    monkeypatch.setattr(sys, "platform", os_name)
    monkeypatch.setattr("platform.mac_ver", lambda: (version, ("", "", ""), ""))
    host = _host(tmp_path)
    if not supported:
        with pytest.raises(NativeProtocolError) as caught:
            await _native(host, "check_direct_capture")
        assert caught.value.code == "direct_capture_check_unavailable"

    output = io.BytesIO()
    await _serve_native_stream(host, input_stream=io.BytesIO(_wire_record("status") * 2), output_stream=output)
    hello, initial, *polls = map(json.loads, output.getvalue().splitlines())
    assert hello["type"] == "hello"
    for status in [initial["status"], *(poll["result"]["status"] for poll in polls)]:
        permissions = status["device"]["permissions"]
        if supported:
            assert permissions["direct_capture_check_supported"] is True
        else:
            assert "direct_capture_check_supported" not in permissions
    assert len(polls) == 2
    shared.assert_not_called()
    frameworks.assert_not_called()


@pytest.mark.asyncio
async def test_direct_capture_rejects_nonempty_parameters_at_dispatch(tmp_path: Path) -> None:
    request = parse_native_request(_wire_record("check_direct_capture", {"window_id": 123}))
    with pytest.raises(NativeProtocolError, match="Action parameters are missing or unsupported") as caught:
        await _host(tmp_path).handle(request)
    assert caught.value.code == "invalid_request"


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["ax", "sr"])
async def test_direct_capture_requires_both_preflights_without_requesting_permission(
    tmp_path: Path,
    direct_capture_framework: tuple[dict[str, bool], Mock],
    missing: str,
) -> None:
    perms, shared = direct_capture_framework
    perms[missing] = False
    with pytest.raises(NativeProtocolError) as caught:
        await _native(_host(tmp_path), "check_direct_capture")
    assert caught.value.code == "permission_missing"
    shared.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ("denial", "direct_capture_check_failed"),
        ("exception", "direct_capture_check_failed"),
        ("timeout", "direct_capture_check_timeout"),
    ],
)
async def test_direct_capture_errors_are_fixed_on_the_wire(
    tmp_path: Path,
    direct_capture_framework: tuple[dict[str, bool], Mock],
    failure: str,
    code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, shared = direct_capture_framework
    detail = "synthetic private window title"
    if failure == "denial":
        shared.side_effect = lambda _exclude, _on_screen, complete: complete(None, detail)
    elif failure == "exception":
        shared.side_effect = RuntimeError(detail)
    else:
        shared.side_effect = TimeoutError(detail)
    with pytest.raises(NativeProtocolError) as caught:
        await _native(_host(tmp_path), "check_direct_capture")
    error = caught.value.to_payload()
    assert error["code"] == code
    assert detail not in json.dumps(error)
    assert detail not in caplog.text
    assert caught.value.__cause__ is None
    shared.assert_called_once()


@pytest.mark.asyncio
async def test_direct_capture_has_empty_result_and_no_readiness_change(
    tmp_path: Path,
    direct_capture_framework: tuple[dict[str, bool], Mock],
) -> None:
    _, shared = direct_capture_framework
    host = _host(tmp_path)
    before = host.status()
    assert await _native(host, "check_direct_capture") == {}
    assert host.status() == before
    shared.assert_called_once()
    await host.shutdown()
    with pytest.raises(NativeProtocolError) as caught:
        await _native(host, "check_direct_capture")
    assert caught.value.code == "not_running"
    shared.assert_called_once()


def test_direct_capture_does_not_block_setup_status_revoke_or_shutdown(
    tmp_path: Path,
    direct_capture_framework: tuple[dict[str, bool], Mock],
) -> None:
    _, shared = direct_capture_framework
    release = Event()
    workers: list[Thread] = []

    async def scenario() -> None:
        runtime = FakeRuntime()
        host = _host(tmp_path, runtime)
        _seed_config(tmp_path)
        await host.handle(_request("start"))
        loop, entered = asyncio.get_running_loop(), asyncio.Event()

        def stalled_selector(_exclude: bool, _on_screen: bool, complete: Callable[[object, None], None]) -> None:
            workers.append(current_thread())
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(3)
            complete(object(), None)

        shared.side_effect = stalled_selector
        check = asyncio.create_task(_native(host, "check_direct_capture"))
        try:
            async with asyncio.timeout(2):
                async with host._setup_lock:
                    await entered.wait()  # The explicit check must start even during setup.
                    assert "status" in await _native(host, "status")
                    await _native(host, "revoke_control")
                    assert runtime.revoked == 1
                    with pytest.raises(NativeProtocolError) as busy:
                        await _native(host, "check_direct_capture")
                    assert busy.value.code == "direct_capture_check_failed"
                    shared.assert_called_once()
                await host.shutdown()
                assert not check.done()
        finally:
            check.cancel()
            await asyncio.gather(check, return_exceptions=True)

    try:
        asyncio.run(scenario())
        assert workers[0].is_alive()  # The event loop must not join the stalled OS worker on exit.
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=3)


def _status_event(controller: PinnedMatrixDevice, requester_id: str, agent_name: str) -> AuthenticatedToDeviceEvent:
    now_ms = round(time.time() * 1000)
    cmd = DesktopCommand("c2-st", "s2", 1, now_ms, now_ms + 60_000, "status", requester_id, agent_name, {})
    return AuthenticatedToDeviceEvent(
        source={"content": cmd.to_content()},
        sender=controller.user_id,
        type=DESKTOP_COMMAND_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(controller.user_id, controller.device_id, "curve", controller.ed25519),
    )


@pytest.mark.asyncio
async def test_upsert_and_remove_controller_actions(
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """upsert_controller and remove_controller work stopped and live, preserving surviving handles and safe status."""
    _enable_primary_screen_offline(monkeypatch)
    perms = _mock_macos_permissions(monkeypatch)
    verified: list[PinnedMatrixDevice] = []
    fail_verify = [False]

    async def verify_controller(_client: object, device: PinnedMatrixDevice) -> None:
        if fail_verify[0]:
            raise OlmToDeviceError("Controller device key mismatch.")
        verified.append(device)

    offline_runtime_session.deps = replace(offline_runtime_session.deps, verify_controller=verify_controller)
    ctrl_1 = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2")
    key_1, key_2 = controller_journal_key(ctrl_1), controller_journal_key(ctrl_2)

    host = _offline_host(tmp_path, offline_runtime_session)
    initial = await host.handle(
        _upsert_request(0, ctrl_1, requester_ids=["@person:example.org"], agent_names=["assistant"]),
    )
    assert [entry["controller_key"] for entry in _result_account(initial)["config"]["controllers"]] == [key_1]
    payload = _config_payload() | {
        "revision": 1,
        "allowed_app_ids": ["primary-screen"],
        "files": {"roots": []},
        "shell": {"enabled": True},
    }
    _seed_config(tmp_path, payload)

    # Stopped upsert and remove project primary controller details and readiness.
    st = _result_account(await host.handle(_upsert_request(2, ctrl_2)))
    assert (
        st["config"]["controller_user_id"],
        st["pairing"]["controller_fingerprint"],
        [entry["controller_key"] for entry in st["config"]["controllers"]],
        _device_status(host)["permissions"]["gui_permissions_ready"],
        st["shell"]["ready"],
    ) == (ctrl_1.user_id, ctrl_1.ed25519, [key_1, key_2], False, False)
    removed_stopped = _result_account(
        await host.handle(_request("remove_controller", expected_revision=3, controller_key=key_2)),
    )
    assert [entry["controller_key"] for entry in removed_stopped["config"]["controllers"]] == [key_1]

    # Start shell-first while macOS GUI permissions are missing, then start a running handle for controller 1.
    started = _result_account(await host.handle(_request("start")))
    assert (started["shell"]["ready"], _device_status(host)["permissions"]["gui_permissions_ready"]) == (True, False)
    perms["ax"] = perms["sr"] = True
    assert _device_status(host)["permissions"]["gui_permissions_ready"] is True

    bridge = offline_runtime_session.bridge()
    await host.handle(_request("grant_shell", until_revoked=True, controller_key=key_1))
    await bridge.on_to_device_event(
        _shell_event("sleep 30", tmp_path, request_id="keep-1", sequence=1, timeout_seconds=1),
    )
    await bridge._execute_pending(shell_starts=True)
    await bridge._deliver_pending()
    handle_1 = str(DesktopResponse.from_content(bridge_transport.await_args.kwargs["content"]).result["handle"])

    # Failed Matrix verification while running leaves config and bridge untouched.
    fail_verify[0] = True
    with pytest.raises(NativeProtocolError) as refused:
        await host.handle(_upsert_request(4, ctrl_2))
    assert (refused.value.code, _account_status(host)["config"]["revision"]) == ("controller_verification_failed", 4)

    # Hot-add controller 2 while running: verifies on Matrix, keeps controller 1's handle alive, routes to ctrl_2.
    fail_verify[0] = False
    bridge._journal.queue_response(DesktopResponse("old", "old-session", True), key_2)
    live = _result_account(await host.handle(_upsert_request(4, ctrl_2)))
    assert (
        verified,
        [entry["controller_key"] for entry in live["config"]["controllers"]],
        bridge._journal._pending_responses(key_2),
    ) == ([ctrl_2], [key_1, key_2], [])
    assert [h["handle"] for h in _account_status(host)["shell"]["handles"]] == [handle_1]
    await bridge.on_to_device_event(_status_event(ctrl_2, "@bob:example.org", "helper"))
    await bridge._execute_pending(shell_starts=False)
    await bridge._deliver_pending()
    assert bridge_transport.await_args.args[1] == ctrl_2

    # Removing ctrl_2 keeps ctrl_1's handle; removing last controller stops bridge with safe empty status.
    await host.handle(_request("remove_controller", expected_revision=5, controller_key=key_2))
    assert [h["handle"] for h in _account_status(host)["shell"]["handles"]] == [handle_1]
    final = _result_account(await host.handle(_request("remove_controller", expected_revision=6, controller_key=key_1)))
    assert (
        final["config"]["controllers"],
        final["config"]["controller_user_id"],
        final["config"]["enabled"],
        final["pairing"]["controller_fingerprint"],
        final["bridge"]["state"],
        final["shell"]["ready"],
    ) == ([], None, False, None, "stopped", False)
    await host.shutdown()


@pytest.mark.asyncio
async def test_fenced_upsert_does_not_save_pin_or_retire_residual_work(
    tmp_path: Path,
    empty_selected_root: Path,
    offline_runtime_session: _OfflineMatrix,
) -> None:
    """Fencing during verification must reject the upsert without durable side effects."""
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    host = _offline_host(tmp_path, offline_runtime_session)
    path = native_config_path(_account_root(tmp_path))
    before = path.read_bytes()
    pin = PinnedMatrixDevice("@other:example.org", "OTHER", "key")
    key = controller_journal_key(pin)
    verify = AsyncMock(side_effect=lambda *_: offline_runtime_session.bridge().fence())
    offline_runtime_session.deps = replace(offline_runtime_session.deps, verify_controller=verify)
    try:
        await host.handle(_request("start"))
        journal = offline_runtime_session.bridge()._journal
        response = DesktopResponse("old", "session", True)
        journal.queue_response(response, key)
        with pytest.raises(NativeProtocolError, match="stopping"):
            await host.handle(_upsert_request(load_native_config(path).revision, pin))
        assert (path.read_bytes(), [reply for _, reply in journal._pending_responses(key)]) == (before, [response])
    finally:
        await host.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["already-stopping", "stops-during-verify", "stopped-during-verify"])
async def test_upsert_does_not_cross_native_stop_tail(
    tmp_path: Path,
    empty_selected_root: Path,
    offline_runtime_session: _OfflineMatrix,
    when: str,
) -> None:
    """A Stop overtaking an upsert cannot let it write after the bridge relinquishes the journal."""
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    host = _offline_host(tmp_path, offline_runtime_session)
    path = native_config_path(_account_root(tmp_path))
    pin = PinnedMatrixDevice("@other:example.org", "OTHER", "key")
    key = controller_journal_key(pin)
    request = _upsert_request(load_native_config(path).revision, pin)
    before = path.read_bytes()
    verifying, verified = asyncio.Event(), asyncio.Event()
    releasing, released = asyncio.Event(), asyncio.Event()

    async def hold_verification(*_args: object) -> None:
        verifying.set()
        await verified.wait()

    async def hold_resource_release() -> None:
        releasing.set()
        await released.wait()

    async def reject_upsert() -> None:
        with pytest.raises(NativeProtocolError, match="stopping"):
            await host.handle(request)

    offline_runtime_session.deps = replace(offline_runtime_session.deps, verify_controller=hold_verification)
    try:
        await host.handle(_request("start"))
        session = host._slots.accounts[_ACCOUNT_KEY].runtime._required_session()
        session._resources.push_async_callback(hold_resource_release)
        reply = DesktopResponse("old", "session", True)
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            try:
                upsert = group.create_task(reject_upsert()) if when != "already-stopping" else None
                if upsert is not None:
                    await verifying.wait()
                stop = group.create_task(host.handle(_request("stop")))
                await releasing.wait()
                assert not session.live
                session.bridge._journal.queue_response(reply, key)
                if when == "stopped-during-verify":
                    released.set()
                    await stop
                verified.set()
                await (reject_upsert() if upsert is None else upsert)
            finally:
                verified.set()
                released.set()
        assert path.read_bytes() == before
        with closing(DesktopCommandJournal.load(session.bridge.journal_path)) as journal:
            assert [response for _, response in journal._pending_responses(key)] == [reply]
    finally:
        await host.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stop", "last-live", "stopped", "drained-runtime"])
async def test_native_stop_and_unpair_settle_outbox_at_its_owner(  # noqa: PLR0915
    bridge_transport: AsyncMock,
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    empty_selected_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Ordinary Stop flushes; unpair retires queued work and outcomes whether the journal is live or not."""
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    _seed_config(tmp_path, _folder_config(empty_selected_root).to_payload())
    path = native_config_path(_account_root(tmp_path))
    config = load_native_config(path)
    host = _offline_host(tmp_path, offline_runtime_session)
    controller = config.controller
    key = controller_journal_key(controller)
    command = DesktopCommand.from_content(
        _status_event(controller, "@person:example.org", "assistant").source["content"],
    )
    finished = replace(command, request_id="finished", sequence=2)
    response = DesktopResponse(finished.request_id, finished.session_id, True, {})
    try:
        await host.handle(_request("start"))
        bridge = offline_runtime_session.bridge()
        bridge._journal.admit(command, "queued", key)
        bridge._journal.remember_response(finished, "finished", response, key)
        if mode != "last-live":
            bridge_transport.side_effect = (
                [OlmToDeviceSendAbortedError("rescope"), None] if mode == "stop" else OlmToDeviceError("offline")
            )
            if mode == "drained-runtime":
                await host._slots.accounts[_ACCOUNT_KEY].runtime._required_session().close()
            else:
                await host.handle(_request("stop"))
            assert bridge_transport.await_count == (2 if mode == "stop" else 1)
            assert bridge_transport.await_args.args[1] == controller
            bridge_transport.reset_mock(side_effect=True)
        if mode != "stop":
            await host.handle(_request("remove_controller", expected_revision=config.revision, controller_key=key))
            bridge_transport.assert_not_awaited()
        with closing(DesktopCommandJournal.load(bridge.journal_path, controller_key=key)) as journal:
            assert not journal.has_pending_responses()
            assert journal.get(finished.request_id).response == response
            receipt = journal.get(command.request_id)
            assert receipt.command_fingerprint == "queued"
            assert receipt.state == ("queued" if mode == "stop" else "completed")
            if mode != "stop":
                assert receipt.response.result["action_outcome"] == "not_sent"
            if mode == "last-live":
                # Recreate the residual outbox of a removal whose config was saved before retirement.
                journal.queue_response(response)
                residual = replace(command, request_id="residual", sequence=3)
                journal.admit(residual, "residual")
        if mode == "last-live":
            await host.handle(_upsert_request(config.revision + 1, controller))
            paired = load_native_config(path)
            save_native_config(
                path,
                replace(config, revision=paired.revision, controllers=paired.controllers),
                expected_revision=paired.revision,
            )
            await host.handle(_request("start"))
            reopened = offline_runtime_session.bridge()
            await reopened._execute_pending(shell_starts=False)
            await reopened._deliver_pending()
            bridge_transport.assert_not_awaited()
            assert reopened._journal.get(residual.request_id, key).response.result["action_outcome"] == "not_sent"
            assert reopened._journal.get(finished.request_id, key).response == response
    finally:
        await host.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("target_index", [0, 1], ids=["primary", "secondary"])
async def test_live_repair_revokes_only_target_grants(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_index: int,
) -> None:
    _enable_primary_screen_offline(monkeypatch)
    devices = (
        PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"),
        PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2"),
    )
    keys = [controller_journal_key(device) for device in devices]
    host = _offline_host(tmp_path, offline_runtime_session)
    payload = _config_payload() | {
        "allowed_app_ids": ["primary-screen"],
        "files": {"roots": []},
        "shell": {"enabled": True},
    }
    _seed_config(tmp_path, payload)
    await host.handle(_upsert_request(1, devices[1]))
    await host.handle(_request("start"))
    try:
        for key in keys:
            await host.handle(_request("grant_control", until_revoked=True, scope="computer", controller_key=key))
            await host.handle(_request("grant_shell", until_revoked=True, controller_key=key))
        before = _account_status(host)
        for key in keys:
            assert before["authority"]["controllers"][key]["control_available"] is True
            assert before["shell"]["controllers"][key]["auto_approve_until_revoked"] is True

        old_entry = before["config"]["controllers"][target_index]
        updated = await host.handle(
            _upsert_request(
                2,
                devices[target_index],
                requester_ids=old_entry["allowed_requester_ids"],
                agent_names=old_entry["allowed_agent_names"],
            ),
        )
        status = _result_account(updated)
        assert [entry["controller_key"] for entry in status["config"]["controllers"]] == keys
        assert status["config"]["controllers"][target_index]["pairing_id"] != old_entry["pairing_id"]
        other_key = keys[1 - target_index]
        target_key = keys[target_index]
        assert status["authority"]["controllers"][target_key]["control_available"] is False
        assert status["shell"]["controllers"][target_key]["auto_approve_until_revoked"] is False
        assert status["authority"]["controllers"][other_key] == before["authority"]["controllers"][other_key]
        assert status["shell"]["controllers"][other_key] == before["shell"]["controllers"][other_key]
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_grant_control_and_shell_accept_optional_controller_key(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional controller_key scopes grant/revoke to one controller; omitting it applies to all configured controllers."""
    _enable_primary_screen_offline(monkeypatch)
    ctrl_1 = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2")
    key_1, key_2 = controller_journal_key(ctrl_1), controller_journal_key(ctrl_2)

    host = _offline_host(tmp_path, offline_runtime_session)
    payload = _config_payload() | {
        "allowed_app_ids": ["primary-screen"],
        "files": {"roots": []},
        "shell": {"enabled": True},
    }
    _seed_config(tmp_path, payload)
    await host.handle(_upsert_request(1, ctrl_2))
    await host.handle(_request("start"))
    try:
        await host.handle(_request("grant_control", until_revoked=True, scope="computer", controller_key=key_1))
        await host.handle(_request("grant_shell", until_revoked=True, controller_key=key_1))
        st = _account_status(host)
        assert (
            st["authority"]["controllers"][key_1]["control_scope"],
            st["authority"]["controllers"][key_2]["control_available"],
        ) == ("computer", False)
        assert (
            st["shell"]["controllers"][key_1]["auto_approve_until_revoked"],
            st["shell"]["controllers"][key_2]["auto_approve_until_revoked"],
        ) == (True, False)

        for action, code in (("grant_control", "control_denied"), ("grant_shell", "shell_denied")):
            with pytest.raises(NativeProtocolError) as refused:
                await host.handle(_request(action, duration_seconds=60, controller_key='["@x","D","k"]'))
            assert refused.value.code == code

        await host.handle(_request("grant_control", duration_seconds=60, controller_key=key_2))
        await host.handle(_request("grant_shell", duration_seconds=60, controller_key=key_2))
        await host.handle(_request("revoke_control", controller_key=key_1))
        await host.handle(_request("revoke_shell", controller_key=key_1))
        st = _account_status(host)
        assert (
            st["authority"]["controllers"][key_1]["control_available"],
            st["authority"]["controllers"][key_2]["control_available"],
        ) == (False, True)
        assert (
            st["shell"]["controllers"][key_1]["auto_approve_until_revoked"],
            st["shell"]["controllers"][key_2]["auto_approve_remaining_seconds"] > 0,
        ) == (False, True)

        # Omitting controller_key on grant scopes ONLY to primary controller (key_1), never leaking to key_2.
        await host.handle(_request("revoke_control"))
        await host.handle(_request("revoke_shell"))
        await host.handle(_request("grant_control", until_revoked=True, scope="computer"))
        await host.handle(_request("grant_shell", until_revoked=True))
        st = _account_status(host)
        assert st["authority"]["controllers"][key_1]["control_scope"] == "computer"
        assert st["authority"]["controllers"][key_2]["control_available"] is False
        assert st["shell"]["controllers"][key_1]["auto_approve_until_revoked"] is True
        assert st["shell"]["controllers"][key_2]["auto_approve_until_revoked"] is False

        # Grant key_2 explicitly too, then revoke without controller_key must revoke BOTH (fail-closed).
        await host.handle(_request("grant_control", duration_seconds=60, controller_key=key_2))
        await host.handle(_request("grant_shell", duration_seconds=60, controller_key=key_2))
        await host.handle(_request("revoke_control"))
        await host.handle(_request("revoke_shell"))
        st = _account_status(host)
        assert all(entry["control_available"] is False for entry in st["authority"]["controllers"].values())
        assert all(entry["auto_approve_until_revoked"] is False for entry in st["shell"]["controllers"].values())
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_pair_targets_selected_controller_when_stopped(
    offline_runtime_session: _OfflineMatrix,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopped pair(controller_key=...) targets that exact controller, defaults to primary, and returns device identity."""
    ctrl_1 = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2")
    key_2 = controller_journal_key(ctrl_2)

    host = _offline_host(tmp_path, offline_runtime_session)
    _seed_config(tmp_path)
    await host.handle(_upsert_request(1, ctrl_2, requester_ids=["@bob:example.org"], agent_names=["helper"]))

    with pytest.raises(NativeProtocolError) as unknown:
        await host.handle(_request("pair", code="bad-code", controller_key='["@missing:example.org", "D", "k"]'))
    assert unknown.value.code == "invalid_request"

    stopped_targets: list[PinnedMatrixDevice] = []
    fake_owner = SimpleNamespace(client=object(), close=AsyncMock())

    async def fake_open_client(*_args: object, **_kwargs: object) -> object:
        return fake_owner

    async def fake_claim(_owner: object, controller: PinnedMatrixDevice, *, code: str) -> str:
        stopped_targets.append(controller)
        return desktop_pairing_verification(code, "stopped-ed25519")

    monkeypatch.setattr("mindroom.desktop.session.open_desktop_client", fake_open_client)
    monkeypatch.setattr("mindroom.desktop.session.client_ed25519_fingerprint", lambda _client: "stopped-ed25519")
    monkeypatch.setattr("mindroom.desktop.pairing_client.send_desktop_pairing_claim", fake_claim)

    stopped_b = await host.handle(_request("pair", code="code-b", controller_key=key_2))
    expected_ver_b = desktop_pairing_verification("code-b", "stopped-ed25519")
    assert stopped_targets == [ctrl_2]
    assert stopped_b["verification"] == expected_ver_b
    assert stopped_b["confirmation_command"] == f"!desktop confirm code-b {expected_ver_b}"
    assert stopped_b["agent_confirmation_command"] == f"!desktop confirm helper code-b {expected_ver_b}"
    assert stopped_b["device_id"] == "LOCAL"
    assert stopped_b["device_ed25519"] == "stopped-ed25519"

    stopped_a = await host.handle(_request("pair", code="code-a"))
    assert stopped_targets == [ctrl_2, ctrl_1]
    assert stopped_a["device_id"] == "LOCAL"
    assert stopped_a["device_ed25519"] == "stopped-ed25519"


@pytest.mark.asyncio
async def test_pair_targets_selected_controller_while_running_preserving_handles(
    offline_runtime_session: _OfflineMatrix,
    bridge_transport: AsyncMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running pair(controller_key=B) uses the live bridge client without stopping it or dropping A's handles."""
    _enable_primary_screen_offline(monkeypatch)
    ctrl_1 = PinnedMatrixDevice("@controller:example.org", "DEVICE", "key")
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2")
    key_1 = controller_journal_key(ctrl_1)
    key_2 = controller_journal_key(ctrl_2)

    payload = _config_payload() | {
        "allowed_app_ids": ["primary-screen"],
        "files": {"roots": []},
        "shell": {"enabled": True},
    }
    _seed_config(tmp_path, payload)
    host = _offline_host(tmp_path, offline_runtime_session)
    await host.handle(_request("start"))
    try:
        bridge = offline_runtime_session.bridge()
        await host.handle(_request("grant_shell", until_revoked=True, controller_key=key_1))
        await bridge.on_to_device_event(
            _shell_event("sleep 30", tmp_path, request_id="live-keep", sequence=1, timeout_seconds=1),
        )
        await bridge._execute_pending(shell_starts=True)
        await bridge._deliver_pending()
        handle_1 = str(DesktopResponse.from_content(bridge_transport.await_args.kwargs["content"]).result["handle"])

        await host.handle(_upsert_request(1, ctrl_2, requester_ids=["@carol:example.org"], agent_names=["coder"]))
        live_claims: list[tuple[PinnedMatrixDevice, str]] = []
        live_fingerprint = "live-helper-ed25519"

        async def resolve_live(_client: object, _controller: PinnedMatrixDevice) -> None:
            return None

        async def send_live_claim(
            _client: object,
            controller: PinnedMatrixDevice,
            *,
            event_type: str,
            content: dict[str, object],
        ) -> None:
            assert event_type == DESKTOP_PAIRING_CLAIM_EVENT_TYPE
            claim = DesktopPairingClaim.from_content(content)
            live_claims.append((controller, claim.token))
            verification = desktop_pairing_verification(claim.token, live_fingerprint)
            ack = AuthenticatedToDeviceEvent(
                source={"content": DesktopPairingAccepted(verification).to_content()},
                sender=controller.user_id,
                type=DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE,
                authenticated_sender=AuthenticatedDevice(
                    controller.user_id,
                    controller.device_id,
                    "curve",
                    controller.ed25519,
                ),
            )
            for callback in list(offline_runtime_session.owner.client.to_device_callbacks):
                if (result := callback.func(ack)) is not None:
                    await result

        monkeypatch.setattr("mindroom.desktop.pairing_client.client_ed25519_fingerprint", lambda _c: live_fingerprint)
        monkeypatch.setattr("mindroom.desktop.session.client_ed25519_fingerprint", lambda _c: live_fingerprint)
        monkeypatch.setattr("mindroom.desktop.pairing_client.resolve_pinned_device", resolve_live)
        monkeypatch.setattr("mindroom.desktop.pairing_client.send_encrypted_to_device", send_live_claim)
        monkeypatch.setattr(
            "mindroom.desktop.pairing_client.authenticated_sender_matches",
            lambda _client, event, pinned: (
                event.sender == pinned.user_id
                and event.authenticated_sender.device_id == pinned.device_id
                and event.authenticated_sender.ed25519 == pinned.ed25519
            ),
        )

        live_result = await host.handle(_request("pair", code="code-b-live", controller_key=key_2))
        expected_ver = desktop_pairing_verification("code-b-live", live_fingerprint)
        assert live_claims == [(ctrl_2, "code-b-live")]
        assert live_result["verification"] == expected_ver
        assert live_result["confirmation_command"] == f"!desktop confirm code-b-live {expected_ver}"
        assert live_result["agent_confirmation_command"] == f"!desktop confirm coder code-b-live {expected_ver}"
        assert live_result["device_id"] == "LOCAL"
        assert live_result["device_ed25519"] == live_fingerprint
        assert _result_account(live_result)["bridge"]["state"] == "observe_only"
        assert len(offline_runtime_session.owner.client.to_device_callbacks) == 1
        assert [h["handle"] for h in _account_status(host)["shell"]["handles"]] == [handle_1]
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_config_mutations_refuse_already_running_when_other_host_holds_lock(tmp_path: Path) -> None:
    """Stopped config-mutating actions fail with already_running and never touch native_config.json while host.lock is held."""
    ctrl_2 = PinnedMatrixDevice("@controller2:example.org", "DEVICE2", "key2")
    ctrl_3 = PinnedMatrixDevice("@controller3:example.org", "DEVICE3", "key3")
    key_2 = controller_journal_key(ctrl_2)

    owner_host = _host(tmp_path, FakeRuntime())
    _seed_config(tmp_path)
    await owner_host.handle(_upsert_request(1, ctrl_2))
    await owner_host.handle(_request("start"))
    try:
        config_file = native_config_path(_account_root(tmp_path))
        before = config_file.read_bytes()
        other_host = _host(tmp_path, FakeRuntime())
        mutating_requests = [
            _request("set_allowed_apps", expected_revision=2, allowed_app_ids=["com.example.Other"]),
            _local_access_request(2, [], enabled=True),
            _request(
                "set_browser_config",
                expected_revision=2,
                browser={"enabled": False, "executable_path": None},
            ),
            _request(
                "finish_setup",
                expected_revision=2,
                expected_session={
                    "homeserver": "https://example.org",
                    "user_id": "@desktop:example.org",
                    "device_id": "D",
                },
            ),
            _upsert_request(2, ctrl_3),
            _request("remove_controller", expected_revision=2, controller_key=key_2),
        ]
        for req in mutating_requests:
            with pytest.raises(NativeProtocolError) as refused:
                await other_host.handle(req)
            assert refused.value.code == "already_running", f"{req.action} returned {refused.value.code}"
            assert config_file.read_bytes() == before
    finally:
        await owner_host.shutdown()


def test_set_browser_config_supports_profile_and_cdp_modes_and_connects_without_npx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native host saves profile/cdp browser modes, advertises stable_targeting, and connects without npx."""

    class _BrowserFakeRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.browser_connected = False

        async def connect_browser(self) -> None:
            self.browser_connected = True

        async def disconnect_browser(self) -> None:
            self.browser_connected = False

        def status(self) -> dict[str, object]:
            return {**super().status(), "browser_connected": self.browser_connected}

    runtime = _BrowserFakeRuntime()
    host = _host(tmp_path, runtime)
    _seed_config(tmp_path)
    profile_dir = tmp_path / "managed-profile"

    # Switch to profile mode.
    saved_profile = asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=1,
                browser={
                    "enabled": True,
                    "mode": "profile",
                    "profile_dir": str(profile_dir),
                    "allow_private_networks": True,
                },
            ),
        ),
    )
    browser_status = cast("dict[str, object]", _result_account(saved_profile)["browser"])
    assert browser_status["configured"] is True
    assert browser_status["mode"] == "profile"
    assert browser_status["stable_targeting"] is True
    assert browser_status["profile_dir"] == str(profile_dir)
    assert browser_status["allow_private_networks"] is True

    # Profile mode reports runtime="missing" when Playwright is absent, and fails browser_connect cleanly.
    import sys  # noqa: PLC0415

    executable = tmp_path / "fake-chromium"
    executable.touch()
    asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=2,
                browser={
                    "enabled": True,
                    "mode": "profile",
                    "profile_dir": str(profile_dir),
                    "executable_path": str(executable),
                    "allow_private_networks": True,
                },
            ),
        ),
    )
    with monkeypatch.context() as no_pw:
        no_pw.setitem(sys.modules, "playwright", None)
        no_pw.setitem(sys.modules, "playwright.async_api", None)
        assert _account_status(host)["browser"]["runtime"] == "missing"
        asyncio.run(host.handle(_request("start")))
        with pytest.raises(NativeProtocolError) as missing_pw_err:
            asyncio.run(host.handle(_request("browser_connect")))
        assert missing_pw_err.value.code == "browser_unavailable"
        assert "uv pip install 'mindroom[browser]'" in (missing_pw_err.value.recovery or "")
        asyncio.run(host.handle(_request("stop")))

    # With Playwright + executable present, profile mode does NOT require npx to report runtime available or connect.
    monkeypatch.setattr("mindroom.desktop.local_browser_runtime.shutil.which", lambda _cmd: None)
    assert _account_status(host)["browser"]["runtime"] == "available"
    asyncio.run(host.handle(_request("start")))
    connected = asyncio.run(host.handle(_request("browser_connect")))
    assert _result_account(connected)["browser"]["extension"] == "connected"
    asyncio.run(host.handle(_request("stop")))

    # Switch to CDP mode and validate local-only cdp_url.
    with pytest.raises(NativeProtocolError) as bad_cdp:
        asyncio.run(
            host.handle(
                _request(
                    "set_browser_config",
                    expected_revision=3,
                    browser={"enabled": True, "mode": "cdp", "cdp_url": "http://remote.example:9222"},
                ),
            ),
        )
    assert bad_cdp.value.code == "invalid_request"

    saved_cdp = asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=3,
                browser={"enabled": True, "mode": "cdp", "cdp_url": "http://127.0.0.1:9222"},
            ),
        ),
    )
    cdp_status = cast("dict[str, object]", _result_account(saved_cdp)["browser"])
    assert cdp_status["mode"] == "cdp"
    assert cdp_status["stable_targeting"] is True
    assert cdp_status["cdp_url"] == "http://127.0.0.1:9222"
    assert cdp_status["profile_dir"] is None

    loaded = load_native_config(native_config_path(_account_root(tmp_path)))
    assert loaded.browser.mode == "cdp"
    assert loaded.browser.cdp_url == "http://127.0.0.1:9222"


def test_native_host_browser_allow_loopback_status_update_and_preservation(tmp_path: Path) -> None:
    """Native host advertises allow_loopback, updates it via set_browser_config, and preserves it when omitted."""
    host = _host(tmp_path, FakeRuntime())
    assert cast("dict[str, object]", _account_status(host)["browser"])["allow_loopback"] is False

    _seed_config(tmp_path)
    initial_browser = cast("dict[str, object]", _account_status(host)["browser"])
    assert initial_browser["allow_loopback"] is False
    assert initial_browser["allow_private_networks"] is False

    enabled = asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=1,
                browser={"enabled": True, "mode": "profile", "allow_loopback": True},
            ),
        ),
    )
    enabled_browser = cast("dict[str, object]", _result_account(enabled)["browser"])
    assert enabled_browser["allow_loopback"] is True
    assert enabled_browser["allow_private_networks"] is False

    # Omitting allow_loopback in a subsequent update preserves the saved True value.
    preserved = asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=2,
                browser={"enabled": True, "mode": "cdp", "cdp_url": "http://127.0.0.1:9222"},
            ),
        ),
    )
    assert cast("dict[str, object]", _result_account(preserved)["browser"])["allow_loopback"] is True
    assert load_native_config(native_config_path(_account_root(tmp_path))).browser.allow_loopback is True

    # Explicitly setting allow_loopback=False disables it again; non-boolean values fail closed.
    disabled = asyncio.run(
        host.handle(
            _request(
                "set_browser_config",
                expected_revision=3,
                browser={"enabled": True, "allow_loopback": False},
            ),
        ),
    )
    assert cast("dict[str, object]", _result_account(disabled)["browser"])["allow_loopback"] is False
    assert load_native_config(native_config_path(_account_root(tmp_path))).browser.allow_loopback is False

    with pytest.raises(NativeProtocolError) as invalid_flag:
        asyncio.run(
            host.handle(
                _request(
                    "set_browser_config",
                    expected_revision=4,
                    browser={"enabled": True, "allow_loopback": "true"},
                ),
            ),
        )
    assert invalid_flag.value.code == "invalid_request"


@pytest.mark.asyncio
async def test_native_host_browser_extension_state_tracks_session_separately_from_live_peer(tmp_path: Path) -> None:
    """browser.extension reflects provider session state while device.extension_peer tracks live hub peers."""
    import struct  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    from mindroom.desktop.browser_extension_hub import BrowserExtensionHub  # noqa: PLC0415

    class _BrowserToggleRuntime(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.browser_connected = False

        async def connect_browser(self) -> None:
            self.browser_connected = True

        async def disconnect_browser(self) -> None:
            self.browser_connected = False

        def status(self) -> dict[str, object]:
            return {**super().status(), "browser_connected": self.browser_connected}

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-peer-") as sock_dir:
        sock_path = Path(sock_dir) / "relay.sock"
        hub = BrowserExtensionHub(socket_path=sock_path, bundled_extension_version="1.2.0")
        peer_connected, peer_gone_evt = asyncio.Event(), asyncio.Event()
        hub.add_active_peer_listener(lambda peer: peer_connected.set() if peer is not None else peer_gone_evt.set())
        runtime = _BrowserToggleRuntime()
        _seed_config(tmp_path)
        host = _NativeDesktopHost(
            _device_paths(tmp_path),
            helper_version="1.2.3",
            dependencies=_NativeHostDependencies(
                runtime_factory=lambda _paths, _config: runtime,
                extension_hub=hub,
            ),
        )
        await host._start_extension_hub()
        _reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            hello = json.dumps(
                {
                    "t": "hello",
                    "browserName": "Brave",
                    "userAgent": "Mozilla/5.0 Chrome/135.0.0.0",
                    "extensionVersion": "1.0.0",
                    "instanceId": "peer-state-test",
                    "paused": False,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            writer.write(struct.pack("<I", len(hello)) + hello)
            await writer.drain()
            await asyncio.wait_for(peer_connected.wait(), timeout=2.0)

            # 1. Browser disabled: live peer is connected, but browser.extension stays disabled.
            disabled_browser = cast("dict[str, Any]", _account_status(host)["browser"])
            assert disabled_browser["extension"] == "disabled"
            assert (
                _device_status(host)["extension_peer"]["state"],
                _device_status(host)["extension_peer"]["browser_name"],
            ) == (
                "connected",
                "Brave",
            )
            assert _device_status(host)["extension_peer"]["bundled_extension_version"] == "1.2.0"
            assert _device_status(host)["extension_peer"]["outdated"] is True

            # 2. Browser enabled + stopped: live peer is connected, but session is disconnected.
            await host.handle(
                _request(
                    "set_browser_config",
                    expected_revision=1,
                    browser={"enabled": True, "mode": "extension"},
                ),
            )
            enabled_stopped = cast("dict[str, Any]", _account_status(host)["browser"])
            assert enabled_stopped["extension"] == "disconnected"
            assert _device_status(host)["extension_peer"]["state"] == "connected"

            # 3. Bridge started + browser connected: both extension and extension_peer report connected.
            await host.handle(_request("start"))
            await host.handle(_request("browser_connect"))
            connected = cast("dict[str, Any]", _account_status(host)["browser"])
            assert connected["extension"] == "connected"
            assert _device_status(host)["extension_peer"]["state"] == "connected"

            # 4. Browser disconnected: browser.extension flips to disconnected while live peer stays connected.
            await host.handle(_request("browser_disconnect"))
            disconnected = cast("dict[str, Any]", _account_status(host)["browser"])
            assert disconnected["extension"] == "disconnected"
            assert _device_status(host)["extension_peer"]["state"] == "connected"

            # 5. Live peer disconnects: extension_peer flips to waiting while browser.extension stays disconnected.
            writer.close()
            await writer.wait_closed()
            await asyncio.wait_for(peer_gone_evt.wait(), timeout=2.0)
            peer_gone = cast("dict[str, Any]", _account_status(host)["browser"])
            assert peer_gone["extension"] == "disconnected"
            assert _device_status(host)["extension_peer"]["state"] == "waiting"
        finally:
            writer.close()
            await host.shutdown()
            await hub.stop()


@pytest.mark.asyncio
async def test_yield_status_uses_starting_slots_account_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Emit both transitions via the normal NDJSON writer, without attaching Matrix or native APIs."""
    host = _host(tmp_path)
    _seed_config(tmp_path)
    output = io.BytesIO()

    async def start(runtime: _NativeBridgeRuntime) -> None:
        callback = runtime._on_foreground_yield_changed
        assert callback is not None
        callback(True)
        callback(False)

    async def read(_stream: object) -> bytes:
        await host.handle(_request("start"))
        return b""

    monkeypatch.setattr(_NativeBridgeRuntime, "start", start)
    monkeypatch.setattr(native_host, "_read_native_line", read)
    await _serve_native_stream(host, input_stream=io.BytesIO(), output_stream=output)
    frames = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [frame for frame in frames if frame["type"] == "foreground_yield"] == [
        {"v": 2, "type": "foreground_yield", "account_key": _ACCOUNT_KEY, "yielding": state} for state in (True, False)
    ]


@pytest.mark.asyncio
async def test_default_native_runtime_binds_and_retires_account_hud(
    tmp_path: Path,
    offline_runtime_session: _OfflineMatrix,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thread device HUD state through the production runtime/session factories, not a custom runtime."""
    _mock_macos_permissions(monkeypatch)
    _seed_config(tmp_path)
    provider = Mock()
    monkeypatch.setattr("mindroom.desktop.bridge_session.LocalDesktopProvider", lambda **_: provider)
    monkeypatch.setattr("mindroom.desktop.bridge_session.DesktopBridge", ManualBridge)
    monkeypatch.setattr(
        native_host,
        "_NativeBridgeRuntime",
        partial(_NativeBridgeRuntime, deps=offline_runtime_session.deps),
    )
    host = _host(tmp_path)
    host._overlays.windows(frozenset({7}), available=False)
    try:
        await host.handle(_request("start"))
        bridge = offline_runtime_session.bridge()
        assert bridge.overlay is not None
        assert bridge.overlay.account == _ACCOUNT_KEY
        assert bridge.approval_interlock is host._approval_interlock
        provider.set_excluded_window_ids.assert_called_once_with(frozenset({7}), frozenset({7}))
        await host.handle(_request("stop"))
        assert bridge.overlay is None
        host._overlays.windows(frozenset({8}), available=False)
        provider.set_excluded_window_ids.assert_called_once_with(frozenset({7}), frozenset({7}))
    finally:
        await host.shutdown()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX native stdio pipes")
async def test_broken_stdout_fences_all_slots_while_stdin_stays_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing the Stop channel must fence every account before waiting for an active gesture to release."""
    draining, release = asyncio.Event(), asyncio.Event()
    fenced: list[FakeRuntime] = []

    class ActiveRuntime(FakeRuntime):
        def fence(self) -> None:
            fenced.append(self)

        async def stop(self) -> None:
            assert len(fenced) == 2
            draining.set()
            await release.wait()
            await super().stop()

    host = _host(tmp_path)
    runtimes = [ActiveRuntime(), ActiveRuntime()]
    for key, runtime in zip((_ACCOUNT_KEY, "a" * 64), runtimes, strict=True):
        slot = host._slots.resolve(key, create=True)
        slot.runtime = runtime
        host._slots.accounts[key] = slot
        await runtime.start()
    shutdown = AsyncMock(wraps=host.shutdown)
    monkeypatch.setattr(host, "shutdown", shutdown)
    with _native_pipe() as (stdin, commands), _native_pipe() as (reader, output):
        serving = asyncio.create_task(_serve_native_stream(host, input_stream=stdin, output_stream=output))
        try:
            assert json.loads(await asyncio.to_thread(reader.readline))["type"] == "hello"
            host._overlays.windows(frozenset({12}), available=True)
            assert host._overlays.show(_ACCOUNT_KEY, str(uuid4()), {"type": "confirm_show"})
            commands.write(b'{"v":')  # A partial record cannot hold shutdown hostage either.
            reader.close()
            assert host._on_yield is not None
            host._on_yield(_ACCOUNT_KEY, True)
            await asyncio.wait_for(draining.wait(), timeout=2)
            assert fenced == runtimes
            assert host._overlays.confirming()
            assert host._overlays._windows == frozenset({12})
            assert not serving.done()
            for request in (_request("grant_control", duration_seconds=60), _request("start")):
                with pytest.raises(NativeProtocolError, match=r"not running|shutting down"):
                    await host.handle(request)
            release.set()
            await asyncio.wait_for(asyncio.shield(serving), timeout=2)
            assert not commands.closed
        finally:
            release.set()
            commands.close()
            await serving
    shutdown.assert_awaited_once()
    assert [runtime.stopped for runtime in runtimes] == [1, 1]
    assert not host._overlays.confirming()
    assert not host._overlays._windows
