"""The native host routes lifecycle and authority independently per Matrix account."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import nio
import pytest

from mindroom.constants import RuntimePaths
from mindroom.desktop.account_key import desktop_account_key, normalize_homeserver_url
from mindroom.desktop.browser_extension_install import inspect_browser_extension, install_browser_extension
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host import (
    _NativeBridgeRuntime,
    _NativeDesktopHost,
    _NativeHostDependencies,
    desktop_host_lock,
)
from mindroom.desktop.native_protocol import _NATIVE_ACTIONS, NativeProtocolError, NativeRequest, parse_native_request
from mindroom.desktop.session import (
    DesktopMatrixSession,
    desktop_session_path,
    save_desktop_session,
)
from mindroom.desktop.shell import DesktopShellError
from tests.desktop_helpers import login_environment as login_environment  # noqa: PLC0414
from tests.test_desktop_native_host import (
    FakeMatrixOwner,
    FakeRuntime,
    _config_payload,
    _enable_primary_screen_offline,
    _mock_macos_permissions,
    _seed_config,
    offline_session_deps,
)
from tests.test_desktop_shell import request as shell_request
from tests.test_desktop_shell import wait_pending

if TYPE_CHECKING:
    from pathlib import Path

_HOME = "https://example.org"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_LIVE_ACTIONS = frozenset({"live_desktop_open", "live_desktop_packet", "live_desktop_close"})


def _paths(root: Path) -> RuntimePaths:
    return RuntimePaths(root / "config.yaml", root, root / ".env", root, process_env={"DESKTOP_TEST": "yes"})


def _request(action: str, **parameters: object) -> NativeRequest:
    return NativeRequest("account-test", action, parameters)


def _wire_request(action: str, **parameters: object) -> NativeRequest:
    version = 2 if action in {"set_excluded_windows", "overlay_event"} else 1
    frame = {"v": version, "request_id": str(uuid4()), "action": action, "parameters": parameters}
    return parse_native_request(json.dumps(frame).encode())


def _slot_paths(root: Path, key: str) -> RuntimePaths:
    return _paths(root / "accounts" / key)


def _accounts(host: _NativeDesktopHost) -> dict[str, Any]:
    return cast("dict[str, Any]", host.status()["accounts"])


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        (" HTTP://ExAmPlE.org:80///?x=1#fragment ", "http://example.org"),
        ("https://EXAMPLE.org:443/matrix///", "https://example.org/matrix"),
        ("https://example.org:8448/Custom/Path/", "https://example.org:8448/Custom/Path"),
        ("HTTPS://[2001:DB8::A]:443/", "https://[2001:db8::a]"),
        ("http://[::1]:8080/base", "http://[::1]:8080/base"),
        ("https://☃.example", "https://xn--n3h.example"),
    ],
)
def test_normalize_homeserver(raw: str, normalized: str) -> None:
    """Normalize transport endpoints without changing subpath case."""
    assert normalize_homeserver_url(raw) == normalized


@pytest.mark.parametrize(
    ("homeserver", "user_id", "key"),
    [
        ("https://matrix.example.org", _ALICE, "e3b293d5c8ad14a5a3af4265554e9e63f49d34231d3b73e823c3caccc2a94348"),
        ("https://matrix.example.org:443/", _ALICE, "e3b293d5c8ad14a5a3af4265554e9e63f49d34231d3b73e823c3caccc2a94348"),
        (
            "http://localhost:8008/sub/",
            "@bob:localhost",
            "b05b135c5126d862045099b1bb117c7d78e861c9f3d176d32cc4a4aaa1a7c082",
        ),
        (
            "https://EXAMPLE.org:443/matrix///?x=1#f",
            "@álîce:example.org",
            "07be3d9e7dc4c75d5f06325595ded11ce9ebd967283b99e2e341166e5d1d5de4",
        ),
    ],
)
def test_account_key_matches_javascript_json_utf8_vector(homeserver: str, user_id: str, key: str) -> None:
    """Match the Track 2 vectors and preserve non-ASCII JSON literals."""
    assert desktop_account_key(homeserver, user_id) == key


@pytest.mark.parametrize(
    ("raw", "normalized", "key"),
    [
        (
            "HTTP://[2001:0DB8:0:0:0:0:0:1]:8008/matrix///",
            "http://[2001:db8::1]:8008/matrix",
            "f6c5bb556225566b94cd21699be5e4b34ad9e28c0bc06ef11ee2a0c2dbadcbb1",
        ),
        (
            "https://Bücher.Example:443/a/../B%20C/",
            "https://xn--bcher-kva.example/B%20C",
            "b91076f3de2a83605279635d39139f97557269c88df679b0889bcdebfbec8450",
        ),
        (
            "https://straße.example/%2E%2e/base/./a%2fb",
            "https://xn--strae-oqa.example/base/a%2fb",
            "5c12c47088041742644cf010abb82646be2e5c487e28cd7ee9fb2b6da53e8e39",
        ),
        (
            'https://example.org/space here/é/[]|^`{}<>"%2f/',
            "https://example.org/space%20here/%C3%A9/[]|%5E%60%7B%7D%3C%3E%22%2f",
            "033ce17860e7ef129e2ba20cf8bcd4ab583ad7f22e41639c6f19f9d87502efb3",
        ),
        (
            "https://example.org/a//b/../../x//y/",
            "https://example.org/a/x//y",
            "42734f16ffc4331bcf623eaf6c429fa67bb302a278f8fef39e09647e3854e93c",
        ),
        (
            r"https://%65xample.org/path\to///",
            "https://example.org/path/to",
            "c9746a0467e18a36dd9a8e868c7cd299f846cedcde4e046a51b1cd59d11377df",
        ),
        (
            "http://0x7f.01:80/path/",
            "http://127.0.0.1/path",
            "b50813b7b29a2299781ef0dd7d4602bf768ece02c021d3dc3363988ee3aec42c",
        ),
    ],
)
def test_account_key_matches_whatwg_url_vectors(raw: str, normalized: str, key: str) -> None:
    """Match Node's WHATWG URL parser as well as the resulting account key."""
    assert normalize_homeserver_url(raw) == normalized
    assert desktop_account_key(raw, _ALICE) == key


@pytest.mark.parametrize(
    ("homeserver", "user_id"),
    [
        ("ftp://example.org", _ALICE),
        ("https:///path", _ALICE),
        ("https://user@example.org", _ALICE),
        ("https://example.org:65536", _ALICE),
        (_HOME, ""),
        (_HOME, f" {_ALICE}"),
    ],
)
def test_invalid_account_identity(homeserver: str, user_id: str) -> None:
    """Reject invalid URLs and ambiguous Matrix IDs."""
    with pytest.raises(ValueError, match=r"homeserver|user_id"):
        desktop_account_key(homeserver, user_id)


async def _assert_scoped_shell_approval(
    host: _NativeDesktopHost,
    runtime: _NativeBridgeRuntime,
    owner: str,
    sibling: str,
    cwd: Path,
) -> None:
    shell = runtime._required_bridge().shell
    assert shell is not None
    execution = asyncio.create_task(shell.execute(shell_request("pwd", cwd)))
    try:
        approval_id = await wait_pending(shell)
        decision = {"approval_id": approval_id, "approved": False, "auto_approve_seconds": 0}
        with pytest.raises(NativeProtocolError, match="No matching pending shell command"):
            await host.handle(_request("decide_shell", account_key=sibling, **decision))
        pending = _accounts(host)[owner]["shell"]["pending"]
        assert (pending["approval_id"], pending["account_key"], pending["homeserver"], pending["user_id"]) == (
            approval_id,
            owner,
            _HOME,
            _BOB,
        )
        await host.handle(_request("decide_shell", account_key=owner, **decision))
        with pytest.raises(DesktopShellError, match="denied locally"):
            await execution
    finally:
        if not execution.done():
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)


@pytest.mark.asyncio
async def test_two_live_accounts_isolate_authority_and_keep_root_lock_until_last_stop(  # noqa: PLR0915 - one two-account flow
    tmp_path: Path,
    login_environment: AsyncMock,  # noqa: ARG001 - replace the real login shell with a portable fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping native runtimes keep independent permissions and shared process ownership."""
    _enable_primary_screen_offline(monkeypatch)
    permissions = _mock_macos_permissions(monkeypatch)
    permissions["ax"] = permissions["sr"] = True
    paths = _paths(tmp_path)
    runtimes: dict[str, _NativeBridgeRuntime] = {}

    def make_runtime(slot_paths: RuntimePaths, config: NativeDesktopConfig) -> _NativeBridgeRuntime:
        assert slot_paths.config_path == paths.config_path
        assert slot_paths.env_path == paths.env_path
        assert slot_paths.process_env == paths.process_env
        runtime = _NativeBridgeRuntime(slot_paths, config, offline_session_deps(FakeMatrixOwner()))
        runtimes[slot_paths.storage_root.name] = runtime
        return runtime

    alice, bob = desktop_account_key(_HOME, _ALICE), desktop_account_key(_HOME, _BOB)
    for account, user in ((alice, _ALICE), (bob, _BOB)):
        root = tmp_path / user[1:].split(":")[0]
        root.mkdir()
        _seed_config(
            tmp_path,
            _config_payload()
            | {
                "allowed_app_ids": ["primary-screen"],
                "files": {"roots": [str(root)]},
                "shell": {"enabled": True},
                "browser": {
                    **cast("dict[str, object]", _config_payload()["browser"]),
                    "mode": "cdp",
                    "cdp_url": "http://127.0.0.1:9222",
                },
                "controller": {"user_id": user, "device_id": "DEVICE", "ed25519": "key"},
            },
            account_key=account,
        )
        save_desktop_session(
            desktop_session_path(_slot_paths(tmp_path, account)),
            DesktopMatrixSession(_HOME, user, "LOCAL", "fixture-token"),
        )
    host = _NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=_NativeHostDependencies(runtime_factory=make_runtime),
    )
    try:
        for account in (alice, bob):
            await host.handle(_request("start", account_key=account))
        await _assert_scoped_shell_approval(host, runtimes[bob], bob, alice, tmp_path / "bob")
        await host.handle(_request("grant_shell", account_key=alice, until_revoked=True))
        await host.handle(_request("grant_control", account_key=alice, duration_seconds=60))
        status = _accounts(host)
        assert status[alice]["bridge"]["state"] == "control"
        assert status[bob]["bridge"]["state"] == "observe_only"
        assert status[alice]["authority"]["control_available"] is True
        assert status[bob]["authority"]["control_available"] is False
        assert status[alice]["shell"]["auto_approve_until_revoked"] is True
        assert status[bob]["shell"]["auto_approve_until_revoked"] is False
        for account, name in ((alice, "alice"), (bob, "bob")):
            assert status[account]["config"]["file_roots"] == [str(tmp_path / name)]
            assert status[account]["config"]["controller_user_id"] == f"@{name}:example.org"
            filesystem = runtimes[account]._required_bridge().filesystem
            assert filesystem is not None
            folders = cast("list[dict[str, str]]", filesystem.list_folders()["folders"])
            assert [folder["path"] for folder in folders] == [str(tmp_path / name)]
        await host.handle(_request("stop", account_key=alice))
        status = _accounts(host)
        assert status[alice]["bridge"]["state"] == "stopped"
        assert status[bob]["bridge"]["state"] == "observe_only"
        with pytest.raises(NativeProtocolError, match="Another MindRoom"), desktop_host_lock(tmp_path):
            pytest.fail("The root host lock was released while Bob was running")
        await host.handle(_request("start", account_key=alice))
        config = _accounts(host)[alice]["config"]
        [controller] = config["controllers"]
        await host.handle(
            _request(
                "remove_controller",
                account_key=alice,
                expected_revision=config["revision"],
                controller_key=controller["controller_key"],
            ),
        )
        alice_status, bob_status = (_accounts(host)[key] for key in (alice, bob))
        assert alice_status["bridge"]["state"] == "stopped"
        assert alice_status["pairing"]["state"] == "unpaired"
        assert alice_status["pairing"]["user_id"] == _ALICE
        saved = load_native_config(native_config_path(_slot_paths(tmp_path, alice).storage_root))
        assert not saved.enabled
        assert not saved.controllers
        assert not saved.has_local_capability
        assert saved.browser == NativeBrowserConfig()
        assert bob_status == status[bob]
        await host.handle(_request("stop", all=True))
        with desktop_host_lock(tmp_path):
            reopened = _NativeDesktopHost(paths, helper_version="1")
            assert {key: value["pairing"]["user_id"] for key, value in _accounts(reopened).items()} == {
                alice: _ALICE,
                bob: _BOB,
            }
            assert _accounts(host)[bob]["bridge"]["state"] == "stopped"
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_first_account_setup_keeps_legacy_browser_and_capture_settings(tmp_path: Path) -> None:
    """Re-pairing the same account and controller preserves helper-owned preferences only."""
    paths = _paths(tmp_path)
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _ALICE, "OLD", "fixture-token"))
    legacy_path = native_config_path(tmp_path)
    payload = _config_payload()
    legacy = save_native_config(
        legacy_path,
        NativeDesktopConfig.from_payload(
            {
                **payload,
                "capture": {"max_screenshot_width": 1024, "jpeg_quality": 85},
                "browser": {**cast("dict[str, object]", payload["browser"]), "enabled": True, "timeout_seconds": 42},
            },
        ),
        expected_revision=0,
    )
    host = _NativeDesktopHost(paths, helper_version="1")
    params = {field: payload[field] for field in ("controller", "allowed_requester_ids", "allowed_agent_names")}
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    for key, user in ((alice, _ALICE), (bob, _BOB)):
        slot = _slot_paths(tmp_path, key)
        save_desktop_session(desktop_session_path(slot), DesktopMatrixSession(_HOME, user, "NEW", "fixture-token"))
        await host.handle(_request("upsert_controller", account_key=key, expected_revision=0, **params))

    saved = load_native_config(native_config_path(_slot_paths(tmp_path, alice).storage_root))
    assert not saved.enabled
    assert not saved.allowed_app_ids
    assert saved.browser == legacy.browser
    assert saved.capture == legacy.capture
    assert _accounts(host)[bob]["browser"]["configured"] is False

    await host.handle(
        _request("set_browser_config", account_key=alice, expected_revision=saved.revision, browser={"enabled": False}),
    )
    reopened = _NativeDesktopHost(paths, helper_version="1")
    revision = _accounts(reopened)[alice]["config"]["revision"]
    await reopened.handle(_request("upsert_controller", account_key=alice, expected_revision=revision, **params))
    assert _accounts(reopened)[alice]["browser"]["configured"] is False
    assert load_native_config(legacy_path) == legacy


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "browser_overrides",
    [
        pytest.param({"mode": "cdp", "cdp_url": "http://[::1:9222"}, id="malformed-cdp-url"),
        pytest.param({"mode": "profile", "profile_dir": "~nonexistent-user-xyz/Profile"}, id="unknown-home"),
    ],
)
async def test_first_account_setup_ignores_invalid_legacy_browser_settings(
    tmp_path: Path,
    browser_overrides: dict[str, object],
) -> None:
    """Invalid legacy browser settings must not block fresh keyed setup."""
    paths = _paths(tmp_path)
    key = desktop_account_key(_HOME, _ALICE)
    slot = _slot_paths(tmp_path, key)
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _ALICE, "OLD", "fixture-token"))
    save_desktop_session(desktop_session_path(slot), DesktopMatrixSession(_HOME, _ALICE, "NEW", "fixture-token"))
    payload = _config_payload()
    legacy_path = native_config_path(tmp_path)
    raw_config = {
        **payload,
        "capture": {"max_screenshot_width": 1024, "jpeg_quality": 85},
        "browser": {
            **cast("dict[str, object]", payload["browser"]),
            "enabled": True,
            **browser_overrides,
        },
    }
    legacy_path.write_text(json.dumps(raw_config), encoding="utf-8")
    legacy_path.chmod(0o600)
    host = _NativeDesktopHost(paths, helper_version="1")
    params = {field: payload[field] for field in ("controller", "allowed_requester_ids", "allowed_agent_names")}
    await host.handle(_request("upsert_controller", account_key=key, expected_revision=0, **params))
    saved = load_native_config(native_config_path(slot.storage_root))
    assert saved.browser == NativeBrowserConfig()
    assert saved.capture == NativeCaptureConfig()


@pytest.mark.asyncio
async def test_first_account_setup_ignores_legacy_browser_settings_for_mismatched_pin(tmp_path: Path) -> None:
    """A controller with a different public key cannot inherit legacy browser access."""
    paths = _paths(tmp_path)
    key = desktop_account_key(_HOME, _ALICE)
    slot = _slot_paths(tmp_path, key)
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _ALICE, "OLD", "fixture-token"))
    save_desktop_session(desktop_session_path(slot), DesktopMatrixSession(_HOME, _ALICE, "NEW", "fixture-token"))
    payload = _config_payload()
    payload["browser"] = {
        **cast("dict[str, object]", payload["browser"]),
        "enabled": True,
        "allow_private_networks": True,
        "allow_loopback": True,
    }
    save_native_config(native_config_path(tmp_path), NativeDesktopConfig.from_payload(payload), expected_revision=0)

    host = _NativeDesktopHost(paths, helper_version="1")
    replacement_key = "different-key"
    await host.handle(
        _request(
            "upsert_controller",
            account_key=key,
            expected_revision=0,
            controller={**cast("dict[str, object]", payload["controller"]), "ed25519": replacement_key},
            allowed_requester_ids=payload["allowed_requester_ids"],
            allowed_agent_names=payload["allowed_agent_names"],
        ),
    )
    saved = load_native_config(native_config_path(slot.storage_root))
    assert saved.controllers[0].controller.ed25519 == replacement_key
    assert saved.browser == NativeBrowserConfig()


@pytest.mark.asyncio
async def test_stop_already_stopped_account_returns_current_status(tmp_path: Path) -> None:
    """Stopping a known account is safe to repeat without changing its saved setup."""
    key = desktop_account_key(_HOME, _ALICE)
    _seed_config(tmp_path, account_key=key)
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    configured = await host.handle(_request("status"))
    assert _accounts(host)[key]["bridge"]["state"] == "stopped"

    stopped = await host.handle(_request("stop", account_key=key))

    assert stopped == configured == {"status": host.status()}


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_stop_all_fences_every_slot_before_draining_any(tmp_path: Path, *, shutdown: bool) -> None:
    """The first still-draining runtime cannot delay fencing another account."""
    release_drain = asyncio.Event()
    runtimes: list[SlowDrain] = []

    class SlowDrain(FakeRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.fenced = False
            self.draining = asyncio.Event()

        def fence(self) -> None:
            self.fenced = True

        async def stop(self) -> None:
            self.draining.set()
            await release_drain.wait()
            await super().stop()

    def make_runtime(*_args: object) -> SlowDrain:
        runtime = SlowDrain()
        runtimes.append(runtime)
        return runtime

    accounts = [desktop_account_key(_HOME, user) for user in (_ALICE, _BOB)]
    for account in accounts:
        _seed_config(tmp_path, account_key=account)
    host = _NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=_NativeHostDependencies(runtime_factory=make_runtime),
    )
    for account in accounts:
        await host.handle(_request("start", account_key=account))
    stopping = asyncio.create_task(host.shutdown() if shutdown else host.handle(_request("stop", all=True)))
    try:
        async with asyncio.timeout(2):
            await asyncio.gather(*(runtime.draining.wait() for runtime in runtimes))
        assert all(runtime.fenced for runtime in runtimes)
        for account in accounts:
            assert _accounts(host)[account]["bridge"]["state"] == "stopping"
            with pytest.raises(NativeProtocolError) as caught:
                await host.handle(_request("grant_shell", account_key=account, until_revoked=True))
            assert caught.value.code == "not_running"
    finally:
        release_drain.set()
        await stopping
    with desktop_host_lock(tmp_path):
        assert all(_accounts(host)[account]["bridge"]["state"] == "stopped" for account in accounts)


@pytest.mark.asyncio
async def test_account_scope_rejects_malformed_missing_and_device_keys(tmp_path: Path) -> None:
    """Ordinary account commands require a key; device-wide actions reject it."""
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    key = desktop_account_key(_HOME, _ALICE)
    device_actions = {
        "status",
        "dashboard_configuration",
        "request_permission",
        "inspect_browser_extension",
        "check_direct_capture",
        "install_browser_extension",
    }
    assert set(host.status()) == {"device", "accounts"}
    assert set(cast("dict[str, object]", host.status()["device"])) == {
        "computer_name",
        "hostname",
        "platform",
        "helper",
        "permissions",
        "extension_peer",
    }
    for action in device_actions:
        with pytest.raises(NativeProtocolError) as invalid:
            await host.handle(_wire_request(action, account_key=key))
        assert invalid.value.code == "invalid_request"
    for action in _NATIVE_ACTIONS - device_actions - _LIVE_ACTIONS - {"login", "set_excluded_windows", "overlay_event"}:
        with pytest.raises(NativeProtocolError) as missing:
            await host.handle(_wire_request(action))
        assert missing.value.code == "account_key_required", action
    for invalid_key in ("a" * 63, "A" * 64, "a" * 64 + "\n", "../outside", None, 1):
        with pytest.raises(NativeProtocolError) as invalid:
            await host.handle(_wire_request("start", account_key=invalid_key))
        assert invalid.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError) as unknown:
        await host.handle(_wire_request("start", account_key=key))
    assert unknown.value.code == "account_not_found"
    with pytest.raises(NativeProtocolError) as mismatch:
        await host.handle(_wire_request("login", account_key=key, homeserver=_HOME, user_id=_BOB))
    assert mismatch.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError) as combined:
        await host.handle(_wire_request("stop", all=True, account_key=key))
    assert combined.value.code == "invalid_request"
    assert _accounts(host) == {}


@pytest.mark.asyncio
async def test_overlay_windows_are_device_wide_but_only_the_prompt_owner_can_reply(tmp_path: Path) -> None:
    """Exercise Chat's v2 frames through the parser before the host's immediate dispatch lane."""
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    host._overlays.emit = lambda _: True
    key = desktop_account_key(_HOME, _ALICE)
    windows = {"window_ids": [7, 9], "interactive_window_ids": [7], "overlay_available": True}
    with pytest.raises(NativeProtocolError, match="overlay"):
        _wire_request("set_excluded_windows", account_key=key, **windows)
    assert await host.handle(_wire_request("set_excluded_windows", **windows)) == {}
    assert host._overlays.available
    assert host._overlays._windows == {7, 9}
    assert host._overlays._interactive == {7}

    token = str(uuid4())
    assert host._overlays.show(key, token, {"type": "confirm_show", "requestId": token})
    event = {"type": "confirm_result", "requestId": token, "decision": "cancel"}
    for params in ({}, {"account_key": "bad"}):
        with pytest.raises(NativeProtocolError, match="overlay") as invalid:
            _wire_request("overlay_event", event=event, **params)
        assert invalid.value.code == "invalid_request"
    await host.handle(_wire_request("overlay_event", event=event, account_key=desktop_account_key(_HOME, _BOB)))
    assert host._overlays.confirming()
    await host.handle(_wire_request("overlay_event", event=event, account_key=key))
    assert not host._overlays.confirming()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", sorted(_LIVE_ACTIONS))
async def test_live_routes_require_an_explicit_account(tmp_path: Path, action: str) -> None:
    """A missing or malformed key on a v1 live request is a redacted failure, never implicit login."""
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    host._emit_live = lambda _: pytest.fail("Unexpected live frame")
    share = str(uuid4())
    for params in ({}, {"account_key": "bad"}):
        with pytest.raises(NativeProtocolError) as rejected:
            await host.handle(_wire_request(action, share_id=share, **params))
        assert rejected.value.code == "live_unavailable"
    assert not host._slots.accounts


@pytest.mark.asyncio
async def test_browser_extension_install_and_inspection_are_device_wide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect and install the bundled extension without selecting or creating an account."""
    applications_dir = tmp_path / "Applications"
    monkeypatch.setattr(
        "mindroom.desktop.browser_extension_install.install_browser_extension",
        partial(install_browser_extension, home=tmp_path, applications_dir=applications_dir),
    )
    monkeypatch.setattr(
        "mindroom.desktop.browser_extension_install.inspect_browser_extension",
        partial(inspect_browser_extension, home=tmp_path, applications_dir=applications_dir),
    )
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    before = list(tmp_path.rglob("*"))
    missing = await host.handle(_request("inspect_browser_extension"))
    assert missing["installation"]["installed_version"] is None
    assert list(tmp_path.rglob("*")) == before
    result = await host.handle(_request("install_browser_extension"))
    installation = result["installation"]
    assert isinstance(installation, dict)
    assert installation["installed_version"] == installation["bundled_version"]
    assert installation["id_matches"] is True
    assert result["status"] == host.status()
    assert await host.handle(_request("inspect_browser_extension")) == {"installation": installation}
    assert _accounts(host) == {}


@pytest.mark.asyncio
async def test_sso_selects_the_account_before_opening_crypto_and_logs_out_rejected_devices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mismatched or busy destination must discard the freshly issued Matrix device."""
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    issued = "fixture-sso-token"
    login = AsyncMock(return_value=nio.LoginResponse(user_id=_BOB, device_id="BOB", access_token=issued))
    logout = AsyncMock()
    monkeypatch.setattr(nio.AsyncClient, "login", login)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    monkeypatch.setattr(nio.AsyncClient, "logout", logout)
    host = _NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=_NativeHostDependencies(runtime_factory=lambda *_: FakeRuntime()),
    )
    credentials = {"homeserver": _HOME, "method": "sso", "login_token": "fixture-sso-code"}
    with pytest.raises(NativeProtocolError, match="different desktop account") as mismatch:
        await host.handle(_request("login", account_key=alice, **credentials))
    assert mismatch.value.code == "invalid_request"
    logout.assert_awaited_once()
    assert not (tmp_path / "accounts").exists()

    result = await host.handle(_request("login", **credentials))
    assert (result["account_key"], result["user_id"]) == (bob, _BOB)
    assert issued not in repr(result)
    assert _accounts(host).keys() == {bob}
    bob_paths = _slot_paths(tmp_path, bob)
    session_path = desktop_session_path(bob_paths)
    assert session_path.exists()
    assert list((bob_paths.storage_root / "desktop_bridge" / "transport").glob("*.json"))
    assert not desktop_session_path(_paths(tmp_path)).exists()

    _seed_config(tmp_path, account_key=bob)
    await host.handle(_request("start", account_key=bob))
    try:
        before = session_path.read_bytes()
        with pytest.raises(NativeProtocolError, match="Stop the desktop bridge") as busy:
            await host.handle(_request("login", **credentials, replace=True))
        assert busy.value.code == "busy"
        assert logout.await_count == 2
        assert session_path.read_bytes() == before
    finally:
        await host.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["parallel-startup", "queued-admission"])
async def test_stop_all_fences_startup_without_serializing_network_io(tmp_path: Path, *, queued: bool) -> None:
    """Healthy starts do not wait for a sibling's network; Stop All still fences queued and in-flight starts."""
    entered, cancelled = asyncio.Event(), asyncio.Event()
    constructed: list[str] = []
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))

    class SlowStart(FakeRuntime):
        async def start(self) -> None:
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

    def make_runtime(paths: RuntimePaths, _config: NativeDesktopConfig) -> FakeRuntime:
        key = paths.storage_root.name
        constructed.append(key)
        return SlowStart() if key == alice else FakeRuntime()

    for key in (alice, bob):
        _seed_config(tmp_path, account_key=key)
    host = _NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=_NativeHostDependencies(runtime_factory=make_runtime),
    )
    async with asyncio.timeout(5):
        starting = asyncio.create_task(host.handle(_request("start", account_key=alice)))
        await entered.wait()
        if queued:
            async with host._setup_lock:
                sibling = asyncio.create_task(host.handle(_request("start", account_key=bob)))
                await asyncio.sleep(0)
                await host.handle(_request("stop", all=True))
            with pytest.raises(NativeProtocolError, match="startup was stopped"):
                await sibling
            assert constructed == [alice]
        else:
            await host.handle(_request("start", account_key=bob))
            assert not starting.done()
            assert _accounts(host)[bob]["bridge"]["state"] == "observe_only"
            await host.handle(_request("stop", all=True))
        with pytest.raises(NativeProtocolError, match="startup was stopped"):
            await starting
        assert cancelled.is_set()
    assert all(account["bridge"]["state"] == "stopped" for account in _accounts(host).values())
    await host.handle(_request("start", account_key=bob))
    await host.shutdown()


@pytest.mark.asyncio
async def test_shell_approval_blocks_input_on_a_gui_only_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    login_environment: AsyncMock,  # noqa: ARG001 - portable login shell
) -> None:
    """A GUI-only runtime participates in the same interlock but has no shell authority."""
    monkeypatch.setattr("mindroom.desktop.shell._AGENT_INPUT_SETTLE_SECONDS", 0.0)
    _enable_primary_screen_offline(monkeypatch)
    runtimes: dict[str, _NativeBridgeRuntime] = {}

    def build_runtime(paths: RuntimePaths, config: NativeDesktopConfig, **kwargs: Any) -> _NativeBridgeRuntime:  # noqa: ANN401
        runtime = _NativeBridgeRuntime(paths, config, offline_session_deps(FakeMatrixOwner()), **kwargs)
        runtimes[paths.storage_root.name] = runtime
        return runtime

    monkeypatch.setattr("mindroom.desktop.native_host._NativeBridgeRuntime", build_runtime)
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    for key, user in ((alice, _ALICE), (bob, _BOB)):
        config = _config_payload() | {"files": {"roots": []}, "shell": {"enabled": key == alice}}
        _seed_config(tmp_path, config, account_key=key)
        save_desktop_session(
            desktop_session_path(_slot_paths(tmp_path, key)),
            DesktopMatrixSession(_HOME, user, "LOCAL", "fixture-token"),
        )
    host = _NativeDesktopHost(_paths(tmp_path), helper_version="1")
    try:
        for key in (alice, bob):
            await host.handle(_request("start", account_key=key))
        shell = runtimes[alice]._required_bridge().shell
        gui = runtimes[bob]._required_bridge()
        assert shell is not None
        assert gui.shell is None
        with gui._agent_input():
            execution = asyncio.create_task(shell.execute(shell_request("pwd", tmp_path)))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert shell.status()["pending"] is None
        try:
            approval = await wait_pending(shell)
            with pytest.raises(DesktopShellError, match="waiting for local approval"), gui._agent_input():
                pytest.fail("Sibling GUI input was admitted while an approval was live")
            await host.handle(
                _request(
                    "decide_shell",
                    account_key=alice,
                    approval_id=approval,
                    approved=False,
                    auto_approve_seconds=0,
                ),
            )
            with pytest.raises(DesktopShellError, match="denied locally"):
                await execution
            with gui._agent_input():
                pass
        finally:
            if not execution.done():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)
    finally:
        await host.shutdown()
