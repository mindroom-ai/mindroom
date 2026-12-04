"""The native host routes lifecycle and authority independently per Matrix account."""

from __future__ import annotations

import asyncio
import io
import json
import os
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import nio
import pytest

from mindroom.constants import RuntimePaths
from mindroom.desktop.account_key import desktop_account_key, normalize_homeserver_url
from mindroom.desktop.command_journal import controller_journal_key
from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeDesktopConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.desktop.native_host import (
    NativeBridgeRuntime,
    NativeDesktopHost,
    NativeHostDependencies,
    desktop_host_lock,
    serve_native_stream,
)
from mindroom.desktop.native_protocol import NativeProtocolError
from mindroom.desktop.session import (
    DesktopMatrixSession,
    desktop_session_path,
    load_desktop_session,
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
    _request,
    _wire_record,
    offline_session_deps,
)
from tests.test_desktop_shell import request as shell_request
from tests.test_desktop_shell import wait_pending

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.desktop.native_config import NativeControllerEntry

_HOME = "https://example.org"
_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"


def _paths(root: Path) -> RuntimePaths:
    return RuntimePaths(root / "config.yaml", root, root / ".env", root, process_env={"DESKTOP_TEST": "yes"})


def _accounts(host: NativeDesktopHost) -> dict[str, Any]:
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


@pytest.mark.asyncio
async def test_legacy_account_stays_in_place_and_new_account_is_discovered(tmp_path: Path) -> None:
    """Keep saved legacy data in place while allowing separately versioned configuration."""
    paths = _paths(tmp_path)
    path = desktop_session_path(paths)
    save_desktop_session(path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    original_stat = path.stat()
    host = NativeDesktopHost(paths, helper_version="1")
    alice, bob = desktop_account_key(_HOME, _ALICE), desktop_account_key(_HOME, _BOB)
    assert list(_accounts(host)) == [alice]
    assert _accounts(host)[alice]["pairing"]["user_id"] == _ALICE
    await host.handle(_request("configure", account_key=alice, expected_revision=0, config=_config_payload()))
    await host.handle(
        _request(
            "upsert_controller",
            account_key=bob,
            expected_revision=0,
            **{key: _config_payload()[key] for key in ("controller", "allowed_requester_ids", "allowed_agent_names")},
        ),
    )
    assert path.stat().st_ino == original_stat.st_ino
    assert native_config_path(tmp_path).is_file()
    assert native_config_path(tmp_path / "desktop_bridge" / "accounts" / bob).is_file()
    assert not (tmp_path / "desktop_bridge" / "accounts" / alice).exists()
    restarted = NativeDesktopHost(paths, helper_version="1")
    status = restarted.status()
    assert _accounts(restarted).keys() == {alice, bob}
    assert status["config"] == _accounts(restarted)[alice]["config"]
    assert status["pairing"] == _accounts(restarted)[alice]["pairing"]
    assert status["device"] == {
        "helper": status["helper"],
        "permissions": status["permissions"],
        "extension_peer": host.extension_hub.status_summary(),
        "legacy_unclaimed": False,
    }
    with pytest.raises(NativeProtocolError) as caught:
        await restarted.handle(_request("start"))
    assert caught.value.code == "account_key_required"


async def _assert_scoped_shell_approval(
    host: NativeDesktopHost,
    runtime: NativeBridgeRuntime,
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
        assert _accounts(host)[owner]["shell"]["pending"]["approval_id"] == approval_id
        await host.handle(_request("decide_shell", account_key=owner, **decision))
        with pytest.raises(DesktopShellError, match="denied locally"):
            await execution
    finally:
        if not execution.done():
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)


@pytest.mark.asyncio
async def test_two_live_accounts_isolate_authority_and_keep_root_lock_until_last_stop(
    tmp_path: Path,
    login_environment: AsyncMock,  # noqa: ARG001 - replace the real login shell with a portable fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping native runtimes keep independent permissions and shared process ownership."""
    _enable_primary_screen_offline(monkeypatch)
    permissions = _mock_macos_permissions(monkeypatch)
    permissions["ax"] = permissions["sr"] = True
    paths = _paths(tmp_path)
    owners = [FakeMatrixOwner(), FakeMatrixOwner()]
    runtimes: dict[str, NativeBridgeRuntime] = {}

    def make_runtime(slot_paths: RuntimePaths, config: NativeDesktopConfig) -> NativeBridgeRuntime:
        assert slot_paths.config_path == paths.config_path
        assert slot_paths.env_path == paths.env_path
        assert slot_paths.process_env == paths.process_env
        runtime = NativeBridgeRuntime(slot_paths, config, offline_session_deps(owners[len(runtimes)]))
        runtimes[slot_paths.storage_root.name] = runtime
        return runtime

    host = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=make_runtime),
    )
    alice, bob = desktop_account_key(_HOME, _ALICE), desktop_account_key(_HOME, _BOB)
    try:
        for account, user in ((alice, _ALICE), (bob, _BOB)):
            root = tmp_path / user[1:].split(":")[0]
            root.mkdir()
            await host.handle(
                _request(
                    "configure",
                    account_key=account,
                    expected_revision=0,
                    config=_config_payload()
                    | {
                        "allowed_app_ids": ["primary-screen"],
                        "files": {"roots": [str(root)]},
                        "shell": {"enabled": True},
                        "controller": {"user_id": user, "device_id": "DEVICE", "ed25519": "key"},
                    },
                ),
            )
            scoped_paths = _paths(tmp_path / "desktop_bridge" / "accounts" / account)
            save_desktop_session(
                desktop_session_path(scoped_paths),
                DesktopMatrixSession(_HOME, user, "LOCAL", "fixture-token"),
            )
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
        await host.handle(_request("stop", account_key=bob))
        with desktop_host_lock(tmp_path):
            assert _accounts(host)[bob]["bridge"]["state"] == "stopped"
    finally:
        await host.shutdown()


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

    host = NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=make_runtime),
    )
    accounts = [desktop_account_key(_HOME, user) for user in (_ALICE, _BOB)]
    for account in accounts:
        await host.handle(_request("configure", account_key=account, expected_revision=0, config=_config_payload()))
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
    """Account keys are exact wire values, never paths or silently ignored hints."""
    host = NativeDesktopHost(_paths(tmp_path), helper_version="1")
    key = desktop_account_key(_HOME, _ALICE)
    assert _accounts(host) == {}
    assert cast("dict[str, object]", host.status()["device"])["legacy_unclaimed"] is False
    for action in ("status", "dashboard_configuration", "import_setup", "request_permission"):
        with pytest.raises(NativeProtocolError) as invalid:
            await host.handle(_request(action, account_key=key))
        assert invalid.value.code == "invalid_request"
    for invalid_key in ("a" * 63, "A" * 64, "a" * 64 + "\n", "../outside", None, 1):
        with pytest.raises(NativeProtocolError) as invalid:
            await host.handle(_request("start", account_key=invalid_key))
        assert invalid.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError) as missing:
        await host.handle(_request("start", account_key=key))
    assert missing.value.code == "account_not_found"
    with pytest.raises(NativeProtocolError) as mismatch:
        await host.handle(_request("login", account_key=key, homeserver=_HOME, user_id=_BOB))
    assert mismatch.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError) as combined:
        await host.handle(_request("stop", all=True, account_key=key))
    assert combined.value.code == "invalid_request"
    assert _accounts(host) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_session", "corrupt_binding"),
    [(False, False), (True, True), (False, True)],
    ids=["missing-session", "corrupt-binding", "both"],
)
async def test_remove_unclaimed_legacy_controller_with_a_keyed_sibling(
    tmp_path: Path,
    *,
    has_session: bool,
    corrupt_binding: bool,
) -> None:
    """Full legacy revocation remains available without touching a running keyed sibling."""
    paths = _paths(tmp_path)
    bob = desktop_account_key(_HOME, _BOB)
    session = desktop_session_path(paths)
    legacy_config = native_config_path(tmp_path)
    config = _config_payload() | {
        "browser": {"enabled": True, "executable_path": None, "user_data_dir": None, "timeout_seconds": 81},
        "files": {"roots": [str(tmp_path)]},
        "shell": {"enabled": True},
    }
    save_native_config(legacy_config, NativeDesktopConfig.from_payload(config), expected_revision=0)
    binding = session.with_name("legacy_account_key.json")
    if has_session:
        save_desktop_session(session, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    if corrupt_binding:
        binding.write_text("not a valid binding")

    bob_root = session.parent / "accounts" / bob
    bob_config = native_config_path(bob_root)
    save_native_config(bob_config, NativeDesktopConfig.from_payload(_config_payload()), expected_revision=0)
    bob_session = desktop_session_path(_paths(bob_root))
    save_desktop_session(bob_session, DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))

    runtime = FakeRuntime()
    host = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda *_: runtime),
    )
    try:
        await host.handle(_request("start", account_key=bob))
        sibling_files = (bob_config.read_bytes(), bob_session.read_bytes())
        status = cast("dict[str, Any]", host.status())
        assert status["accounts"].keys() == {bob}
        assert status["pairing"]["session_state"] == ("invalid" if corrupt_binding else "missing")
        [controller] = status["config"]["controllers"]
        params = {"expected_revision": status["config"]["revision"], "controller_key": controller["controller_key"]}
        for selector in ({}, {"legacy": False}):
            with pytest.raises(NativeProtocolError) as ambiguous:
                await host.handle(_request("remove_controller", **params, **selector))
            assert ambiguous.value.code == "account_key_required"

        revoked = cast(
            "dict[str, Any]",
            (await host.handle(_request("remove_controller", legacy=True, **params)))["status"],
        )
        assert status["device"]["legacy_unclaimed"] is True
        assert revoked["config"]["controllers"] == []
        assert revoked["pairing"]["state"] == "unpaired"
        assert revoked["bridge"]["state"] == "stopped"
        assert revoked["bridge"]["last_error"] is None
        assert not binding.exists()
        assert revoked["device"]["legacy_unclaimed"] is (not has_session)
        assert revoked["pairing"]["session_state"] == ("ready" if has_session else "missing")
        saved = load_native_config(legacy_config)
        assert not saved.enabled
        assert not saved.has_local_capability
        assert saved.browser == NativeBrowserConfig()
        assert revoked["accounts"][bob] == status["accounts"][bob]
        assert (bob_config.read_bytes(), bob_session.read_bytes()) == sibling_files
        assert runtime.stopped == 0
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_remove_controller_validates_the_legacy_selector(tmp_path: Path) -> None:
    """Only unclaimed legacy storage can use the override, and only for controller removal."""
    paths = _paths(tmp_path)
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    host = NativeDesktopHost(paths, helper_version="1")
    alice = desktop_account_key(_HOME, _ALICE)
    await host.handle(_request("configure", account_key=alice, expected_revision=0, config=_config_payload()))
    [controller] = _accounts(host)[alice]["config"]["controllers"]
    params = {"expected_revision": 1, "controller_key": controller["controller_key"]}
    with pytest.raises(NativeProtocolError, match="when the legacy desktop account has a known identity") as claimed:
        await host.handle(_request("remove_controller", legacy=True, **params))
    assert claimed.value.code == "account_key_required"
    with pytest.raises(NativeProtocolError, match="Specify either account_key or legacy, not both") as mixed:
        await host.handle(_request("remove_controller", account_key=alice, legacy=True, **params))
    assert mixed.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError, match="legacy must be a boolean") as invalid:
        await host.handle(_request("remove_controller", legacy="true", **params))
    assert invalid.value.code == "invalid_request"
    with pytest.raises(NativeProtocolError, match="parameters are missing or unsupported") as unsupported:
        await host.handle(_request("set_allowed_apps", legacy=True, expected_revision=1, allowed_app_ids=[]))
    assert unsupported.value.code == "invalid_request"

    await host.handle(_request("remove_controller", account_key=alice, legacy=False, **params))
    assert _accounts(host)[alice]["config"]["controllers"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("with_controllers", [False, True])
@pytest.mark.parametrize("sso_identity_unknown", [False, True])
async def test_unkeyed_login_replaces_only_legacy_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sso_identity_unknown: bool,
    with_controllers: bool,
) -> None:
    """Unkeyed clients can replace their only legacy login and keep using unkeyed configuration."""
    code = "fixture-sso-code"
    login = AsyncMock(
        side_effect=[
            nio.LoginResponse(_ALICE, "ALICE", "fixture-token"),
            nio.LoginResponse(_BOB, "BOB", "fixture-token"),
        ],
    )
    monkeypatch.setattr(nio.AsyncClient, "login", login)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    paths = _paths(tmp_path)
    runtime = FakeRuntime()
    host = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda *_: runtime),
    )
    session_path = desktop_session_path(paths)
    binding = session_path.with_name("legacy_account_key.json")
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))

    await host.handle(_request("login", homeserver=_HOME, user_id=_ALICE, method="sso", login_token=code))
    assert _accounts(host).keys() == {alice}
    assert not binding.exists()
    revision = 0
    if with_controllers:
        config = _config_payload()
        browser = cast("dict[str, object]", config["browser"])
        browser.update(enabled=True, mode="profile")
        config["files"] = {"roots": [str(tmp_path)]}
        config["shell"] = {"enabled": True}
        await host.handle(_request("configure", expected_revision=0, config=config))
        assert json.loads(binding.read_text()) == alice
        await host.handle(_request("start"))
        revision = 2
    identity = {} if sso_identity_unknown else {"user_id": _BOB}
    replaced = await host.handle(
        _request("login", homeserver=_HOME, method="sso", login_token=code, replace=True, **identity),
    )
    assert replaced["account_key"] == bob
    assert _accounts(host).keys() == {bob}
    assert load_desktop_session(session_path).user_id == _BOB
    assert not binding.exists()
    assert not (tmp_path / "desktop_bridge" / "accounts").exists()
    if with_controllers:
        assert runtime.stopped == 1
        saved = load_native_config(native_config_path(tmp_path))
        assert not saved.enabled
        assert not saved.controllers
        assert not saved.has_local_capability
        assert saved.browser == NativeBrowserConfig()
        assert _accounts(host)[bob]["config"]["controllers"] == []
    await host.handle(
        _request("configure", expected_revision=revision, config=_config_payload() | {"revision": revision}),
    )
    assert json.loads(binding.read_text()) == bob


@pytest.mark.asyncio
@pytest.mark.parametrize("login_mode", ["replace", "scoped", "without-replace"])
@pytest.mark.parametrize("session_state", ["missing", "unreadable"])
async def test_login_never_adopts_unverified_legacy_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    login_mode: str,
    session_state: str,
) -> None:
    """Only explicit unkeyed replacement may clear an unclaimed setup and reuse its root."""
    paths = _paths(tmp_path)
    session = desktop_session_path(paths)
    config_path = native_config_path(tmp_path)
    config = _config_payload() | {"files": {"roots": [str(tmp_path)]}, "shell": {"enabled": True}}
    cast("dict[str, object]", config["browser"]).update(enabled=True, mode="profile")
    saved = save_native_config(config_path, NativeDesktopConfig.from_payload(config), expected_revision=0)
    if session_state == "unreadable":
        session.write_text("invalid")
    binding = session.with_name("legacy_account_key.json")
    host = NativeDesktopHost(paths, helper_version="1")
    assert _accounts(host) == {}
    login = AsyncMock(return_value=nio.LoginResponse(_BOB, "BOB", "fixture-token"))
    monkeypatch.setattr(nio.AsyncClient, "login", login)
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    bob = desktop_account_key(_HOME, _BOB)
    args = {"homeserver": _HOME, "method": "sso", "login_token": "fixture-sso-code"}

    if login_mode == "without-replace":
        with pytest.raises(NativeProtocolError) as error:
            await host.handle(_request("login", user_id=_BOB, **args))
        assert error.value.code == "session_conflict"
        login.assert_not_awaited()
        assert load_native_config(config_path) == saved
    elif login_mode == "scoped":
        result = await host.handle(_request("login", account_key=bob, replace=True, **args))
        named_root = session.parent / "accounts" / bob
        assert result["account_key"] == bob
        assert load_desktop_session(desktop_session_path(_paths(named_root))).user_id == _BOB
        assert not native_config_path(named_root).exists()
        assert load_native_config(config_path) == saved
        assert session.exists() is (session_state == "unreadable")
    else:

        def save_replacement(path: Path, replacement: DesktopMatrixSession) -> None:
            cleaned = load_native_config(config_path)
            assert not cleaned.enabled
            assert not cleaned.controllers
            assert not cleaned.has_local_capability
            assert cleaned.browser == NativeBrowserConfig()
            save_desktop_session(path, replacement)

        monkeypatch.setattr("mindroom.desktop.session.save_desktop_session", save_replacement)
        result = await host.handle(_request("login", replace=True, **args))
        assert result["account_key"] == bob
        assert load_desktop_session(session).user_id == _BOB
        assert _accounts(host)[bob]["config"]["controllers"] == []
    assert not binding.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", ["no-replace", "invalid-config", "named-only", "multiple"])
async def test_unkeyed_replace_rejects_switches_that_would_break_existing_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing: str,
) -> None:
    """An unkeyed replace cannot adopt existing controllers or silently create an inaccessible account."""
    login = AsyncMock()
    monkeypatch.setattr(nio.AsyncClient, "login", login)
    paths = _paths(tmp_path)
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    session_path = desktop_session_path(paths)
    session = DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token")
    if existing != "named-only":
        save_desktop_session(session_path, session)
    host = NativeDesktopHost(paths, helper_version="1")
    if existing in {"no-replace", "invalid-config"}:
        await host.handle(_request("configure", account_key=alice, expected_revision=0, config=_config_payload()))
        if existing == "invalid-config":
            native_config_path(tmp_path).write_text("invalid")
    else:
        key = alice if existing == "named-only" else bob
        await host.handle(_request("configure", account_key=key, expected_revision=0, config=_config_payload()))

    code = "fixture-sso-code"
    with pytest.raises(NativeProtocolError) as error:
        await host.handle(
            _request(
                "login",
                homeserver=_HOME,
                user_id=_BOB,
                method="sso",
                login_token=code,
                replace=existing != "no-replace",
            ),
        )
    assert error.value.code == ("account_key_required" if existing == "multiple" else "session_conflict")
    login.assert_not_awaited()
    assert _accounts(host).keys() == ({alice, bob} if existing == "multiple" else {alice})
    if existing != "named-only":
        assert load_desktop_session(session_path) == session
    assert not desktop_session_path(_paths(tmp_path / "desktop_bridge" / "accounts" / bob)).exists()


@pytest.mark.asyncio
async def test_sso_chooses_storage_before_opening_crypto_and_refuses_running_account(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSO learns the identity before writing transport state and never replaces a live slot."""
    paths = _paths(tmp_path)
    alice_key, bob_key = (desktop_account_key(_HOME, user_id) for user_id in (_ALICE, _BOB))
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    before = desktop_session_path(paths).read_bytes()
    issued = "fixture-sso-token"
    sso_code = "fixture-sso-code"
    monkeypatch.setattr(
        nio.AsyncClient,
        "login",
        AsyncMock(return_value=nio.LoginResponse(user_id=_BOB, device_id="BOB", access_token=issued)),
    )
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    host = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda *_: FakeRuntime()),
    )
    result = await host.handle(
        _request("login", account_key=bob_key, homeserver=_HOME, method="sso", login_token=sso_code),
    )
    assert result["account_key"] == bob_key
    assert result["user_id"] == _BOB
    assert issued not in repr(result)
    assert _accounts(host).keys() == {alice_key, bob_key}
    bob_storage = tmp_path / "desktop_bridge" / "accounts" / bob_key
    session_path = desktop_session_path(_paths(bob_storage))
    assert session_path.exists()
    assert list((bob_storage / "desktop_bridge" / "transport").glob("*.json"))
    assert desktop_session_path(paths).read_bytes() == before
    assert not (tmp_path / "desktop_bridge" / "transport").exists()

    await host.handle(_request("configure", account_key=bob_key, expected_revision=0, config=_config_payload()))
    await host.handle(_request("start", account_key=bob_key))
    try:
        bob_before = session_path.read_bytes()
        with pytest.raises(NativeProtocolError, match="Stop the desktop bridge") as busy:
            await host.handle(
                _request(
                    "login",
                    account_key=bob_key,
                    homeserver=_HOME,
                    method="sso",
                    login_token=sso_code,
                    replace=True,
                ),
            )
        assert busy.value.code == "busy"
        assert session_path.read_bytes() == bob_before
        assert desktop_session_path(paths).read_bytes() == before
    finally:
        await host.shutdown()


@pytest.mark.asyncio
async def test_stop_bypasses_slow_login_and_retains_lock_for_its_write(tmp_path: Path) -> None:
    """Stopping the last running slot does not release another slot's configuration mutation guard."""
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    login_entered, release_login = asyncio.Event(), asyncio.Event()

    async def login(paths: RuntimePaths, _parameters: dict[str, object]) -> dict[str, object]:
        login_entered.set()
        await release_login.wait()
        session = DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token")
        save_desktop_session(desktop_session_path(paths), session)
        return {"user_id": session.user_id, "homeserver": session.homeserver, "device_id": session.device_id}

    host = NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=NativeHostDependencies(login=login, runtime_factory=lambda *_: FakeRuntime()),
    )
    await host.handle(_request("configure", account_key=bob, expected_revision=0, config=_config_payload()))
    await host.handle(_request("start", account_key=bob))
    logging_in = asyncio.create_task(
        host.handle(_request("login", account_key=alice, homeserver=_HOME, user_id=_ALICE)),
    )
    try:
        async with asyncio.timeout(2):
            await login_entered.wait()
            await host.handle(_request("revoke_control", account_key=bob))
            await host.handle(_request("stop", account_key=bob))
        assert _accounts(host)[bob]["bridge"]["state"] == "stopped"
        with pytest.raises(NativeProtocolError, match="Another MindRoom"), desktop_host_lock(tmp_path):
            pytest.fail("The login must keep exclusive root ownership until its write finishes")
    finally:
        release_login.set()
        result = await logging_in
        await host.shutdown()
    assert result["account_key"] == alice
    assert _accounts(host)[alice]["pairing"]["user_id"] == _ALICE
    with desktop_host_lock(tmp_path):
        assert _accounts(host).keys() == {alice, bob}


@pytest.mark.asyncio
async def test_legacy_session_replacement_does_not_adopt_existing_account(tmp_path: Path) -> None:
    """A terminal session replacement cannot relabel a legacy config or shadow the named slot."""
    paths = _paths(tmp_path)
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    legacy_session = desktop_session_path(paths)
    save_desktop_session(legacy_session, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    host = NativeDesktopHost(paths, helper_version="1")
    for key, user in ((alice, _ALICE), (bob, _BOB)):
        config = _config_payload() | {"controller": {"user_id": user, "device_id": "CTRL", "ed25519": "key"}}
        await host.handle(_request("configure", account_key=key, expected_revision=0, config=config))
    bob_paths = _paths(tmp_path / "desktop_bridge" / "accounts" / bob)
    save_desktop_session(desktop_session_path(bob_paths), DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))

    save_desktop_session(legacy_session, DesktopMatrixSession(_HOME, _BOB, "CLI", "fixture-token"))
    reopened = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda *_: FakeRuntime()),
    )
    with pytest.raises(NativeProtocolError) as conflict:
        await reopened.handle(_request("start", account_key=alice))
    assert conflict.value.code == "session_conflict"
    status = _accounts(reopened)
    assert status[alice]["config"]["controller_user_id"] == _ALICE
    assert status[alice]["pairing"]["session_state"] == "invalid"
    assert status[bob]["config"]["controller_user_id"] == _BOB
    assert status[bob]["pairing"]["device_id"] == "BOB"
    await reopened.handle(_request("start", account_key=bob))
    await reopened.shutdown()


@pytest.mark.asyncio
async def test_resident_helper_keeps_a_pinned_legacy_account_on_external_replacement(tmp_path: Path) -> None:
    """An external session and binding rewrite cannot reassign a pinned legacy account in memory."""
    paths = _paths(tmp_path)
    alice, bob = (desktop_account_key(_HOME, user_id) for user_id in (_ALICE, _BOB))
    session_path = desktop_session_path(paths)
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    host = NativeDesktopHost(paths, helper_version="1")
    await host.handle(_request("configure", account_key=alice, expected_revision=0, config=_config_payload()))
    binding = session_path.with_name("legacy_account_key.json")
    assert json.loads(binding.read_text()) == alice

    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))
    binding.write_text(json.dumps(bob))

    accounts = _accounts(host)
    assert accounts.keys() == {alice}
    assert accounts[alice]["pairing"]["session_state"] == "invalid"
    with pytest.raises(NativeProtocolError) as conflict:
        await host.handle(_request("start", account_key=alice))
    assert conflict.value.code == "session_conflict"

    binding.write_text(json.dumps(alice))
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    assert _accounts(host)[alice]["pairing"]["session_state"] == "ready"


@pytest.mark.parametrize("rewrite", ["replace", "remove", "corrupt"])
def test_resident_helper_refreshes_an_unpinned_session(tmp_path: Path, rewrite: str) -> None:
    """An inferred identity tracks the session file instead of becoming a durable pin."""
    paths = _paths(tmp_path)
    alice, bob = (desktop_account_key(_HOME, user_id) for user_id in (_ALICE, _BOB))
    session_path = desktop_session_path(paths)
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    host = NativeDesktopHost(paths, helper_version="1")
    assert _accounts(host).keys() == {alice}

    if rewrite == "replace":
        save_desktop_session(session_path, DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))
    elif rewrite == "remove":
        session_path.unlink()
    else:
        session_path.write_text("invalid")

    assert _accounts(host).keys() == ({bob} if rewrite == "replace" else set())
    assert not session_path.with_name("legacy_account_key.json").exists()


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

    host = NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=make_runtime),
    )
    for key in (alice, bob):
        await host.handle(_request("configure", account_key=key, expected_revision=0, config=_config_payload()))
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
async def test_stop_all_wire_request_bypasses_a_scoped_drain(tmp_path: Path) -> None:
    """The scoped stop lane cannot reject a subsequent emergency Stop All as busy."""
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    drains = {key: asyncio.Event() for key in (alice, bob)}
    release = asyncio.Event()

    class SlowDrain(FakeRuntime):
        def __init__(self, key: str) -> None:
            super().__init__()
            self.key = key

        async def stop(self) -> None:
            drains[self.key].set()
            await release.wait()
            await super().stop()

    host = NativeDesktopHost(
        _paths(tmp_path),
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda paths, _config: SlowDrain(paths.storage_root.name)),
    )
    for key in (alice, bob):
        await host.handle(_request("configure", account_key=key, expected_revision=0, config=_config_payload()))
        await host.handle(_request("start", account_key=key))
    read_fd, write_fd = os.pipe()
    output = io.BytesIO()
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb", buffering=0) as writer:
        stream = asyncio.create_task(serve_native_stream(host, input_stream=reader, output_stream=output))
        try:
            async with asyncio.timeout(5):
                writer.write(_wire_record("stop", {"account_key": alice}))
                await drains[alice].wait()
                stop_all = str(uuid4())
                writer.write(_wire_record("stop", {"all": True}, request_id=stop_all))
                await drains[bob].wait()
        finally:
            release.set()
            writer.close()
            await stream
    frames = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [frame["ok"] for frame in frames if frame.get("request_id") == stop_all] == [True]


@pytest.mark.asyncio
async def test_shell_approval_blocks_input_on_a_gui_only_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    login_environment: AsyncMock,  # noqa: ARG001 - portable login shell
) -> None:
    """A GUI-only runtime participates in the same interlock but has no shell authority."""
    _enable_primary_screen_offline(monkeypatch)
    runtimes: dict[str, NativeBridgeRuntime] = {}

    def build_runtime(paths: RuntimePaths, config: NativeDesktopConfig, **kwargs: Any) -> NativeBridgeRuntime:  # noqa: ANN401
        runtime = NativeBridgeRuntime(paths, config, offline_session_deps(FakeMatrixOwner()), **kwargs)
        runtimes[paths.storage_root.name] = runtime
        return runtime

    monkeypatch.setattr("mindroom.desktop.native_host.NativeBridgeRuntime", build_runtime)
    host = NativeDesktopHost(_paths(tmp_path), helper_version="1")
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    try:
        for key, user in ((alice, _ALICE), (bob, _BOB)):
            config = _config_payload() | {"files": {"roots": []}, "shell": {"enabled": key == alice}}
            await host.handle(_request("configure", account_key=key, expected_revision=0, config=config))
            scoped_paths = _paths(tmp_path / "desktop_bridge" / "accounts" / key)
            save_desktop_session(
                desktop_session_path(scoped_paths),
                DesktopMatrixSession(_HOME, user, "LOCAL", "fixture-token"),
            )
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


def _assert_downgraded_root_accepts_another_identity(
    paths: RuntimePaths,
    binding: Path,
    empty: NativeDesktopConfig,
    controller: NativeControllerEntry,
) -> None:
    # Emulate an older helper replacing the root session, then saving a new pairing there.
    bob = desktop_account_key(_HOME, _BOB)
    save_desktop_session(desktop_session_path(paths), DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))
    assert _accounts(NativeDesktopHost(paths, helper_version="1")).keys() == {bob}
    assert not binding.exists()
    save_native_config(
        native_config_path(paths.storage_root),
        empty.with_upserted_controller(controller),
        expected_revision=empty.revision,
    )
    switched = NativeDesktopHost(paths, helper_version="1")
    assert _accounts(switched)[bob]["pairing"]["user_id"] == _BOB
    assert json.loads(binding.read_text()) == bob


async def _login_other_account(host: NativeDesktopHost, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    issued = "fixture-sso-token"
    code = "fixture-sso-code"
    monkeypatch.setattr(nio.AsyncClient, "login", AsyncMock(return_value=nio.LoginResponse(_BOB, "BOB", issued)))
    monkeypatch.setattr(nio.AsyncClient, "keys_upload", AsyncMock())
    await host.handle(
        _request("login", account_key=key, homeserver=_HOME, method="sso", login_token=code, replace=False),
    )


def test_discovery_releases_an_interrupted_controller_free_legacy_binding(tmp_path: Path) -> None:
    """A stale pin must not trap a controller-free legacy slot after restart."""
    paths = _paths(tmp_path)
    session_path = desktop_session_path(paths)
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _BOB, "BOB", "fixture-token"))
    config = NativeDesktopConfig.from_payload(_config_payload())
    config = config.with_removed_controller(controller_journal_key(config.controller))
    save_native_config(native_config_path(tmp_path), config, expected_revision=0)
    binding = session_path.with_name("legacy_account_key.json")
    binding.write_text(json.dumps(desktop_account_key(_HOME, _ALICE)))

    host = NativeDesktopHost(paths, helper_version="1")
    bob = desktop_account_key(_HOME, _BOB)
    assert _accounts(host).keys() == {bob}
    assert _accounts(host)[bob]["pairing"]["session_state"] == "ready"
    assert not binding.exists()


@pytest.mark.asyncio
async def test_last_legacy_revocation_unpins_before_runtime_drains(tmp_path: Path) -> None:
    """Revocation persists before an interrupted drain while the live slot retains its identity."""
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowDrain(FakeRuntime):
        async def stop(self) -> None:
            entered.set()
            await release.wait()
            await super().stop()

    paths = _paths(tmp_path)
    session_path = desktop_session_path(paths)
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    host = NativeDesktopHost(
        paths,
        helper_version="1",
        dependencies=NativeHostDependencies(runtime_factory=lambda *_: SlowDrain()),
    )
    await host.handle(_request("configure", expected_revision=0, config=_config_payload()))
    alice = desktop_account_key(_HOME, _ALICE)
    [controller] = _accounts(host)[alice]["config"]["controllers"]
    binding = session_path.with_name("legacy_account_key.json")
    assert binding.exists()
    await host.handle(_request("start"))
    revoke = _request("remove_controller", expected_revision=1, controller_key=controller["controller_key"])
    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(host.handle(revoke))
        try:
            await entered.wait()
            assert not binding.exists()
            assert not load_native_config(native_config_path(tmp_path)).controllers
            assert _accounts(host)[alice]["bridge"]["state"] == "stopping"
        finally:
            release.set()
    assert _accounts(host)[alice]["bridge"]["state"] == "stopped"


@pytest.mark.asyncio
@pytest.mark.parametrize("next_pairing", ["same", "new", "downgrade"])
async def test_last_legacy_controller_revocation_keeps_session_but_releases_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    next_pairing: str,
) -> None:
    """Full revocation keeps a usable session without reserving the revoked account on disk."""
    paths = _paths(tmp_path)
    alice, bob = (desktop_account_key(_HOME, user) for user in (_ALICE, _BOB))
    session_path = desktop_session_path(paths)
    save_desktop_session(session_path, DesktopMatrixSession(_HOME, _ALICE, "ALICE", "fixture-token"))
    claim = AsyncMock(return_value={"verification": "fixture-verification"})
    dependencies = NativeHostDependencies(pair=claim)
    host = NativeDesktopHost(paths, helper_version="1", dependencies=dependencies)
    config_path = native_config_path(tmp_path)
    folder = tmp_path / "selected"
    folder.mkdir()
    config = _config_payload() | {"files": {"roots": [str(folder)]}, "shell": {"enabled": True}}
    await host.handle(_request("configure", account_key=alice, expected_revision=0, config=config))
    await host.handle(
        _request(
            "upsert_controller",
            account_key=alice,
            expected_revision=1,
            controller={"user_id": "@second-controller:example.org", "device_id": "CTRL", "ed25519": "key"},
            allowed_requester_ids=[_ALICE],
            allowed_agent_names=["computer"],
        ),
    )
    [first, last] = _accounts(host)[alice]["config"]["controllers"]
    await host.handle(
        _request("remove_controller", account_key=alice, expected_revision=2, controller_key=first["controller_key"]),
    )
    binding = tmp_path / "desktop_bridge" / "legacy_account_key.json"
    assert json.loads(binding.read_text()) == alice
    before_revoked = load_native_config(config_path)
    assert before_revoked.files.roots == (folder,)
    revoked = await host.handle(
        _request("remove_controller", account_key=alice, expected_revision=3, controller_key=last["controller_key"]),
    )
    revoked_status = cast("dict[str, Any]", revoked["status"])
    assert revoked_status["accounts"][alice]["config"]["controllers"] == []
    assert not binding.exists()
    empty = load_native_config(config_path)
    assert not empty.controllers
    assert not empty.has_local_capability
    assert not empty.browser.enabled
    reopened = NativeDesktopHost(paths, helper_version="1", dependencies=dependencies)
    assert _accounts(reopened)[alice]["pairing"]["user_id"] == _ALICE
    assert not binding.exists()  # Even a modern restart must not undo full revocation.

    if next_pairing == "downgrade":
        _assert_downgraded_root_accepts_another_identity(paths, binding, empty, before_revoked.controllers[0])
        return

    target_key, target_root, revision = alice, tmp_path, empty.revision
    if next_pairing == "new":
        target_key, target_root, revision = bob, tmp_path / "desktop_bridge" / "accounts" / bob, 0
        await _login_other_account(reopened, monkeypatch, bob)
        assert desktop_session_path(_paths(target_root)).exists()

    await reopened.handle(
        _request(
            "upsert_controller",
            account_key=target_key,
            expected_revision=revision,
            controller=config["controller"],
            allowed_requester_ids=config["allowed_requester_ids"],
            allowed_agent_names=config["allowed_agent_names"],
        ),
    )
    assert native_config_path(target_root).is_file()
    paired = await reopened.handle(_request("pair", account_key=target_key, code="fixture-code"))
    assert paired["verification"] == "fixture-verification"
    [call] = claim.await_args_list
    assert call.args[0].storage_root == target_root
    if target_key == alice:
        assert json.loads(binding.read_text()) == alice  # Re-pairing durably protects the new controller.
    else:
        assert not binding.exists()  # Pairing Bob must not change Alice's legacy root.
        assert _accounts(reopened)[alice]["config"]["controllers"] == []
