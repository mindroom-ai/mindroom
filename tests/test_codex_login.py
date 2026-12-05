"""Drive the login manager through real stdio pipes and an isolated fake Codex executable."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import os
import signal
import stat
import sys
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.providers.openai import codex_login
from mindroom.providers.openai.codex_auth import CodexLoginStatus, codex_login_status, user_codex_home, write_codex_auth
from mindroom.providers.openai.codex_login import CodexLoginUnavailableError, _CodexLoginManager
from mindroom.providers.pipeline import fallback

if TYPE_CHECKING:
    from mindroom.credentials.manager import CredentialsManager

_USER = "@alice:example.org"
_OTHER = "@bob:example.org"
_ORIGINAL = {"auth_mode": "chatgpt", "tokens": {"access_token": "old-access", "refresh_token": "old-refresh"}}
_NEW = {"auth_mode": "chatgpt", "tokens": {"access_token": "new-access", "refresh_token": "new-refresh"}}


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A fake helper waits for a completion file, then writes scratch credentials even on failure."""
    ready, complete = tmp_path / "ready", tmp_path / "complete"
    cli = tmp_path / "codex"
    cli.write_text(
        f"""#!{sys.executable}
import json, os, pathlib, stat, sys, time
assert sys.argv[1:] == ['app-server', '--listen', 'stdio://', '-c', 'cli_auth_credentials_store="file"']
assert 'MINDROOM_TEST_UNPASSED' not in os.environ
assert os.environ['HTTPS_PROXY'] == 'http://proxy.example.org:8443'
assert os.environ['NO_PROXY'] == 'localhost,127.0.0.1'
home = pathlib.Path(os.environ['CODEX_HOME'])
assert home == pathlib.Path.cwd() == pathlib.Path(os.environ['HOME'])
assert stat.S_IMODE(home.stat().st_mode) == 0o700
assert os.getpid() == os.getpgid(0)
pathlib.Path({str(ready)!r}).write_text(json.dumps([os.getpid(), str(home)]))
def get():
    return json.loads(sys.stdin.readline())
def send(payload):
    print(json.dumps(payload), flush=True)
init = get()
assert init['method'] == 'initialize' and init['params']['capabilities']['experimentalApi'] is True
send({{'id': init['id'], 'result': {{}}}})
assert get()['method'] == 'initialized'
start = get()
assert start['method'] == 'account/login/start' and start['params'] == {{'type': 'chatgptDeviceCode'}}
send({{'id': start['id'], 'result': {{'loginId': 'login-1', 'verificationUrl': 'https://auth.openai.com/codex/device', 'userCode': 'TEST-CODE'}}}})
finish = pathlib.Path({str(complete)!r})
while not finish.exists():
    time.sleep(0.01)
(home / 'auth.json').write_text({json.dumps(_NEW)!r})
send({{'method': 'account/login/completed', 'params': {{'loginId': 'some-other-id', 'success': True}}}})
send({{'method': 'account/login/completed', 'params': {{'loginId': 'login-1', 'success': finish.read_text() == 'ok', 'error': 'TEST-CODE'}}}})
while True:
    time.sleep(0.1)
""",
        encoding="utf-8",
    )
    cli.chmod(0o700)
    monkeypatch.setenv("MINDROOM_TEST_UNPASSED", "secret fixture value")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:8443")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("PATH", str(tmp_path))
    return ready, complete


def _reaped(ready: Path) -> None:
    pid, home = json.loads(ready.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    assert not Path(home).exists()


def _check_saved_login(auth_file: Path, original: bytes, *, completed: bool) -> None:
    if completed:
        saved = json.loads(auth_file.read_bytes())
        assert saved.pop("mindroom_login_id") != json.loads(original)["mindroom_login_id"]
        assert saved == _NEW
    else:
        assert auth_file.read_bytes() == original
    assert stat.S_IMODE(auth_file.stat().st_mode) == 0o600


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed", "canceled", "expired", "shutdown"])
async def test_login_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Path, Path],
    outcome: Literal["completed", "failed", "canceled", "expired", "shutdown"],
) -> None:
    ready, finish = fake_cli
    manager = _CodexLoginManager()
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    home = user_codex_home(tmp_path, _USER)
    write_codex_auth(home, _ORIGINAL)
    auth_file = home / "auth.json"
    original = auth_file.read_bytes()
    alice_key, bob_key = (f"model:codex:user:{user_codex_home(tmp_path, owner).name}" for owner in (_USER, _OTHER))
    monkeypatch.setitem(fallback._COOLDOWN_UNTIL, alice_key, 3.0)
    monkeypatch.setitem(fallback._COOLDOWN_UNTIL, bob_key, 4.0)
    if outcome == "expired":
        monkeypatch.setattr(codex_login, "_LOGIN_TTL", 0.2)
    start = manager.start_login
    try:
        first, second = await asyncio.gather(
            start(paths, _USER),
            start(paths, _USER),
        )
        assert first is second
        assert (first.login_id, first.user_code) == ("login-1", "TEST-CODE")
        other_status, other_challenge = await manager.snapshot(paths, _OTHER)
        assert not other_status.signed_in
        assert other_challenge is None
        if outcome in {"completed", "failed"}:
            finish.write_text("ok" if outcome == "completed" else "fail", encoding="utf-8")
        elif outcome == "canceled":
            await manager.cancel_login(paths, _USER)
        elif outcome == "shutdown":
            await manager.close_all()
        async with asyncio.timeout(5):
            while True:
                status, current = await manager.snapshot(paths, _USER)
                if current is None or current.status != "pending":
                    break
                await asyncio.sleep(0.01)
        assert status.signed_in
        _reaped(ready)
        _check_saved_login(auth_file, original, completed=outcome == "completed")
        if outcome in {"canceled", "shutdown"}:
            assert current is None
        else:
            assert current is not None
            assert (current.status, current.user_code) == (outcome, "")
            assert "TEST-CODE" not in (current.error or "")
        assert (alice_key in fallback._COOLDOWN_UNTIL) == (outcome != "completed")
        assert bob_key in fallback._COOLDOWN_UNTIL
        assert await manager.disconnect(paths, _USER)
        assert not auth_file.exists()
        assert alice_key not in fallback._COOLDOWN_UNTIL
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_app_server_reaps_after_killpg_permission_error(monkeypatch: pytest.MonkeyPatch) -> None:
    process = Mock(pid=1234, communicate=AsyncMock())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    kill_group = Mock(side_effect=PermissionError)
    monkeypatch.setattr(os, "killpg", kill_group)

    async with codex_login._app_server("codex") as (_, scratch):
        assert scratch.is_dir()

    kill_group.assert_called_once_with(process.pid, signal.SIGKILL)
    process.communicate.assert_awaited_once()
    assert not scratch.exists()


@pytest.mark.asyncio
async def test_login_capacity_missing_cli_and_disconnect_pending(
    tmp_path: Path,
    fake_cli: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _CodexLoginManager()
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    monkeypatch.setattr(codex_login, "_MAX_ACTIVE_LOGINS", 1)
    try:
        await manager.start_login(paths, _USER)
        with pytest.raises(CodexLoginUnavailableError, match="Too many Codex sign-ins"):
            await manager.start_login(paths, _OTHER)
        assert not await manager.disconnect(paths, _USER)
        _reaped(fake_cli[0])
        monkeypatch.setenv("PATH", str(tmp_path / "not-installed"))
        assert not manager.cli_available()
        with pytest.raises(CodexLoginUnavailableError, match="Codex CLI is not installed"):
            await manager.start_login(paths, _OTHER)
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_snapshot_never_pairs_completion_with_a_prepublication_credential_read(
    tmp_path: Path,
    fake_cli: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _CodexLoginManager()
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    started, release = Event(), Event()
    clock = Mock(return_value=1000.0)
    monkeypatch.setattr(codex_login, "time", Mock(time=clock))

    def read(*, codex_home: Path, credentials_manager: CredentialsManager) -> CodexLoginStatus:
        status = codex_login_status(codex_home=codex_home, credentials_manager=credentials_manager)
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return status

    monkeypatch.setattr(codex_login, "codex_login_status", read)
    await manager.start_login(paths, _USER)
    try:
        async with asyncio.TaskGroup() as tasks:
            stale = tasks.create_task(manager.snapshot(paths, _USER))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                clock.return_value += 90
                fake_cli[1].write_text("ok", encoding="utf-8")
                async with asyncio.timeout(5):
                    while True:
                        _, challenge = await manager.snapshot(paths, _USER)
                        if challenge is not None and challenge.status == "completed":
                            break
                        await asyncio.sleep(0.01)
            finally:
                release.set()
        status, challenge = stale.result()
        assert status.signed_in
        assert challenge is not None
        assert challenge.status == "completed"
        # Keep settled results for one minute from settlement, not from challenge start or expiry.
        clock.return_value += 59
        assert (await manager.snapshot(paths, _USER))[1] is challenge
        clock.return_value += 1
        assert (await manager.snapshot(paths, _USER))[1] is None
    finally:
        await manager.close_all()
