"""Drive the login manager through real stdio pipes and an isolated fake Codex executable."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Literal

import pytest

from mindroom.providers.openai import codex_login
from mindroom.providers.openai.codex_auth import user_codex_home, write_codex_auth
from mindroom.providers.openai.codex_login import CodexLoginManager, CodexLoginUnavailableError
from mindroom.providers.pipeline import fallback

_USER = "@alice:example.org"
_OTHER = "@bob:example.org"
_ORIGINAL = {"auth_mode": "chatgpt", "tokens": {"access_token": "old-access"}}
_NEW = {"auth_mode": "chatgpt", "tokens": {"access_token": "new-access"}}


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
    monkeypatch.setenv("PATH", str(tmp_path))
    return ready, complete


def _reaped(ready: Path) -> None:
    pid, home = json.loads(ready.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    assert not Path(home).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed", "canceled", "expired", "shutdown"])
async def test_login_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: tuple[Path, Path],
    outcome: Literal["completed", "failed", "canceled", "expired", "shutdown"],
) -> None:
    ready, finish = fake_cli
    manager = CodexLoginManager()
    home = user_codex_home(tmp_path, _USER)
    write_codex_auth(home, _ORIGINAL)
    alice_key, bob_key = (f"model:codex:user:{user_codex_home(tmp_path, owner).name}" for owner in (_USER, _OTHER))
    monkeypatch.setitem(fallback._COOLDOWN_UNTIL, alice_key, 3.0)
    monkeypatch.setitem(fallback._COOLDOWN_UNTIL, bob_key, 4.0)
    changes: list[tuple[Path, str]] = []

    def changed(root: Path, owner: str) -> None:
        changes.append((root, owner))

    if outcome == "expired":
        monkeypatch.setattr(codex_login, "_LOGIN_TTL", 0.2)
    start = manager.start_login
    try:
        first, second = await asyncio.gather(
            start(tmp_path, _USER, on_credential_change=changed),
            start(tmp_path, _USER),
        )
        assert first is second
        assert (first.login_id, first.user_code) == ("login-1", "TEST-CODE")
        assert manager.get_challenge(tmp_path, _OTHER) is None
        if outcome in {"completed", "failed"}:
            finish.write_text("ok" if outcome == "completed" else "fail", encoding="utf-8")
        elif outcome == "canceled":
            await manager.cancel_login(tmp_path, _USER)
        elif outcome == "shutdown":
            await manager.close_all()
        async with asyncio.timeout(5):
            while (current := manager.get_challenge(tmp_path, _USER)) is not None and current.status == "pending":  # noqa: ASYNC110 - poll the same public status as Connections
                await asyncio.sleep(0.01)
        _reaped(ready)
        auth_file = home / "auth.json"
        assert json.loads(auth_file.read_text(encoding="utf-8")) == (_NEW if outcome == "completed" else _ORIGINAL)
        assert stat.S_IMODE(auth_file.stat().st_mode) == 0o600
        if outcome in {"canceled", "shutdown"}:
            assert current is None
        else:
            assert current is not None
            assert (current.status, current.user_code) == (outcome, "")
            assert "TEST-CODE" not in (current.error or "")
        assert (alice_key in fallback._COOLDOWN_UNTIL) == (outcome != "completed")
        assert bob_key in fallback._COOLDOWN_UNTIL
        assert changes == ([(tmp_path, _USER)] if outcome == "completed" else [])
        assert await manager.disconnect(tmp_path, _USER, on_credential_change=changed)
        assert not auth_file.exists()
        assert alice_key not in fallback._COOLDOWN_UNTIL
        assert changes[-1] == (tmp_path, _USER)
    finally:
        await manager.close_all()


@pytest.mark.asyncio
async def test_login_capacity_missing_cli_and_disconnect_pending(
    tmp_path: Path,
    fake_cli: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = CodexLoginManager()
    monkeypatch.setattr(codex_login, "_MAX_ACTIVE_LOGINS", 1)
    try:
        await manager.start_login(tmp_path, _USER)
        with pytest.raises(CodexLoginUnavailableError):
            await manager.start_login(tmp_path, _OTHER)
        assert not await manager.disconnect(tmp_path, _USER)
        _reaped(fake_cli[0])
        monkeypatch.setenv("PATH", str(tmp_path / "not-installed"))
        assert not manager.cli_available()
        with pytest.raises(CodexLoginUnavailableError):
            await manager.start_login(tmp_path, _OTHER)
    finally:
        await manager.close_all()
