"""Per-user Codex credentials are private and never borrow the instance's login."""
# ruff: noqa: D103

from __future__ import annotations

import hashlib
import stat
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import httpx2
import pytest

from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.llm.errors import PROVIDER_LOGIN_REQUIRED, AuthenticationFailed, ProviderUnavailable
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, complete
from mindroom.providers import registry
from mindroom.providers.openai.build import ProviderRuntime, build_provider
from mindroom.providers.openai.codex_auth import (
    CodexAuthError,
    borrow_user_codex_key,
    codex_login_status,
    delete_codex_auth,
    user_codex_home,
    write_codex_auth,
)
from mindroom.providers.openai.responses import ResponsesAdapter
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.providers.pipeline import fallback
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage.provider_limits import discover_accounts
from tests.providers.golden_support import encoded_response, httpx2_transport
from tests.providers.openai_family_support import unsigned_jwt
from tests.providers.test_openai_family_wire import _completed, _responses_reply, _text_events

if TYPE_CHECKING:
    from pathlib import Path

_ALICE = "@alice:example.org"
_ALIAS = "@alice-bridge:example.org"
_BOB = "@bob:example.org"
_CODEX = ModelConfig(provider="codex", id="gpt-6.2-sol", extra_kwargs={"auth_scope": "user"})
_REQUEST = ModelRequest(messages=(Message(role="user", content="Hello"),))


def _payload(*, exp: int = 4102444800) -> dict[str, object]:
    return {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": exp})}}


def test_scope_settings_and_admin_discovery(tmp_path: Path) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    assert ResponsesSettings(auth_scope="user").auth_scope == "user"
    registry.check_extra_kwargs(_CODEX, paths)
    for extra in ({"auth_scope": []}, {"auth_scope": "other"}, {"auth_scope": "user", "codex_home": "/unused"}):
        with pytest.raises(ValueError, match="auth_scope"):
            registry.check_extra_kwargs(_CODEX.model_copy(update={"extra_kwargs": extra}), paths)
    with pytest.raises(ValueError, match="official Codex endpoint"):
        registry.check_extra_kwargs(
            _CODEX.model_copy(
                update={
                    "extra_kwargs": {"auth_scope": "user", "client_params": {"base_url": "https://proxy.example.org"}},
                },
            ),
            paths,
        )
    with pytest.raises(ValueError, match="auth_scope"):
        registry.check_extra_kwargs(
            ModelConfig(provider="openai", id="gpt-6", extra_kwargs={"auth_scope": "user"}),
            paths,
        )
    assert discover_accounts(Config(models={"default": _CODEX}), paths) == []


def test_user_auth_is_private_and_status_does_not_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = user_codex_home(tmp_path, _ALICE)
    key = hashlib.sha256(_ALICE.encode()).hexdigest()[:32]
    assert home == tmp_path / "primary_runtime_scoped_credentials" / "model_accounts" / "codex" / key
    with pytest.raises(CodexAuthError):
        write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": " "}})
    assert not codex_login_status(codex_home=home).signed_in
    expired = unsigned_jwt({"exp": 1})
    write_codex_auth(home, _payload(exp=1))
    assert not codex_login_status(codex_home=home).signed_in
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": expired, "refresh_token": "refresh"}})
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: pytest.fail("status must not refresh"))
    assert codex_login_status(codex_home=home).signed_in
    for directory in (home, *home.parents[:3]):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((home / "auth.json").stat().st_mode) == 0o600
    assert delete_codex_auth(home)
    assert not delete_codex_auth(home)
    assert not codex_login_status(codex_home=home).signed_in


@pytest.mark.parametrize("refresh_fields", [{}, {"refresh_token": " "}], ids=["missing", "blank"])
def test_expired_user_login_without_refresh_token_is_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refresh_fields: dict[str, str],
) -> None:
    home = user_codex_home(tmp_path, _ALICE)
    tokens = {"access_token": unsigned_jwt({"exp": 1}), **refresh_fields}
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": tokens})
    auth_path = home / "auth.json"
    original = auth_path.read_bytes()
    refresh = Mock()
    monkeypatch.setattr(httpx, "post", refresh)

    assert not codex_login_status(codex_home=home).signed_in
    with pytest.raises(AuthenticationFailed) as error:
        borrow_user_codex_key(str(home))
    assert error.value.code == PROVIDER_LOGIN_REQUIRED
    assert auth_path.read_bytes() == original
    refresh.assert_not_called()


@pytest.mark.parametrize(
    ("response", "rejected"),
    [
        pytest.param(httpx.Response(400, json={"error": "invalid_request"}), False, id="invalid-request"),
        pytest.param(httpx.Response(400, text="invalid_grant"), False, id="non-json"),
        pytest.param(httpx.Response(400, json={"error": "invalid_grant"}), True, id="invalid-grant"),
        pytest.param(httpx.Response(400, json={"error": {"code": "refresh_token_reused"}}), True, id="nested-code"),
        pytest.param(httpx.Response(400, json={"error_code": "refresh_token_expired"}), True, id="error-code"),
        pytest.param(httpx.Response(400, json={"code": "token_revoked"}), True, id="code"),
        pytest.param(httpx.Response(401), True, id="unauthorized"),
        pytest.param(httpx.Response(503, json={"error": "invalid_grant"}), False, id="unavailable"),
    ],
)
def test_user_refresh_only_forgets_a_definitively_rejected_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
    rejected: bool,
) -> None:
    home = user_codex_home(tmp_path, _ALICE)
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 1}), "refresh_token": "saved"}},
    )
    auth_path = home / "auth.json"
    saved = auth_path.read_bytes()
    monkeypatch.setattr(httpx, "post", Mock(return_value=response))

    with pytest.raises(AuthenticationFailed if rejected else ProviderUnavailable) as error:
        borrow_user_codex_key(str(home))

    if rejected:
        assert error.value.code == PROVIDER_LOGIN_REQUIRED
        assert not auth_path.exists()
    else:
        assert error.value.code != PROVIDER_LOGIN_REQUIRED
        assert auth_path.read_bytes() == saved


@pytest.mark.asyncio
async def test_user_scope_fails_closed_even_with_host_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host_home = tmp_path / ".codex"
    write_codex_auth(host_home, _payload())
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"CODEX_HOME": str(host_home)})
    config = Config(models={"default": _CODEX}, bot_accounts=["@bot:example.org"])
    home = user_codex_home(tmp_path, _ALICE)
    write_codex_auth(home, _payload(exp=1))
    corrupt = user_codex_home(tmp_path, _BOB)
    corrupt.mkdir(parents=True)
    (corrupt / "auth.json").write_text("[]", encoding="utf-8")
    invalid = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id="@:example.org")
    assert registry._cooldown_key(config, "default", runtime_paths=paths, execution_identity=invalid).endswith(
        ":anonymous",
    )
    for identity in (
        None,
        *(
            build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=user)
            for user in (None, "not-a-mxid", "@bot:example.org", _ALICE, _BOB, "@no-login:example.org")
        ),
    ):
        provider = registry.build_model_provider(config, paths, execution_identity=identity)
        with pytest.raises(AuthenticationFailed) as error:
            await complete(provider, _REQUEST)
        assert (error.value.code, error.value.status_code) == (PROVIDER_LOGIN_REQUIRED, 401)


@pytest.mark.asyncio
async def test_runtime_alias_cooldown_and_upstream_rejection_are_user_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    config = Config.model_validate(
        {
            "models": {
                "default": _CODEX.model_copy(update={"fallbacks": ["backup"]}),
                "backup": {"provider": "synthetic", "id": "backup", "extra_kwargs": {"chars_per_second": 0}},
            },
            "authorization": {"aliases": {_ALICE: [_ALIAS]}},
        },
    )
    alice = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    alias = replace(alice, requester_id=_ALIAS)
    bob = replace(alice, requester_id=_BOB)
    alice_key = registry._cooldown_key(config, "default", runtime_paths=paths, execution_identity=alice)
    assert registry._cooldown_key(config, "default", runtime_paths=paths, execution_identity=bob) != alice_key
    assert registry._cooldown_key(config, "default", runtime_paths=paths, execution_identity=alias) == alice_key
    bob_token = unsigned_jwt({"exp": 4102444800, "sub": "bob"})
    write_codex_auth(user_codex_home(tmp_path, _BOB), {"auth_mode": "chatgpt", "tokens": {"access_token": bob_token}})
    sent: list[str] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        if sent[-1] == f"Bearer {bob_token}":
            return encoded_response(_responses_reply(*_text_events("Codex answered"), _completed()))
        return httpx.Response(401, json={"error": {"message": "Login revoked"}})

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:

        def build(model: ModelConfig, runtime: ProviderRuntime) -> ResponsesAdapter:
            adapter = build_provider(model, replace(runtime, http_client=client))
            assert isinstance(adapter, ResponsesAdapter)
            return adapter

        monkeypatch.setattr(registry, "build_openai_provider", build)
        turn = await complete(registry.build_model_provider(config, paths, execution_identity=alias), _REQUEST)
        assert turn.message.meta.fallback_model == "backup"
        assert sent == []
        monkeypatch.setitem(fallback._COOLDOWN_UNTIL, alice_key, time.monotonic() + 120)
        turn = await complete(registry.build_model_provider(config, paths, execution_identity=bob), _REQUEST)
        assert turn.message.content == "Codex answered"
        assert sent == [f"Bearer {bob_token}"]
        write_codex_auth(user_codex_home(tmp_path, _ALICE), _payload())
        terminal = Config(models={"default": _CODEX}, authorization=config.authorization)
        with pytest.raises(AuthenticationFailed) as error:
            await complete(registry.build_model_provider(terminal, paths, execution_identity=alias), _REQUEST)
        assert error.value.code == PROVIDER_LOGIN_REQUIRED
        assert len(sent) == 2
        assert not codex_login_status(codex_home=user_codex_home(tmp_path, _ALICE)).signed_in


@pytest.mark.asyncio
@pytest.mark.parametrize("refreshed_reply", ["accepted", "rejected", "reconnected"])
async def test_official_401_tries_refresh_once_before_forgetting_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refreshed_reply: str,
) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    home = user_codex_home(tmp_path, _ALICE)
    old, fresh, new_login = (unsigned_jwt({"exp": 4102444800, "sub": tag}) for tag in ("old", "fresh", "new"))
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": old, "refresh_token": "saved"}})
    refresh = Mock(return_value=httpx.Response(200, json={"access_token": fresh}))
    monkeypatch.setattr(httpx, "post", refresh)
    sent: list[str] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request.headers["authorization"])
        if sent[-1] == f"Bearer {fresh}":
            if refreshed_reply == "accepted":
                return encoded_response(_responses_reply(*_text_events("Refreshed answer"), _completed()))
            if refreshed_reply == "reconnected":
                write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": new_login}})
        return httpx.Response(401, json={"error": {"message": "Access denied"}})

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as http_client:
        adapter = build_provider(
            _CODEX,
            ProviderRuntime(
                runtime_paths=paths,
                execution_identity=build_requester_execution_identity(
                    agent_name="agent",
                    runtime_paths=paths,
                    requester_id=_ALICE,
                ),
                codex_default_instructions="",
                codex_requester_id=_ALICE,
                http_client=http_client,
            ),
        )
        if refreshed_reply == "accepted":
            assert (await complete(adapter, _REQUEST)).message.content == "Refreshed answer"
        else:
            with pytest.raises(AuthenticationFailed) as error:
                await complete(adapter, _REQUEST)
            assert error.value.code == (PROVIDER_LOGIN_REQUIRED if refreshed_reply == "rejected" else None)
    refresh.assert_called_once()
    assert sent == [f"Bearer {old}", f"Bearer {fresh}"]
    assert codex_login_status(codex_home=home).signed_in == (refreshed_reply != "rejected")
