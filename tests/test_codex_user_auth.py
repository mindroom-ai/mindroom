"""Per-user Codex credentials are private and never borrow the instance's login."""
# ruff: noqa: D103

from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import stat
import time
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import httpx2
import pytest

from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.history.storage import set_force_compaction
from mindroom.llm.errors import (
    PROVIDER_LOGIN_REQUIRED,
    AuthenticationFailed,
    ModelSafeguardRefusal,
    ProviderUnavailable,
)
from mindroom.llm.live_vision import LiveVision
from mindroom.llm.media import File, Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, NativeCompactionReplay, complete
from mindroom.llm.request_context import bind_request_headers
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.llm.usage import MessageMetrics
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, after_checkpoint_state, native_compaction_route
from mindroom.providers import registry
from mindroom.providers.openai import cli_login
from mindroom.providers.openai.build import ProviderRuntime, build_provider
from mindroom.providers.openai.codex_auth import (
    CodexAuthError,
    _read_codex_auth,
    borrow_managed_codex_login,
    codex_account_id,
    codex_login_owner,
    codex_login_status,
    delete_codex_auth,
    resolve_shared_codex_home,
    shared_codex_home,
    user_codex_home,
    write_codex_auth,
)
from mindroom.providers.openai.response_replay import RESPONSE_OUTPUT_KEY
from mindroom.providers.openai.responses import ResponsesAdapter
from mindroom.providers.openai.responses_replay_plan import request_replay
from mindroom.providers.openai.responses_wire import replays_encrypted_state
from mindroom.providers.openai.settings import ResponsesSettings
from mindroom.providers.pipeline import fallback
from mindroom.token_counting.counts import count
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage.limit_store import get_passive_windows
from mindroom.usage.provider_accounts import discover_accounts
from tests.fakes.summary_model import summary_model
from tests.history_helpers import _make_config, seeded_storage
from tests.providers.golden_support import encoded_response, httpx2_transport
from tests.providers.openai_family_support import unsigned_jwt
from tests.providers.test_openai_family_wire import _completed, _item_event, _response, _responses_reply, _text_events
from tests.support.turn_preparation import prepare_history_for_run_for_test

if TYPE_CHECKING:
    from collections.abc import Iterator

    from openai import AsyncOpenAI

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

_ALICE = "@alice:example.org"
_ALIAS = "@alice-bridge:example.org"
_BOB = "@bob:example.org"
_CODEX = ModelConfig(provider="codex", id="gpt-6.2-sol", extra_kwargs={"auth_scope": "user"})
_REQUEST = ModelRequest(messages=(Message(role="user", content="Hello"),))
_OWNER_KEY = "mindroom_codex_account"
_borrow_personal = partial(borrow_managed_codex_login, credentials_manager=None, user_scoped=True)


def _payload(*, exp: int = 4102444800) -> dict[str, object]:
    return {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": exp})}}


def _login_request(*, live: bool) -> ModelRequest:
    def current() -> Image:
        return Image(content=b"\xff\xd8\xffsynthetic\xff\xd9", mime_type="image/jpeg")

    return replace(_REQUEST, live_vision=LiveVision("turn", current)) if live else _REQUEST


def _encrypted_paths(root: Path, key: bytes = b"a" * 32) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=root / "config.yaml",
        storage_path=root,
        process_env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.b64encode(key).decode()},
    )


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
    missing = codex_login_status(codex_home=home)
    assert not missing.signed_in
    assert not missing.has_credentials
    expired = unsigned_jwt({"exp": 1})
    write_codex_auth(home, _payload(exp=1))
    expired_status = codex_login_status(codex_home=home)
    assert not expired_status.signed_in
    assert expired_status.has_credentials
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": {"access_token": expired, "refresh_token": "refresh"}})
    monkeypatch.setattr(httpx, "post", lambda *_args, **_kwargs: pytest.fail("status must not refresh"))
    assert codex_login_status(codex_home=home).signed_in
    for directory in (home, *home.parents[:3]):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((home / "auth.json").stat().st_mode) == 0o600
    assert delete_codex_auth(home)
    assert not delete_codex_auth(home)
    assert not codex_login_status(codex_home=home).signed_in


@pytest.mark.parametrize("operation", ["write", "replace"])
def test_private_write_failure_preserves_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    auth = tmp_path / "auth.json"
    auth.write_bytes(b"original")
    error = OSError(f"{operation} failed")
    fail = Mock(side_effect=error)
    if operation == "write":
        fdopen = os.fdopen

        @contextmanager
        def fail_write(fd: int, mode: str) -> Iterator[Mock]:
            with fdopen(fd, mode):
                yield Mock(write=fail)

        monkeypatch.setattr(os, "fdopen", fail_write)
    else:
        monkeypatch.setattr(Path, "replace", fail)

    with pytest.raises(OSError, match=f"{operation} failed") as raised:
        cli_login.write_private_bytes(auth, b"new")
    assert raised.value is error
    assert auth.read_bytes() == b"original"
    assert not auth.with_name("auth.json.tmp").exists()


@pytest.mark.parametrize("owner_in_tokens", [False, True], ids=["top-level-owner", "token-owner"])
def test_codex_login_owner_includes_fresh_login_id_and_upstream_owner(tmp_path: Path, *, owner_in_tokens: bool) -> None:
    paths = _encrypted_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    home = user_codex_home(tmp_path, _ALICE)
    signed_out = hashlib.sha256(json.dumps([str(home.resolve()), "", "", "", ""]).encode()).hexdigest()[:16]
    assert codex_login_owner(codex_home=home, credentials_manager=manager) == signed_out
    tokens = {
        "access_token": unsigned_jwt({"exp": 4102444800}),
        **({"login_owner_id": "token-owner"} if owner_in_tokens else {}),
    }
    auth = {
        "auth_mode": "chatgpt",
        "tokens": tokens,
        "mindroom_login_id": "incoming-id",
        "login_owner_id": "top-level-owner",
    }
    write_codex_auth(home, auth, credentials_manager=manager)
    stored, _ = _read_codex_auth(home / "auth.json", credentials_manager=manager)
    login_id = stored["mindroom_login_id"]
    assert login_id != auth["mindroom_login_id"] == "incoming-id"
    upstream_owner = "token-owner" if owner_in_tokens else "top-level-owner"
    owner = hashlib.sha256(json.dumps([str(home.resolve()), login_id, upstream_owner, "", ""]).encode()).hexdigest()[
        :16
    ]
    assert codex_login_owner(codex_home=home, credentials_manager=manager) == owner
    assert _borrow_personal(str(home), credentials_manager=manager).owner == owner

    # Reconnect with an identical payload: neither a workspace ID nor a JWT subject is needed to invalidate replay.
    write_codex_auth(home, auth, credentials_manager=manager)
    assert codex_login_owner(codex_home=home, credentials_manager=manager) != owner


def test_encrypted_login_can_be_read_refreshed_and_conditionally_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _encrypted_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    home = user_codex_home(paths.storage_root, _ALICE)
    assert not codex_login_status(codex_home=home, credentials_manager=manager).signed_in
    assert not home.exists()

    old = unsigned_jwt({"exp": 4102444800, "sub": "before-refresh"})
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "after-refresh"})
    auth = {
        "auth_mode": "chatgpt",
        "tokens": {"access_token": old, "refresh_token": "old-refresh", "account_id": "acct"},
    }
    write_codex_auth(home, auth, credentials_manager=manager)
    auth_path = home / "auth.json"
    original = auth_path.read_bytes()
    assert original.startswith(b"MINDROOM-CREDENTIALS-V1\n")
    assert old.encode() not in original
    assert b"old-refresh" not in original
    assert stat.S_IMODE(auth_path.stat().st_mode) == 0o600
    assert codex_login_status(codex_home=home, credentials_manager=manager).signed_in
    assert codex_account_id(codex_home=home, credentials_manager=manager) == "acct"
    login = _borrow_personal(str(home), credentials_manager=manager)
    assert (login.access_token, login.account_id) == (old, "acct")

    refresh = Mock(return_value=httpx.Response(200, json={"access_token": fresh, "refresh_token": "new-refresh"}))
    monkeypatch.setattr(httpx, "post", refresh)
    refreshed_login = _borrow_personal(str(home), rejected_access_token=old, credentials_manager=manager)
    assert (refreshed_login.access_token, refreshed_login.account_id) == (fresh, "acct")
    refresh.assert_called_once()
    updated = auth_path.read_bytes()
    assert updated.startswith(b"MINDROOM-CREDENTIALS-V1\n")
    assert updated != original
    assert fresh.encode() not in updated
    assert b"new-refresh" not in updated
    assert not delete_codex_auth(home, rejected_access_token=old, credentials_manager=manager)
    assert _borrow_personal(str(home), credentials_manager=manager) == refreshed_login
    assert delete_codex_auth(home, rejected_access_token=fresh, credentials_manager=manager)
    assert not auth_path.exists()


@pytest.mark.parametrize("wrong_key", [False, True], ids=["plaintext", "wrong-key"])
def test_unreadable_encrypted_store_fails_closed_and_can_be_reconnected(tmp_path: Path, wrong_key: bool) -> None:
    home = user_codex_home(tmp_path, _ALICE)
    previous_manager = get_runtime_credentials_manager(_encrypted_paths(tmp_path, b"b" * 32)) if wrong_key else None
    write_codex_auth(home, _payload(), credentials_manager=previous_manager)
    manager = get_runtime_credentials_manager(_encrypted_paths(tmp_path))
    auth_path = home / "auth.json"
    original = auth_path.read_bytes()
    assert not codex_login_status(codex_home=home, credentials_manager=manager).signed_in
    with pytest.raises(AuthenticationFailed, match=r"^Codex sign-in required$") as error:
        _borrow_personal(str(home), credentials_manager=manager)
    assert error.value.code == PROVIDER_LOGIN_REQUIRED
    assert auth_path.read_bytes() == original

    write_codex_auth(home, _payload(), credentials_manager=manager)
    assert auth_path.read_bytes().startswith(b"MINDROOM-CREDENTIALS-V1\n")
    assert auth_path.read_bytes() != original
    assert codex_login_status(codex_home=home, credentials_manager=manager).signed_in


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
        _borrow_personal(str(home))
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
        pytest.param(httpx.Response(403, json={"error": "invalid_grant"}), True, id="forbidden-invalid-grant"),
        pytest.param(httpx.Response(403), False, id="bare-forbidden"),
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
        _borrow_personal(str(home))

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
@pytest.mark.parametrize(
    ("scope", "account_id"),
    [
        ("user", "acct-user"),
        ("user", None),
        ("dashboard", "acct-managed"),
        ("dashboard", None),
        ("host", "acct-shared"),
    ],
)
@pytest.mark.parametrize("raw_request", [False, True], ids=["extra-headers", "request-params"])
@pytest.mark.parametrize("live", [False, True], ids=["text", "live-vision"])
async def test_managed_codex_login_owns_authentication_and_account_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    account_id: str | None,
    raw_request: bool,
    live: bool,
) -> None:
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "aUtHoRiZaTiOn: Bearer ambient\nCHatGPT-Account-ID: acct-ambient\nX-Ambient: kept",
    )
    paths = _encrypted_paths(tmp_path)
    managed = scope != "host"
    home = {
        "user": user_codex_home(tmp_path, _ALICE),
        "dashboard": shared_codex_home(tmp_path),
        "host": tmp_path / "shared-codex",
    }[scope]
    manager = get_runtime_credentials_manager(paths) if managed else None
    token = unsigned_jwt({"exp": 4102444800})
    tokens = {"access_token": token}
    if account_id is not None:
        tokens["account_id"] = account_id
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": tokens}, credentials_manager=manager)

    authored_request = {"authorization": "Bearer wrong2", "chatgpt-account-id": "acct-wrong2", "X-Request": "kept"}
    extra_kwargs = {
        "auth_scope": "user" if scope == "user" else "shared",
        "client_params": {
            "api_key": "sk-wrong",
            "default_headers": {
                "Authorization": "Bearer wrong",
                "ChatGPT-Account-ID": "acct-wrong",
                "X-Client": "kept",
            },
        },
        "default_headers": {
            "AUTHORIZATION": "Bearer defaults",
            "CHATGPT-ACCOUNT-ID": "acct-defaults",
            "X-Defaults": "kept",
        },
        **(
            {"request_params": {"extra_headers": authored_request}}
            if raw_request
            else {"extra_headers": authored_request}
        ),
        **({} if managed else {"codex_home": str(home)}),
    }
    bound = {"AuThOrIzAtIoN": "Bearer injected", "CHATGPT-ACCOUNT-ID": "acct-injected", "X-Injected": "kept"}
    sent: list[httpx2.Headers] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        assert (b"input_image" in request.content) is live
        sent.append(request.headers)
        return encoded_response(_responses_reply(*_text_events("Codex answered"), _completed()))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as http_client:
        adapter = build_provider(
            _CODEX.model_copy(update={"extra_kwargs": extra_kwargs}),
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
        assert isinstance(adapter, ResponsesAdapter)
        client = await adapter.clients.client()
        defaults = {name.casefold(): value for name, value in client.default_headers.items()}
        assert client.api_key == (token if managed else "sk-wrong")
        assert defaults["authorization"] == (f"Bearer {token}" if managed else "Bearer wrong")
        assert defaults.get("chatgpt-account-id") == (account_id if managed else "acct-wrong")
        with bind_request_headers(lambda: bound):
            turn = await complete(adapter, _login_request(live=live))
        if managed:
            assert adapter._routing_headers().get("chatgpt-account-id") == account_id
            assert turn.message.meta.cache_routing == adapter.cache_route_key

    [headers] = sent
    assert headers.get_list("authorization") == [f"Bearer {token}" if managed else "Bearer injected"]
    expected_account = account_id if managed else "acct-injected"
    assert headers.get_list("chatgpt-account-id") == ([expected_account] if expected_account else [])
    assert headers.get("x-defaults") == ("kept" if managed else None)
    assert headers["x-ambient"] == headers["x-client"] == headers["x-request"] == headers["x-injected"] == "kept"


def _replay_runtime(paths: RuntimePaths, client: httpx2.AsyncClient, *, requester: str = _ALICE) -> ProviderRuntime:
    return ProviderRuntime(
        runtime_paths=paths,
        execution_identity=build_requester_execution_identity(
            agent_name="agent",
            runtime_paths=paths,
            requester_id=requester,
        ),
        codex_requester_id=requester,
        codex_default_instructions="",
        http_client=client,
    )


def _save_account(
    paths: RuntimePaths,
    account: str,
    *,
    requester: str = _ALICE,
    shared_home: Path | None = None,
    managed: bool = False,
) -> None:
    write_codex_auth(
        shared_home or user_codex_home(paths.storage_root, requester),
        {
            "auth_mode": "chatgpt",
            **({"mindroom_shared_login": True} if managed else {}),
            "tokens": {"account_id": account, "access_token": unsigned_jwt({"exp": 4102444800, "sub": account})},
        },
        credentials_manager=get_runtime_credentials_manager(paths) if shared_home is None or managed else None,
    )


def _native(adapter: ResponsesAdapter) -> NativeCompactionReplay:
    native = adapter.native_compaction_settings(threshold=60_000, history_generation="g1", allow_authored=False)
    assert native is not None
    return native


def _reasoned_output(label: str, text: str) -> list[dict[str, object]]:
    return [
        {"id": f"rs_{label}", "type": "reasoning", "summary": [], "encrypted_content": f"reasoning-for-{label}"},
        {
            "id": f"msg_{label}",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fallback", "overlap"),
    [
        (None, False),
        ("default", False),
        ("codex-alias", False),
        ("codex-provider-synonym", False),
        ("codex-model-id-alias", False),
        (None, True),
    ],
    ids=["implicit", "authored", "authored-alias", "provider-synonym", "effective-model-id", "provider-overlap"],
)
async def test_compaction_fallback_uses_the_active_codex_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str | None,
    overlap: bool,
) -> None:
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=CompactionConfig(model="summary", reserve_tokens=500),
        models={
            "default": _CODEX.model_copy(update={"context_window": 48_000}),
            "codex-alias": _CODEX.model_copy(update={"context_window": 48_000}),
            "codex-provider-synonym": _CODEX.model_copy(update={"provider": "openai_codex", "context_window": 48_000}),
            "codex-model-id-alias": _CODEX.model_copy(
                update={"id": f"openai-codex/{_CODEX.id}", "context_window": 48_000},
            ),
            "summary": ModelConfig(
                provider="anthropic",
                id="summary-model",
                context_window=48_000,
                fallbacks=["default"] if overlap else ([fallback] if fallback else []),
            ),
        },
    )
    _save_account(paths, "personal")
    identity = build_requester_execution_identity(agent_name="test_agent", runtime_paths=paths, requester_id=_ALICE)
    refusal = ModelSafeguardRefusal(provider="anthropic", usage=MessageMetrics())
    unavailable = ProviderUnavailable("Summary model unavailable", provider="Anthropic", status_code=503)
    primary = (
        summary_model(unavailable, unavailable, provider="Anthropic", default=None)
        if overlap
        else summary_model(refusal, provider="Anthropic")
    )
    storage = seeded_storage(config, paths)
    session = storage.load_session("session-1")
    assert session is not None
    set_force_compaction(storage, session=session, forced=True)
    accounts: list[str] = []
    build_model = Mock(wraps=registry.build_single_model_provider)
    monkeypatch.setattr(registry, "build_single_model_provider", build_model)

    def upstream(request: httpx2.Request) -> httpx.Response:
        accounts.append(request.headers["chatgpt-account-id"])
        return encoded_response(_responses_reply(*_text_events("Codex summary"), _completed()))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        build_adapter = registry._build_adapter

        def build(
            model: ModelConfig,
            config: Config,
            paths: RuntimePaths,
            *,
            execution_identity: ToolExecutionIdentity | None,
            codex_requester_id: str | None,
        ) -> ModelProvider:
            if model.id == "summary-model":
                return primary
            return build_adapter(
                model,
                config,
                paths,
                execution_identity=execution_identity,
                codex_requester_id=codex_requester_id,
            )

        def build_openai(model: ModelConfig, runtime: ProviderRuntime) -> ModelProvider:
            return build_provider(model, replace(runtime, http_client=client))

        monkeypatch.setattr(registry, "_build_adapter", build)
        monkeypatch.setattr(registry, "build_openai_provider", build_openai)
        active = registry.build_model_provider(config, paths, "default", execution_identity=identity)
        assert (await complete(active, _REQUEST)).content == "Codex summary"
        prepared = await prepare_history_for_run_for_test(
            agent_name="test_agent",
            full_prompt="Continue",
            session_id=session.session_id,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
            model=active,
        )

    assert len(primary.requests) == (2 if overlap else 1)
    assert prepared.compaction_reply_outcome == "success"
    assert accounts == ["personal", "personal"]
    # An authored alias builds its own per-user provider; only the bound alias can reuse the active one.
    expected_builds = ["summary"] if fallback in {None, "default"} else ["summary", fallback]
    assert [call.args[2] for call in build_model.call_args_list] == expected_builds
    assert all(call.kwargs["execution_identity"] is identity for call in build_model.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["shared-to-user", "user-to-shared", "user-to-user"])
@pytest.mark.parametrize("checkpoint_kind", ["none", "in-band", "after-answer"])
async def test_codex_rebuilds_foreign_state_but_keeps_text_and_tool_history(
    tmp_path: Path,
    transition: str,
    checkpoint_kind: str,
) -> None:
    paths = _encrypted_paths(tmp_path)
    home = tmp_path / "shared-codex"
    shared = _CODEX.model_copy(update={"extra_kwargs": {"codex_home": str(home)}})
    first_model = shared if transition == "shared-to-user" else _CODEX
    second_model = shared if transition == "user-to-shared" else _CODEX
    second_requester = _BOB if transition == "user-to-user" else _ALICE
    # The same ChatGPT account ID must not let shared auth or another requester's personal route use this state.
    _save_account(paths, "same-account", shared_home=home if first_model is shared else None)
    _save_account(
        paths,
        "same-account",
        requester=second_requester,
        shared_home=home if second_model is shared else None,
    )
    text = "I will check the forecast."
    call = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "weather",
        "arguments": "{}",
        "status": "completed",
    }
    output = [*_reasoned_output("first", text), call]
    checkpoint = {"id": "cmp_a", "type": "compaction", "encrypted_content": "checkpoint-for-first"}
    initial = Message(role="user", content="Read these notes", files=[File(content="notes", mime_type="text/plain")])
    sent: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            return encoded_response(
                _responses_reply(
                    *_text_events(text),
                    _item_event("added", call),
                    _completed([checkpoint, *output] if checkpoint_kind == "in-band" else output),
                ),
            )
        if b"reasoning-for-first" in request.content or b"checkpoint-for-first" in request.content:
            return httpx.Response(400, json={"error": {"code": "invalid_encrypted_content"}})
        return encoded_response(_responses_reply(*_text_events("Sunny."), _completed()))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        first = build_provider(first_model, _replay_runtime(paths, client))
        second = build_provider(second_model, _replay_runtime(paths, client, requester=second_requester))
        assert isinstance(first, ResponsesAdapter)
        assert isinstance(second, ResponsesAdapter)
        first_native, second_native = _native(first), _native(second)
        assert first_native.route != second_native.route
        answer = (await complete(first, ModelRequest(messages=[initial], native_compaction=first_native))).message
        assert is_v2_stamp(answer.meta.cache_routing)
        assert answer.provider_data is not None
        assert answer.provider_data[RESPONSE_OUTPUT_KEY] == output
        if checkpoint_kind == "after-answer":
            answer.provider_data[AFTER_CHECKPOINT_KEY] = after_checkpoint_state(
                first_native.route,
                "prefix",
                [checkpoint],
            )
        messages = [initial, answer, Message(role="tool", tool_call_id="call_1", content="sun")]
        before = ModelRequest(messages=messages, native_compaction=first_native)
        original = request_replay(first.wire, before, encrypted_owner=answer.provider_data.get(_OWNER_KEY))
        assert original.history == (messages if checkpoint_kind == "none" else messages[1:])
        assert replays_encrypted_state(original)

        follow_up = replace(before, native_compaction=second_native)
        result = await complete(second, follow_up)
        second_owner = (result.message.provider_data or {}).get(_OWNER_KEY)
        assert second_owner != answer.provider_data.get(_OWNER_KEY)
        rebuilt = replace(
            follow_up,
            messages=[initial, replace(answer, meta=MessageMeta(), provider_data=None), messages[-1]],
        )
        # Even an accidentally reused compaction route must keep the full prefix and its media in the estimate.
        with bind_request_headers(lambda: pytest.fail("estimates must not read bound headers")):
            assert second.request_tokens(follow_up) == second.request_tokens(before) == second.request_tokens(rebuilt)
        for request in (follow_up, before):
            replay = request_replay(second.wire, request, encrypted_owner=second_owner)
            assert replay.history == messages
            assert not replays_encrypted_state(replay)

    assert [request.headers["chatgpt-account-id"] for request in sent] == ["same-account", "same-account"]
    items = json.loads(sent[1].content)["input"]
    assert items[0]["content"][1]["type"] == "input_file"
    assert items[1:] == [
        {"role": "assistant", "content": text},
        {key: value for key, value in call.items() if key != "id"},
        {"type": "function_call_output", "call_id": "call_1", "output": "sun"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_checkpoint", [False, True], ids=["reasoning-only", "with-checkpoint"])
async def test_personal_codex_rebuilds_unstamped_shared_history(tmp_path: Path, *, with_checkpoint: bool) -> None:
    paths = _encrypted_paths(tmp_path)
    _save_account(paths, "personal")
    text = "I will check the forecast."
    canonical_call = {
        "type": "function_call",
        "call_id": "call_weather",
        "name": "weather",
        "arguments": "{}",
        "status": "completed",
    }
    legacy = Message(
        role="assistant",
        content=text,
        tool_calls=[
            {
                "id": "fc_weather",
                "call_id": "call_weather",
                "type": "function",
                "function": {"name": "weather", "arguments": "{}"},
            },
        ],
        provider_data={
            RESPONSE_OUTPUT_KEY: [*_reasoned_output("legacy", text), {**canonical_call, "id": "fc_weather"}],
        },
        meta=MessageMeta(),
    )
    native = NativeCompactionReplay(route="conversation-route", threshold=60_000)
    if with_checkpoint:
        legacy.meta = MessageMeta(
            native_compaction={
                "route": native.route,
                "threshold": native.threshold,
                "checkpoint_prefix": True,
                "items": [{"id": "cmp_legacy", "type": "compaction", "encrypted_content": "checkpoint-for-legacy"}],
            },
        )
    own_output = _reasoned_output("personal", "Sunny.")
    sent: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        if b"reasoning-for-legacy" in request.content or b"checkpoint-for-legacy" in request.content:
            return httpx.Response(400, json={"error": {"code": "invalid_encrypted_content"}})
        return encoded_response(_responses_reply(*_text_events("Sunny."), _completed(own_output)))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(_CODEX, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        newer_question = Message(role="user", content="What did the forecast say?")
        own = (await complete(adapter, ModelRequest(messages=[newer_question]))).message
        assert (own.provider_data or {})[_OWNER_KEY] == codex_login_owner(
            codex_home=user_codex_home(paths.storage_root, _ALICE),
            credentials_manager=get_runtime_credentials_manager(paths),
        )
        follow_up = ModelRequest(
            messages=[
                Message(role="user", content="Check the forecast."),
                legacy,
                Message(role="tool", tool_call_id="call_weather", content="sun"),
                newer_question,
                own,
                Message(role="user", content="And tomorrow?"),
            ],
            native_compaction=native,
        )
        await complete(adapter, follow_up)
        rebuilt = replace(
            follow_up,
            messages=[
                follow_up.messages[0],
                replace(legacy, meta=MessageMeta(), provider_data=None),
                *follow_up.messages[2:],
            ],
        )
        with bind_request_headers(lambda: pytest.fail("estimates must not read bound headers")):
            assert adapter.request_tokens(follow_up) == adapter.request_tokens(rebuilt)

    assert json.loads(sent[1].content)["input"] == [
        {"role": "user", "content": "Check the forecast."},
        {"role": "assistant", "content": text},
        canonical_call,
        {"type": "function_call_output", "call_id": "call_weather", "output": "sun"},
        {"role": "user", "content": newer_question.content},
        *own_output,
        {"role": "user", "content": "And tomorrow?"},
    ]


@pytest.mark.asyncio
async def test_shared_codex_replays_unstamped_and_other_requesters_reasoning(tmp_path: Path) -> None:
    paths = _encrypted_paths(tmp_path)
    home = tmp_path / "shared-codex"
    _save_account(paths, "shared", shared_home=home)
    model = _CODEX.model_copy(update={"extra_kwargs": {"auth_scope": "shared", "codex_home": str(home)}})
    alice_output = _reasoned_output("alice", "Sunny.")
    legacy_output = _reasoned_output("legacy", "Stormy.")
    legacy = Message(role="assistant", content="Stormy.", provider_data={RESPONSE_OUTPUT_KEY: legacy_output})
    sent: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(_responses_reply(*_text_events("Sunny."), _completed(alice_output)))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        alice = build_provider(model, _replay_runtime(paths, client))
        bob = build_provider(model, _replay_runtime(paths, client, requester=_BOB))
        assert isinstance(bob, ResponsesAdapter)
        assert bob.identity.endpoint is not None
        assert _native(bob).route == native_compaction_route(
            provider=bob.identity.provider,
            model_id=bob.identity.id,
            endpoint=bob.identity.endpoint,
            history_generation="g1",
        )
        request = ModelRequest(messages=[*_REQUEST.messages, legacy, Message(role="user", content="And today?")])
        answer = (await complete(alice, request)).message
        assert _OWNER_KEY not in (answer.provider_data or {})
        assert is_v2_stamp(answer.meta.cache_routing)
        assert answer.meta.cache_routing != bob.cache_route_key
        await complete(
            bob,
            replace(request, messages=[*request.messages, answer, Message(role="user", content="Thanks")]),
        )

    assert [request.headers["chatgpt-account-id"] for request in sent] == ["shared", "shared"]
    first, second = (json.loads(request.content) for request in sent)
    assert first["prompt_cache_key"] != second["prompt_cache_key"]
    assert first["input"][1:3] == legacy_output
    assert second["input"] == [
        {"role": "user", "content": "Hello"},
        *legacy_output,
        {"role": "user", "content": "And today?"},
        *alice_output,
        {"role": "user", "content": "Thanks"},
    ]


@pytest.mark.asyncio
async def test_codex_uses_new_account_checkpoint_only_after_replaying_full_history(tmp_path: Path) -> None:
    paths = _encrypted_paths(tmp_path)
    _save_account(paths, "account-a")
    sent: list[httpx2.Request] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        account = request.headers["chatgpt-account-id"]
        sent.append(request)
        if account == "account-b" and (
            b"checkpoint-for-account-a" in request.content or b"reasoning-for-a" in request.content
        ):
            return httpx.Response(400, json={"error": {"code": "invalid_encrypted_content"}})
        checkpoint = {
            "id": f"cmp_{account[-1]}",
            "type": "compaction",
            "encrypted_content": f"checkpoint-for-{account}",
        }
        text = f"Answer from {account}"
        output = (
            [checkpoint, *_reasoned_output("a", text)] if len(sent) == 1 else [checkpoint] if len(sent) == 4 else []
        )
        return encoded_response(_responses_reply(*_text_events(text), _completed(output)))

    notes = "A file from before the old checkpoint. " * 1_000
    initial = Message(role="user", content="Read these notes", files=[File(content=notes, mime_type="text/plain")])
    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(_CODEX, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        native = _native(adapter)
        request = ModelRequest(messages=[initial], native_compaction=native)
        old = (await complete(adapter, request)).message
        assert isinstance(old.meta.native_compaction, dict)
        assert old.meta.native_compaction["items"][0]["encrypted_content"] == "checkpoint-for-account-a"
        follow_up = replace(request, messages=[initial, old, Message(role="user", content="Continue")])
        original_context = adapter.context_key(follow_up)
        assert adapter.request_tokens(follow_up) < count(adapter.token_counter, notes)
        await complete(adapter, follow_up)

        _save_account(paths, "account-b")
        assert adapter.context_key(follow_up) != original_context
        assert adapter.request_tokens(follow_up) > count(adapter.token_counter, notes)
        new_native = _native(adapter)
        assert new_native.route != native.route
        follow_up = replace(follow_up, native_compaction=new_native)
        without_checkpoint = (await complete(adapter, follow_up)).message
        next_request = replace(
            follow_up,
            messages=[*follow_up.messages, without_checkpoint, Message(role="user", content="Please continue")],
        )
        assert adapter.request_tokens(next_request) > count(adapter.token_counter, notes)
        new = (await complete(adapter, next_request)).message
        assert new.content == "Answer from account-b"
        assert isinstance(new.meta.native_compaction, dict)
        assert new.meta.native_compaction["route"] == new_native.route
        final = replace(
            next_request,
            messages=[*next_request.messages, new, Message(role="user", content="Continue again")],
        )
        assert adapter.request_tokens(final) < count(adapter.token_counter, notes)
        await complete(adapter, final)

    assert json.loads(sent[1].content)["input"] == [
        {"id": "cmp_a", "type": "compaction", "encrypted_content": "checkpoint-for-account-a"},
        *_reasoned_output("a", "Answer from account-a"),
        {"role": "user", "content": "Continue"},
    ]
    for request_before_new_checkpoint in sent[2:4]:
        inputs = json.loads(request_before_new_checkpoint.content)["input"]
        assert inputs[0]["content"][0]["text"] == "Read these notes"
        assert inputs[0]["content"][1]["type"] == "input_file"
        assert inputs[1] == {"role": "assistant", "content": "Answer from account-a"}
        assert not any(item.get("type") == "compaction" for item in inputs)
    assert json.loads(sent[4].content)["input"] == [
        {"id": "cmp_b", "type": "compaction", "encrypted_content": "checkpoint-for-account-b"},
        {"role": "user", "content": "Continue again"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("account_id", "new_account"),
    [
        pytest.param(None, None, id="no-workspace"),
        pytest.param("before", "before", id="same-workspace"),
        pytest.param(None, "after", id="adds-workspace"),
        pytest.param("before", "after", id="changes-workspace"),
    ],
)
async def test_codex_refresh_uses_the_borrowed_account_for_replay_and_stamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    account_id: str | None,
    new_account: str | None,
) -> None:
    paths = _encrypted_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    home = user_codex_home(tmp_path, _ALICE)
    tokens = {
        "access_token": unsigned_jwt({"exp": 4102444800}),
        "id_token": unsigned_jwt({"sub": "same-subject", "iat": 1}),
        "refresh_token": "saved",
        **({"account_id": account_id} if account_id else {}),
    }
    write_codex_auth(home, {"auth_mode": "chatgpt", "tokens": tokens}, credentials_manager=manager)
    original, _ = _read_codex_auth(home / "auth.json", credentials_manager=manager)
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "refreshed"})
    refreshed = {"access_token": fresh, "id_token": unsigned_jwt({"sub": "same-subject", "iat": 2})}
    if new_account:
        refreshed["account_id"] = new_account
    refresh = Mock(return_value=httpx.Response(200, json=refreshed))
    monkeypatch.setattr(httpx, "post", refresh)
    sent: list[httpx2.Request] = []
    checkpoint = {"id": "cmp_old", "type": "compaction", "encrypted_content": "checkpoint-before-refresh"}
    output = _reasoned_output("old", "Before")

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            return encoded_response(_responses_reply(*_text_events("Before"), _completed([checkpoint, *output])))
        if len(sent) == 2:
            return httpx.Response(401, json={"error": {"message": "Access token expired"}})
        incomplete = {"type": "response.incomplete", "sequence_number": 9, "response": _response("incomplete")}
        return encoded_response(_responses_reply(*_text_events("After"), incomplete))

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(_CODEX, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        native = _native(adapter)
        previous = await complete(adapter, replace(_REQUEST, native_compaction=native))
        follow_up = ModelRequest(
            messages=[*_REQUEST.messages, previous.message, Message(role="user", content="Continue")],
            native_compaction=native,
        )
        result = await complete(adapter, follow_up)
        assert result.stop_reason == "incomplete"
        owner = (result.message.provider_data or {})[_OWNER_KEY]
        assert owner == codex_login_owner(codex_home=home, credentials_manager=manager)
        same_workspace = new_account == account_id
        assert (owner == (previous.message.provider_data or {})[_OWNER_KEY]) is same_workspace
        assert (_native(adapter) == native) is same_workspace

    saved, _ = _read_codex_auth(home / "auth.json", credentials_manager=manager)
    assert saved["mindroom_login_id"] == original["mindroom_login_id"]
    refresh.assert_called_once()
    assert [request.headers.get("chatgpt-account-id") for request in sent] == [account_id, account_id, new_account]
    assert sent[2].headers["authorization"] == f"Bearer {fresh}"
    prefix = (
        [checkpoint, *output]
        if same_workspace
        else [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Before"},
        ]
    )
    assert json.loads(sent[2].content)["input"] == [*prefix, {"role": "user", "content": "Continue"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "user-raw", "shared"])
@pytest.mark.parametrize("compact", [False, True], ids=["stored-response", "native-checkpoint"])
async def test_managed_codex_reconnect_rebuilds_history(
    tmp_path: Path,
    *,
    scope: str,
    compact: bool,
) -> None:
    paths = (
        resolve_runtime_paths(storage_path=tmp_path, process_env={})
        if scope == "user-raw"
        else _encrypted_paths(tmp_path)
    )
    manager = get_runtime_credentials_manager(paths)
    home = shared_codex_home(tmp_path) if scope == "shared" else user_codex_home(tmp_path, _ALICE)
    text = "I will check the forecast."
    call = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "weather",
        "arguments": "{}",
        "status": "completed",
    }
    output = [*_reasoned_output("first", text), call]
    checkpoint = {"id": "cmp_1", "type": "compaction", "encrypted_content": "checkpoint-for-first"}
    sent: list[httpx2.Request] = []

    def connect(subject: str) -> None:
        tokens = {
            # For raw auth.json the subject is the only field that changes.
            "access_token": unsigned_jwt({"exp": 4102444800}),
            "id_token": unsigned_jwt({"sub": subject}),
            "account_id": "same-workspace",
        }
        auth = {"auth_mode": "chatgpt", "tokens": tokens}
        if scope == "user-raw":
            home.mkdir(parents=True, exist_ok=True)
            (home / "auth.json").write_text(json.dumps(auth), encoding="utf-8")
        else:
            write_codex_auth(home, auth, credentials_manager=manager)

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        if len(sent) == 1:
            return encoded_response(
                _responses_reply(
                    *_text_events(text),
                    _item_event("added", call),
                    _completed([checkpoint, *output] if compact else output),
                ),
            )
        return encoded_response(_responses_reply(*_text_events("Sunny."), _completed()))

    connect("first")
    model = _CODEX.model_copy(
        update={"extra_kwargs": {"auth_scope": scope.split("-", maxsplit=1)[0], "store": not compact}},
    )
    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(model, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        first_request = replace(_REQUEST, native_compaction=_native(adapter) if compact else None)
        answer = (await complete(adapter, first_request)).message
        follow_up = replace(
            first_request,
            messages=[*_REQUEST.messages, answer, Message(role="tool", tool_call_id="call_1", content="sun")],
        )
        original_context = adapter.context_key(follow_up)

        def reconnect_after_borrow() -> AsyncOpenAI:
            borrowed = adapter.clients.factory()
            connect("second")
            return borrowed

        # A reconnect after borrowing must not relabel the still-in-flight request with the next login's owner.
        in_flight = replace(adapter, clients=replace(adapter.clients, factory=reconnect_after_borrow))
        continued = (await complete(in_flight, follow_up)).message
        reconnected = (await complete(adapter, follow_up)).message
        owner = (answer.provider_data or {})[_OWNER_KEY]
        assert (continued.provider_data or {})[_OWNER_KEY] == owner
        assert (reconnected.provider_data or {})[_OWNER_KEY] != owner
        assert adapter.context_key(follow_up) != original_context
        if compact:
            assert _native(adapter) != first_request.native_compaction

    assert [request.headers.get("chatgpt-account-id") for request in sent] == ["same-workspace"] * 3
    first_follow_up, after_reconnect = (json.loads(request.content) for request in sent[1:])
    tool_result = {"type": "function_call_output", "call_id": "call_1", "output": "sun"}
    if compact:
        assert first_follow_up["input"] == [checkpoint, *output, tool_result]
    else:
        assert first_follow_up["previous_response_id"] == "resp_1"
        assert first_follow_up["input"] == [tool_result]
    assert "previous_response_id" not in after_reconnect
    assert after_reconnect["input"] == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": text},
        {key: value for key, value in call.items() if key != "id"},
        tool_result,
    ]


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
@pytest.mark.parametrize("scope", ["user", "shared"])
@pytest.mark.parametrize("live", [False, True], ids=["text", "live-vision"])
async def test_official_401_tries_refresh_once_before_forgetting_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refreshed_reply: str,
    scope: str,
    *,
    live: bool,
) -> None:
    paths = _encrypted_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    home = shared_codex_home(tmp_path) if scope == "shared" else user_codex_home(tmp_path, _ALICE)
    old, fresh, new_login = (unsigned_jwt({"exp": 4102444800, "sub": tag}) for tag in ("old", "fresh", "new"))
    write_codex_auth(
        home,
        {"auth_mode": "chatgpt", "tokens": {"access_token": old, "refresh_token": "saved"}},
        credentials_manager=manager,
    )
    refresh = Mock(return_value=httpx.Response(200, json={"access_token": fresh}))
    monkeypatch.setattr(httpx, "post", refresh)
    sent: list[str] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        assert (b"input_image" in request.content) is (live and not sent)
        sent.append(request.headers["authorization"])
        if sent[-1] == f"Bearer {fresh}":
            if refreshed_reply == "accepted":
                return encoded_response(_responses_reply(*_text_events("Refreshed answer"), _completed()))
            if refreshed_reply == "reconnected":
                write_codex_auth(
                    home,
                    {"auth_mode": "chatgpt", "tokens": {"access_token": new_login}},
                    credentials_manager=manager,
                )
        return httpx.Response(401, json={"error": {"message": "upstream-private-body"}})

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as http_client:
        adapter = build_provider(
            _CODEX.model_copy(update={"extra_kwargs": {"auth_scope": scope}}),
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
        request = _login_request(live=live)
        if refreshed_reply == "accepted":
            assert (await complete(adapter, request)).message.content == "Refreshed answer"
        else:
            with pytest.raises(AuthenticationFailed) as error:
                await complete(adapter, request)
            assert error.value.code == (
                PROVIDER_LOGIN_REQUIRED if scope == "user" and refreshed_reply == "rejected" else None
            )
            if scope == "shared":
                assert "dashboard" in str(error.value)
                assert "upstream-private-body" not in str(error.value)
    refresh.assert_called_once()
    assert sent == [f"Bearer {old}", f"Bearer {fresh}"]
    assert codex_login_status(codex_home=home, credentials_manager=manager).signed_in == (refreshed_reply != "rejected")
    assert (home / "auth.json").exists() == (scope == "shared" or refreshed_reply != "rejected")


@pytest.mark.asyncio
async def test_retained_shared_adapter_switches_sources_but_never_sends_dashboard_login_to_proxy(
    tmp_path: Path,
) -> None:
    host, explicit = tmp_path / "host", tmp_path / "explicit"
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"CODEX_HOME": str(host)})
    shared = shared_codex_home(tmp_path)
    model = ModelConfig(provider="openai_codex", id="gpt-6.2-sol", extra_kwargs={"prompt_cache_key": "shared-cache"})
    config = Config(models={"default": model})
    _save_account(paths, "host", shared_home=host)
    _save_account(paths, "explicit", shared_home=explicit)
    (host / "installation_id").write_text("host-installation\n", encoding="utf-8")
    sent: list[tuple[str, str | None]] = []
    installation_ids: list[str | None] = []

    def upstream(request: httpx2.Request) -> httpx.Response:
        sent.append((request.url.host, request.headers.get("ChatGPT-Account-ID")))
        installation_ids.append(json.loads(request.content).get("client_metadata", {}).get("x-codex-installation-id"))
        response = encoded_response(_responses_reply(*_text_events("Answer"), _completed()))
        response.headers["X-Codex-Primary-Used-Percent"] = "20"
        return response

    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        runtime = _replay_runtime(paths, client)
        adapter = build_provider(model, runtime)
        first = await complete(adapter, _REQUEST)
        assert _OWNER_KEY not in (first.message.provider_data or {})
        _save_account(paths, "dashboard", shared_home=shared, managed=True)
        (shared / "installation_id").write_text("dashboard-installation\n", encoding="utf-8")
        dashboard = await complete(adapter, _REQUEST)
        assert _OWNER_KEY in (dashboard.message.provider_data or {})
        [account] = discover_accounts(config, paths)
        assert account.managed_credentials
        assert get_passive_windows("codex", account.scope_key) is not None

        for extra in (
            {"base_url": "https://proxy.example.net/codex"},
            {"client_params": {"base_url": "https://proxy.example.net/codex"}},
            {"codex_home": str(explicit)},
        ):
            await complete(build_provider(model.model_copy(update={"extra_kwargs": extra}), runtime), _REQUEST)
        unsafe = model.model_copy(
            update={
                "extra_kwargs": {
                    "base_url": "https://proxy.example.net/codex",
                    "codex_home": str(shared),
                },
            },
        )
        with pytest.raises(AuthenticationFailed, match="managed by the MindRoom dashboard"):
            await complete(build_provider(unsafe, runtime), _REQUEST)

        (shared / "auth.json").write_bytes(b"corrupt")
        with pytest.raises(AuthenticationFailed, match="administrator") as error:
            await complete(adapter, _REQUEST)
        assert error.value.code is None
        assert str(tmp_path) not in str(error.value)
        assert delete_codex_auth(shared)
        assert (shared / "auth.json.lock").exists()
        last = await complete(adapter, _REQUEST)
        assert _OWNER_KEY not in (last.message.provider_data or {})

    assert sent == [
        ("chatgpt.com", "host"),
        ("chatgpt.com", "dashboard"),
        ("proxy.example.net", "host"),
        ("proxy.example.net", "host"),
        ("chatgpt.com", "explicit"),
        ("chatgpt.com", "host"),
    ]
    assert installation_ids == [
        "host-installation",
        "dashboard-installation",
        "host-installation",
        "host-installation",
        None,  # The explicit override has no installation ID.
        "host-installation",
    ]


def test_unstatable_dashboard_auth_still_shadows_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = tmp_path / "host"
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"CODEX_HOME": str(host)})
    _save_account(paths, "host", shared_home=host)
    home = shared_codex_home(tmp_path)
    stat_path = Path.stat

    def denied(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path == home / "auth.json":
            raise PermissionError(errno.EACCES, "Permission denied")
        return stat_path(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", denied)
    resolved = resolve_shared_codex_home(paths)
    assert resolved.source == "dashboard"
    assert resolved.managed
    assert resolved.codex_home == str(home)
    status = codex_login_status(
        codex_home=resolved.codex_home,
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    assert status.has_credentials
    assert not status.signed_in


@pytest.mark.parametrize("invalid_home", [123, False])
def test_malformed_codex_home_is_not_dashboard_eligible(tmp_path: Path, invalid_home: object) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={})
    default = ModelConfig(provider="codex", id="gpt-6.2-sol")
    malformed = default.model_copy(update={"extra_kwargs": {"codex_home": invalid_home}})
    config = Config(models={"default": default, "malformed": malformed})
    _save_account(paths, "shared", shared_home=shared_codex_home(tmp_path), managed=True)
    assert resolve_shared_codex_home(paths, invalid_home).source == "explicit"
    [account] = discover_accounts(config, paths)
    assert account.managed_credentials
    assert account.model_keys == ("default",)
    assert not registry._cooldown_key(config, "malformed", runtime_paths=paths).endswith(":codex:shared")


@pytest.mark.asyncio
async def test_inaccessible_dashboard_home_does_not_abort_planning_or_borrow_host_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, shared = tmp_path / "host", shared_codex_home(tmp_path)
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"CODEX_HOME": str(host)})
    _save_account(paths, "host", shared_home=host)
    _save_account(paths, "dashboard", shared_home=shared, managed=True)
    auth_path, installation_path = shared / "auth.json", shared / "installation_id"
    installation_path.write_text("dashboard-installation\n", encoding="utf-8")
    original_stat, original_read = Path.stat, Path.read_bytes

    def denied_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path in {auth_path, installation_path}:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return original_stat(path, follow_symlinks=follow_symlinks)

    def denied_read(path: Path) -> bytes:
        if path == auth_path:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return original_read(path)

    monkeypatch.setattr(Path, "stat", denied_stat)
    monkeypatch.setattr(Path, "read_bytes", denied_read)
    upstream = Mock(side_effect=AssertionError("An inaccessible dashboard login must not fall back to the host"))
    model = ModelConfig(provider="codex", id="gpt-6.2-sol", extra_kwargs={"session_id": "shared-session"})
    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(model, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        assert adapter.context_key(_REQUEST)
        assert adapter.request_tokens(_REQUEST) > 0
        with pytest.raises(AuthenticationFailed, match="administrator must reconnect shared Codex") as raised:
            await complete(adapter, _REQUEST)

    assert raised.value.code is None
    assert str(tmp_path) not in str(raised.value)
    upstream.assert_not_called()


def test_dangling_dashboard_auth_shadows_host_until_disconnected(tmp_path: Path) -> None:
    host = tmp_path / "host"
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"CODEX_HOME": str(host)})
    _save_account(paths, "host", shared_home=host)
    home = shared_codex_home(paths.storage_root)
    home.mkdir(parents=True)
    auth_path = home / "auth.json"
    auth_path.symlink_to(home / "missing.json")

    assert resolve_shared_codex_home(paths).source == "dashboard"
    status = codex_login_status(codex_home=home, credentials_manager=get_runtime_credentials_manager(paths))
    assert status.has_credentials
    assert not status.signed_in
    assert delete_codex_auth(home)
    assert not auth_path.is_symlink()
    assert resolve_shared_codex_home(paths).source == "host"


@pytest.mark.asyncio
async def test_shared_credential_manager_failure_is_deferred_to_dispatch(tmp_path: Path) -> None:
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"MINDROOM_CREDENTIALS_ENCRYPTION_KEY": "invalid"})
    _save_account(paths, "dashboard", shared_home=shared_codex_home(paths.storage_root))
    upstream = Mock(side_effect=AssertionError("Unavailable dashboard credentials must not reach the upstream"))
    model = ModelConfig(provider="codex", id="gpt-6.2-sol")
    async with httpx2.AsyncClient(transport=httpx2_transport(upstream)) as client:
        adapter = build_provider(model, _replay_runtime(paths, client))
        assert isinstance(adapter, ResponsesAdapter)
        assert adapter.cache_route_key
        assert adapter.context_key(_REQUEST)
        assert adapter.request_tokens(_REQUEST) > 0
        with pytest.raises(AuthenticationFailed, match="administrator must reconnect shared Codex") as raised:
            await complete(adapter, _REQUEST)
    assert raised.value.code is None
    upstream.assert_not_called()
