"""Tests for the standalone local provisioning service script."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import tomllib
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Self
from urllib.parse import urlparse

import httpx
import pytest
from fastapi import HTTPException
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient

import scripts.local_mindroom_provisioning_service as provisioning
from mindroom.cli import connect as cli_connect
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths, runtime_matrix_homeserver
from mindroom.matrix import provisioning as matrix_provisioning
from mindroom.matrix.provisioning_env import provisioning_url_from_env
from tests.test_cli_connect import _CONNECTED, _START, _fake_transport

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _clear_inherited_desktop_grants_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE", raising=False)


class _FrozenClock:
    """Pin the provisioning service's wall clock until the test advances it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr(provisioning, "_now_utc", lambda: self.now)

    def advance(self, delta: timedelta) -> datetime:
        """Advance the clock and return the new time."""
        self.now += delta
        return self.now


def test_service_script_pins_its_whole_dependency_set() -> None:
    """A newly published release of a direct or transitive dependency must not change what the service imports."""
    source = Path(provisioning.__file__).read_text(encoding="utf-8")
    block = re.search(r"(?m)^# /// script$\s(?P<content>(^#(| .*)$\s)+)^# ///$", source)
    assert block is not None
    lines = block.group("content").splitlines(keepends=True)
    metadata = tomllib.loads("".join(line[2:] if line.startswith("# ") else line[1:] for line in lines))

    assert metadata["dependencies"]
    assert all(re.fullmatch(r"[a-z0-9-]+==[0-9.]+", dependency) for dependency in metadata["dependencies"])
    assert datetime.fromisoformat(metadata["tool"]["uv"]["exclude-newer"]).tzinfo is not None


def _service_config(
    state_path: Path,
    *,
    matrix_homeserver: str = "https://mindroom.chat",
    matrix_server_name: str = "mindroom.chat",
    google_oauth_client_id: str | None = None,
    google_oauth_client_secret: str | None = None,
    required_room: str | None = None,
    matrix_homeserver_api_url: str | None = None,
) -> provisioning.ServiceConfig:
    return provisioning.ServiceConfig(
        matrix_homeserver=matrix_homeserver,
        matrix_server_name=matrix_server_name,
        matrix_ssl_verify=True,
        matrix_registration_token="server-secret-token",  # noqa: S106
        state_path=state_path,
        pair_code_ttl_seconds=600,
        pair_poll_interval_seconds=3,
        cors_origins=["https://chat.mindroom.chat"],
        listen_host="127.0.0.1",
        listen_port=8776,
        google_oauth_client_id=google_oauth_client_id,
        google_oauth_client_secret=google_oauth_client_secret,
        required_room=required_room,
        matrix_homeserver_api_url=matrix_homeserver_api_url,
    )


@pytest.mark.parametrize(
    ("client_id", "client_secret"),
    [("google-client-id", None), (None, "google-client-secret")],
)
def test_service_config_rejects_partial_google_oauth_client(
    monkeypatch: pytest.MonkeyPatch,
    client_id: str | None,
    client_secret: str | None,
) -> None:
    """The provisioning service fails at startup when only half the Google client is configured."""
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    monkeypatch.delenv("MATRIX_REGISTRATION_TOKEN_FILE", raising=False)
    monkeypatch.delenv("MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET_FILE", raising=False)
    if client_id is None:
        monkeypatch.delenv("MINDROOM_GOOGLE_OAUTH_CLIENT_ID", raising=False)
    else:
        monkeypatch.setenv("MINDROOM_GOOGLE_OAUTH_CLIENT_ID", client_id)
    if client_secret is None:
        monkeypatch.delenv("MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET", raising=False)
    else:
        monkeypatch.setenv("MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET", client_secret)

    with pytest.raises(ValueError, match="must be configured together"):
        provisioning._load_service_config_from_env()


OPENID_TOKEN_HEADER = "X-Matrix-OpenID-Token"  # noqa: S105
ALICE_OPENID_HEADERS = {OPENID_TOKEN_HEADER: "openid-alice"}
BOB_OPENID_HEADERS = {OPENID_TOKEN_HEADER: "openid-bob"}


def _patch_openid_auth(monkeypatch: pytest.MonkeyPatch, *, server_name: str = "mindroom.chat") -> None:
    token_to_user = {
        "openid-alice": f"@alice:{server_name}",
        "openid-bob": f"@bob:{server_name}",
    }

    async def _fake_matrix_openid_userinfo(config: provisioning.ServiceConfig, openid_token: str) -> str:
        del config
        user_id = token_to_user.get(openid_token)
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid Matrix OpenID token")
        return user_id

    monkeypatch.setattr(provisioning, "_matrix_openid_userinfo", _fake_matrix_openid_userinfo)


def _managed_agent_username(entity_name: str, namespace: str) -> str:
    return f"{provisioning.MANAGED_AGENT_USERNAME_PREFIX}{entity_name}_{namespace}"


def _invalid_managed_agent_username(case: str, namespace: str) -> str:
    if case == "missing_entity_between_prefix_and_namespace":
        return _managed_agent_username("", namespace)
    if case == "wrong_namespace_suffix":
        return f"{_managed_agent_username('code', namespace)}x"
    if case == "wrong_prefix_for_namespace":
        return f"other_code_{namespace}"
    if case == "plain_username_without_namespace":
        return f"{provisioning.MANAGED_AGENT_USERNAME_PREFIX}foo"
    if case == "invalid_localpart_for_namespace":
        return _managed_agent_username("Foo", namespace)
    msg = f"Unknown invalid username case: {case}"
    raise ValueError(msg)


def _start_device_pairing(client: TestClient, client_name: str = "alice-macbook") -> dict[str, object]:
    response = client.post(
        "/v1/local-mindroom/pair/device/start",
        json={"client_name": client_name, "client_pubkey_or_fingerprint": "sha256:abc123"},
    )
    assert response.status_code == 200
    return response.json()


def _pair_local_client(client: TestClient, headers: dict[str, str] = ALICE_OPENID_HEADERS) -> dict[str, str]:
    started = _start_device_pairing(client)
    approved = client.post(
        "/v1/local-mindroom/pair/device/approve",
        json={"pair_code": started["pair_code"]},
        headers=headers,
    )
    assert approved.status_code == 200
    polled = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": started["device_secret"]})
    assert polled.json()["status"] == "connected"
    return polled.json()


def _check_agents(
    client: TestClient,
    usernames: list[str],
    headers: dict[str, str] = ALICE_OPENID_HEADERS,
) -> httpx.Response:
    return client.post("/v1/local-mindroom/check-agents", json={"usernames": usernames}, headers=headers)


def _stored_rows(state_path: Path, table: str) -> list[dict[str, str | None]]:
    """Read one table of the state database through a separate connection."""
    with closing(sqlite3.connect(state_path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(f"SELECT * FROM {table}")]  # noqa: S608


def _set_connection_namespace(state_path: Path, connection_id: str, namespace: str | None) -> None:
    """Edit the state database the way an operator would (service stopped)."""
    with closing(sqlite3.connect(state_path)) as db, db:
        db.execute("UPDATE connections SET namespace = ? WHERE id = ?", (namespace, connection_id))


def _install_fake_register(monkeypatch: pytest.MonkeyPatch, register_calls: list[str]) -> None:
    async def _fake_register(
        config: provisioning.ServiceConfig,
        payload: provisioning.RegisterAgentRequest,
    ) -> provisioning.RegisterAgentResponse:
        del config
        register_calls.append(payload.username)
        return provisioning.RegisterAgentResponse(
            status="created",
            user_id=f"@{payload.username}:mindroom.chat",
        )

    monkeypatch.setattr(provisioning, "_register_agent_with_matrix", _fake_register)


def _install_fake_homeserver(monkeypatch: pytest.MonkeyPatch, response: httpx.Response) -> list[dict[str, object]]:
    """Answer the service's Matrix registration with `response` and record each request body."""
    register_payloads: list[dict[str, object]] = []

    class _FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            del exc_type, exc, tb

        async def post(self, url: str, *, json: dict[str, object]) -> httpx.Response:
            assert url.endswith("/_matrix/client/v3/register")
            register_payloads.append(json)
            return response

    monkeypatch.setattr(provisioning.httpx, "AsyncClient", _FakeAsyncClient)
    return register_payloads


def _post_register_agent(
    client: TestClient,
    complete: dict[str, str],
    username: str,
    password: str | None = "agent-pass-123",  # noqa: S107
    *,
    homeserver: str = "https://mindroom.chat",
) -> httpx.Response:
    payload = {"homeserver": homeserver, "username": username, "display_name": "CodeAgent"}
    if password is not None:
        payload["password"] = password
    return client.post(
        "/v1/local-mindroom/register-agent",
        json=payload,
        headers={
            "X-Local-MindRoom-Client-Id": complete["client_id"],
            "X-Local-MindRoom-Client-Secret": complete["client_secret"],
        },
    )


def test_register_agent_flow_until_revoked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end happy path: pair -> register agent -> revoke -> registration refused."""
    _patch_openid_auth(monkeypatch)
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        payload = _pair_local_client(client)
        assert payload["owner_user_id"] == "@alice:mindroom.chat"
        assert len(payload["namespace"]) == 8
        assert payload["namespace"] == payload["connection"]["namespace"]
        agent_username = _managed_agent_username("code", payload["namespace"])

        register = _post_register_agent(client, payload, agent_username)
        assert register.status_code == 200
        assert register.json()["status"] == "created"
        assert register.json()["user_id"] == f"@{agent_username}:mindroom.chat"

        revoke = client.delete(f"/v1/local-mindroom/connections/{payload['client_id']}", headers=ALICE_OPENID_HEADERS)
        assert revoke.status_code == 200
        assert revoke.json()["revoked"] is True

        register_after_revoke = _post_register_agent(
            client,
            payload,
            _managed_agent_username("other", payload["namespace"]),
        )
        assert register_after_revoke.status_code == 403
        assert register_calls == [agent_username]


def test_paired_client_fetches_google_oauth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an authenticated paired runtime receives the installed-app client."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(
        _service_config(
            tmp_path / "state.sqlite3",
            google_oauth_client_id="google-client-id",
            google_oauth_client_secret="google-client-secret",  # noqa: S106
        ),
    )

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        missing_auth = client.get("/v1/local-mindroom/oauth/google-client")
        response = client.get(
            "/v1/local-mindroom/oauth/google-client",
            headers={
                "X-Local-MindRoom-Client-Id": complete["client_id"],
                "X-Local-MindRoom-Client-Secret": complete["client_secret"],
            },
        )

    assert missing_auth.status_code == 401
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json() == {
        "client_id": "google-client-id",
        "client_secret": "google-client-secret",
    }


def _post_heartbeat(client: TestClient, client_id: str, client_secret: str) -> httpx.Response:
    return client.post(
        "/v1/local-mindroom/heartbeat",
        headers={
            "X-Local-MindRoom-Client-Id": client_id,
            "X-Local-MindRoom-Client-Secret": client_secret,
        },
    )


def _listed_last_seen(client: TestClient) -> datetime:
    listed = client.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS)
    assert listed.status_code == 200
    [connection] = listed.json()["connections"]
    return datetime.fromisoformat(connection["last_seen_at"])


def test_heartbeat_requires_paired_client_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Heartbeats authenticate exactly like register-agent."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        missing = client.post("/v1/local-mindroom/heartbeat")
        wrong_secret = _post_heartbeat(client, complete["client_id"], "wrong-secret")
        unknown_client = _post_heartbeat(client, "unknown-client", complete["client_secret"])
        accepted = _post_heartbeat(client, complete["client_id"], complete["client_secret"])

    assert missing.status_code == 401
    assert wrong_secret.status_code == 401
    assert unknown_client.status_code == 401
    assert accepted.status_code == 200
    assert accepted.json() == {"status": "ok"}


def test_heartbeat_rejects_revoked_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A revoked install learns that its connection was revoked."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        client.delete(
            f"/v1/local-mindroom/connections/{complete['client_id']}",
            headers=ALICE_OPENID_HEADERS,
        )
        response = _post_heartbeat(client, complete["client_id"], complete["client_secret"])

    assert response.status_code == 403
    assert response.json()["detail"] == provisioning.CONNECTION_REVOKED_DETAIL


def test_heartbeat_updates_last_seen_with_throttled_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heartbeats refresh the listed last-seen time but write the connection at most every ten minutes."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))
    persisted: list[datetime] = []
    real_save = provisioning._save_connection

    def _counting_save(db: sqlite3.Connection, connection: provisioning.LocalConnection) -> None:
        persisted.append(connection.last_seen_at)
        real_save(db, connection)

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        monkeypatch.setattr(provisioning, "_save_connection", _counting_save)

        first = clock.advance(timedelta(minutes=11))
        assert _post_heartbeat(client, complete["client_id"], complete["client_secret"]).status_code == 200
        assert _listed_last_seen(client) == first

        clock.advance(timedelta(minutes=5))
        assert _post_heartbeat(client, complete["client_id"], complete["client_secret"]).status_code == 200
        assert _listed_last_seen(client) == first

        later = clock.advance(timedelta(minutes=5))
        assert _post_heartbeat(client, complete["client_id"], complete["client_secret"]).status_code == 200
        assert _listed_last_seen(client) == later

    assert persisted == [first, later]
    [stored] = _stored_rows(state_path, "connections")
    assert stored["last_seen_at"] == provisioning._as_utc_iso(later)


def test_register_agent_and_google_client_rewrite_state_at_most_every_ten_minutes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Client-authenticated calls refresh last_seen_at like heartbeats instead of writing the connection each time."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    _install_fake_register(monkeypatch, [])
    app = provisioning.create_app(
        _service_config(
            tmp_path / "state.sqlite3",
            google_oauth_client_id="google-client-id",
            google_oauth_client_secret="google-client-secret",  # noqa: S106
        ),
    )
    persisted: list[datetime] = []
    real_save = provisioning._save_connection

    def _counting_save(db: sqlite3.Connection, connection: provisioning.LocalConnection) -> None:
        persisted.append(connection.last_seen_at)
        real_save(db, connection)

    def _call_both() -> None:
        username = _managed_agent_username("code", complete["namespace"])
        assert _post_register_agent(client, complete, username).status_code == 200
        google = client.get(
            "/v1/local-mindroom/oauth/google-client",
            headers={
                "X-Local-MindRoom-Client-Id": complete["client_id"],
                "X-Local-MindRoom-Client-Secret": complete["client_secret"],
            },
        )
        assert google.status_code == 200

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        monkeypatch.setattr(provisioning, "_save_connection", _counting_save)
        for _ in range(5):
            _call_both()
        assert persisted == []

        later = clock.advance(timedelta(minutes=11))
        _call_both()
        assert _listed_last_seen(client) == later

    assert persisted == [later]


def test_heartbeat_is_rate_limited_per_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A misbehaving install cannot hammer the heartbeat endpoint."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        statuses = [
            _post_heartbeat(client, complete["client_id"], complete["client_secret"]).status_code for _ in range(11)
        ]

    assert statuses == [200] * 10 + [429]


def test_google_oauth_client_endpoint_requires_server_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A paired client receives an explicit error when the server has no Google app."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        response = client.get(
            "/v1/local-mindroom/oauth/google-client",
            headers={
                "X-Local-MindRoom-Client-Id": complete["client_id"],
                "X-Local-MindRoom-Client-Secret": complete["client_secret"],
            },
        )

    assert response.status_code == 503
    assert response.json()["detail"] == "Google OAuth client is not configured"


@pytest.mark.parametrize(
    ("invalid_username_case", "expected_status"),
    [
        ("missing_entity_between_prefix_and_namespace", 403),
        ("wrong_namespace_suffix", 403),
        ("wrong_prefix_for_namespace", 403),
        ("plain_username_without_namespace", 403),
        ("invalid_localpart_for_namespace", 400),
    ],
)
def test_register_agent_rejects_username_outside_connection_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_username_case: str,
    expected_status: int,
) -> None:
    """A local client must not register Matrix users outside its assigned namespace."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        namespace = complete["namespace"]

        register = client.post(
            "/v1/local-mindroom/register-agent",
            json={
                "homeserver": "https://mindroom.chat",
                "username": _invalid_managed_agent_username(invalid_username_case, namespace),
                "password": "agent-pass-123",
                "display_name": "CodeAgent",
            },
            headers={
                "X-Local-MindRoom-Client-Id": complete["client_id"],
                "X-Local-MindRoom-Client-Secret": complete["client_secret"],
            },
        )

        assert register.status_code == expected_status
        if expected_status == 403:
            assert register.json()["detail"] == "Requested username is outside this local connection namespace"
        else:
            assert "not a valid Matrix localpart" in register.json()["detail"]
        assert register_calls == []


def test_register_agent_allows_plain_username_for_namespace_exempt_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection with operator-set namespace "" may register plain mindroom_<entity> usernames."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        complete = _pair_local_client(client)

    _set_connection_namespace(state_path, complete["client_id"], "")

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        register = _post_register_agent(client, complete, "mindroom_foo")

        assert register.status_code == 200
        assert register.json()["status"] == "created"
        assert register.json()["user_id"] == "@mindroom_foo:mindroom.chat"
        assert register_calls == ["mindroom_foo"]


@pytest.mark.parametrize(
    ("username", "expected_status"),
    [
        ("other_foo", 403),  # missing managed prefix
        ("mindroom_", 403),  # bare prefix without entity
        ("mindroom_Foo", 400),  # invalid Matrix localpart (uppercase)
    ],
)
def test_register_agent_namespace_exempt_connection_still_requires_managed_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    username: str,
    expected_status: int,
) -> None:
    """Namespace-exempt connections still only get mindroom_-prefixed valid localparts."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        complete = _pair_local_client(client)

    _set_connection_namespace(state_path, complete["client_id"], "")

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        register = _post_register_agent(client, complete, username)

        assert register.status_code == expected_status
        assert register_calls == []


@pytest.mark.parametrize("corrupt_namespace", [None, " "], ids=["null", "whitespace"])
def test_state_load_fails_closed_for_missing_or_blank_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt_namespace: str | None,
) -> None:
    """Only a literal "" exempts; null or whitespace namespaces must fail closed to a derived one."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        complete = _pair_local_client(client)

    _set_connection_namespace(state_path, complete["client_id"], corrupt_namespace)

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        register = _post_register_agent(client, complete, "mindroom_foo")
        assert register.status_code == 403
        assert register_calls == []

        listed = client.get(
            "/v1/local-mindroom/connections",
            headers=ALICE_OPENID_HEADERS,
        )
        derived = listed.json()["connections"][0]["namespace"]
        assert isinstance(derived, str)
        assert derived.strip() != ""


def test_state_round_trip_preserves_empty_namespace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An operator-set empty namespace must survive load and re-persist cycles."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        complete = _pair_local_client(client)

    _set_connection_namespace(state_path, complete["client_id"], "")

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        listed = client.get(
            "/v1/local-mindroom/connections",
            headers=ALICE_OPENID_HEADERS,
        )
        assert listed.status_code == 200
        assert listed.json()["connections"][0]["namespace"] == ""

        # Registering after the last-seen resolution updates last_seen_at and writes the connection again.
        clock.advance(provisioning.LAST_SEEN_RESOLUTION)
        assert _post_register_agent(client, complete, "mindroom_foo").status_code == 200

    assert [item["namespace"] for item in _stored_rows(state_path, "connections")] == [""]

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        assert _post_register_agent(client, complete, "mindroom_bar").status_code == 200


@pytest.mark.parametrize(
    ("homeserver", "expected_status"),
    [
        (None, 200),
        ("", 200),
        ("https://mindroom.chat", 200),
        (" https://mindroom.chat/ ", 200),
        ("https://mindroom.chat:443", 400),
        ("https://MINDROOM.CHAT", 400),
        ("https://matrix.mindroom.chat/", 400),
        ("mindroom.chat", 400),
        ("http://localhost:8008", 400),
    ],
)
def test_implicit_hosted_provisioning_matches_registration_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    homeserver: str | None,
    expected_status: int,
) -> None:
    """Every implicitly hosted runtime uses a URL and Matrix domain the service accepts for registration."""
    env = {} if homeserver is None else {"MATRIX_HOMESERVER": homeserver}
    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env=env)
    if expected_status == 200:
        assert provisioning_url_from_env(runtime_paths) == "https://mindroom.chat"
        assert Config().get_domain(runtime_paths) == "mindroom.chat"
    else:
        assert provisioning_url_from_env(runtime_paths) is None
    _patch_openid_auth(monkeypatch)
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)

    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        complete = _pair_local_client(client)
        username = _managed_agent_username("code", complete["namespace"])
        response = _post_register_agent(
            client,
            complete,
            username,
            homeserver=runtime_matrix_homeserver(runtime_paths),
        )

    assert response.status_code == expected_status, response.text
    assert register_calls == ([username] if expected_status == 200 else [])


def test_register_agent_validates_homeserver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Register-agent should reject homeserver mismatches."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    async def _fake_register(
        config: provisioning.ServiceConfig,
        payload: provisioning.RegisterAgentRequest,
    ) -> provisioning.RegisterAgentResponse:
        del config, payload
        return provisioning.RegisterAgentResponse(status="created", user_id="@mindroom_code:mindroom.chat")

    monkeypatch.setattr(provisioning, "_register_agent_with_matrix", _fake_register)

    with TestClient(app) as client:
        complete = _pair_local_client(client)

        register = client.post(
            "/v1/local-mindroom/register-agent",
            json={
                "homeserver": "https://other.example",
                "username": "mindroom_code",
                "password": "agent-pass-123",
                "display_name": "CodeAgent",
            },
            headers={
                "X-Local-MindRoom-Client-Id": complete["client_id"],
                "X-Local-MindRoom-Client-Secret": complete["client_secret"],
            },
        )
        assert register.status_code == 400


def test_state_persists_between_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Connections should survive process restarts via the state database."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        _pair_local_client(client)

    with TestClient(provisioning.create_app(_service_config(state_path))) as restarted_client:
        listed = restarted_client.get(
            "/v1/local-mindroom/connections",
            headers=ALICE_OPENID_HEADERS,
        )
        assert listed.status_code == 200
        assert listed.headers["Cache-Control"] == "private, no-store"
        assert len(listed.json()["connections"]) == 1
        assert isinstance(listed.json()["connections"][0]["namespace"], str)


def test_check_agents_only_reports_active_owned_namespaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Report unique, normalized localparts in request order and drop revoked namespaces."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        alice = _pair_local_client(client)
        other_alice_install = _pair_local_client(client)
        bob = _pair_local_client(client, BOB_OPENID_HEADERS)
        general = _managed_agent_username("general", alice["namespace"])
        router = _managed_agent_username("router", alice["namespace"])
        other_general = _managed_agent_username("general", other_alice_install["namespace"])
        requested = [
            _managed_agent_username("general", bob["namespace"]),
            router.upper(),
            "mindroom_general",
            general,
            router,
            other_general,
            "mindroom_router",
            "mindroom_",
            _managed_agent_username("bad name", alice["namespace"]),
            _managed_agent_username("", alice["namespace"]),
            f"other_general_{alice['namespace']}",
        ]
        checked = _check_agents(client, requested)
        assert checked.status_code == 200
        assert checked.headers["Cache-Control"] == "private, no-store"
        assert checked.json() == {"owned_usernames": [router, general, other_general]}

        revoked = client.delete(f"/v1/local-mindroom/connections/{alice['client_id']}", headers=ALICE_OPENID_HEADERS)
        assert revoked.status_code == 200
        assert _check_agents(client, requested).json() == {"owned_usernames": [other_general]}


def test_check_agents_exempt_user_respects_retained_claims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator may claim plain names, not another user's namespace after revocation or eviction."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    monkeypatch.setattr(provisioning, "time", SimpleNamespace(monotonic=lambda: clock.now.timestamp()))
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))

    with TestClient(app) as client:
        exempt = _pair_local_client(client)
        namespaced = _pair_local_client(client)
        bob = _pair_local_client(client, BOB_OPENID_HEADERS)
    _set_connection_namespace(state_path, exempt["client_id"], "")

    bob_username = _managed_agent_username("general", bob["namespace"])
    alice_usernames = [
        "mindroom_general",
        "mindroom_mindroom_dev",
        _managed_agent_username("general", namespaced["namespace"]),
    ]
    # Even an unclaimed suffix such as "research" is ambiguous if it looks like a namespace.
    requested = [*alice_usernames, bob_username, "mindroom_router", "mindroom_web_research"]
    alice_owned = {"owned_usernames": alice_usernames}
    bob_claim = {"namespace": bob["namespace"], "user_id": "@bob:mindroom.chat"}

    with TestClient(app) as client:
        assert _check_agents(client, requested).json() == alice_owned
        assert _check_agents(client, requested, BOB_OPENID_HEADERS).json() == {"owned_usernames": [bob_username]}
        revoked = client.delete(f"/v1/local-mindroom/connections/{bob['client_id']}", headers=BOB_OPENID_HEADERS)
        assert revoked.status_code == 200
        assert bob_claim in _stored_rows(state_path, "claimed_namespaces")
        assert _check_agents(client, requested).json() == alice_owned
        assert _check_agents(client, requested, BOB_OPENID_HEADERS).json() == {"owned_usernames": []}

        # Pair 20 more installs for Bob, exceeding the default retention cap and evicting his revoked install.
        for _ in range(20):
            clock.advance(timedelta(seconds=61))
            _pair_local_client(client, BOB_OPENID_HEADERS)
        connections = client.get("/v1/local-mindroom/connections", headers=BOB_OPENID_HEADERS).json()["connections"]
        assert len(connections) == 20
        assert bob["client_id"] not in {connection["id"] for connection in connections}
        assert bob_claim in _stored_rows(state_path, "claimed_namespaces")
        assert _check_agents(client, requested, BOB_OPENID_HEADERS).json() == {"owned_usernames": []}

    with TestClient(app) as restarted:
        assert _check_agents(restarted, requested).json() == alice_owned

        # Force the next allocation to try Bob's evicted namespace before drawing a fresh one.
        collision = iter(bob["namespace"])
        choice = provisioning.secrets.choice

        def _try_collision(alphabet: str) -> str:
            if alphabet == provisioning.NAMESPACE_ALPHABET:
                return next(collision, None) or choice(alphabet)
            return choice(alphabet)

        monkeypatch.setattr(provisioning.secrets, "choice", _try_collision)
        assert _pair_local_client(restarted)["namespace"] != bob["namespace"]
        assert _check_agents(restarted, requested).json() == alice_owned

        revoked = restarted.delete(
            f"/v1/local-mindroom/connections/{exempt['client_id']}",
            headers=ALICE_OPENID_HEADERS,
        )
        assert revoked.status_code == 200
        assert _check_agents(restarted, requested).json() == {"owned_usernames": alice_usernames[-1:]}


def test_check_agents_exempt_blocks_pre_upgrade_evictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrecorded namespaces in either historical format must not count as plain names."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))
    own_namespace = "abgh2345"
    with TestClient(app) as client:
        exempt = _pair_local_client(client)
        active = _pair_local_client(client)
    _set_connection_namespace(state_path, exempt["client_id"], "")
    _set_connection_namespace(state_path, active["client_id"], own_namespace)
    with closing(sqlite3.connect(state_path)) as db, db:
        db.execute("DROP TABLE claimed_namespaces")  # No ledger before the upgrade.

    expected = [
        "mindroom_general",
        "mindroom_mindroom_dev",
        "mindroom_home_assistant",
        _managed_agent_username("general", own_namespace),
    ]
    requested = [*expected, "mindroom_general_gjkz2345", "mindroom_general_01deadbf"]

    with TestClient(app) as client:
        # The two historical namespaces have no connection rows or claims to load.
        assert _stored_rows(state_path, "claimed_namespaces") == [
            {"namespace": own_namespace, "user_id": "@alice:mindroom.chat"},
        ]
        checked = _check_agents(client, requested)
        assert checked.status_code == 200
        assert checked.json() == {"owned_usernames": expected}


def test_check_agents_blocks_multiple_exempt_users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiple exempt installs for one user are fine; multiple exempt users are ambiguous."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))
    with TestClient(app) as client:
        alice_exempt = [_pair_local_client(client) for _ in range(2)]
        alice_namespaced = _pair_local_client(client)
        bob_exempt = _pair_local_client(client, BOB_OPENID_HEADERS)
        bob_namespaced = _pair_local_client(client, BOB_OPENID_HEADERS)
    for connection in alice_exempt:
        _set_connection_namespace(state_path, connection["client_id"], "")

    plain = "mindroom_general"
    alice_agent = _managed_agent_username("general", alice_namespaced["namespace"])
    bob_agent = _managed_agent_username("general", bob_namespaced["namespace"])
    requested = [plain, alice_agent, bob_agent]
    with TestClient(app) as client:
        assert _check_agents(client, requested).json() == {"owned_usernames": [plain, alice_agent]}

    _set_connection_namespace(state_path, bob_exempt["client_id"], "")
    with TestClient(app) as client:
        assert _check_agents(client, requested).json() == {"owned_usernames": [alice_agent]}
        assert _check_agents(client, requested, BOB_OPENID_HEADERS).json() == {"owned_usernames": [bob_agent]}


@pytest.mark.parametrize("evict_at_startup", [False, True], ids=["revoked", "evicted"])
def test_check_agents_remembers_former_exempt_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evict_at_startup: bool,
) -> None:
    """A revoked exempt install must count even if startup trims it before serving requests."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))
    with TestClient(app) as client:
        alice = _pair_local_client(client)
        _pair_local_client(client)
        bob = _pair_local_client(client, BOB_OPENID_HEADERS)
    _set_connection_namespace(state_path, alice["client_id"], "")
    requested = ["mindroom_general"]
    with TestClient(app) as client:
        assert _check_agents(client, requested).json() == {"owned_usernames": requested}
        revoked = client.delete(f"/v1/local-mindroom/connections/{alice['client_id']}", headers=ALICE_OPENID_HEADERS)
        assert revoked.status_code == 200

    with closing(sqlite3.connect(state_path)) as db, db:
        db.execute("DROP TABLE IF EXISTS exempt_owners")  # Simulate upgrade with Alice's revoked row still present.
    if evict_at_startup:
        monkeypatch.setattr(provisioning, "MAX_CONNECTIONS_PER_USER", 1)
    with TestClient(app):
        present_ids = {row["id"] for row in _stored_rows(state_path, "connections")}
        assert (alice["client_id"] not in present_ids) == evict_at_startup

    _set_connection_namespace(state_path, bob["client_id"], "")
    with TestClient(app) as client:
        assert _check_agents(client, requested, BOB_OPENID_HEADERS).json() == {"owned_usernames": []}
        assert {row["user_id"] for row in _stored_rows(state_path, "exempt_owners")} == {
            "@alice:mindroom.chat",
            "@bob:mindroom.chat",
        }


def test_check_agents_limits_batch_size_and_requests_per_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bound batch size and username length, and give verified users separate rate budgets."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        assert _check_agents(client, ["mindroom_general"] * 65).status_code == 422
        assert _check_agents(client, ["x" * 256]).status_code == 422
        assert _check_agents(client, ["x" * 255] * 64).status_code == 200
        for _ in range(59):
            assert _check_agents(client, []).status_code == 200
        assert _check_agents(client, []).status_code == 429
        assert _check_agents(client, [], BOB_OPENID_HEADERS).status_code == 200


@pytest.mark.asyncio
async def test_register_agent_user_in_use_respects_matrix_server_name_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User-in-use should return user_id on configured MATRIX_SERVER_NAME domain."""
    config = provisioning.ServiceConfig(
        matrix_homeserver="https://internal-matrix:8448",
        matrix_server_name="mindroom.chat",
        matrix_ssl_verify=True,
        matrix_registration_token="server-secret-token",  # noqa: S106
        state_path=tmp_path / "state.sqlite3",
        pair_code_ttl_seconds=600,
        pair_poll_interval_seconds=3,
        cors_origins=["https://chat.mindroom.chat"],
        listen_host="127.0.0.1",
        listen_port=8776,
    )

    _install_fake_homeserver(
        monkeypatch,
        httpx.Response(400, json={"errcode": "M_USER_IN_USE", "error": "User ID already taken"}),
    )
    payload = provisioning.RegisterAgentRequest(
        homeserver="https://internal-matrix:8448",
        username="mindroom_code",
        password="agent-pass",  # noqa: S106
        display_name="CodeAgent",
    )

    result = await provisioning._register_agent_with_matrix(config, payload)
    assert result.status == "user_in_use"
    assert result.user_id == "@mindroom_code:mindroom.chat"


def test_register_agent_without_password_returns_the_generated_password(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that sends no password gets back the one-time password the homeserver registered."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        complete = _pair_local_client(client)
        username = _managed_agent_username("code", complete["namespace"])
        registered = _install_fake_homeserver(
            monkeypatch,
            httpx.Response(200, json={"user_id": f"@{username}:mindroom.chat"}),
        )
        response = _post_register_agent(client, complete, username, password=None)

    assert response.status_code == 200
    generated_password = registered[0]["password"]
    assert isinstance(generated_password, str)
    assert len(generated_password) >= 32
    assert response.json() == {
        "status": "created",
        "user_id": f"@{username}:mindroom.chat",
        "password": generated_password,
    }


def test_register_agent_with_client_password_registers_it_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older clients still register their own password and get no password back."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        complete = _pair_local_client(client)
        username = _managed_agent_username("code", complete["namespace"])
        registered = _install_fake_homeserver(
            monkeypatch,
            httpx.Response(200, json={"user_id": f"@{username}:mindroom.chat"}),
        )
        response = _post_register_agent(client, complete, username, password="agent-pass-123")  # noqa: S106

    assert registered[0]["password"] == "agent-pass-123"  # noqa: S105
    assert response.json() == {"status": "created", "user_id": f"@{username}:mindroom.chat"}


def test_register_agent_user_in_use_returns_no_password(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing account keeps its password, so the service returns none."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        complete = _pair_local_client(client)
        username = _managed_agent_username("code", complete["namespace"])
        _install_fake_homeserver(monkeypatch, httpx.Response(400, json={"errcode": "M_USER_IN_USE", "error": "taken"}))
        response = _post_register_agent(client, complete, username, password=None)

    assert response.json() == {"status": "user_in_use", "user_id": f"@{username}:mindroom.chat"}


def test_client_error_detail_constants_match_service() -> None:
    """The runtime client classifies register-agent and heartbeat 403s by these exact strings."""
    assert matrix_provisioning._CONNECTION_REVOKED_DETAIL == provisioning.CONNECTION_REVOKED_DETAIL
    assert matrix_provisioning._NAMESPACE_MISMATCH_DETAIL == provisioning.NAMESPACE_MISMATCH_DETAIL


def test_cli_pair_poll_detail_constant_matches_service() -> None:
    """`mindroom connect` and `run` recognize a lost approval by this exact 410 detail."""
    assert cli_connect._PAIR_SESSION_ALREADY_CLAIMED_DETAIL == provisioning.PAIR_SESSION_ALREADY_CLAIMED_DETAIL


def test_cli_expiry_grace_covers_the_service_approved_claim_grace() -> None:
    """`mindroom connect` keeps waiting through an outage as long as the service may still hand out a late approval."""
    assert cli_connect._EXPIRY_GRACE_SECONDS >= provisioning.APPROVED_CLAIM_GRACE_SECONDS


def test_cli_device_pairing_messages_match_service_models(tmp_path: Path) -> None:
    """The CLI's device-pairing requests and its response fixtures satisfy the service schemas."""
    calls: list[tuple[str, dict[str, object]]] = []
    post = _fake_transport([httpx.Response(200, json=_START), httpx.Response(200, json=_CONNECTED)], calls)

    cli_connect._run_device_pairing(
        provisioning_url="https://provisioning.example",
        client_name="devbox",
        client_fingerprint=cli_connect._local_client_fingerprint(config_path=tmp_path / "config.yaml"),
        announce=lambda _session: None,
        post_request=post,
        sleep=lambda _seconds: None,
    )

    (start_url, start_payload), (poll_url, poll_payload) = calls
    service_paths = {
        route.path
        for route in iter_route_contexts(provisioning.create_app(_service_config(tmp_path / "state.sqlite3")).routes)
    }
    assert urlparse(start_url).path in service_paths
    assert urlparse(poll_url).path in service_paths
    provisioning.DevicePairStartRequest.model_validate(start_payload)
    provisioning.DevicePairPollRequest.model_validate(poll_payload)
    provisioning.DevicePairStartResponse.model_validate(_START)
    provisioning.DevicePairPollResponse.model_validate(_CONNECTED)


@pytest.mark.asyncio
async def test_cli_register_agent_messages_match_service_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI's register-agent request sends no password and reads the service's one-time password."""
    service_response = {"status": "created", "user_id": "@mindroom_code:mindroom.chat", "password": "one-time-pass"}
    requests: list[httpx.Request] = []

    def _handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=service_response)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(_handle), **kwargs),
    )

    result = await matrix_provisioning.register_user_via_provisioning_service(
        provisioning_url="https://provisioning.example",
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        homeserver="https://mindroom.chat",
        username="mindroom_code",
        display_name="CodeAgent",
    )

    (request,) = requests
    service_paths = {
        route.path
        for route in iter_route_contexts(provisioning.create_app(_service_config(tmp_path / "state.sqlite3")).routes)
    }
    assert request.url.path in service_paths
    payload = json.loads(request.content)
    assert "password" not in payload
    provisioning.RegisterAgentRequest.model_validate(payload)
    assert provisioning.RegisterAgentResponse.model_validate(service_response).model_dump() == service_response
    assert result.password == service_response["password"]


def test_device_start_retries_colliding_pair_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A generated pair code already held by a live session is replaced before it is handed out."""
    codes = iter(["AAAA-BBBB", "AAAA-BBBB", "CCCC-DDDD"])
    monkeypatch.setattr(provisioning, "_generate_pair_code", lambda: next(codes))
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        first = _start_device_pairing(client)
        second = _start_device_pairing(client)

    assert first["pair_code"] == "AAAA-BBBB"
    assert second["pair_code"] == "CCCC-DDDD"


def test_device_pairing_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A local client starts, a browser user approves, and the first poll returns credentials once."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        pair_code = started["pair_code"]
        assert started["approve_url"] == f"https://chat.mindroom.chat/connect?code={pair_code}"
        assert started["poll_interval_seconds"] == 3

        pending = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": started["device_secret"]})
        assert pending.json()["status"] == "pending"

        inspected = client.post(
            "/v1/local-mindroom/pair/device/inspect",
            json={"pair_code": pair_code},
            headers=ALICE_OPENID_HEADERS,
        )
        assert inspected.status_code == 200
        assert inspected.json()["client_name"] == "alice-macbook"
        assert inspected.json()["client_ip"] == "testclient"
        assert inspected.json()["status"] == "pending"

        approved = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": pair_code},
            headers=ALICE_OPENID_HEADERS,
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "approved"

        connected = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": started["device_secret"]})
        body = connected.json()
        assert body["status"] == "connected"
        assert body["owner_user_id"] == "@alice:mindroom.chat"
        assert body["client_id"] == body["connection"]["id"]
        assert body["connection"]["client_name"] == "alice-macbook"

        claimed_again = client.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": started["device_secret"]},
        )
        assert claimed_again.status_code == 410
        assert claimed_again.json()["detail"] == "Pair session already claimed"

        listed = client.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS)
        assert [item["id"] for item in listed.json()["connections"]] == [body["client_id"]]


def test_device_pairing_credentials_register_agents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Credentials from device pairing authenticate register-agent like browser-issued ones."""
    _patch_openid_auth(monkeypatch)
    register_calls: list[str] = []
    _install_fake_register(monkeypatch, register_calls)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        body = client.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": started["device_secret"]},
        ).json()
        response = _post_register_agent(client, body, _managed_agent_username("code", body["namespace"]))

    assert response.status_code == 200
    assert register_calls == [_managed_agent_username("code", body["namespace"])]


def test_device_approve_requires_matrix_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a signed-in Matrix user may inspect or approve a device code."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        for path in ("inspect", "approve"):
            response = client.post(f"/v1/local-mindroom/pair/device/{path}", json={"pair_code": started["pair_code"]})
            assert response.status_code == 401


def test_device_code_approved_by_one_user_cannot_be_taken_by_another(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second user cannot re-approve a code another user already approved."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        code = {"pair_code": started["pair_code"]}
        assert (
            client.post(
                "/v1/local-mindroom/pair/device/approve",
                json=code,
                headers=ALICE_OPENID_HEADERS,
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/local-mindroom/pair/device/approve",
                json=code,
                headers=ALICE_OPENID_HEADERS,
            ).status_code
            == 200
        )
        taken = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json=code,
            headers=BOB_OPENID_HEADERS,
        )
        assert taken.status_code == 409
        assert taken.json()["detail"] == "Pair code already approved"


def test_device_code_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expired device codes can neither be approved nor polled into credentials."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        clock.advance(timedelta(seconds=601))

        approve = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert approve.status_code == 410
        poll = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": started["device_secret"]})
        assert poll.json()["status"] == "expired"


def test_device_poll_rejects_unknown_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Polling with a secret the service never issued fails without revealing sessions."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        response = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": "not-issued"})
        assert response.status_code == 404


def test_device_start_is_rate_limited_per_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unauthenticated device starts are limited per client address."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        for _ in range(10):
            _start_device_pairing(client)
        response = client.post(
            "/v1/local-mindroom/pair/device/start",
            json={"client_name": "x", "client_pubkey_or_fingerprint": "sha256:x"},
        )
        assert response.status_code == 429


def _count_homeserver_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    lookups: list[str] = []

    async def _fake_openid_userinfo(config: provisioning.ServiceConfig, openid_token: str) -> str:
        del config
        lookups.append(openid_token)
        raise HTTPException(status_code=401, detail="Invalid Matrix OpenID token")

    monkeypatch.setattr(provisioning, "_matrix_openid_userinfo", _fake_openid_userinfo)
    return lookups


def _garbage_browser_request(client: TestClient, endpoint: str) -> httpx.Response:
    headers = {OPENID_TOKEN_HEADER: "garbage"}
    if endpoint == "connections-list":
        return client.get("/v1/local-mindroom/connections", headers=headers)
    if endpoint == "connections-revoke":
        return client.delete("/v1/local-mindroom/connections/some-connection", headers=headers)
    return client.post(f"/v1/local-mindroom/pair/device/{endpoint}", json={"pair_code": "AAAA-BBBB"}, headers=headers)


@pytest.mark.parametrize("endpoint", ["inspect", "approve", "connections-list", "connections-revoke"])
def test_homeserver_token_lookups_are_rate_limited_per_client_before_the_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
) -> None:
    """Unauthenticated callers cannot make the service call the homeserver more than the per-address limit."""
    lookups = _count_homeserver_lookups(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    limit = provisioning.HOMESERVER_TOKEN_LOOKUP_LIMIT_PER_MINUTE

    with TestClient(app) as client:
        statuses = [_garbage_browser_request(client, endpoint).status_code for _ in range(limit + 1)]
    with TestClient(app, client=("203.0.113.9", 50000)) as other_client:
        other_status = _garbage_browser_request(other_client, endpoint).status_code

    assert statuses == [401] * limit + [429]
    assert other_status == 401
    assert len(lookups) == limit + 1


def test_homeserver_token_lookup_limit_is_shared_across_browser_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One address shares a single lookup budget across every browser-authenticated endpoint."""
    lookups = _count_homeserver_lookups(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    limit = provisioning.HOMESERVER_TOKEN_LOOKUP_LIMIT_PER_MINUTE
    endpoints = ("inspect", "approve", "connections-list")

    with TestClient(app) as client:
        for index in range(limit):
            assert _garbage_browser_request(client, endpoints[index % len(endpoints)]).status_code == 401
        assert _garbage_browser_request(client, "connections-revoke").status_code == 429

    assert len(lookups) == limit


def test_verified_users_behind_one_address_reach_their_own_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The per-address lookup limit leaves room for several users behind one NAT to reach their per-user limits."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        statuses = {
            user: [client.get("/v1/local-mindroom/connections", headers=headers).status_code for _ in range(61)]
            for user, headers in (("alice", ALICE_OPENID_HEADERS), ("bob", BOB_OPENID_HEADERS))
        }
        inspect_statuses = [
            client.post(
                "/v1/local-mindroom/pair/device/inspect",
                json={"pair_code": "AAAA-BBBB"},
                headers=ALICE_OPENID_HEADERS,
            ).status_code
            for _ in range(21)
        ]

    assert statuses == {"alice": [200] * 60 + [429], "bob": [200] * 60 + [429]}
    assert inspect_statuses == [404] * 20 + [429]


def test_device_poll_is_rate_limited_per_device_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One polling client cannot use up the budget of other clients behind the same address."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    per_secret = provisioning.DEVICE_POLL_LIMIT_PER_SECRET_PER_MINUTE
    per_address = provisioning.DEVICE_POLL_LIMIT_PER_ADDRESS_PER_MINUTE

    def _poll(device_secret: object) -> httpx.Response:
        return client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": device_secret})

    with TestClient(app) as client:
        greedy = _start_device_pairing(client, "greedy")
        polite = _start_device_pairing(client, "polite")
        greedy_statuses = [_poll(greedy["device_secret"]).status_code for _ in range(per_address)]
        polite_poll = _poll(polite["device_secret"])
        # Polls rejected by the device limit leave the shared address budget untouched.
        remaining = per_address - per_secret - 1
        other_statuses = [_poll(f"secret-{index}").status_code for index in range(remaining + 1)]

    assert greedy_statuses == [200] * per_secret + [429] * (per_address - per_secret)
    assert polite_poll.status_code == 200
    assert polite_poll.json()["status"] == "pending"
    assert other_statuses == [404] * remaining + [429]


def test_device_poll_allows_many_clients_behind_one_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-address poll limit leaves room for many CLIs polling every few seconds behind one NAT."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        statuses = [
            client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": f"secret-{index}"}).status_code
            for index in range(301)
        ]

    assert statuses == [404] * 300 + [429]


def test_unknown_device_secrets_do_not_grow_rate_limit_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A flood of random device secrets from one address only ever touches that address's bucket."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    per_address = provisioning.DEVICE_POLL_LIMIT_PER_ADDRESS_PER_MINUTE

    with TestClient(app) as client:
        statuses = [
            client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": f"random-{index}"}).status_code
            for index in range(2000)
        ]
        buckets = set(app.state.runtime_state.rate_limit_buckets)

    assert statuses == [404] * per_address + [429] * (2000 - per_address)
    assert buckets == {"pair:device:poll:testclient"}


def test_approved_device_session_survives_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An approval persisted before a restart can still be claimed after it."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        started = _start_device_pairing(client)
        client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )

    assert started["device_secret"] not in json.dumps(_stored_rows(state_path, "pair_sessions"))

    with TestClient(provisioning.create_app(_service_config(state_path))) as restarted:
        inspected = restarted.post(
            "/v1/local-mindroom/pair/device/inspect",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        ).json()
        assert inspected["client_ip"] == "testclient"
        body = restarted.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": started["device_secret"]},
        ).json()
        assert body["status"] == "connected"
        assert body["owner_user_id"] == "@alice:mindroom.chat"


def test_service_config_reads_approve_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Operators can point approval links at their own chat client."""
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    monkeypatch.setenv("MINDROOM_PROVISIONING_APPROVE_URL", "https://chat.example.org/connect/")
    for name in ("MINDROOM_GOOGLE_OAUTH_CLIENT_ID", "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)

    assert provisioning._load_service_config_from_env().approve_url == "https://chat.example.org/connect"


def test_service_config_reads_and_validates_forwarded_allow_ips(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trusted proxy IPs/CIDRs default to loopback, fall back to FORWARDED_ALLOW_IPS, allow empty opt-out, and reject invalid entries."""
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    for name in (
        "MINDROOM_GOOGLE_OAUTH_CLIENT_ID",
        "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET",
        "MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS",
        "FORWARDED_ALLOW_IPS",
    ):
        monkeypatch.delenv(name, raising=False)

    assert provisioning._load_service_config_from_env().forwarded_allow_ips == ("127.0.0.1", "::1")

    # Uvicorn's standard FORWARDED_ALLOW_IPS remains honored when the provisioning-specific var is unset.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.20.0.5")
    assert provisioning._load_service_config_from_env().forwarded_allow_ips == ("10.20.0.5",)

    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "")
    assert provisioning._load_service_config_from_env().forwarded_allow_ips == ()

    # MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS takes precedence over FORWARDED_ALLOW_IPS.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.20.0.5")
    monkeypatch.setenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS", "10.0.0.0/8, 127.0.0.1, ::1")
    assert provisioning._load_service_config_from_env().forwarded_allow_ips == ("10.0.0.0/8", "127.0.0.1", "::1")

    monkeypatch.setenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS", "   ")
    assert provisioning._load_service_config_from_env().forwarded_allow_ips == ()

    for invalid in ("*", "127.0.0.1,*", "not-an-ip", "10.0.0.1/8"):
        monkeypatch.setenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS", invalid)
        with pytest.raises(ValueError, match="MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS"):
            provisioning._load_service_config_from_env()

    monkeypatch.delenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS")
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    with pytest.raises(ValueError, match="FORWARDED_ALLOW_IPS"):
        provisioning._load_service_config_from_env()


def test_main_passes_forwarded_allow_ips_to_uvicorn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """main() enables uvicorn proxy headers only for configured trusted proxy IPs/CIDRs."""
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    monkeypatch.setenv("MINDROOM_PROVISIONING_STATE_PATH", str(tmp_path / "state.sqlite3"))
    for name in (
        "MINDROOM_GOOGLE_OAUTH_CLIENT_ID",
        "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET",
        "MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS",
        "FORWARDED_ALLOW_IPS",
    ):
        monkeypatch.delenv(name, raising=False)

    calls: list[dict[str, object]] = []

    def _fake_run(app: object, **kwargs: object) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(provisioning.uvicorn, "run", _fake_run)

    provisioning.main()
    assert calls[-1]["proxy_headers"] is True
    assert calls[-1]["forwarded_allow_ips"] == ["127.0.0.1", "::1"]

    monkeypatch.setenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS", "10.0.0.0/8,127.0.0.1")
    provisioning.main()
    assert calls[-1]["proxy_headers"] is True
    assert calls[-1]["forwarded_allow_ips"] == ["10.0.0.0/8", "127.0.0.1"]

    monkeypatch.setenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS", "")
    provisioning.main()
    assert calls[-1]["proxy_headers"] is False
    assert calls[-1]["forwarded_allow_ips"] == []


def _throttled_polls(monkeypatch: pytest.MonkeyPatch, interval_seconds: int) -> int:
    """Count polls the per-device limit rejects for one client polling at a fixed interval for two minutes."""
    now = [1000.0]
    monkeypatch.setattr(provisioning, "time", SimpleNamespace(monotonic=lambda: now[0]))
    throttled = 0
    with closing(sqlite3.connect(":memory:")) as db:
        state = provisioning._new_runtime_state(db)
        for _ in range(120 // interval_seconds + 1):
            try:
                provisioning._enforce_rate_limit_unlocked(
                    state,
                    key="pair:device:poll:secret:hash",
                    limit=provisioning.DEVICE_POLL_LIMIT_PER_SECRET_PER_MINUTE,
                    window_seconds=60,
                )
            except HTTPException:
                throttled += 1
            now[0] += interval_seconds
    return throttled


def test_minimum_poll_interval_stays_within_device_poll_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients polling at the shortest allowed interval are never throttled; one second less would be."""
    minimum = provisioning.MIN_PAIR_POLL_INTERVAL_SECONDS
    assert minimum <= provisioning.DEFAULT_PAIR_POLL_INTERVAL_SECONDS
    assert _throttled_polls(monkeypatch, minimum) == 0
    assert _throttled_polls(monkeypatch, minimum - 1) > 0


def test_service_config_rejects_poll_interval_below_device_poll_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The service refuses to start when it would advertise a poll interval its own device limit throttles."""
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    for name in ("MINDROOM_GOOGLE_OAUTH_CLIENT_ID", "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    minimum = provisioning.MIN_PAIR_POLL_INTERVAL_SECONDS

    monkeypatch.setenv("MINDROOM_PROVISIONING_POLL_INTERVAL_SECONDS", str(minimum))
    assert provisioning._load_service_config_from_env().pair_poll_interval_seconds == minimum

    monkeypatch.setenv("MINDROOM_PROVISIONING_POLL_INTERVAL_SECONDS", str(minimum - 1))
    with pytest.raises(ValueError, match=f"MINDROOM_PROVISIONING_POLL_INTERVAL_SECONDS must be >= {minimum}"):
        provisioning._load_service_config_from_env()


def test_expired_pair_sessions_are_pruned_on_new_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sessions expired for longer than one more code lifetime are removed when new pairing starts."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))

    with TestClient(app) as client:
        old_device = _start_device_pairing(client, "old-machine")

        clock.advance(timedelta(seconds=2 * 600 + 1))

        _start_device_pairing(client, "new-machine")

    assert [session["client_name"] for session in _stored_rows(state_path, "pair_sessions")] == ["new-machine"]

    with TestClient(app) as restarted:
        inspect = restarted.post(
            "/v1/local-mindroom/pair/device/inspect",
            json={"pair_code": old_device["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert inspect.status_code == 404
        poll = restarted.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": old_device["device_secret"]},
        )
        assert poll.status_code == 404


def test_recently_expired_device_code_still_reports_expired_after_another_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A renewed CLI start keeps the old code answering 410 and the old poll answering expired for one more TTL."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        old = _start_device_pairing(client, "old-code")

        clock.advance(timedelta(seconds=601))
        _start_device_pairing(client, "renewed-code")

        for action in ("inspect", "approve"):
            response = client.post(
                f"/v1/local-mindroom/pair/device/{action}",
                json={"pair_code": old["pair_code"]},
                headers=ALICE_OPENID_HEADERS,
            )
            assert response.status_code == 410
            assert response.json()["detail"] == "Pair code expired"
        poll = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": old["device_secret"]})
        assert poll.status_code == 200
        assert poll.json()["status"] == "expired"

        clock.advance(timedelta(seconds=600))
        _start_device_pairing(client, "renewed-again")

        inspect = client.post(
            "/v1/local-mindroom/pair/device/inspect",
            json={"pair_code": old["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert inspect.status_code == 404
        poll = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": old["device_secret"]})
        assert poll.status_code == 404


def test_connected_pair_sessions_are_pruned_after_one_more_code_lifetime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claimed sessions keep answering 410 for one code lifetime, then disappear while their connections stay."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(state_path))

    with TestClient(app) as client:
        device = _start_device_pairing(client, "device")
        client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": device["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        device_complete = client.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": device["device_secret"]},
        ).json()
        assert device_complete["status"] == "connected"

        clock.advance(timedelta(seconds=599))
        _start_device_pairing(client, "renewed")
        replay = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": device["device_secret"]})
        assert replay.status_code == 410
        assert replay.json()["detail"] == provisioning.PAIR_SESSION_ALREADY_CLAIMED_DETAIL

        # Let the renewed code expire and age out too.
        clock.advance(timedelta(seconds=2 * 600 + 1))
        _start_device_pairing(client, "latest")
        replay = client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": device["device_secret"]})
        assert replay.status_code == 404
        listed = client.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS).json()

    assert [session["client_name"] for session in _stored_rows(state_path, "pair_sessions")] == ["latest"]
    stored_ids = [connection["id"] for connection in _stored_rows(state_path, "connections")]
    assert stored_ids == [connection["id"] for connection in listed["connections"]] == [device_complete["client_id"]]


def test_pairing_beyond_the_per_user_cap_deletes_revoked_then_least_recently_seen_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairing keeps each user's persisted connections at the cap, and deleted ones stay gone after restart."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    monkeypatch.setattr(provisioning, "MAX_CONNECTIONS_PER_USER", 2)
    state_path = tmp_path / "state.sqlite3"

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        oldest = _pair_local_client(client)
        clock.advance(timedelta(minutes=1))
        revoked = _pair_local_client(client)
        client.delete(
            f"/v1/local-mindroom/connections/{revoked['client_id']}",
            headers=ALICE_OPENID_HEADERS,
        )
        clock.advance(timedelta(minutes=1))
        bob = _pair_local_client(client, BOB_OPENID_HEADERS)
        clock.advance(timedelta(minutes=1))
        kept = _pair_local_client(client)
        # The revoked connection went first even though `oldest` was seen less recently.
        assert _post_heartbeat(client, oldest["client_id"], oldest["client_secret"]).status_code == 200
        assert _post_heartbeat(client, revoked["client_id"], revoked["client_secret"]).status_code == 401
        clock.advance(timedelta(minutes=1))
        newest = _pair_local_client(client)

    expected_ids = {kept["client_id"], newest["client_id"], bob["client_id"]}
    assert {connection["id"] for connection in _stored_rows(state_path, "connections")} == expected_ids

    with TestClient(provisioning.create_app(_service_config(state_path))) as restarted:
        listed = restarted.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS).json()
        assert {connection["id"] for connection in listed["connections"]} == {kept["client_id"], newest["client_id"]}
        assert _post_heartbeat(restarted, oldest["client_id"], oldest["client_secret"]).status_code == 401
        assert _post_heartbeat(restarted, kept["client_id"], kept["client_secret"]).status_code == 200


def test_loading_state_over_the_per_user_cap_trims_and_persists_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup backfills namespace claims before trimming existing connections to the cap."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        oldest = _pair_local_client(client)
        clock.advance(timedelta(minutes=1))
        kept = _pair_local_client(client)
        clock.advance(timedelta(minutes=1))
        newest = _pair_local_client(client)
    with closing(sqlite3.connect(state_path)) as db, db:
        db.execute("DROP TABLE claimed_namespaces")  # Simulate a database created before namespace claims.

    monkeypatch.setattr(provisioning, "MAX_CONNECTIONS_PER_USER", 2)
    with TestClient(provisioning.create_app(_service_config(state_path))) as restarted:
        persisted = _stored_rows(state_path, "connections")
        assert _post_heartbeat(restarted, oldest["client_id"], oldest["client_secret"]).status_code == 401
        assert _post_heartbeat(restarted, kept["client_id"], kept["client_secret"]).status_code == 200

    assert {connection["id"] for connection in persisted} == {kept["client_id"], newest["client_id"]}
    assert {row["namespace"]: row["user_id"] for row in _stored_rows(state_path, "claimed_namespaces")} == {
        pair["namespace"]: "@alice:mindroom.chat" for pair in (oldest, kept, newest)
    }


def test_each_change_writes_only_the_records_it_touches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With thousands of stored records, pairing, last-seen updates, and revocation each write a few rows."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    with TestClient(provisioning.create_app(_service_config(state_path))):
        pass
    stored_at = provisioning._as_utc_iso(clock.now)
    expires_at = provisioning._as_utc_iso(clock.now + timedelta(days=1))
    with closing(sqlite3.connect(state_path)) as db, db:
        db.executemany(
            "INSERT INTO connections VALUES (?, ?, 'laptop', 'sha256:x', ?, 'hash', ?, ?, NULL)",
            [
                (f"c{index}", f"@user{index // 20}:mindroom.chat", f"n{index}", stored_at, stored_at)
                for index in range(5000)
            ],
        )
        db.executemany(
            "INSERT INTO pair_sessions "
            "(id, pair_code_hash, status, created_at, expires_at, device_secret_hash, client_name, fingerprint) "
            "VALUES (?, ?, 'pending', ?, ?, ?, 'laptop', 'sha256:x')",
            [(f"s{index}", f"h{index}", stored_at, expires_at, f"d{index}") for index in range(5000)],
        )

    app = provisioning.create_app(_service_config(state_path))
    rows_written: list[int] = []
    with TestClient(app) as client:
        db = app.state.runtime_state.db

        def _call(method: str, path: str, **kwargs: object) -> dict[str, str]:
            before = db.total_changes
            response = client.request(method, path, **kwargs)
            assert response.status_code == 200
            rows_written.append(db.total_changes - before)
            return response.json()

        device = _call(
            "POST",
            "/v1/local-mindroom/pair/device/start",
            json={"client_name": "alice-desktop", "client_pubkey_or_fingerprint": "sha256:b"},
        )
        approve = {"pair_code": device["pair_code"]}
        _call("POST", "/v1/local-mindroom/pair/device/approve", json=approve, headers=ALICE_OPENID_HEADERS)
        complete = _call("POST", "/v1/local-mindroom/pair/device/poll", json={"device_secret": device["device_secret"]})

        credentials = {
            "X-Local-MindRoom-Client-Id": complete["client_id"],
            "X-Local-MindRoom-Client-Secret": complete["client_secret"],
        }
        clock.advance(provisioning.LAST_SEEN_RESOLUTION)
        _call("POST", "/v1/local-mindroom/heartbeat", headers=credentials)
        _call("POST", "/v1/local-mindroom/heartbeat", headers=credentials)
        _call("DELETE", f"/v1/local-mindroom/connections/{complete['client_id']}", headers=ALICE_OPENID_HEADERS)

    # device start, approve, poll, heartbeat, throttled heartbeat, revoke
    assert rows_written == [1, 1, 3, 1, 0, 1]
    assert len(_stored_rows(state_path, "connections")) == 5001
    assert len(_stored_rows(state_path, "pair_sessions")) == 5001


def test_approve_extends_claim_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Approval near expiry extends the window so CLI can still claim credentials."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        clock.advance(timedelta(seconds=595))

        approve = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert approve.status_code == 200

        clock.advance(timedelta(seconds=10))

        body = client.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": started["device_secret"]},
        ).json()
        assert body["status"] == "connected"


def test_poll_expires_after_grace_period(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Poll after grace period returns expired."""
    _patch_openid_auth(monkeypatch)
    clock = _FrozenClock(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        clock.advance(timedelta(seconds=595))

        approve = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert approve.status_code == 200

        clock.advance(timedelta(seconds=70))

        body = client.post(
            "/v1/local-mindroom/pair/device/poll",
            json={"device_secret": started["device_secret"]},
        ).json()
        assert body["status"] == "expired"


def test_approve_and_inspect_reject_connected_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After credentials are claimed, approve and inspect return 409."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = _start_device_pairing(client)
        client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        client.post("/v1/local-mindroom/pair/device/poll", json={"device_secret": started["device_secret"]})

        for endpoint in ("approve", "inspect"):
            response = client.post(
                f"/v1/local-mindroom/pair/device/{endpoint}",
                json={"pair_code": started["pair_code"]},
                headers=ALICE_OPENID_HEADERS,
            )
            assert response.status_code == 409
            assert response.json()["detail"] == "Pair code already used"


@pytest.mark.parametrize("legacy_store", ["state_database", "legacy_state_file"])
def test_state_drops_browser_initiated_sessions_and_keeps_connections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy_store: str,
) -> None:
    """Sessions from the removed browser-initiated flow are dropped at startup while every connection stays intact."""
    _patch_openid_auth(monkeypatch)
    state_path = tmp_path / "state.sqlite3"
    now = _FrozenClock(monkeypatch).now
    created_at = provisioning._as_utc_iso(now)
    expires_at = provisioning._as_utc_iso(now + timedelta(seconds=600))
    paired_at = provisioning._as_utc_iso(now - timedelta(days=1))

    def _connection(
        connection_id: str,
        user_id: str,
        namespace: str,
        revoked_at: str | None = None,
    ) -> dict[str, str | None]:
        return {
            "id": connection_id,
            "user_id": user_id,
            "client_name": f"{connection_id}-machine",
            "fingerprint": f"sha256:{connection_id}",
            "namespace": namespace,
            "client_secret_hash": provisioning._hash_token(f"{connection_id}-secret"),
            "created_at": paired_at,
            "last_seen_at": revoked_at or paired_at,
            "revoked_at": revoked_at,
        }

    connections = [
        _connection("alice-browser", "@alice:mindroom.chat", "abcd2345"),
        _connection("alice-exempt", "@alice:mindroom.chat", ""),
        _connection("alice-revoked", "@alice:mindroom.chat", "jkmn2345", revoked_at=paired_at),
        _connection("bob-browser", "@bob:mindroom.chat", "efgh6789"),
    ]
    with TestClient(provisioning.create_app(_service_config(tmp_path / "seed.sqlite3"))) as seed:
        device = _start_device_pairing(seed)
    [device_session] = _stored_rows(tmp_path / "seed.sqlite3", "pair_sessions")
    pair_sessions = [
        # Written by the removed pair/start endpoint, before and after device fields existed.
        {
            "id": "browser-pending",
            "user_id": "@alice:mindroom.chat",
            "pair_code_hash": provisioning._hash_token("AAAA-BBBB"),
            "status": "pending",
            "created_at": created_at,
            "expires_at": expires_at,
            "completed_at": None,
            "connection_id": None,
        },
        {
            "id": "browser-connected",
            "user_id": "@alice:mindroom.chat",
            "pair_code_hash": provisioning._hash_token("CCCC-DDDD"),
            "status": "connected",
            "created_at": created_at,
            "expires_at": expires_at,
            "completed_at": created_at,
            "connection_id": "alice-browser",
            "device_secret_hash": None,
            "client_name": None,
            "fingerprint": None,
            "approved_at": None,
        },
        device_session,
    ]
    if legacy_store == "legacy_state_file":
        legacy_state = {"pair_sessions": pair_sessions, "connections": connections}
        (tmp_path / "state.json").write_text(json.dumps(legacy_state), encoding="utf-8")
    else:
        with TestClient(provisioning.create_app(_service_config(state_path))):
            pass
        with closing(sqlite3.connect(state_path)) as db, db:
            for table, rows in (("pair_sessions", pair_sessions), ("connections", connections)):
                for row in rows:
                    placeholders = ", ".join("?" * len(row))
                    db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({placeholders})", tuple(row.values()))  # noqa: S608

    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        alice = client.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS).json()["connections"]
        bob = client.get("/v1/local-mindroom/connections", headers=BOB_OPENID_HEADERS).json()["connections"]
        assert [(item["id"], item["namespace"], item["revoked_at"] is not None) for item in alice] == [
            ("alice-browser", "abcd2345", False),
            ("alice-exempt", "", False),
            ("alice-revoked", "jkmn2345", True),
        ]
        assert [(item["id"], item["namespace"]) for item in bob] == [("bob-browser", "efgh6789")]

        register_calls: list[str] = []
        _install_fake_register(monkeypatch, register_calls)
        credentials = {"client_id": "alice-browser", "client_secret": "alice-browser-secret"}
        assert _post_register_agent(client, credentials, "mindroom_code_abcd2345").status_code == 200
        revoked_credentials = {"client_id": "alice-revoked", "client_secret": "alice-revoked-secret"}
        revoked = _post_register_agent(client, revoked_credentials, "mindroom_code_jkmn2345")
        assert revoked.status_code == 403
        assert revoked.json()["detail"] == provisioning.CONNECTION_REVOKED_DETAIL
        assert register_calls == ["mindroom_code_abcd2345"]

        for pair_code in ("AAAA-BBBB", "CCCC-DDDD"):
            response = client.post(
                "/v1/local-mindroom/pair/device/approve",
                json={"pair_code": pair_code},
                headers=ALICE_OPENID_HEADERS,
            )
            assert response.status_code == 404
        approved = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": device["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )
        assert approved.status_code == 200

    assert [session["id"] for session in _stored_rows(state_path, "pair_sessions")] == [device_session["id"]]
    stored = {connection["id"]: connection for connection in _stored_rows(state_path, "connections")}
    registered = stored.pop("alice-browser")
    assert registered["last_seen_at"] != paired_at
    assert {**registered, "last_seen_at": paired_at} == connections[0]
    assert list(stored.values()) == connections[1:]


def test_legacy_state_loads_device_sessions_without_client_ip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Device sessions persisted before requester addresses were recorded still load and show no address."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        started = _start_device_pairing(client)
    sessions = _stored_rows(tmp_path / "state.sqlite3", "pair_sessions")
    for item in sessions:
        del item["client_ip"]
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "state.json").write_text(json.dumps({"pair_sessions": sessions, "connections": []}), encoding="utf-8")

    with TestClient(provisioning.create_app(_service_config(legacy_dir / "state.sqlite3"))) as restarted:
        inspected = restarted.post(
            "/v1/local-mindroom/pair/device/inspect",
            json={"pair_code": started["pair_code"]},
            headers=ALICE_OPENID_HEADERS,
        )

    assert inspected.status_code == 200
    assert inspected.json()["client_ip"] is None


def test_first_start_imports_the_legacy_state_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A state.json from earlier versions is imported by the first start that succeeds and never read again."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "old.sqlite3"))) as client:
        paired = _pair_local_client(client)
    legacy_payload = {
        "pair_sessions": _stored_rows(tmp_path / "old.sqlite3", "pair_sessions"),
        "connections": _stored_rows(tmp_path / "old.sqlite3", "connections"),
    }
    state_path = tmp_path / "state.sqlite3"
    legacy_path = tmp_path / "state.json"

    legacy_path.write_text('{"connections": [{"id": "truncated"}]}', encoding="utf-8")
    with pytest.raises(KeyError), TestClient(provisioning.create_app(_service_config(state_path))):
        pass

    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    with TestClient(provisioning.create_app(_service_config(state_path))) as client:
        assert _post_heartbeat(client, paired["client_id"], paired["client_secret"]).status_code == 200

    legacy_path.write_text("not json", encoding="utf-8")
    with TestClient(provisioning.create_app(_service_config(state_path))) as restarted:
        assert _post_heartbeat(restarted, paired["client_id"], paired["client_secret"]).status_code == 200
    assert [connection["id"] for connection in _stored_rows(state_path, "connections")] == [paired["client_id"]]


def test_legacy_json_state_path_opens_the_database_beside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment still configured with the old state.json path imports it into state.sqlite3 and keeps the file."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "old.sqlite3"))) as client:
        paired = _pair_local_client(client)
    legacy_path = tmp_path / "state.json"
    legacy_text = json.dumps(
        {
            "pair_sessions": _stored_rows(tmp_path / "old.sqlite3", "pair_sessions"),
            "connections": _stored_rows(tmp_path / "old.sqlite3", "connections"),
        },
    )
    legacy_path.write_text(legacy_text, encoding="utf-8")

    with TestClient(provisioning.create_app(_service_config(legacy_path))) as client:
        assert _post_heartbeat(client, paired["client_id"], paired["client_secret"]).status_code == 200
    assert legacy_path.read_text(encoding="utf-8") == legacy_text
    state_path = tmp_path / "state.sqlite3"
    assert [connection["id"] for connection in _stored_rows(state_path, "connections")] == [paired["client_id"]]

    legacy_path.write_text("not json", encoding="utf-8")
    for configured_path in (legacy_path, state_path):
        with TestClient(provisioning.create_app(_service_config(configured_path))) as restarted:
            assert _post_heartbeat(restarted, paired["client_id"], paired["client_secret"]).status_code == 200


def _install_homeserver(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[float]:
    real_async_client = httpx.AsyncClient
    client_timeouts: list[float] = []

    def _client(*, timeout: float, verify: bool) -> httpx.AsyncClient:
        assert verify is True
        client_timeouts.append(timeout)
        return real_async_client(timeout=timeout, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(provisioning.httpx, "AsyncClient", _client)
    return client_timeouts


@pytest.mark.asyncio
async def test_openid_userinfo_returns_local_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The service asks its own homeserver who owns the OpenID token and never sends an access token."""
    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"sub": "@alice:mindroom.chat"})

    _install_homeserver(monkeypatch, _handler)

    user_id = await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-secret")

    assert user_id == "@alice:mindroom.chat"
    [request] = requests
    assert request.method == "GET"
    assert request.url.copy_with(query=None) == "https://mindroom.chat/_matrix/federation/v1/openid/userinfo"
    assert request.url.params["access_token"] == "openid-secret"  # noqa: S105
    assert "authorization" not in request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sub",
    [
        "@mindroom_dev:mindroom.chat",
        "@mindroom_code_abcd2345:mindroom.chat",
        "@MindRoom_router:mindroom.chat",
        "@mindroom_:mindroom.chat",
    ],
)
async def test_openid_userinfo_rejects_managed_agent_accounts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sub: str,
) -> None:
    """Managed mindroom_* agent accounts cannot approve pairings or manage connections via OpenID."""
    _install_homeserver(monkeypatch, lambda _request: httpx.Response(200, json={"sub": sub}))

    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-agent")

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == "Managed agent accounts cannot authenticate to the provisioning service"


def test_agent_account_cannot_approve_pairing_or_check_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent with a valid OpenID token cannot approve pairings or query ownership, while @mindroom can."""
    token_to_user = {
        "openid-agent": "@mindroom_code_abcd2345:mindroom.chat",
        "openid-human": "@mindroom:mindroom.chat",
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        sub = token_to_user.get(request.url.params.get("access_token", ""))
        if sub is None:
            return httpx.Response(401, json={"errcode": "M_UNKNOWN_TOKEN"})
        return httpx.Response(200, json={"sub": sub})

    _install_homeserver(monkeypatch, _handler)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        started = client.post(
            "/v1/local-mindroom/pair/device/start",
            json={"client_name": "Work Laptop", "client_pubkey_or_fingerprint": "fp-1"},
        ).json()
        approved = client.post(
            "/v1/local-mindroom/pair/device/approve",
            json={"pair_code": started["pair_code"]},
            headers={OPENID_TOKEN_HEADER: "openid-agent"},
        )
        assert approved.status_code == 403
        listed = client.get(
            "/v1/local-mindroom/connections",
            headers={OPENID_TOKEN_HEADER: "openid-agent"},
        )
        assert listed.status_code == 403
        checked = _check_agents(client, ["mindroom_code_abcd2345"], {OPENID_TOKEN_HEADER: "openid-agent"})
        assert checked.status_code == 403
        # A plain human username without the `mindroom_` prefix is still accepted.
        human_ok = client.get(
            "/v1/local-mindroom/connections",
            headers={OPENID_TOKEN_HEADER: "openid-human"},
        )
        assert human_ok.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sub",
    ["@alice:evil.example", "@alice:mindroom.chat.evil", "alice:mindroom.chat", "@:mindroom.chat", "@alice", None],
)
async def test_openid_userinfo_rejects_users_of_other_servers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sub: str | None,
) -> None:
    """Only a well-formed user ID on the service's own server name is accepted."""
    _install_homeserver(monkeypatch, lambda _request: httpx.Response(200, json={"sub": sub}))

    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-secret")

    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (401, {"errcode": "M_UNKNOWN_TOKEN", "error": "Access Token unknown or expired"}),
        (403, {"errcode": "M_FORBIDDEN", "error": "Forbidden"}),
        (400, {"errcode": "M_UNKNOWN_TOKEN", "error": "Invalid token"}),
    ],
)
async def test_openid_userinfo_rejects_invalid_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: dict[str, str],
) -> None:
    """Unknown or expired OpenID tokens are an authentication failure, not a server error."""
    _install_homeserver(monkeypatch, lambda _request: httpx.Response(status_code, json=body))

    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-secret")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid Matrix OpenID token"


@pytest.mark.asyncio
async def test_openid_userinfo_reports_unreachable_homeserver_without_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transport failures map to 502, and the token in the query string never reaches the error detail."""

    def _handler(request: httpx.Request) -> httpx.Response:
        msg = f"connection refused for {request.url}"
        raise httpx.ConnectError(msg, request=request)

    _install_homeserver(monkeypatch, _handler)

    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-secret")

    assert exc_info.value.status_code == 502
    assert "openid-secret" not in str(exc_info.value.detail)
    assert exc_info.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [httpx.Response(500, json={"errcode": "M_UNKNOWN"}), httpx.Response(200, text="not json")],
)
async def test_openid_userinfo_reports_homeserver_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
) -> None:
    """Other homeserver failures are gateway errors."""
    _install_homeserver(monkeypatch, lambda _request: response)

    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_service_config(tmp_path / "state.sqlite3"), "openid-secret")

    assert exc_info.value.status_code == 502


@pytest.mark.parametrize(
    "headers",
    [{"Authorization": "Bearer token-alice"}, {"X-Matrix-Access-Token": "token-alice"}],
    ids=["authorization_bearer", "x_matrix_access_token"],
)
def test_browser_endpoints_reject_access_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
) -> None:
    """Browser endpoints accept only OpenID tokens, never Matrix access tokens."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        complete = _pair_local_client(client)
        started = _start_device_pairing(client)
        responses = [
            client.post(
                f"/v1/local-mindroom/pair/device/{path}",
                json={"pair_code": started["pair_code"]},
                headers=headers,
            )
            for path in ("inspect", "approve")
        ]
        responses.append(client.get("/v1/local-mindroom/connections", headers=headers))
        responses.append(client.delete(f"/v1/local-mindroom/connections/{complete['client_id']}", headers=headers))
        responses.append(_check_agents(client, ["mindroom_general"], headers))

        for response in responses:
            assert response.status_code == 401
            assert response.json()["detail"] == "Missing Matrix OpenID token"
        listed = client.get("/v1/local-mindroom/connections", headers=ALICE_OPENID_HEADERS).json()["connections"]
        assert [item["revoked_at"] for item in listed] == [None]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/local-mindroom/pair/start"),
        ("GET", "/v1/local-mindroom/pair/status"),
        ("POST", "/v1/local-mindroom/pair/complete"),
    ],
)
def test_browser_initiated_pairing_endpoints_are_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
) -> None:
    """The browser-initiated pairing flow is gone; only device pairing issues credentials."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        response = client.request(
            method,
            path,
            headers={**ALICE_OPENID_HEADERS, "X-Local-MindRoom-Pair-Session-Id": "session"},
            json={"pair_code": "AAAA-BBBB", "client_name": "x", "client_pubkey_or_fingerprint": "x"},
        )

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


@pytest.mark.parametrize(
    "header",
    ["authorization", "x-matrix-access-token", "x-local-mindroom-pair-session-id"],
)
def test_cors_rejects_removed_browser_headers(tmp_path: Path, header: str) -> None:
    """Browsers may no longer send access-token or pair-session headers cross-origin."""
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

    with TestClient(app) as client:
        response = client.options(
            "/v1/local-mindroom/connections",
            headers={
                "Origin": "https://chat.mindroom.chat",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": header,
            },
        )

    assert response.status_code == 400
    assert header not in response.headers["access-control-allow-headers"].lower()


@pytest.mark.parametrize("origin", ["https://chat.mindroom.chat", "capacitor://localhost"])
@pytest.mark.parametrize("configured_origins", [None, ""])
def test_default_cors_allows_openid_token_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    origin: str,
    configured_origins: str | None,
) -> None:
    """By default the web and Mac chat apps may send the OpenID token header cross-origin."""
    _set_base_service_env(monkeypatch)
    monkeypatch.setenv("MINDROOM_PROVISIONING_STATE_PATH", str(tmp_path / "state.sqlite3"))
    if configured_origins is None:
        monkeypatch.delenv("MINDROOM_PROVISIONING_CORS_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("MINDROOM_PROVISIONING_CORS_ORIGINS", configured_origins)
    app = provisioning.create_app()

    with TestClient(app) as client:
        response = client.options(
            "/v1/local-mindroom/check-agents",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-matrix-openid-token",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "x-matrix-openid-token" in response.headers["access-control-allow-headers"].lower()


def test_app_silences_httpx_request_url_logging(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The httpx logger stays above INFO because request URLs carry the OpenID token."""
    httpx_logger = logging.getLogger("httpx")
    original_level = httpx_logger.level
    httpx_logger.setLevel(logging.NOTSET)
    # An operator enabling INFO logging globally must still not see request URLs.
    caplog.set_level(logging.INFO)
    try:
        provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))

        assert httpx_logger.level >= logging.WARNING
        assert not httpx_logger.isEnabledFor(logging.INFO)
    finally:
        httpx_logger.setLevel(original_level)


def _set_base_service_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MATRIX_REGISTRATION_TOKEN", "server-secret-token")
    monkeypatch.setenv("MATRIX_HOMESERVER", "https://matrix.example.org")
    for name in (
        "MATRIX_SERVER_NAME",
        "MATRIX_REGISTRATION_TOKEN_FILE",
        "MINDROOM_GOOGLE_OAUTH_CLIENT_ID",
        "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET",
        "MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET_FILE",
        "MINDROOM_PROVISIONING_REQUIRED_ROOM",
        "MINDROOM_PROVISIONING_HOMESERVER_API_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def desktop_grants_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the service at an isolated operator file and test homeserver."""
    _set_base_service_env(monkeypatch)
    _patch_openid_auth(monkeypatch, server_name="example.org")
    monkeypatch.setenv("MATRIX_SERVER_NAME", "example.org")
    monkeypatch.setenv("MINDROOM_PROVISIONING_STATE_PATH", str(tmp_path / "state.sqlite3"))
    path = tmp_path / "desktop-grants.json"
    monkeypatch.setenv("MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE", str(path))
    return path


def test_desktop_pairing_grants_are_private_and_do_not_require_installs(desktop_grants_file: Path) -> None:
    """An exact grant appears only for its recipient, never as ownership, and disappears on restart after removal."""
    alice = {"@alice:example.org": ["@mindroom_lark:example.org"]}
    bob = {"@bob:example.org": ["@mindroom_wren:example.org"]}
    desktop_grants_file.write_text(json.dumps(alice | bob), encoding="utf-8")
    url = "/v1/local-mindroom/connections"

    with TestClient(provisioning.create_app()) as client:
        assert client.get(url).status_code == 401
        listed = client.get(url, headers=ALICE_OPENID_HEADERS)
        assert listed.status_code == 200
        assert listed.headers["Cache-Control"] == "private, no-store"
        assert listed.json() == {
            "connections": [],
            "desktop_pairing_shares": [],
            "desktop_pairing_grants": ["@mindroom_lark:example.org"],
        }
        assert client.get(url, headers=BOB_OPENID_HEADERS).json() == {
            "connections": [],
            "desktop_pairing_grants": ["@mindroom_wren:example.org"],
            "desktop_pairing_shares": [],
        }
        assert _check_agents(client, ["mindroom_lark"]).json() == {"owned_usernames": []}
        desktop_grants_file.write_text(json.dumps(bob), encoding="utf-8")

    with TestClient(provisioning.create_app()) as client:
        assert client.get(url, headers=ALICE_OPENID_HEADERS).json() == {
            "connections": [],
            "desktop_pairing_shares": [],
            "desktop_pairing_grants": [],
        }


def test_desktop_pairing_grants_use_plain_names_without_changing_exempt_ownership(desktop_grants_file: Path) -> None:
    """Current shape and historical claims both reserve names, even for an operator-approved grant."""
    desktop_grants_file.write_text(
        json.dumps(
            {
                "@alice:example.org": [
                    "@mindroom_lark:example.org",
                    "@mindroom_lark_retired:example.org",
                    "@mindroom_lark_gjkz2345:example.org",
                    "@mindroom_lark_01deadbf:example.org",
                ],
            },
        ),
        encoding="utf-8",
    )
    with TestClient(provisioning.create_app()) as client:
        bob = _pair_local_client(client, BOB_OPENID_HEADERS)
    state_path = desktop_grants_file.with_name("state.sqlite3")
    _set_connection_namespace(state_path, bob["client_id"], "")
    # An old explicit namespace that no remaining connection uses and that does not look generated.
    with closing(sqlite3.connect(state_path)) as db, db:
        db.execute("INSERT INTO claimed_namespaces (namespace, user_id) VALUES (?, ?)", ("retired", "@bob:example.org"))

    with TestClient(provisioning.create_app()) as client:
        url = "/v1/local-mindroom/connections"
        listed = client.get(url, headers=ALICE_OPENID_HEADERS)
        assert listed.json() == {
            "connections": [],
            "desktop_pairing_shares": [],
            "desktop_pairing_grants": ["@mindroom_lark:example.org"],
        }
        assert client.get(url, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_grants"] == []
        names = ["mindroom_lark", "mindroom_lark_retired", "mindroom_lark_gjkz2345", "mindroom_lark_01deadbf"]
        assert _check_agents(client, names, BOB_OPENID_HEADERS).json() == {"owned_usernames": ["mindroom_lark"]}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "not JSON",
        "[]",
        '{"@alice:example.org": "@mindroom_lark:example.org"}',
        '{"@alice:example.org": [null]}',
        '{"alice:example.org": []}',
        '{"@a*ice:example.org": []}',
        '{"@alice:other.example": []}',
        '{"@mindroom_lark:example.org": []}',
        '{"@Alice:example.org": []}',
        '{"@alice:example.org": ["mindroom_lark"]}',
        '{"@alice:example.org": ["@mindroom_lark:other.example"]}',
        '{"@alice:example.org": ["@mindroom_lark:EXAMPLE.ORG"]}',
        '{"@alice:example.org": [" @mindroom_lark:example.org"]}',
        '{"@alice:example.org": ["@mindroom_lark*:example.org"]}',
        '{"@alice:example.org": ["@mindroom_Lark:example.org"]}',
        '{"@alice:example.org": ["@mindroom_router:example.org"]}',
        json.dumps({"@alice:example.org": [f"@mindroom_{'a' * 129}:example.org"]}),
    ],
)
def test_desktop_pairing_grants_reject_invalid_operator_file(desktop_grants_file: Path, raw: str | None) -> None:
    """A configured but missing, malformed, or noncanonical grants file prevents startup."""
    if raw is not None:
        desktop_grants_file.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE"):
        provisioning.create_app()


def test_desktop_pairing_grants_reject_duplicate_human_keys(desktop_grants_file: Path) -> None:
    """A second entry cannot silently restore a grant removed from the first entry."""
    desktop_grants_file.write_text(
        '{"@alice:example.org": [], "@alice:example.org": ["@mindroom_lark:example.org"]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE.*duplicate") as exc:
        provisioning.create_app()
    assert "@" not in str(exc.value)


def _example_config(
    tmp_path: Path,
    *,
    required_room: str | None = None,
    matrix_homeserver_api_url: str | None = None,
) -> provisioning.ServiceConfig:
    return _service_config(
        tmp_path / "state.sqlite3",
        matrix_homeserver="https://matrix.example.org",
        matrix_server_name="example.org",
        required_room=required_room,
        matrix_homeserver_api_url=matrix_homeserver_api_url,
    )


def test_service_config_reads_and_validates_required_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """MINDROOM_PROVISIONING_REQUIRED_ROOM accepts v1/v12 room IDs and local aliases and rejects invalid values."""
    _set_base_service_env(monkeypatch)
    monkeypatch.setenv("MATRIX_SERVER_NAME", "example.org")

    assert provisioning._load_service_config_from_env().required_room is None
    for blank in ("", "   "):
        monkeypatch.setenv("MINDROOM_PROVISIONING_REQUIRED_ROOM", blank)
        assert provisioning._load_service_config_from_env().required_room is None

    for raw, expected in (
        ("  !v12serverlesshash  ", "!v12serverlesshash"),
        ("!room1:example.org", "!room1:example.org"),
        ("#lobby:example.org", "#lobby:example.org"),
    ):
        monkeypatch.setenv("MINDROOM_PROVISIONING_REQUIRED_ROOM", raw)
        assert provisioning._load_service_config_from_env().required_room == expected

    invalid_env_values = (
        "#lobby:other.org",
        "#:example.org",
        "#lobby",
        "lobby:example.org",
        "!",
        "!room id",
        "#lo bby:example.org",
        "!room\x1fid",
        "!room\nid",
        "!room\x7fid",
    )
    for invalid in invalid_env_values:
        monkeypatch.setenv("MINDROOM_PROVISIONING_REQUIRED_ROOM", invalid)
        with pytest.raises(ValueError, match="MINDROOM_PROVISIONING_REQUIRED_ROOM"):
            provisioning._load_service_config_from_env()
    with pytest.raises(ValueError, match="MINDROOM_PROVISIONING_REQUIRED_ROOM"):
        provisioning._parse_required_room("!room\x00id", matrix_server_name="example.org")


def test_service_config_reads_and_validates_homeserver_api_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """MINDROOM_PROVISIONING_HOMESERVER_API_URL defaults to MATRIX_HOMESERVER and keeps MATRIX_SERVER_NAME inferred from it."""
    _set_base_service_env(monkeypatch)
    monkeypatch.setenv("MATRIX_HOMESERVER", "https://matrix.example.org/")

    default_cfg = provisioning._load_service_config_from_env()
    assert default_cfg.matrix_homeserver_api_url is None
    assert default_cfg.homeserver_api_url == "https://matrix.example.org"
    assert default_cfg.matrix_server_name == "matrix.example.org"

    monkeypatch.setenv("MINDROOM_PROVISIONING_HOMESERVER_API_URL", "http://matrix.internal:8008/")
    internal_cfg = provisioning._load_service_config_from_env()
    assert internal_cfg.matrix_homeserver_api_url == "http://matrix.internal:8008"
    assert internal_cfg.homeserver_api_url == "http://matrix.internal:8008"
    assert internal_cfg.matrix_server_name == "matrix.example.org"

    for invalid in ("ftp://matrix.internal:8008", "matrix.internal:8008", "http://", "http://matrix.internal:badport"):
        monkeypatch.setenv("MINDROOM_PROVISIONING_HOMESERVER_API_URL", invalid)
        with pytest.raises(ValueError, match="MINDROOM_PROVISIONING_HOMESERVER_API_URL"):
            provisioning._load_service_config_from_env()

    monkeypatch.delenv("MINDROOM_PROVISIONING_HOMESERVER_API_URL")
    for invalid in ("ftp://matrix.example.org", "matrix.example.org", "http://"):
        monkeypatch.setenv("MATRIX_HOMESERVER", invalid)
        with pytest.raises(ValueError, match="MATRIX_HOMESERVER"):
            provisioning._load_service_config_from_env()


@pytest.mark.asyncio
async def test_openid_userinfo_with_required_room_id_and_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenID verification sends io.mindroom.room_id directly or after resolving a local #alias in one client."""
    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.startswith("/_matrix/client/v3/directory/room/"):
            return httpx.Response(200, json={"room_id": "!resolved123"})
        return httpx.Response(200, json={"sub": "@alice:example.org", "io.mindroom.room_joined": True})

    clients = _install_homeserver(monkeypatch, _handler)
    assert (
        await provisioning._matrix_openid_userinfo(_example_config(tmp_path, required_room="!direct123"), "tok")
        == "@alice:example.org"
    )
    assert len(clients) == 1
    assert [(r.url.path, dict(r.url.params)) for r in requests] == [
        ("/_matrix/federation/v1/openid/userinfo", {"access_token": "tok", "io.mindroom.room_id": "!direct123"}),
    ]

    requests.clear()
    clients.clear()
    assert (
        await provisioning._matrix_openid_userinfo(_example_config(tmp_path, required_room="#lobby:example.org"), "tok")
        == "@alice:example.org"
    )
    assert len(clients) == 1
    assert [r.url.raw_path for r in requests] == [
        b"/_matrix/client/v3/directory/room/%23lobby%3Aexample.org",
        b"/_matrix/federation/v1/openid/userinfo?access_token=tok&io.mindroom.room_id=%21resolved123",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("required_room", "status_code", "body", "expected_status", "expected_detail"),
    [
        (
            "!secret:example.org",
            403,
            {"errcode": "M_FORBIDDEN", "error": "Not in !secret:example.org"},
            403,
            "Matrix account is not authorized for local provisioning",
        ),
        ("!secret:example.org", 401, {"errcode": "M_UNKNOWN_TOKEN"}, 401, "Invalid Matrix OpenID token"),
        ("!secret:example.org", 403, {"errcode": "M_UNKNOWN_TOKEN"}, 401, "Invalid Matrix OpenID token"),
        (None, 403, {"errcode": "M_FORBIDDEN"}, 401, "Invalid Matrix OpenID token"),
    ],
)
async def test_openid_userinfo_required_room_error_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    required_room: str | None,
    status_code: int,
    body: dict[str, str],
    expected_status: int,
    expected_detail: str,
) -> None:
    """403 maps to generic 403 only when required_room is set; 401/M_UNKNOWN_TOKEN always map to 401."""
    _install_homeserver(monkeypatch, lambda _request: httpx.Response(status_code, json=body))
    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_example_config(tmp_path, required_room=required_room), "tok")
    assert exc_info.value.status_code == expected_status
    assert exc_info.value.detail == expected_detail
    if required_room is not None:
        assert required_room not in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"sub": "@alice:example.org"},
        {"sub": "@alice:example.org", "io.mindroom.room_joined": False},
        {"sub": "@alice:example.org", "io.mindroom.room_joined": 1},
        {"sub": "@alice:example.org", "io.mindroom.room_joined": "true"},
    ],
)
async def test_openid_userinfo_required_room_fails_closed_without_membership_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
) -> None:
    """Missing, false, or non-bool io.mindroom.room_joined fails closed with 502."""
    _install_homeserver(monkeypatch, lambda _request: httpx.Response(200, json=payload))
    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_example_config(tmp_path, required_room="!room123"), "tok")
    assert exc_info.value.status_code == 502
    assert exc_info.value.detail == "Matrix homeserver did not verify required room membership"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alias_response",
    [
        httpx.Response(404, json={"errcode": "M_NOT_FOUND"}),
        httpx.Response(500, json={"errcode": "M_UNKNOWN"}),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=["!room123"]),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"room_id": "!"}),
        httpx.Response(200, json={"room_id": "room123"}),
        httpx.Response(200, json={"room_id": 123}),
        None,
    ],
)
async def test_openid_userinfo_required_room_alias_lookup_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias_response: httpx.Response | None,
) -> None:
    """Alias lookup errors or malformed room_id fail closed with 502 before calling openid/userinfo."""
    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if alias_response is None:
            msg = f"connection refused for {request.url}"
            raise httpx.ConnectError(msg, request=request)
        return alias_response

    _install_homeserver(monkeypatch, _handler)
    with pytest.raises(HTTPException) as exc_info:
        await provisioning._matrix_openid_userinfo(_example_config(tmp_path, required_room="#lobby:example.org"), "tok")
    assert exc_info.value.status_code == 502
    assert "#lobby:example.org" not in str(exc_info.value.detail)
    assert len(requests) == 1


def test_homeserver_api_url_routes_all_server_calls_while_keeping_public_homeserver_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 4 server-to-homeserver calls hit homeserver_api_url, while register-agent validates public MATRIX_HOMESERVER."""
    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.raw_path == b"/_matrix/client/v3/directory/room/%23lobby%3Aexample.org":
            return httpx.Response(200, json={"room_id": "!lobby123"})
        if request.url.path == "/_matrix/federation/v1/openid/userinfo":
            return httpx.Response(200, json={"sub": "@alice:example.org", "io.mindroom.room_joined": True})
        if request.url.path == "/_matrix/client/v3/register":
            username = json.loads(request.content)["username"]
            return httpx.Response(200, json={"user_id": f"@{username}:example.org", "access_token": "agent-tok"})
        if request.url.path.endswith("/displayname"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    _install_homeserver(monkeypatch, _handler)
    config = _example_config(
        tmp_path,
        required_room="#lobby:example.org",
        matrix_homeserver_api_url="http://matrix.internal:8008",
    )
    with TestClient(provisioning.create_app(config)) as client:
        paired = _pair_local_client(client)
        username = _managed_agent_username("code", paired["namespace"])
        assert (
            _post_register_agent(client, paired, username, homeserver="http://matrix.internal:8008").status_code == 400
        )
        registered = _post_register_agent(client, paired, username, homeserver="https://matrix.example.org")
        assert registered.status_code == 200
        assert registered.json()["status"] == "created"

    assert all(f"{r.url.scheme}://{r.url.netloc.decode()}" == "http://matrix.internal:8008" for r in requests)
    assert [(r.method, r.url.raw_path.split(b"?")[0]) for r in requests] == [
        ("GET", b"/_matrix/client/v3/directory/room/%23lobby%3Aexample.org"),
        ("GET", b"/_matrix/federation/v1/openid/userinfo"),
        ("POST", b"/_matrix/client/v3/register"),
        ("PUT", f"/_matrix/client/v3/profile/%40{username}%3Aexample.org/displayname".encode()),
    ]


_SHARES_URL = "/v1/local-mindroom/desktop-pairing-shares"
_CONNECTIONS_URL = "/v1/local-mindroom/connections"
_SHARE_AUDIENCE = "https://mindroom.chat/local-mindroom/desktop-pairing-shares"


def _linked_headers(paired: dict[str, str]) -> dict[str, str]:
    return {
        "X-Local-MindRoom-Client-Id": paired["client_id"],
        "X-Local-MindRoom-Client-Secret": paired["client_secret"],
    }


def test_desktop_pairing_shares_require_linked_credentials(tmp_path: Path) -> None:
    """There is no unlinked or browser-authenticated publication path."""
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        assert client.put(_SHARES_URL, json={"shares": []}).status_code == 401


def _share_payload(user_id: str, *recipients: str, proof: str = "example-proof") -> dict[str, object]:
    return {"user_id": user_id, "openid_token": proof, "recipients": list(recipients or ("@bob:mindroom.chat",))}


@pytest.mark.parametrize("namespace", ["ab12cd34", ""])
def test_desktop_pairing_shares_are_exact_private_leases(  # noqa: PLR0915 - one linked-install lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    namespace: str,
) -> None:
    """Projected identities survive restart until cleared, expired, or revoked; they do not convey ownership."""
    clock = _FrozenClock(monkeypatch)
    path = tmp_path / "state.sqlite3"
    config = _service_config(
        path,
        required_room="!lobby:mindroom.chat",
        matrix_homeserver_api_url="https://matrix.example.test",
    )
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(config)
    username = "mindroom_lark_blue" + (f"_{namespace}" if namespace else "")
    agent_id = f"@{username}:mindroom.chat"
    payload = {"shares": [_share_payload(agent_id, "@bob:mindroom.chat", "@alice:mindroom.chat")]}
    expected = {
        "connections": [],
        "desktop_pairing_shares": [{"user_id": agent_id, "agent_name": "lark_blue", "namespace": namespace}],
        "desktop_pairing_grants": [] if namespace else [agent_id],
    }
    real_client = httpx.AsyncClient
    audience_binding = True
    calls: list[str] = []

    def matrix(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "matrix.example.test"
        calls.append(request.url.path)
        if request.url.path == "/_matrix/client/versions":
            return httpx.Response(200, json={"unstable_features": {"io.mindroom.openid_audience": audience_binding}})
        assert request.url.path == "/_matrix/federation/v1/openid/userinfo"
        params = request.url.params
        assert set(params) == {"io.mindroom.audience", "access_token"}  # No human-only room check.
        assert params["io.mindroom.audience"] == _SHARE_AUDIENCE
        match params["access_token"]:
            case "example-proof":
                return httpx.Response(200, json={"sub": agent_id})
            case "wrong-subject":
                return httpx.Response(200, json={"sub": "@mindroom_unrelated:mindroom.chat"})
            case _:
                return httpx.Response(401)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(matrix), **kw))
    with TestClient(app) as client:
        link = _pair_local_client(client)
        headers = _linked_headers(link)
    _set_connection_namespace(path, link["client_id"], namespace)
    with TestClient(app) as client:
        assert client.put(_SHARES_URL, headers=headers, json=payload).status_code == 204
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json() == expected
        assert client.get(_CONNECTIONS_URL, headers=ALICE_OPENID_HEADERS).json()["desktop_pairing_shares"] == []
        assert _check_agents(client, [username], BOB_OPENID_HEADERS).json() == {"owned_usernames": []}
        assert _check_agents(client, [username]).json() == {"owned_usernames": [username]}
        assert set(_stored_rows(path, "desktop_pairing_shares")[0]) == {
            "connection_id",
            "namespace",
            "user_id",
            "recipient_id",
            "expires_at",
        }
        # The first entry may already have passed proof validation; the second failure rejects the whole replacement.
        other_agent = f"@mindroom_wren{f'_{namespace}' if namespace else ''}:mindroom.chat"
        rejected = {
            "shares": [
                _share_payload(agent_id, "@new:mindroom.chat"),
                _share_payload(other_agent, proof="wrong-subject"),
            ],
        }
        assert client.put(_SHARES_URL, headers=headers, json=rejected).status_code == 403
        assert (
            client.put(
                _SHARES_URL,
                headers=headers,
                json={"shares": [_share_payload(agent_id, proof="expired")]},
            ).status_code
            == 403
        )
        audience_binding = False
        assert client.put(_SHARES_URL, headers=headers, json=payload).status_code == 503
        audience_binding = True
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json() == expected

    with TestClient(app) as client:
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json() == expected
        clock.advance(timedelta(minutes=6))
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_shares"] == []
        assert client.put(_SHARES_URL, headers=headers, json=payload).status_code == 204
        call_count = len(calls)
        assert client.put(_SHARES_URL, headers=headers, json={"shares": []}).status_code == 204
        assert len(calls) == call_count
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_shares"] == []
        assert client.put(_SHARES_URL, headers=headers, json=payload).status_code == 204
        url = f"{_CONNECTIONS_URL}/{link['client_id']}"
        assert client.delete(url, headers=ALICE_OPENID_HEADERS).status_code == 200
        assert client.put(_SHARES_URL, headers=headers, json=payload).status_code == 403
        assert client.get(_CONNECTIONS_URL, headers=BOB_OPENID_HEADERS).json()["desktop_pairing_shares"] == []


@pytest.mark.parametrize(
    ("localpart", "namespace", "recipients", "status"),
    [
        ("mindroom_router", "", [], 403),
        ("mindroom_router_ab12cd34", "ab12cd34", [], 403),
        ("mindroom_wren_ab12cd34", "", [], 403),
        ("mindroom_wren_retired", "", [], 403),
        ("mindroom_wren_ab12cd34", "bc23de45", [], 403),
        ("mindroom_wren", "ab12cd34", [], 403),
        ("mindroom_wren", "", ["@bob:example.org"], 422),
        ("mindroom_wren", "", ["@bob*:mindroom.chat"], 422),
        ("mindroom_wren", "", ["@mindroom_lark:mindroom.chat"], 422),
        ("mindroom_wren", "", ["@bob:mindroom.chat"] * 2, 422),
    ],
)
def test_desktop_share_rejects_out_of_scope_names_before_proof_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    localpart: str,
    namespace: str,
    recipients: list[str],
    status: int,
) -> None:
    """Exemption is literal; even a valid proof cannot move an account outside its connection scope."""
    _patch_openid_auth(monkeypatch)
    path = tmp_path / "state.sqlite3"
    app = provisioning.create_app(_service_config(path))
    with TestClient(app) as client:
        link = _pair_local_client(client)
    _set_connection_namespace(path, link["client_id"], namespace)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO claimed_namespaces VALUES (?, ?)", ("retired", "@other:mindroom.chat"))

    async def unexpected_proof(*_: object) -> None:
        pytest.fail("request must not reach Matrix proof verification")

    monkeypatch.setattr(provisioning, "_verify_desktop_share_proofs", unexpected_proof)
    with TestClient(app) as client:
        payload = {"shares": [_share_payload(f"@{localpart}:mindroom.chat", *recipients)]}
        assert client.put(_SHARES_URL, headers=_linked_headers(link), json=payload).status_code == status


def test_desktop_share_bounds_and_redacts_even_invalid_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation, size and rate failures don't reach the verifier or echo any proof."""
    _patch_openid_auth(monkeypatch)
    with TestClient(provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))) as client:
        link = _pair_local_client(client)
        headers = _linked_headers(link)
        share = _share_payload(f"@mindroom_wren_{link['namespace']}:mindroom.chat")
        invalid = [
            ({"shares": [{**share, "openid_token": {"bad": "example-proof"}}]}, 422),
            ({"shares": [{**share, "unexpected": "example-proof"}]}, 422),
            ({"shares": [share, share]}, 422),
            ({"shares": [share] * 17}, 422),
            ({"shares": [{**share, "openid_token": "example-proof" * 20000}]}, 413),
        ]
        for payload, status in invalid:
            result = client.put(_SHARES_URL, headers=headers, json=payload)
            assert result.status_code == status
            assert "example-proof" not in result.text
        for _ in range(5):
            assert client.put(_SHARES_URL, headers=headers, json={"shares": []}).status_code == 204
        assert client.put(_SHARES_URL, headers=headers, json={"shares": []}).status_code == 429


def test_desktop_share_revocation_during_matrix_proof_cannot_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proof work must release the service lock; a concurrent revocation wins before the commit."""
    _patch_openid_auth(monkeypatch)
    app = provisioning.create_app(_service_config(tmp_path / "state.sqlite3"))
    with TestClient(app) as client:
        link = _pair_local_client(client)

        async def matrix_proof(*_: object) -> None:
            async with (
                asyncio.timeout(3),
                httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="https://provision.example.test") as api,
            ):
                response = await api.delete(f"{_CONNECTIONS_URL}/{link['client_id']}", headers=ALICE_OPENID_HEADERS)
                assert response.status_code == 200

        monkeypatch.setattr(provisioning, "_verify_desktop_share_proofs", matrix_proof)
        response = client.put(
            _SHARES_URL,
            headers=_linked_headers(link),
            json={"shares": [_share_payload(f"@mindroom_wren_{link['namespace']}:mindroom.chat")]},
        )
        assert response.status_code == 403
        assert _stored_rows(tmp_path / "state.sqlite3", "desktop_pairing_shares") == []
