"""Exercise the Google relay through browser callbacks and OAuth token grants."""

import base64
import hmac
import logging
import time
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from backend.services import provisioner_service
from main import app
from tests.fake_supabase import FakeSupabase

_PATH = "/oauth/google"
_CLIENT_ID = "shared-google-client"
_CALENDAR = "https://www.googleapis.com/auth/calendar.events"
_PROVIDERS = ["google_calendar", "google_docs", "google_sheets", "google_tasks"]


def _active_instances():
    return FakeSupabase({"instances": [{"instance_id": iid, "status": "running"} for iid in (12, 34, 101, 102)]})


def _assert_oauth_error(response, status, code):
    assert response.status_code == status
    assert response.json()["error"] == code
    assert response.headers["cache-control"] == "no-store"


def _relay_key(iid):
    digest = hmac.digest(
        provisioner_service.instance_platform_sso_secret(iid).encode(),
        b"mindroom.platform_google_oauth_relay.v1",
        "sha256",
    )
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def _secret(iid):
    return f"mr1.{iid}.{_relay_key(iid)}"


def _state(kid="12", signing_iid="12", algorithm="HS256", **overrides):
    now = int(time.time())
    claims = {
        "typ": "platform_google_oauth_state",
        "aud": "platform_google_oauth_callback",
        "iid": kid,
        "pid": "google_calendar",
        "iat": now,
        "exp": now + 300,
        "st": "tenant-state",
        **overrides,
    }
    return jwt.encode(claims, _relay_key(signing_iid), algorithm=algorithm, headers={"kid": kid})


@pytest.fixture
def relay(monkeypatch):
    from backend.routes import google_oauth

    monkeypatch.setattr(google_oauth, "GOOGLE_OAUTH_CLIENT_ID", _CLIENT_ID)
    monkeypatch.setattr(google_oauth, "GOOGLE_OAUTH_CLIENT_SECRET", "platform-only")
    monkeypatch.setattr(google_oauth, "supabase", _active_instances())
    monkeypatch.setattr(google_oauth, "PLATFORM_DOMAIN", "example.test")
    monkeypatch.setattr(google_oauth, "INSTANCE_BASE_DOMAIN", "tenants.example.test")
    monkeypatch.setattr(provisioner_service, "INSTANCE_CREDENTIALS_ENCRYPTION_SECRET", "test-platform-root")
    return TestClient(app, follow_redirects=False), google_oauth


@pytest.fixture
def google(relay, monkeypatch):
    _, route = relay
    upstream = AsyncMock(return_value=httpx.Response(200, json={"access_token": "access", "scope": _CALENDAR}))
    transport = MagicMock(return_value=upstream)
    transport.return_value.__aenter__.return_value.post = upstream
    monkeypatch.setattr(route.httpx, "AsyncClient", transport)
    return upstream, transport


def _code(client):
    response = client.get(f"{_PATH}/callback", params={"state": _state(), "code": "google-code"})
    assert response.status_code == 302
    return parse_qs(urlsplit(response.headers["location"]).query)["code"][0]


def _token(client, value, *, iid="12", field="code", **overrides):
    form = {
        "client_id": _CLIENT_ID,
        "client_secret": _secret(iid),
        "grant_type": "authorization_code" if field == "code" else "refresh_token",
        field: value,
        **overrides,
    }
    return client.post(f"{_PATH}/token", data=form)


@pytest.mark.parametrize("path", [f"{_PATH}/callback?code=raw-code", f"{_PATH}/client", "/health"])
def test_access_logger_filters_relay_paths(path):
    logger = logging.getLogger("uvicorn.access")
    record = logger.makeRecord(
        logger.name, logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d', ("127.0.0.1", "GET", path, "1.1", 200), None
    )
    assert bool(logger.filter(record)) is (path == "/health")


def test_client_metadata_never_returns_a_secret(relay, monkeypatch):
    client, route = relay
    headers = {"Authorization": f"Bearer {_secret('12')}"}
    response = client.get(f"{_PATH}/client", headers=headers)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "client_id": _CLIENT_ID,
        "redirect_uri": "https://api.example.test/oauth/google/callback",
        "token_url": "https://api.example.test/oauth/google/token",
        "allowed_providers": _PROVIDERS,
    }
    for secret in ("broken", f"mr1.012.{_relay_key('012')}", f"mr1.34.{_relay_key('12')}"):
        assert client.get(f"{_PATH}/client", headers={"Authorization": f"Bearer {secret}"}).status_code == 401
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_SECRET", "")
    assert client.get(f"{_PATH}/client", headers=headers).status_code == 503


@pytest.mark.parametrize(
    "state_options",
    [
        {"kid": "012"},
        {"iid": "34"},
        {"signing_iid": "34"},
        {"pid": "google_gmail"},
        {"typ": "wrong"},
        {"aud": "wrong"},
        {"st": ""},
        {"exp": 0},
        {"iat": None},
        {"iat": 1},
        {"exp": 99999999999},
        {"algorithm": "HS384"},
        {"iat": 99999999999, "exp": 100000000000},
    ],
)
def test_callback_verifies_tenant_state(relay, state_options):
    client, _ = relay
    response = client.get(f"{_PATH}/callback", params={"state": _state(**state_options), "code": "google-code"})
    assert response.status_code == 400
    assert "location" not in response.headers


@pytest.mark.parametrize("google_error", [False, True])
def test_callback_seals_code_or_forwards_error(relay, google_error):
    client, _ = relay
    params = {"state": _state(), "code": "google-code"}
    if google_error:
        params["error"] = "access_denied"
    response = client.get(f"{_PATH}/callback", params=params)
    assert response.status_code == 302
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    location = urlsplit(response.headers["location"])
    assert (location.scheme, location.netloc, location.path) == (
        "https",
        "12.tenants.example.test",
        "/api/oauth/google_calendar/callback",
    )
    params = parse_qs(location.query)
    assert params.pop("state") == ["tenant-state"]
    if google_error:
        assert params == {"error": ["access_denied"]}
    else:
        assert params["code"][0].startswith("mr1c.")
        assert "google-code" not in response.headers["location"]


def test_callback_uses_platform_domain_when_instance_base_domain_is_empty(relay, monkeypatch):
    client, route = relay
    monkeypatch.setattr(route, "INSTANCE_BASE_DOMAIN", "")

    response = client.get(f"{_PATH}/callback", params={"state": _state(), "error": "access_denied"})

    assert response.status_code == 302
    assert response.headers["location"] == (
        "https://12.example.test/api/oauth/google_calendar/callback?state=tenant-state&error=access_denied"
    )


@pytest.mark.parametrize(("skew", "status"), [(5, 302), (60, 400)])
def test_callback_bounds_forward_clock_skew(relay, monkeypatch, skew, status):
    client, route = relay
    now = int(time.time())
    monkeypatch.setattr(route.time, "time", lambda: now)
    state = _state(iat=now + skew, exp=now + skew + 300)

    response = client.get(f"{_PATH}/callback", params={"state": state, "error": "access_denied"})

    assert response.status_code == status
    if status == 400:
        assert response.json()["detail"] == "Invalid relay state"
        assert "location" not in response.headers


def test_exchange_and_refresh_round_trip_without_audit_writes(relay, google, monkeypatch):
    client, route = relay
    upstream, transport = google
    sb = _active_instances()
    monkeypatch.setattr(route, "supabase", sb)
    audit = MagicMock(wraps=sb)
    monkeypatch.setattr("backend.middleware.audit_logging.supabase", audit)
    upstream.return_value = httpx.Response(
        200,
        json={
            "access_token": "access",
            "scope": f"openid {_CALENDAR}",
            "refresh_token": "google-refresh",
        },
    )
    code = _code(client)
    _assert_oauth_error(_token(client, code, iid="34"), 400, "invalid_grant")
    response = _token(client, code, code_verifier="pkce", redirect_uri="https://ignored.test")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    handle = response.json()["refresh_token"]
    assert handle.startswith("mr1r.") and "google-refresh" not in response.text
    upstream.assert_awaited_once_with(
        "https://oauth2.googleapis.com/token",
        data={
            "grant_type": "authorization_code",
            "client_id": _CLIENT_ID,
            "client_secret": "platform-only",
            "code": "google-code",
            "code_verifier": "pkce",
            "redirect_uri": "https://api.example.test/oauth/google/callback",
        },
    )
    assert transport.call_args.kwargs["follow_redirects"] is False
    _assert_oauth_error(_token(client, handle, iid="34", field="refresh_token"), 400, "invalid_grant")
    upstream.return_value = httpx.Response(200, json={"access_token": "next", "refresh_token": "rotated"})
    response = _token(client, handle, field="refresh_token", scope="ignored")
    assert response.status_code == 200
    rotated = response.json()["refresh_token"]
    assert rotated.startswith("mr1r.") and rotated != handle
    upstream.assert_awaited_with(
        "https://oauth2.googleapis.com/token",
        data={
            "grant_type": "refresh_token",
            "client_id": _CLIENT_ID,
            "client_secret": "platform-only",
            "refresh_token": "google-refresh",
        },
    )
    assert not audit.table.called
    monkeypatch.setattr(route, "GOOGLE_OAUTH_ALLOWED_PROVIDERS", ("google_docs",))
    _assert_oauth_error(_token(client, rotated, field="refresh_token"), 400, "invalid_grant")
    assert upstream.await_count == 2


@pytest.mark.parametrize("field", ["code", "refresh_token"])
def test_token_rejects_raw_handles_and_conflicting_auth(relay, google, field):
    client, _ = relay
    upstream, _ = google
    _assert_oauth_error(_token(client, "raw-google-credential", field=field), 400, "invalid_grant")
    form = f"client_id={_CLIENT_ID}&client_secret={_secret('12')}&grant_type=authorization_code&code=raw"
    for extra, headers in [
        ("&client_secret=duplicated", {}),
        ("&client_id=duplicated", {}),
        ("", {"Authorization": "Basic eDph"}),
    ]:
        response = client.post(
            f"{_PATH}/token",
            content=form + extra,
            headers={"Content-Type": "application/x-www-form-urlencoded", **headers},
        )
        assert response.status_code in {400, 401}
    _assert_oauth_error(_token(client, "raw", client_secret=f"mr1.12.{_relay_key('34')}"), 401, "invalid_client")
    _assert_oauth_error(_token(client, "raw", client_id="different-client"), 401, "invalid_client")
    assert not upstream.called


@pytest.mark.parametrize(
    "scope", [None, "", "https://www.googleapis.com/auth/gmail.modify", "https://www.googleapis.com/auth/drive"]
)
def test_google_scope_is_checked_before_releasing_tokens(relay, google, scope):
    client, _ = relay
    upstream, _ = google
    code = _code(client)
    upstream.return_value = httpx.Response(
        200, json={"access_token": "access", "scope": _CALENDAR, "refresh_token": "google-refresh"}
    )
    handle = _token(client, code).json()["refresh_token"]
    upstream.return_value = httpx.Response(
        200, json={"access_token": "secret", "refresh_token": "secret", "scope": scope}
    )
    exchange = _token(client, code)
    refreshed = _token(client, handle, field="refresh_token")
    _assert_oauth_error(exchange, 403, "invalid_scope")
    _assert_oauth_error(refreshed, 400, "invalid_grant")
    assert "secret" not in exchange.text and "secret" not in refreshed.text


@pytest.mark.parametrize("fields", [{}, {"access_token": ""}, {"access_token": " \t"}, {"access_token": 123}])
def test_google_success_without_a_usable_access_token_is_not_forwarded(relay, google, fields):
    client, _ = relay
    upstream, _ = google
    upstream.return_value = httpx.Response(200, json={"scope": _CALENDAR, **fields})
    response = _token(client, _code(client))
    _assert_oauth_error(response, 502, "temporarily_unavailable")
    assert response.json()["error_description"] == "Invalid Google token response"


def test_token_permanently_rejects_missing_instance(relay, google, monkeypatch):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    monkeypatch.setattr(route, "supabase", FakeSupabase({"instances": []}))
    response = _token(client, code)
    _assert_oauth_error(response, 400, "invalid_grant")
    assert response.json()["error_description"] == "Instance no longer available"
    assert not upstream.called


@pytest.mark.parametrize(
    "status", [None, "", "provisioning", "restarting", "stopped", "deprovisioned", "failed", "error"]
)
def test_token_checks_nonterminal_instance_status_before_using_google(relay, google, monkeypatch, status):
    client, route = relay
    upstream, _ = google
    monkeypatch.setattr(route, "supabase", FakeSupabase({"instances": [{"instance_id": 12, "status": status}]}))
    response = _token(client, _code(client))
    if status == "restarting":
        assert response.status_code == 200
        upstream.assert_awaited_once()
    else:
        _assert_oauth_error(response, 503, "temporarily_unavailable")
        assert not upstream.called


def test_stopped_instance_can_refresh_same_grant_after_resume(relay, google):
    client, route = relay
    upstream, _ = google
    upstream.return_value = httpx.Response(
        200, json={"access_token": "access", "scope": _CALENDAR, "refresh_token": "rt"}
    )
    issued = _token(client, _code(client))
    assert issued.status_code == 200
    handle = issued.json()["refresh_token"]

    upstream.reset_mock()
    route.instances_data.update_instance(route.supabase, 12, {"status": "stopped"})
    _assert_oauth_error(_token(client, handle, field="refresh_token"), 503, "temporarily_unavailable")
    upstream.assert_not_awaited()

    route.instances_data.update_instance(route.supabase, 12, {"status": "running"})
    upstream.return_value = httpx.Response(200, json={"access_token": "refreshed"})
    resumed = _token(client, handle, field="refresh_token")
    assert resumed.status_code == 200
    assert resumed.json()["access_token"] == "refreshed"
    upstream.assert_awaited_once()


@pytest.mark.parametrize("unconfigured", [False, True])
def test_token_fails_closed_when_instance_status_unavailable(relay, google, monkeypatch, unconfigured):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    if unconfigured:
        monkeypatch.setattr(route, "supabase", None)
    else:
        monkeypatch.setattr(route.instances_data, "get_instance", MagicMock(side_effect=httpx.ConnectError("offline")))
    response = _token(client, code)
    _assert_oauth_error(response, 503, "temporarily_unavailable")
    assert response.json()["error_description"] == "Instance status check unavailable"
    assert not upstream.called


def test_token_keeps_upstream_outages_distinct_from_invalid_grant(relay, google, monkeypatch):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    upstream.return_value = httpx.Response(400, json={"error": "invalid_grant"})
    _assert_oauth_error(_token(client, code), 400, "invalid_grant")
    # A 5xx is never terminal, even if an intermediary sends an OAuth-looking error body.
    upstream.return_value = httpx.Response(503, json={"error": "invalid_grant"})
    _assert_oauth_error(_token(client, code), 503, "temporarily_unavailable")
    upstream.side_effect = httpx.ConnectError("offline")
    _assert_oauth_error(_token(client, code), 502, "temporarily_unavailable")
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_SECRET", "")
    _assert_oauth_error(_token(client, code), 503, "temporarily_unavailable")


def test_grants_are_bound_to_client_id_and_codes_expire(relay, google, monkeypatch):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_ID", "replacement-client")
    _assert_oauth_error(_token(client, code, client_id="replacement-client"), 400, "invalid_grant")
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_ID", _CLIENT_ID)
    later = time.time() + 301
    monkeypatch.setattr(route.time, "time", lambda: later)
    _assert_oauth_error(_token(client, code), 400, "invalid_grant")
    assert not upstream.called


def test_token_rate_limit_uses_authenticated_instance(relay, monkeypatch):
    from limits import parse

    client, route = relay
    monkeypatch.setattr(route, "_TENANT_LIMIT", parse("1/minute"))
    assert _token(client, "raw", iid="101").status_code == 400
    limited = _token(client, "raw", iid="101")
    assert limited.status_code == 429
    assert limited.headers["cache-control"] == "no-store"
    assert _token(client, "raw", iid="102").status_code == 400
