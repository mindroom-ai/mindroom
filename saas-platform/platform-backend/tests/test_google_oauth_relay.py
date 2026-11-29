"""Exercise the Google relay through browser callbacks and OAuth token grants."""

import base64
import hmac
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
    monkeypatch.setattr(google_oauth, "supabase", None)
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


def test_exchange_and_refresh_round_trip_without_audit_writes(relay, google, monkeypatch):
    client, route = relay
    upstream, transport = google
    sb = FakeSupabase({"instances": [{"instance_id": 12, "status": "running"}]})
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
    assert _token(client, code, iid="34").status_code in {400, 403}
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
    monkeypatch.setattr(route, "supabase", None)
    assert _token(client, handle, iid="34", field="refresh_token").status_code == 400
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
    assert _token(client, rotated, field="refresh_token").status_code == 403
    assert upstream.await_count == 2


@pytest.mark.parametrize("field", ["code", "refresh_token"])
def test_token_rejects_raw_handles_and_conflicting_auth(relay, google, field):
    client, _ = relay
    upstream, _ = google
    assert _token(client, "raw-google-credential", field=field).status_code == 400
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
    assert _token(client, "raw", client_secret=f"mr1.12.{_relay_key('34')}").status_code == 401
    assert not upstream.called


@pytest.mark.parametrize(
    "scope", [None, "", "https://www.googleapis.com/auth/gmail.modify", "https://www.googleapis.com/auth/drive"]
)
def test_google_scope_is_checked_before_releasing_tokens(relay, google, scope):
    client, _ = relay
    upstream, _ = google
    code = _code(client)
    upstream.return_value = httpx.Response(200, json={"scope": _CALENDAR, "refresh_token": "google-refresh"})
    handle = _token(client, code).json()["refresh_token"]
    upstream.return_value = httpx.Response(
        200, json={"access_token": "secret", "refresh_token": "secret", "scope": scope}
    )
    for response in (_token(client, code), _token(client, handle, field="refresh_token")):
        assert response.status_code == 403
        assert "secret" not in response.text


def test_token_checks_instance_lifecycle_and_preserves_upstream_errors(relay, google, monkeypatch):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    monkeypatch.setattr(
        route, "supabase", FakeSupabase({"instances": [{"instance_id": 12, "status": "deprovisioned"}]})
    )
    assert _token(client, code).status_code == 403
    assert not upstream.called
    monkeypatch.setattr(route, "supabase", None)
    for status, body in [(400, {"error": "invalid_grant"}), (503, {"error": "temporarily_unavailable"})]:
        upstream.return_value = httpx.Response(status, json=body)
        response = _token(client, code)
        assert response.status_code == status
        assert response.json() == body
        assert response.headers["cache-control"] == "no-store"


def test_grants_are_bound_to_client_id_and_codes_expire(relay, google, monkeypatch):
    client, route = relay
    upstream, _ = google
    code = _code(client)
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_ID", "replacement-client")
    assert _token(client, code, client_id="replacement-client").status_code == 400
    monkeypatch.setattr(route, "GOOGLE_OAUTH_CLIENT_ID", _CLIENT_ID)
    later = time.time() + 301
    monkeypatch.setattr(route.time, "time", lambda: later)
    assert _token(client, code).status_code == 400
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
