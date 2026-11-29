"""Matrix OIDC bridge for tenant homeserver login."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from backend.routes import matrix_oidc, sso
from backend.services import provisioner_service
from backend.services.members_service import invite_instance_member, remove_instance_member
from main import app
from tests.fake_supabase import FakeSupabase


def _test_private_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


def _patch_oidc(monkeypatch):
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_ENABLED", True)
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_CLIENT_ID", "mindroom-matrix")
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_CLIENT_SECRET", "client-secret")
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_PRIVATE_KEY", _test_private_key())
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_KEY_ID", "test-key")
    monkeypatch.setattr(matrix_oidc, "PLATFORM_DOMAIN", "mindroom.chat")
    monkeypatch.setattr(sso, "PLATFORM_DOMAIN", "mindroom.chat")
    monkeypatch.setattr(sso, "INSTANCE_BASE_DOMAIN", "mindroom.chat")
    return matrix_oidc


def test_matrix_oidc_discovery_advertises_platform_issuer(monkeypatch) -> None:
    _patch_oidc(monkeypatch)
    client = TestClient(app)

    response = client.get("/matrix-oidc/.well-known/openid-configuration", headers={"host": "api.mindroom.chat"})

    assert response.status_code == 200
    body = response.json()
    assert body["issuer"] == "https://api.mindroom.chat/matrix-oidc"
    assert body["authorization_endpoint"] == "https://api.mindroom.chat/matrix-oidc/authorize"
    assert body["token_endpoint_auth_methods_supported"] == ["client_secret_basic", "client_secret_post"]
    assert body["id_token_signing_alg_values_supported"] == ["RS256"]


def test_matrix_oidc_authorize_redirects_anonymous_users_to_platform_login(monkeypatch) -> None:
    _patch_oidc(monkeypatch)
    client = TestClient(app)
    params = {
        "response_type": "code",
        "client_id": "mindroom-matrix",
        "redirect_uri": "https://1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "scope": "openid profile email",
        "state": "state-123",
        "nonce": "nonce-123",
    }

    response = client.get(
        "/matrix-oidc/authorize", params=params, headers={"host": "api.mindroom.chat"}, follow_redirects=False
    )

    assert response.status_code == 307
    location = response.headers["location"]
    assert location.startswith("https://app.mindroom.chat/auth/login?")
    assert parse_qs(urlparse(location).query)["redirect_to"][0].startswith(
        "https://api.mindroom.chat/matrix-oidc/authorize?"
    )


@pytest.mark.parametrize(("callback_client", "status"), [("tenant-matrix", 307), ("mindroom-matrix", 400)])
def test_matrix_oidc_callback_names_the_configured_client(monkeypatch, callback_client: str, status: int) -> None:
    """Tuwunel's callback path ends in the client ID, so only the configured client's callback gets a code."""
    matrix_oidc = _patch_oidc(monkeypatch)
    monkeypatch.setattr(matrix_oidc, "MATRIX_OIDC_CLIENT_ID", "tenant-matrix")
    client = TestClient(app)

    response = client.get(
        "/matrix-oidc/authorize",
        params={
            "response_type": "code",
            "client_id": "tenant-matrix",
            "redirect_uri": f"https://1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/{callback_client}",
            "scope": "openid",
            "state": "state-123",
        },
        headers={"host": "api.mindroom.chat"},
        follow_redirects=False,
    )

    assert response.status_code == status


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "http://1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "https://01.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "https://1.matrix.mindroom.chat:8448/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "https://user@1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "https://1.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
        "https://1.matrix.mindroom.chat/other",
        "https://1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/other-client",
        "https://1.matrix.mindroom.chat/_synapse/client/oidc/callback",
        "https://[::1/_matrix/client/unstable/login/sso/callback/mindroom-matrix",
    ],
)
def test_matrix_oidc_authorize_rejects_non_instance_callbacks(monkeypatch, redirect_uri: str) -> None:
    """Codes are only issued to the canonical Tuwunel callback for this client on one instance's Matrix host."""
    _patch_oidc(monkeypatch)
    client = TestClient(app)

    response = client.get(
        "/matrix-oidc/authorize",
        params={
            "response_type": "code",
            "client_id": "mindroom-matrix",
            "redirect_uri": redirect_uri,
            "scope": "openid",
            "state": "state-123",
        },
        headers={"host": "api.mindroom.chat"},
        follow_redirects=False,
    )

    assert response.status_code == 400


_CALLBACK = "https://1.matrix.mindroom.chat/_matrix/client/unstable/login/sso/callback/mindroom-matrix"


@pytest.fixture
def oidc_workspace(monkeypatch):
    monkeypatch.setattr("backend.services.members_service.INSTANCE_MATRIX_OIDC_ENABLED", "true")
    matrix_oidc = _patch_oidc(monkeypatch)
    owner = {"id": "owner", "email": "_Alice=Ops@Example.com", "status": "active"}
    guest = {"id": "guest", "email": "guest@example.com", "status": "active"}
    sb = FakeSupabase(
        {
            "instances": [
                {
                    "instance_id": 1,
                    "subscription_id": "sub",
                    "account_id": "owner",
                    "multi_user_ready_at": "2026-11-28T00:00:00Z",
                }
            ],
            "accounts": [owner, guest],
            "subscriptions": [{"id": "sub", "tier": "hobby", "status": "active"}],
        }
    )
    user = {
        "user_id": "owner",
        "account_id": "owner",
        "email": owner["email"],
        "email_confirmed": True,
        "account": {"full_name": "Alice Example"},
    }
    monkeypatch.setattr(sso, "verify_user", AsyncMock(return_value=user))
    monkeypatch.setattr(matrix_oidc, "ensure_supabase", lambda: sb)

    def get_current_auth_user(account_id):
        account = sb.row("accounts", id=account_id)
        return SimpleNamespace(user=SimpleNamespace(email=account["email"], email_confirmed_at="confirmed"))

    monkeypatch.setattr(sb.auth.admin, "get_user_by_id", get_current_auth_user, raising=False)
    client = TestClient(app, headers={"host": "api.mindroom.chat"})
    client.cookies.set(sso.SSO_COOKIE_NAME, "supabase-access-token")
    return client, sb, user


def _authorize(client):
    return client.get(
        "/matrix-oidc/authorize",
        params={
            "response_type": "code",
            "client_id": "mindroom-matrix",
            "redirect_uri": _CALLBACK,
            "scope": "openid profile email",
            "state": "state-123",
            "nonce": "nonce-123",
        },
        follow_redirects=False,
    )


def _code(client):
    response = _authorize(client)
    assert response.status_code == 307, response.text
    redirect = urlparse(response.headers["location"])
    assert redirect.scheme == "https"
    assert redirect.netloc == "1.matrix.mindroom.chat"
    query = parse_qs(redirect.query)
    assert query["state"] == ["state-123"]
    return query["code"][0]


def _exchange(client, code):
    return client.post(
        "/matrix-oidc/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": _CALLBACK,
            "client_id": "mindroom-matrix",
            "client_secret": "client-secret",
        },
    )


def _claims(client):
    response = _exchange(client, _code(client))
    assert response.status_code == 200, response.text
    return jwt.decode(response.json()["id_token"], options={"verify_signature": False})


def _invite_guest(sb, user, *, email_confirmed=True):
    member = invite_instance_member(sb, instance_id=1, owner_account_id="owner", email="guest@example.com")
    user.update(user_id="guest", account_id="guest", email="Guest@EXAMPLE.COM", email_confirmed=email_confirmed)
    return member


def test_matrix_oidc_owner_keeps_frozen_legacy_identity_without_multi_user_readiness(oidc_workspace) -> None:
    client, sb, user = oidc_workspace
    sb.row("instances", instance_id=1)["multi_user_ready_at"] = None
    assert _claims(client)["preferred_username"] == "=5falice=3dops"

    user.update(email="renamed@example.com", email_confirmed=False)
    sb.row("accounts", id="owner")["email"] = user["email"]
    response = _exchange(client, _code(client))
    assert response.status_code == 200
    tokens = response.json()
    claims = jwt.decode(tokens["id_token"], options={"verify_signature": False})
    assert claims["iss"] == "https://api.mindroom.chat/matrix-oidc"
    assert claims["aud"] == "mindroom-matrix"
    assert claims["sub"] == "owner"
    assert claims["email"] == "renamed@example.com"
    assert claims["email_verified"] is False
    assert claims["preferred_username"] == "=5falice=3dops"
    assert claims["name"] == "Alice Example"
    assert claims["nonce"] == "nonce-123"

    userinfo = client.get("/matrix-oidc/userinfo", headers={"authorization": f"Bearer {tokens['access_token']}"})
    assert userinfo.status_code == 200
    assert userinfo.json()["preferred_username"] == "=5falice=3dops"
    assert userinfo.json()["email_verified"] is False


def test_matrix_oidc_claims_email_invite_only_when_confirmed_and_ready(oidc_workspace) -> None:
    client, sb, user = oidc_workspace
    member = _invite_guest(sb, user, email_confirmed=False)
    row = sb.row("instance_members", id=member["id"])
    assert _authorize(client).status_code == 403
    assert row["status"] == "invited"
    assert row.get("account_id") is None

    user["email_confirmed"] = True
    instance = sb.row("instances", instance_id=1)
    ready_at = instance.pop("multi_user_ready_at")
    assert _authorize(client).status_code == 403
    instance["multi_user_ready_at"] = ready_at

    code = _code(client)
    code_claims = jwt.decode(code, options={"verify_signature": False})
    assert code_claims["member_id"] == member["id"]
    assert code_claims["user_email_confirmed"] is True
    assert row["status"] == "invited"
    exchanged = _exchange(client, code)
    assert exchanged.status_code == 200
    assert row["status"] == "active"
    assert row["joined_at"]
    assert row["account_id"] == "guest"
    user.update(email="renamed@example.com", email_confirmed=False)
    assert _claims(client)["preferred_username"] == member["matrix_localpart"]


@pytest.mark.asyncio
async def test_matrix_oidc_uninstall_removes_guest_access_after_reprovision(oidc_workspace, monkeypatch) -> None:
    client, sb, user = oidc_workspace
    instance = sb.row("instances", instance_id=1)
    instance.update(status="running", api_url="https://1.api.example.test")
    old_ready_at = instance["multi_user_ready_at"]
    active = _invite_guest(sb, user)
    assert _claims(client)["preferred_username"] == active["matrix_localpart"]
    active_user = user.copy()

    pending = {"id": "pending", "email": "pending@example.com", "status": "active"}
    sb.tables["accounts"].append(pending)
    invite_instance_member(sb, instance_id=1, owner_account_id="owner", email=pending["email"])
    user.update(user_id=pending["id"], account_id=pending["id"], email=pending["email"])
    assert _authorize(client).status_code == 307

    owner = sb.row("instance_members", instance_id=1, role="owner").copy()
    sb.tables["instances"].append({**instance, "instance_id": 2, "subscription_id": "other-sub", "account_id": "guest"})
    sb.tables["subscriptions"].append({"id": "other-sub", "tier": "hobby", "status": "active"})
    other = invite_instance_member(sb, instance_id=2, owner_account_id="guest", email=pending["email"])
    other_row = sb.row("instance_members", id=other["id"]).copy()

    monkeypatch.setattr("backend.deps.supabase", sb)
    monkeypatch.setattr(provisioner_service, "run_helm", AsyncMock(return_value=(0, "", "")))
    monkeypatch.setattr(provisioner_service, "run_kubectl", AsyncMock(return_value=(0, "", "")))
    assert (await provisioner_service.uninstall_instance(1))["success"]
    assert instance["status"] == "deprovisioned"
    assert instance["multi_user_ready_at"] is None
    assert sb.table("instance_members").select("*").eq("instance_id", 1).execute().data == [owner]
    assert sb.row("instance_members", id=other["id"]) == other_row

    # A fresh deployment passes the room-policy check and gets a new readiness stamp.
    instance["status"] = "provisioning"
    monkeypatch.setattr(provisioner_service, "_confirm_multi_user_rooms_ready", AsyncMock(return_value=True))
    await provisioner_service._record_running(sb, "1", instance["api_url"])
    assert instance["status"] == "running"
    assert instance["multi_user_ready_at"] not in (None, old_ready_at)
    assert _authorize(client).status_code == 403
    user.update(active_user)
    assert _authorize(client).status_code == 403


@pytest.mark.parametrize("reinvite", [False, True])
def test_matrix_oidc_revocation_invalidates_in_flight_code(oidc_workspace, reinvite) -> None:
    client, sb, user = oidc_workspace
    member = _invite_guest(sb, user)
    assert _claims(client)["email_verified"] is True
    code = _code(client)
    remove_instance_member(sb, instance_id=1, owner_account_id="owner", member_id=member["id"])
    assert _authorize(client).status_code == 403
    if reinvite:
        invite_instance_member(sb, instance_id=1, owner_account_id="owner", email="guest@example.com")
        assert _authorize(client).status_code == 307
    response = _exchange(client, code)
    assert response.status_code == 403
    assert set(response.json()) == {"detail"}


@pytest.mark.parametrize("already_joined", [False, True])
def test_matrix_oidc_downgrade_blocks_member_but_not_owner(oidc_workspace, already_joined) -> None:
    client, sb, user = oidc_workspace
    _invite_guest(sb, user)
    if already_joined:
        _claims(client)
    code = _code(client)
    sb.row("subscriptions", id="sub")["tier"] = "byok"
    assert _authorize(client).status_code == 403
    response = _exchange(client, code)
    assert response.status_code == 403
    assert set(response.json()) == {"detail"}
    user.update(user_id="owner", account_id="owner")
    assert _claims(client)["sub"] == "owner"


@pytest.mark.parametrize("same_account", [True, False])
def test_matrix_oidc_reinvite_requires_current_email_and_preserves_mxid_reservation(oidc_workspace, same_account):
    client, sb, user = oidc_workspace
    member = _invite_guest(sb, user)
    assert _claims(client)["preferred_username"] == "guest"
    remove_instance_member(sb, instance_id=1, owner_account_id="owner", member_id=member["id"])
    old = sb.row("instance_members", id=member["id"])
    joined_at = old["joined_at"]
    reinvited = invite_instance_member(sb, instance_id=1, owner_account_id="owner", email="guest@example.com")
    assert reinvited["id"] != member["id"]
    assert reinvited["status"] == "invited"
    assert reinvited["account_id"] is None
    assert reinvited["matrix_localpart"] == "guest_2"
    assert old["status"] == "revoked"

    user["email_confirmed"] = False
    assert _authorize(client).status_code == 403
    user["email_confirmed"] = True
    code_before_rename = _code(client)
    user["email"] = "renamed@example.com"
    sb.row("accounts", id="guest")["email"] = user["email"]
    assert _authorize(client).status_code == 403
    assert _exchange(client, code_before_rename).status_code == 403

    if same_account:
        pending = invite_instance_member(sb, instance_id=1, owner_account_id="owner", email=user["email"])
        assert pending["matrix_localpart"] == "renamed"
        assert pending["account_id"] is None
    else:
        sb.tables["accounts"].append({"id": "new", "email": "guest@example.com", "status": "active"})
        user.update(account_id="new", user_id="new", email=" Guest@EXAMPLE.COM ")
        pending = reinvited

    code = _code(client)
    assert old["status"] == "revoked"
    assert "preferred_username" not in jwt.decode(code, options={"verify_signature": False})
    response = _exchange(client, code)
    assert response.status_code == 200, response.text
    tokens = response.json()
    claims = jwt.decode(tokens["id_token"], options={"verify_signature": False})
    mxid_localpart = "guest" if same_account else "guest_2"
    assert claims["preferred_username"] == mxid_localpart
    assert claims["sub"] == user["user_id"]
    info = client.get("/matrix-oidc/userinfo", headers={"authorization": f"Bearer {tokens['access_token']}"})
    assert info.json()["preferred_username"] == mxid_localpart
    active = sb.row("instance_members", matrix_localpart=mxid_localpart)
    assert active["account_id"] == user["account_id"]
    assert active["status"] == "active"
    assert old["matrix_localpart"] == "guest"
    assert old["account_id"] == "guest"
    if same_account:
        assert active["id"] == old["id"]
        assert active["joined_at"] == joined_at
        assert active["invited_email"] == "renamed@example.com"
        assert active["revoked_at"] is None
        assert not any(row["id"] == pending["id"] for row in sb.tables["instance_members"])
    else:
        assert active["id"] == pending["id"]
        assert old["status"] == "revoked"
