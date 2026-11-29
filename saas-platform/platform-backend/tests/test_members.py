"""Member management and the invitee's shared-workspaces view."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from backend.deps import verify_user
from backend.services import members_service
from main import app
from tests.fake_supabase import FakeSupabase

OWNER = "00000000-0000-0000-0000-000000000001"
GUEST = "00000000-0000-0000-0000-000000000002"
MEMBERS = "/my/instances/42/members"


@pytest.fixture
def workspace(monkeypatch):
    monkeypatch.setattr(members_service, "INSTANCE_MATRIX_OIDC_ENABLED", "true")
    sb = FakeSupabase(
        {
            "accounts": [
                {"id": OWNER, "email": "owner@example.com", "status": "active"},
                {"id": GUEST, "email": "guest@example.com", "status": "active"},
            ],
            "instances": [
                {
                    "instance_id": 42,
                    "name": "Workspace",
                    "account_id": OWNER,
                    "subscription_id": "sub",
                    "status": "running",
                    "frontend_url": "https://42.example.com",
                    "multi_user_ready_at": datetime.now(UTC).isoformat(),
                }
            ],
            "subscriptions": [{"id": "sub", "tier": "hobby", "status": "active"}],
        }
    )
    user = {"account_id": OWNER, "email": "owner@example.com", "email_confirmed": True}
    monkeypatch.setattr("backend.deps.supabase", sb)
    monkeypatch.setitem(app.dependency_overrides, verify_user, lambda: user)
    return TestClient(app), sb, user


def test_manage_invites_and_seats(workspace, monkeypatch):
    client, sb, _ = workspace
    monkeypatch.setattr(members_service, "INSTANCE_BASE_DOMAIN", "example.com")
    chat_login_url = "https://chat.mindroom.chat/login/https%3A%2F%2F42.matrix.example.com/?addAccount=1"
    listed = client.get(MEMBERS).json()
    assert listed["active_seats"] == listed["seats_used"] == 1
    assert listed["max_members"] == 5
    assert listed["chat_login_url"] == chat_login_url
    owner = listed["members"][0]
    assert owner["role"] == "owner"
    assert client.delete(f"{MEMBERS}/{owner['id']}").status_code == 400
    assert client.post(MEMBERS, json={"email": "not-an-email"}).status_code == 422

    for email, localpart in [
        (" Mindroom_Ops@EXAMPLE.COM ", "u.mindroom_ops"),
        ("mind@example.com", "u.mind"),
        ("alex@example.com", "alex"),
        ("alex@example.org", "alex_2"),
    ]:
        response = client.post(MEMBERS, json={"email": email})
        assert response.status_code == 200, response.text
        member = response.json()
        assert member["invited_email"] == email.strip().lower()
        assert member["matrix_localpart"] == localpart
        assert member["chat_login_url"] == chat_login_url
    assert client.get(MEMBERS).json()["seats_used"] == 5
    assert client.post(MEMBERS, json={"email": "extra@example.com"}).status_code == 403

    original = sb.row("instance_members", matrix_localpart="alex")
    assert client.delete(f"{MEMBERS}/{original['id']}").json()["active_session_warning"] is None
    assert original not in sb.tables["instance_members"]
    replacement = client.post(MEMBERS, json={"email": "alex@example.net"}).json()
    assert replacement["matrix_localpart"] == "alex"
    assert replacement["id"] != original["id"]


def test_lapsed_owner_can_manage_existing_members_but_not_invite(workspace):
    client, sb, _ = workspace
    active = client.post(MEMBERS, json={"email": "guest@example.com"}).json()["id"]
    sb.row("instance_members", id=active).update(
        status="active", account_id=GUEST, joined_at=datetime.now(UTC).isoformat()
    )
    pending = client.post(MEMBERS, json={"email": "pending@example.com"}).json()["id"]
    sb.row("subscriptions", id="sub")["status"] = "cancelled"
    instance = sb.row("instances", instance_id=42)
    instance["status"] = "stopped"

    listed = client.get(MEMBERS)
    assert listed.status_code == 200, listed.text
    assert {row["id"]: row["status"] for row in listed.json()["members"] if row["role"] == "member"} == {
        active: "active",
        pending: "invited",
    }
    assert client.post(MEMBERS, json={"email": "another@example.com"}).status_code == 402
    assert client.delete(f"{MEMBERS}/{active}").json()["message"] == "Member revoked"
    assert client.delete(f"{MEMBERS}/{pending}").json()["message"] == "Invite removed"
    assert sb.row("instance_members", id=active)["status"] == "revoked"
    assert all(row["id"] != pending for row in sb.tables["instance_members"])

    instance["status"] = "deprovisioned"
    assert client.get(MEMBERS).status_code == 403
    assert client.delete(f"{MEMBERS}/{active}").status_code == 403


def test_invite_retries_if_localpart_is_taken_after_allocation(workspace, monkeypatch):
    client, _, _ = workspace
    assert client.post(MEMBERS, json={"email": "alex@example.com"}).status_code == 200
    allocate = members_service.allocate_member_localpart
    candidates = iter(["alex"])

    def stale_once(sb, *, instance_id, email):
        return next(candidates, None) or allocate(sb, instance_id=instance_id, email=email)

    monkeypatch.setattr(members_service, "allocate_member_localpart", stale_once)
    response = client.post(MEMBERS, json={"email": "alex@example.org"})
    assert response.status_code == 200, response.text
    assert response.json()["matrix_localpart"] == "alex_2"


def test_reinvite_after_email_handover_exposes_only_fresh_pending_identity(workspace):
    client, sb, user = workspace
    member = client.post(MEMBERS, json={"email": "guest@example.com"}).json()
    stored = sb.row("instance_members", id=member["id"])
    stored.update(status="active", account_id=GUEST, joined_at=datetime.now(UTC).isoformat())
    assert client.delete(f"{MEMBERS}/{member['id']}").json()["active_session_warning"] == (
        "Future MindRoom OIDC sign-ins are blocked immediately. "
        "This does not terminate existing Matrix sessions or disable any local Matrix password they set. "
        "Ban them from shared rooms (including #lobby) in MindRoom Chat; kicking alone lets them rejoin public rooms. "
        "On workspaces with personal agents, they can still use an existing session to access their private Mind "
        "and spend the workspace's model budget until you remove or disable personal agents or reset the instance."
    )
    sb.row("accounts", id=GUEST)["email"] = "renamed@example.com"

    response = client.post(MEMBERS, json={"email": "guest@example.com"})
    assert response.status_code == 200, response.text
    pending = response.json()
    assert pending["id"] != member["id"]
    assert pending["status"] == "invited"
    assert pending["account_id"] is None
    assert pending["matrix_localpart"] == "guest_2"
    assert [row["id"] for row in client.get(MEMBERS).json()["members"] if row["status"] == "invited"] == [pending["id"]]
    assert stored["status"] == "revoked"
    assert stored["account_id"] == GUEST

    owner = user.copy()
    user.update(account_id=GUEST, email="renamed@example.com")
    assert client.get("/my/memberships").json() == {"memberships": []}
    new_holder = "00000000-0000-0000-0000-000000000003"
    sb.tables["accounts"].append({"id": new_holder, "email": "guest@example.com", "status": "active"})
    user.update(account_id=new_holder, email="Guest@EXAMPLE.COM")
    (shared,) = client.get("/my/memberships").json()["memberships"]
    assert shared["membership_status"] == "invited"
    assert shared["matrix_user_id"] == pending["matrix_user_id"] != member["matrix_user_id"]

    user.update(owner)
    assert client.delete(f"{MEMBERS}/{pending['id']}").json()["message"] == "Invite removed"
    assert stored["status"] == "revoked"


def test_shared_workspace_requires_confirmed_email_and_exposes_no_admin_data(workspace):
    client, _, user = workspace
    member = client.post(MEMBERS, json={"email": "guest@example.com"}).json()
    assert client.get("/my/memberships").json() == {"memberships": []}
    user.update(account_id=GUEST, email="Guest@EXAMPLE.COM", email_confirmed=False)
    assert client.get("/my/memberships").json() == {"memberships": []}
    user["email_confirmed"] = True
    memberships = client.get("/my/memberships").json()["memberships"]
    assert memberships == [
        {
            "instance_id": 42,
            "name": "Workspace",
            "status": "running",
            "matrix_server_url": memberships[0]["matrix_server_url"],
            "matrix_localpart": "guest",
            "matrix_user_id": member["matrix_user_id"],
            "role": "member",
            "membership_status": "invited",
        }
    ]
    assert ".matrix." in memberships[0]["matrix_server_url"]
    assert client.get(MEMBERS).status_code == 403
    assert client.post(MEMBERS, json={"email": "extra@example.com"}).status_code == 403
    assert client.delete(f"{MEMBERS}/{member['id']}").status_code == 403


def test_inviting_requires_readiness_and_current_paid_seat_limit(workspace):
    client, sb, _ = workspace
    instance = sb.row("instances", instance_id=42)
    instance["multi_user_ready_at"] = None
    email = {"email": "guest@example.com"}
    assert client.get(MEMBERS).json()["multi_user_ready"] is False
    assert client.post(MEMBERS, json=email).status_code == 403
    instance["multi_user_ready_at"] = datetime.now(UTC).isoformat()
    subscription = sb.row("subscriptions", id="sub")
    subscription["tier"] = "byok"
    assert client.get(MEMBERS).json()["max_members"] == 1
    assert client.post(MEMBERS, json=email).status_code == 403
    subscription.update(tier="enterprise", status="cancelled")
    assert client.post(MEMBERS, json=email).status_code == 402
    subscription["status"] = "active"
    assert client.get(MEMBERS).json()["max_members"] is None
    assert client.post(MEMBERS, json=email).status_code == 200
    sb.row("accounts", id=OWNER)["deleted_at"] = datetime.now(UTC).isoformat()
    assert client.get(MEMBERS).status_code == 403


def test_disabled_instance_oidc_overrides_stamped_readiness(workspace, monkeypatch):
    client, _, user = workspace
    assert client.post(MEMBERS, json={"email": "guest@example.com"}).status_code == 200

    monkeypatch.setattr(members_service, "INSTANCE_MATRIX_OIDC_ENABLED", "false")

    assert client.get(MEMBERS).json()["multi_user_ready"] is False
    assert client.post(MEMBERS, json={"email": "another@example.com"}).status_code == 403
    user.update(account_id=GUEST, email="guest@example.com")
    assert client.get("/my/memberships").json() == {"memberships": []}


@pytest.mark.parametrize(("status", "ready_at"), [("deprovisioned", "now"), ("running", None)])
def test_shared_workspaces_omit_deprovisioned_or_unverified_instances(workspace, status, ready_at):
    client, sb, user = workspace
    assert client.post(MEMBERS, json={"email": "guest@example.com"}).status_code == 200
    sb.row("instances", instance_id=42).update(status=status, multi_user_ready_at=ready_at)
    user.update(account_id=GUEST, email="guest@example.com", email_confirmed=True)
    assert client.get("/my/memberships").json() == {"memberships": []}


def test_member_localpart_truncates_whole_matrix_escapes(workspace):
    _, sb, _ = workspace
    email = "a" * 45 + "+===@example.com"
    allocate = members_service.allocate_member_localpart
    base = allocate(sb, instance_id=42, email=email)
    assert base == "a" * 45 + "+"
    sb.table("instance_members").insert({"instance_id": 42, "matrix_localpart": base}).execute()
    # Force the collision suffix to cut a different escape in the base.
    email = "a" * 45 + "=x@example.com"
    base = allocate(sb, instance_id=42, email=email)
    assert base == "a" * 45 + "=3d"
    sb.table("instance_members").insert({"instance_id": 42, "matrix_localpart": base}).execute()
    assert allocate(sb, instance_id=42, email=email) == "a" * 45 + "_2"


def test_owner_membership_cannot_use_a_row_for_a_different_account(workspace):
    client, sb, _ = workspace
    sb.table("instance_members").insert(
        {"instance_id": 42, "role": "owner", "status": "active", "account_id": GUEST}
    ).execute()
    assert client.get(MEMBERS).status_code == 403
