"""Hosted workspace seats and the frozen Matrix identities that occupy them."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from fastapi import HTTPException
from postgrest.exceptions import APIError
from supabase_auth.errors import AuthError

from backend.config import INSTANCE_BASE_DOMAIN, INSTANCE_MATRIX_OIDC_ENABLED, PLATFORM_DOMAIN
from backend.deps import account_is_active
from backend.entitlements import assert_instance_entitlement, subscription_max_members
from backend.services import instances_data
from backend.services.provisioner_service import _env_flag_enabled, matrix_localpart_from_email
from backend.utils.paging import select_all_pages

if TYPE_CHECKING:
    from supabase import Client

_RESERVED = {"mindroom", "mind", "router", "admin", "server", "tuwunel", "conduit", "system", "support"}
_OCCUPIED = ["active", "invited"]
_ACCESS_DENIED = "Instance not found or access denied"
_SEAT_LIMIT = "This workspace has reached its plan seat limit."
_LOCALPART_UNIQUE = "instance_members_instance_id_matrix_localpart_key"


def _first(query: Any) -> dict[str, Any] | None:
    rows = query.limit(1).execute().data
    return rows[0] if rows else None


def _members(sb: Client, instance_id: int | str):
    return sb.table("instance_members").select("*").eq("instance_id", instance_id)


def _truncate_localpart(localpart: str, length: int) -> str:
    return re.sub(r"=[0-9a-f]?\Z", "", localpart[:length])


def allocate_member_localpart(sb: Client, *, instance_id: int | str, email: str) -> str:
    """Find an unused, non-reserved localpart; the insert must still handle races."""
    base = matrix_localpart_from_email(email)
    if base.startswith("mindroom_") or base in _RESERVED:
        base = f"u.{base}"
    candidate, n = _truncate_localpart(base, 48), 2
    while _first(_members(sb, instance_id).eq("matrix_localpart", candidate)):
        suffix = f"_{n}"
        candidate = _truncate_localpart(base, 48 - len(suffix)) + suffix
        n += 1
    return candidate


def ensure_owner_member(
    sb: Client, *, instance_id: int | str, owner_account_id: str, owner_email: str
) -> dict[str, Any]:
    """Freeze an existing owner's MXID, preserving the pre-membership mapping."""

    def find_owner() -> dict[str, Any] | None:
        row = _first(_members(sb, instance_id).eq("role", "owner").eq("status", "active"))
        if row is not None and str(row["account_id"]) != str(owner_account_id):
            raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
        return row

    member = find_owner()
    if member is not None:
        return member
    try:
        return (
            sb.table("instance_members")
            .insert(
                {
                    "instance_id": int(instance_id),
                    "account_id": owner_account_id,
                    "invited_email": owner_email.strip().lower(),
                    "matrix_localpart": matrix_localpart_from_email(owner_email),
                    "role": "owner",
                    "status": "active",
                    "joined_at": datetime.now(UTC).isoformat(),
                }
            )
            .execute()
            .data[0]
        )
    except APIError as exc:
        if exc.code == "23505" and (member := find_owner()) is not None:
            return member
        raise


def _account(sb: Client, account_id: str) -> dict[str, Any]:
    return _first(sb.table("accounts").select("id,email,status,deleted_at").eq("id", account_id)) or {}


def _workspace(
    sb: Client,
    instance_id: int | str,
    action: str,
    *,
    owner_account_id: str | None = None,
    require_entitled: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    instance = instances_data.get_instance(sb, instance_id)
    if (
        not instance
        or instance.get("status") == "deprovisioned"
        or not instance.get("account_id")
        or (owner_account_id is not None and str(instance["account_id"]) != owner_account_id)
    ):
        raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
    owner = _account(sb, instance["account_id"])
    if not account_is_active(owner):
        raise HTTPException(status_code=403, detail="Workspace owner account is not active")
    subscription = _first(sb.table("subscriptions").select("*").eq("id", instance["subscription_id"])) or {}
    if require_entitled:
        assert_instance_entitlement(subscription, action)
    return instance, owner, subscription


def _multi_user_ready(instance: dict[str, Any]) -> bool:
    return bool(instance.get("multi_user_ready_at")) and _env_flag_enabled(INSTANCE_MATRIX_OIDC_ENABLED)


def _require_multi_user_ready(instance: dict[str, Any]) -> None:
    if not _multi_user_ready(instance):
        raise HTTPException(status_code=403, detail="Upgrade the workspace before using member invites")


def _write_member(
    sb: Client,
    instance_id: int | str,
    subscription: dict[str, Any],
    member: dict[str, Any],
    *,
    expected_at: str | None = None,
) -> dict[str, Any] | None:
    try:
        rows = (
            sb.rpc(
                "write_instance_member",
                {
                    "p_instance_id": int(instance_id),
                    "p_tier": subscription["tier"],
                    "p_max_members": subscription_max_members(subscription),
                    "p_member": member,
                    "p_expected_at": expected_at,
                },
            )
            .execute()
            .data
        )
    except APIError as exc:
        if exc.code == "PT403":
            raise HTTPException(status_code=403, detail=exc.message) from exc
        raise
    return rows[0] if rows else None


def _matrix_server(instance_id: int | str) -> str:
    return f"https://{instance_id}.matrix.{INSTANCE_BASE_DOMAIN or PLATFORM_DOMAIN}"


def _chat_login_url(instance_id: int | str) -> str:
    return f"https://chat.mindroom.chat/login/{quote(_matrix_server(instance_id), safe='')}/?addAccount=1"


def _matrix_user_id(instance_id: int | str, member: dict[str, Any]) -> str:
    return f"@{member['matrix_localpart']}:{instance_id}.{INSTANCE_BASE_DOMAIN or PLATFORM_DOMAIN}"


def _member_response(instance_id: int | str, member: dict[str, Any]) -> dict[str, Any]:
    return {
        **member,
        "matrix_user_id": _matrix_user_id(instance_id, member),
        "chat_login_url": _chat_login_url(instance_id),
    }


def list_instance_members(sb: Client, *, instance_id: int, owner_account_id: str) -> dict[str, Any]:
    """List a tenant's roster and current seat usage for its owner."""
    instance, owner, subscription = _workspace(
        sb, instance_id, "manage", owner_account_id=owner_account_id, require_entitled=False
    )
    ensure_owner_member(sb, instance_id=instance_id, owner_account_id=owner_account_id, owner_email=owner["email"])
    members = select_all_pages(lambda: _members(sb, instance_id).order("invited_at").order("id"))
    return {
        "instance_id": instance_id,
        "max_members": subscription_max_members(subscription),
        "seats_used": sum(row["status"] in _OCCUPIED for row in members),
        "active_seats": sum(row["status"] == "active" for row in members),
        "multi_user_ready": _multi_user_ready(instance),
        "chat_login_url": _chat_login_url(instance_id),
        "members": [_member_response(instance_id, row) for row in members],
    }


def invite_instance_member(sb: Client, *, instance_id: int, owner_account_id: str, email: str) -> dict[str, Any]:
    """Reserve a seat and a fresh localpart for an unbound invite."""
    instance, owner, subscription = _workspace(sb, instance_id, "invite members to", owner_account_id=owner_account_id)
    _require_multi_user_ready(instance)
    ensure_owner_member(sb, instance_id=instance_id, owner_account_id=owner_account_id, owner_email=owner["email"])
    email = email.strip().lower()
    if email == owner["email"].strip().lower():
        raise HTTPException(status_code=409, detail="The owner already has a seat")

    while True:
        try:
            member = _write_member(
                sb,
                instance_id,
                subscription,
                {
                    "invited_email": email,
                    "matrix_localpart": allocate_member_localpart(sb, instance_id=instance_id, email=email),
                    "invited_by": owner_account_id,
                },
            )
        except APIError as exc:
            if exc.code != "23505":
                raise
            if _LOCALPART_UNIQUE in (exc.message or ""):
                continue
            raise HTTPException(status_code=409, detail="This member already has a seat") from exc
        if not member:
            raise HTTPException(status_code=409, detail="Membership changed; please try again")
        return _member_response(instance_id, member)


def remove_instance_member(sb: Client, *, instance_id: int, owner_account_id: str, member_id: str) -> dict[str, Any]:
    """Delete unused invites; reserve the identities of members who have joined."""
    _workspace(sb, instance_id, "remove members from", owner_account_id=owner_account_id, require_entitled=False)
    member = _first(_members(sb, instance_id).eq("id", member_id))
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    if member["role"] == "owner":
        raise HTTPException(status_code=400, detail="Cannot remove the workspace owner")
    table = sb.table("instance_members")
    # The null guard prevents deleting an identity claimed while this removal was in progress.
    if member.get("joined_at") is None and table.delete().eq("id", member_id).is_("joined_at", "null").execute().data:
        return {"success": True, "message": "Invite removed", "active_session_warning": None}
    table.update({"status": "revoked", "revoked_at": datetime.now(UTC).isoformat()}).eq("id", member_id).in_(
        "status", _OCCUPIED
    ).execute()
    return {
        "success": True,
        "message": "Member revoked",
        "active_session_warning": (
            "Future MindRoom OIDC sign-ins are blocked immediately. "
            "This does not terminate existing Matrix sessions or disable any local Matrix password they set. "
            "Ban them from shared rooms (including #lobby) in MindRoom Chat; "
            "kicking alone lets them rejoin public rooms. "
            "On workspaces with personal agents, they can still use an existing session to access their private Mind "
            "and spend the workspace's model budget until you remove or disable personal agents or reset the instance."
        ),
    }


def _confirmed_email(user: dict[str, Any]) -> str | None:
    return (str(user.get("email") or "").strip().lower() or None) if user.get("email_confirmed") is True else None


def list_user_memberships(sb: Client, *, user: dict[str, Any]) -> list[dict[str, Any]]:
    """Disclose only the safe Matrix entry points for shared workspaces."""

    def query():
        return sb.table("instance_members").select("*").eq("role", "member").order("id")

    rows = select_all_pages(lambda: query().eq("account_id", user["account_id"]).eq("status", "active"))
    if email := _confirmed_email(user):
        rows.extend(
            select_all_pages(
                lambda: query().eq("invited_email", email).is_("account_id", "null").eq("status", "invited")
            )
        )
    workspaces = {}
    for member in rows:
        instance_id = member["instance_id"]
        if instance_id in workspaces:
            continue  # A bound membership takes precedence over a pending invite.
        instance = instances_data.get_instance(sb, instance_id)
        if (
            instance
            and instance["status"] != "deprovisioned"
            and _multi_user_ready(instance)
            and str(instance.get("account_id")) != str(user["account_id"])
        ):
            workspaces[instance_id] = {
                "instance_id": instance_id,
                "name": instance.get("name"),
                "status": instance["status"],
                "matrix_server_url": _matrix_server(instance_id),
                "matrix_localpart": member["matrix_localpart"],
                "matrix_user_id": _matrix_user_id(instance_id, member),
                "role": "member",
                "membership_status": member["status"],
            }
    return list(workspaces.values())


def resolve_matrix_login_member(
    sb: Client,
    *,
    instance_id: int | str,
    user: dict[str, Any],
    bind_if_invited: bool,
    expected_invite: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve an entitled Matrix identity, claiming its invite only on code exchange."""
    instance, owner, subscription = _workspace(sb, instance_id, "sign in to")
    owner_member = ensure_owner_member(
        sb, instance_id=instance_id, owner_account_id=owner["id"], owner_email=owner["email"]
    )
    account_id = str(user["account_id"])
    email = _confirmed_email(user)
    member = owner_member
    if account_id != str(instance["account_id"]):
        _require_multi_user_ready(instance)
        if not account_is_active(_account(sb, account_id)):
            raise HTTPException(status_code=403, detail="Account is not active")
        member = _first(_members(sb, instance_id).eq("account_id", account_id).eq("status", "active"))
        if member is None and email:
            member = _first(
                _members(sb, instance_id)
                .eq("invited_email", email)
                .eq("role", "member")
                .eq("status", "invited")
                .is_("account_id", "null")
            )
    if member is None or (expected_invite is not None and (member["id"], member["invited_at"]) != expected_invite):
        raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
    if member["role"] == "owner":
        return member

    invited = member["status"] == "invited"
    if invited:
        if not email or email != member["invited_email"].strip().lower():
            raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
        if bind_if_invited:
            # A code proves what was confirmed at authorize time; check that the user still owns that email.
            try:
                current = sb.auth.admin.get_user_by_id(account_id).user
            except AuthError as exc:
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED) from exc
            if not current or not current.email_confirmed_at or (current.email or "").strip().lower() != email:
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
            claim = {"id": member["id"], "account_id": account_id, "invited_email": email}
            try:
                claimed = _write_member(sb, instance_id, subscription, claim, expected_at=member["invited_at"])
            except APIError as exc:
                if exc.code != "23505":
                    raise
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED) from exc
            if not claimed:
                raise HTTPException(status_code=403, detail=_ACCESS_DENIED)
            return claimed
    if (limit := subscription_max_members(subscription)) is not None:
        active = (
            sb.table("instance_members")
            .select("id", count="exact", head=True)
            .eq("instance_id", instance_id)
            .eq("status", "active")
            .execute()
            .count
            or 0
        )
        if active > limit or (invited and active == limit):
            raise HTTPException(status_code=403, detail=_SEAT_LIMIT)
    return member
