"""Owner-only member management and invitees' shared workspaces."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request

from backend.deps import ensure_supabase, limiter, verify_user
from backend.models import InstanceMemberOut, InviteMember, MembershipsOut, MembersOut, RemoveMemberOut
from backend.services import members_service

router = APIRouter()
User = Annotated[dict, Depends(verify_user)]


@router.get("/my/instances/{instance_id}/members", response_model=MembersOut)
def list_members(instance_id: int, user: User) -> dict[str, Any]:
    """Return the member roster and seat usage for an owned workspace."""
    return members_service.list_instance_members(
        ensure_supabase(), instance_id=instance_id, owner_account_id=user["account_id"]
    )


@router.post("/my/instances/{instance_id}/members", response_model=InstanceMemberOut)
@limiter.limit("20/minute")
def invite_member(request: Request, instance_id: int, invite: InviteMember, user: User) -> dict[str, Any]:
    """Reserve a seat for an email address."""
    return members_service.invite_instance_member(
        ensure_supabase(),
        instance_id=instance_id,
        owner_account_id=user["account_id"],
        email=invite.email,
    )


@router.delete("/my/instances/{instance_id}/members/{member_id}", response_model=RemoveMemberOut)
@limiter.limit("20/minute")
def remove_member(request: Request, instance_id: int, member_id: UUID, user: User) -> dict[str, Any]:
    """Remove an invite or block a member's future Matrix sign-ins."""
    return members_service.remove_instance_member(
        ensure_supabase(),
        instance_id=instance_id,
        owner_account_id=user["account_id"],
        member_id=str(member_id),
    )


@router.get("/my/memberships", response_model=MembershipsOut)
@limiter.limit("30/minute")
def list_memberships(request: Request, user: User) -> dict[str, Any]:
    """Return only the caller's shared workspace Matrix sign-in information."""
    return {"memberships": members_service.list_user_memberships(ensure_supabase(), user=user)}
