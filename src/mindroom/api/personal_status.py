"""The signed-in person's own status, over direct HTTPS and Matrix Olm HTTP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict

from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.constants import RuntimePaths
from mindroom.personal_status.store import PersonalStatus, new_status, read_status, save_status
from mindroom.plugin_http import ClientUser, require_client_user
from mindroom.requester_identity import canonical_human_requester_id

__all__ = ["router"]

router = APIRouter(prefix="/api/personal-status", tags=["personal-status"])


class _StatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    expires_at: AwareDatetime


class _StatusResponse(BaseModel):
    status: PersonalStatus | None


async def _owner(
    request: Request,
    user: Annotated[ClientUser, Depends(require_client_user)],
) -> tuple[RuntimePaths, str]:
    snapshot = bind_current_request_snapshot(request)
    if snapshot.runtime_config is None:
        raise HTTPException(503, "The personal status is unavailable.")
    owner = canonical_human_requester_id(user.user_id, snapshot.runtime_config, snapshot.runtime_paths)
    if owner is None:
        raise HTTPException(403, "Only a person has a status.")
    return snapshot.runtime_paths, owner


_Owner = Annotated[tuple[RuntimePaths, str], Depends(_owner)]


def _save(owner: tuple[RuntimePaths, str], status: PersonalStatus | None) -> None:
    try:
        save_status(*owner, status, by_agent=False)
    except OSError:
        raise HTTPException(503, "The personal status could not be saved.") from None


@router.get("")
def _get_status(owner: _Owner) -> _StatusResponse:
    """Return the caller's status, or null when there is none."""
    return _StatusResponse(status=read_status(*owner))


@router.put("")
def _put_status(owner: _Owner, body: _StatusUpdate) -> _StatusResponse:
    """Save the caller's own status, also when an agent set the current one."""
    try:
        status = new_status(body.text, body.expires_at - datetime.now(UTC))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    _save(owner, status)
    return _StatusResponse(status=status)


@router.delete("", status_code=204)
def _delete_status(owner: _Owner) -> None:
    """Clear the caller's status, whoever set it."""
    _save(owner, None)
