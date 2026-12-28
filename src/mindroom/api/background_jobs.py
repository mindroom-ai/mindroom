"""Requester-only inspection of the shell job behind a reply's nested calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from mindroom.api.client_sessions import authenticated_client_user_id
from mindroom.api.config_lifecycle import rebind_current_request_snapshot
from mindroom.config.personal_agents import live_generated_agent_owners
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.plugin_http import ClientUser, require_room_member
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.room_agent_access import admission_room_members, joined_room_members
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import BackgroundJobInspection  # noqa: TC001 - FastAPI response schema.

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["inspect_background_job", "router"]

router = APIRouter(prefix="/api/rooms/{room_id}/background-jobs", tags=["background-jobs"])
_UNAVAILABLE = "Background job is not available in this conversation."


@router.get("/{job_id}")
async def inspect_background_job(
    request: Request,
    user: Annotated[ClientUser, Depends(require_room_member)],
    room_id: str,
    job_id: str,
    sender_id: Annotated[str, Query(max_length=1024)],
    thread_id: Annotated[str | None, Query(min_length=1, max_length=1024)] = None,
) -> BackgroundJobInspection:
    """Read the original human requester's exact job without affecting delivery of its outcome."""
    members = await admission_room_members(request, user.user_id, room_id)
    paths = rebind_current_request_snapshot(request).runtime_paths
    runtime = get_background_runtime(paths)
    if runtime is None or sender_id not in members:
        raise HTTPException(404, _UNAVAILABLE)

    async def check_membership() -> bool:
        members = await joined_room_members(request, user.user_id, room_id)
        return sender_id in members

    def access_config(owner: ToolExecutionIdentity) -> Config | None:
        # A cold lookup can cross a reload or session revocation. Use the config and identity current at disclosure.
        snapshot = rebind_current_request_snapshot(request)
        config = snapshot.runtime_config
        if config is None or get_background_runtime(paths) is not runtime:
            return None
        user_id = authenticated_client_user_id(request)
        if user_id != user.user_id:
            return None
        requester = canonical_human_requester_id(user_id, config, paths)
        if (
            requester is None
            or requester != owner.requester_id
            or prepared_entity_names_by_user_id(config, paths).get(sender_id) != owner.recipient
            or owner.agent_name not in config.agents
        ):
            return None
        # Requester-private instances are already scoped by the exact requester above. Generated agents also
        # have an owner roster that can revoke access before the change reaches the config snapshots.
        team = config.teams.get(owner.recipient)
        generated = {
            name
            for name in (owner.agent_name, owner.recipient, *(team.agents if team is not None else ()))
            if config.generated_agent(name) is not None
        }
        if generated:
            live = live_generated_agent_owners(paths)
            if any(
                requester not in (config.generated_agent_owners(name) or ()) or requester not in live.get(name, ())
                for name in generated
            ):
                return None
        return config

    view = await runtime.inspect_shell_job(
        job_id,
        room_id=room_id,
        thread_id=thread_id,
        check_membership=check_membership,
        access_config=access_config,
    )
    if view is None:
        raise HTTPException(404, _UNAVAILABLE)
    return view
