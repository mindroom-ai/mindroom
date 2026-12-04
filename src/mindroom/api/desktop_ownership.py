"""Read-only discovery of the caller's user-owned Desktop agents."""

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request

from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.desktop.configuration import desktop_pairing_error
from mindroom.entity_resolution import MissingManagedEntityAccountError, current_entity_id
from mindroom.matrix_identifiers import has_agent_username
from mindroom.matrix_openid import MatrixOpenIDError, verify_unbound_matrix_openid
from mindroom.requester_identity import is_human_requester_id

router = APIRouter(tags=["Desktop"])
OWNED_AGENTS_PATH = "/v1/desktop/owned-agents"


@router.get(OWNED_AGENTS_PATH)
async def owned_agents(
    request: Request,
    openid_token: Annotated[str | None, Header(alias="X-Matrix-OpenID-Token")] = None,
) -> dict[str, list[str]]:
    """List the Matrix IDs of active, pairing-eligible agents the caller owns."""
    token = (openid_token or "").strip()
    if not token:
        raise HTTPException(401, "Missing Matrix OpenID token.")

    snapshot = bind_current_request_snapshot(request)
    paths = snapshot.runtime_paths
    try:
        user_id = await verify_unbound_matrix_openid(token, paths)
    except MatrixOpenIDError as error:
        raise HTTPException(error.status_code, error.detail) from None

    config = snapshot.runtime_config
    if config is None:
        raise HTTPException(503, "Desktop ownership configuration is unavailable.")
    if has_agent_username(user_id) or not is_human_requester_id(user_id, config, paths):
        raise HTTPException(403, "Only human Matrix accounts can discover owned Desktop agents.")

    try:
        ids = sorted(
            current_entity_id(name, paths).full_id
            for name in config.agents
            if (owners := config.generated_agent_owners(name)) is not None
            and user_id in owners
            and desktop_pairing_error(config, name) is None
        )
    except MissingManagedEntityAccountError:
        raise HTTPException(503, "Desktop agent identities are not available yet.") from None
    return {"owned_agent_user_ids": ids}
