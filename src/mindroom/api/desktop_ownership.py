"""Read-only discovery of the caller's user-owned Desktop agents."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Header, HTTPException, Request

from mindroom.api.app_state import app_state
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.desktop.configuration import desktop_pairing_error
from mindroom.entity_resolution import MissingManagedEntityAccountError, current_entity_id
from mindroom.matrix_identifiers import has_agent_username
from mindroom.matrix_openid import MatrixOpenIDError, verify_unbound_matrix_openid
from mindroom.requester_identity import is_human_requester_id

if TYPE_CHECKING:
    from mindroom.api.app_state import EmbeddedRuntime
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

router = APIRouter(tags=["Desktop"])
OWNED_AGENTS_PATH = "/v1/desktop/owned-agents"


def _require_human_requester(user_id: str, config: Config, paths: RuntimePaths) -> None:
    if has_agent_username(user_id) or not is_human_requester_id(user_id, config, paths):
        raise HTTPException(403, "Only human Matrix accounts can discover owned Desktop agents.")


def _owned_agent_ids(config: Config, paths: RuntimePaths, user_id: str, embedded: EmbeddedRuntime | None) -> list[str]:
    ids = []
    for name in config.agents:
        bot = embedded.agent_bot(name) if embedded is not None else None
        if embedded is not None and (bot is None or not bot.running or bot.client is None):
            continue
        # A config can be committed while bots are still draining. The receiver reads the bot's applied config.
        applied = bot.config if bot is not None else config
        if applied is not config:
            _require_human_requester(user_id, applied, paths)
        if user_id in (applied.generated_agent_owners(name) or ()) and desktop_pairing_error(applied, name) is None:
            ids.append(bot.matrix_id.full_id if bot is not None else current_entity_id(name, paths).full_id)
    return sorted(ids)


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
    _require_human_requester(user_id, config, paths)

    try:
        ids = _owned_agent_ids(config, paths, user_id, app_state(request.app).embedded)
    except MissingManagedEntityAccountError:
        raise HTTPException(503, "Desktop agent identities are not available yet.") from None
    return {"owned_agent_user_ids": ids}
