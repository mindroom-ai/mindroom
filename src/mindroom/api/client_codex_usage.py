"""Client reads for a human's own configured Codex connections."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.api.app_state import app_state
from mindroom.api.client_agents import list_client_agents
from mindroom.api.config_lifecycle import ApiSnapshot, bind_current_request_snapshot, rebind_current_request_snapshot
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.plugin_http import ClientUser, require_client_user
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.usage.codex_connections import configured_codex_connections
from mindroom.usage.codex_spend import group_spend

__all__ = ["router"]

router = APIRouter(prefix="/api/client/codex-usage", tags=["client-codex-usage"])
_Client = Annotated[ClientUser, Depends(require_client_user)]
# Leave room for accounting and transport within Chat's eight-second direct read.
_LABEL_DISCOVERY_SECONDS = 1.0


def _owner(request: Request, user: ClientUser) -> tuple[ApiSnapshot, str | None]:
    if request.query_params:
        raise HTTPException(400, "Codex usage target overrides are not accepted")
    snapshot = bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    owner = canonical_human_requester_id(user.user_id, config, snapshot.runtime_paths) if config is not None else None
    if config is not None and owner is None:
        raise HTTPException(403, "Codex usage requires a human requester")
    return snapshot, owner


@router.get("/available")
async def _codex_usage_available(request: Request, user: _Client) -> dict[str, bool]:
    """Advertise configured support without discovering usage sources or opening any login."""
    snapshot, _ = _owner(request, user)
    config = snapshot.runtime_config
    return {"available": config is not None and bool(configured_codex_connections(config))}


async def _discover_labels(request: Request, user: ClientUser, snapshot: ApiSnapshot) -> dict[str, str]:
    try:
        async with asyncio.timeout(_LABEL_DISCOVERY_SECONDS):
            discovery = await list_client_agents(request, user)
    except TimeoutError:
        return {}  # A slow membership refresh must not hold up spend and quota.
    except HTTPException as error:
        if error.status_code not in {403, 503}:
            raise
        return {}  # Unresolved permissions never disclose a label; totals remain available.
    config = snapshot.runtime_config
    assert config is not None
    names = prepared_entity_names_by_user_id(config, snapshot.runtime_paths)
    labels = {
        f"{agent.kind}:{name}": entity.display_name.strip() or name
        for agent in discovery.agents
        if (name := names.get(agent.user_id)) is not None
        and (entity := (config.agents if agent.kind == "agent" else config.teams).get(name)) is not None
    }
    counts = Counter(labels.values())
    used = set(labels.values())
    for key, display in labels.items():
        if counts[display] > 1:
            name = key.split(":", 1)[1]
            label, serial = f"{display} ({name})", 2
            while label in used:
                label = f"{display} ({name}, {serial})"
                serial += 1
            labels[key] = label
            used.add(label)
    return labels


@router.get("")
async def _codex_usage(request: Request, user: _Client) -> dict[str, object]:
    """Return private spend and passive quota, with responder labels filtered for this viewer."""
    snapshot, owner = _owner(request, user)
    config = snapshot.runtime_config
    if config is None or owner is None:
        return {"as_of": None, "pending": False, "accounts": []}
    reader = app_state(request.app).codex_usage
    if reader is None:
        raise HTTPException(503, "Codex usage is unavailable")
    report = await reader.read(config, snapshot.runtime_paths, owner)
    labels = (
        await _discover_labels(request, user, snapshot)
        if any(bucket.label is not None for row in report.accounts for bucket in row.spend.by_agent)
        else {}
    )
    viewer = await require_client_user(request)
    current = rebind_current_request_snapshot(request)
    if (
        current.runtime_config is not config
        or current.runtime_paths is not snapshot.runtime_paths
        or viewer != user
        or canonical_human_requester_id(viewer.user_id, config, current.runtime_paths) != owner
    ):
        raise HTTPException(409, "Codex account configuration changed")
    accounts = []
    for row in report.accounts:
        spend, quota = row.spend, row.quota
        accounts.append(
            {
                "connection": row.connection,
                "reported_tokens_7d": spend.total.tokens,
                "api_equivalent_usd_7d": spend.total.api_equivalent_usd,
                "incomplete": report.incomplete or spend.total.incomplete or spend.total.tokens is None,
                "by_day": spend.by_day,
                "by_model": spend.by_model,
                "by_agent": group_spend(
                    replace(bucket, label=labels.get(bucket.label or "")) for bucket in spend.by_agent
                ),
                "windows": [window.to_dict() for window in quota.windows],
                "limits_observed_at": quota.limits_observed_at,
                "stale": quota.stale,
                "history": quota.history,
            },
        )
    return {"as_of": report.as_of, "pending": report.pending, "accounts": accounts}
