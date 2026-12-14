"""Publish short-lived Desktop pairing discovery from the current authenticated fleet."""

from __future__ import annotations

import asyncio
import re
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING
from urllib.parse import quote

import httpx

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import (
    DEFAULT_MATRIX_HOMESERVER,
    runtime_matrix_homeserver,
    runtime_mindroom_namespace,
    tracking_dir,
)
from mindroom.desktop.configuration import desktop_pairing_error, public_desktop_pairing_requesters
from mindroom.logging_config import get_logger
from mindroom.matrix.provisioning import local_client_credentials_rejected
from mindroom.matrix.provisioning_env import (
    local_client_headers,
    local_provisioning_client_credentials_from_env,
    provisioning_url_from_env,
)
from mindroom.matrix_identifiers import agent_username_localpart
from mindroom.matrix_openid import MatrixOpenIDToken
from mindroom.path_confinement import write_file_within_root

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["run_desktop_pairing_share_publication"]

logger = get_logger(__name__)
_REFRESH_SECONDS = 120
_SHARE_PATH = "/v1/local-mindroom/desktop-pairing-shares"
_SHARE_AUDIENCE = f"{DEFAULT_MATRIX_HOMESERVER}/local-mindroom/desktop-pairing-shares"
_PUBLIC_MATRIX_DOMAIN = DEFAULT_MATRIX_HOMESERVER.removeprefix("https://")
# Match the offline portion of the standalone service's namespace check (current and legacy suffixes).
# Only the service can check historical, explicitly claimed namespaces.
_PROVISIONED_NAMESPACE_SUFFIX = re.compile(r"_(?:[abcdefghjkmnpqrstuvwxyz23456789]{8}|[0-9a-f]{8})\Z")


@dataclass(frozen=True)
class _AgentShare:
    user_id: str
    access_token: str = field(repr=False)
    recipients: tuple[str, ...]


def _share_snapshot(
    config: Config,
    bots: Mapping[str, AgentBot],
    paths: RuntimePaths,
    *,
    diagnose: bool = False,
) -> list[_AgentShare]:
    plain = not runtime_mindroom_namespace(paths)
    shares: list[_AgentShare] = []
    for name, agent in config.agents.items():
        if not agent.desktop_pairing_users or not re.fullmatch(r"[a-z0-9_]{1,128}", name):
            continue
        bot = bots.get(name)
        if bot is None or not bot.running or not bot.first_sync_complete or (client := bot.client) is None:
            continue
        expected_id = f"@{agent_username_localpart(name, paths)}:{_PUBLIC_MATRIX_DOMAIN}"
        if client.user_id != expected_id or not client.access_token or desktop_pairing_error(config, name) is not None:
            continue
        requesters = public_desktop_pairing_requesters(config, name, paths)
        if not requesters or len(requesters) < 2:
            continue
        if plain and _PROVISIONED_NAMESPACE_SUFFIX.search(name):
            if diagnose:
                logger.warning(
                    "Desktop pairing share skipped: plain agent names ending in a provisioning namespace are not "
                    "discoverable. Use a different agent name or a namespaced installation.",
                    agent=name,
                )
            continue
        shares.append(_AgentShare(expected_id, client.access_token, requesters[1:]))
    return shares


async def _mint_agent_proof(client: httpx.AsyncClient, share: _AgentShare) -> str:
    user_path = quote(share.user_id, safe="")
    response = await client.post(
        f"{DEFAULT_MATRIX_HOMESERVER}/_matrix/client/v3/user/{user_path}/openid/request_token",
        headers={"Authorization": f"Bearer {share.access_token}"},
        json={"io.mindroom.audience": _SHARE_AUDIENCE},
    )
    response.raise_for_status()
    token = MatrixOpenIDToken.model_validate_json(response.content)
    if token.matrix_server_name != _PUBLIC_MATRIX_DOMAIN:
        msg = "Unexpected Matrix server for Desktop pairing proof"
        raise ValueError(msg)
    return token.access_token


def _publication_headers(paths: RuntimePaths) -> dict[str, str] | None:
    if (
        runtime_matrix_homeserver(paths) != DEFAULT_MATRIX_HOMESERVER
        or provisioning_url_from_env(paths) != DEFAULT_MATRIX_HOMESERVER
    ):
        return None
    try:
        credentials = local_provisioning_client_credentials_from_env(paths)
    except ValueError:
        return None  # Startup already diagnoses incomplete pairing credentials.
    return None if credentials is None else local_client_headers(*credentials)


async def _publish_snapshot(
    shares: list[_AgentShare],
    snapshot: Callable[[], list[_AgentShare]],
    headers: dict[str, str],
    marker: Path,
) -> httpx.Response | None:
    client = await asyncio.to_thread(httpx.AsyncClient, timeout=15)
    async with client:
        if snapshot() != shares:
            return None
        async with asyncio.timeout(10):
            projection = [
                {
                    "user_id": share.user_id,
                    "openid_token": await _mint_agent_proof(client, share),
                    "recipients": share.recipients,
                }
                for share in shares
            ]
        needs_marker = bool(shares) and not await asyncio.to_thread(marker.exists)
        if snapshot() != shares:
            return None
        if needs_marker:
            await run_blocking_until_complete(write_file_within_root, marker.parent, marker.name, b"")
            if snapshot() != shares:
                return None
        response = await client.put(
            f"{DEFAULT_MATRIX_HOMESERVER}{_SHARE_PATH}",
            headers=headers,
            json={"shares": projection},
        )
    if response.status_code == 204 and not shares:
        await run_blocking_until_complete(partial(marker.unlink, missing_ok=True))
    return response


async def run_desktop_pairing_share_publication(
    paths: RuntimePaths,
    *,
    applied_config: Callable[[], Config],
    running_bots: Callable[[], Mapping[str, AgentBot]],
    changed: asyncio.Event,
) -> None:
    """Reconcile on readiness, applied reloads and a lease timer, with one request in flight."""
    headers = _publication_headers(paths)
    if headers is None:
        return

    def snapshot(*, diagnose: bool = False) -> list[_AgentShare]:
        return _share_snapshot(applied_config(), running_bots(), paths, diagnose=diagnose)

    # Record only that a lease may exist, before any nonempty PUT, so a restart or lost response cannot forget it.
    marker = tracking_dir(paths) / "desktop-pairing-shares.pending"
    while True:
        changed.clear()
        try:
            shares = snapshot(diagnose=True)
            if shares or await asyncio.to_thread(marker.exists):
                response = await _publish_snapshot(shares, snapshot, headers, marker)
                if response is None:
                    continue
                if local_client_credentials_rejected(response):
                    logger.warning("Desktop pairing share publication rejected; run `mindroom connect` again.")
                    return
                if response.status_code != 204:
                    logger.debug("Desktop pairing share publication rejected", status_code=response.status_code)
        except (httpx.HTTPError, TimeoutError, ValueError):
            # Do not log HTTP exception details or validation inputs (which can contain credentials).
            logger.debug("Desktop pairing share publication failed; will retry")
        except OSError:
            logger.warning("Could not update Desktop pairing publication state; check storage directory permissions.")
        with suppress(TimeoutError):
            await asyncio.wait_for(changed.wait(), timeout=_REFRESH_SECONDS)
