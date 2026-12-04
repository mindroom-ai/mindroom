"""Built-in Spotify OAuth provider."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import AGENT_NAME_PATTERN
from mindroom.credentials.manager import (
    get_runtime_credentials_manager,
    primary_runtime_credential_document_path,
    verifiable_primary_runtime_agent_scopes,
)
from mindroom.logging_config import get_logger
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.credential_store import oauth_credential_transaction
from mindroom.oauth.legacy_spotify_credentials import LEGACY_SPOTIFY_CREDENTIALS
from mindroom.oauth.providers import OAuthProvider
from mindroom.tool_system.worker_routing import build_requester_execution_identity, build_worker_target_from_runtime_env

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["SPOTIFY_SCOPES", "migrate_legacy_spotify_credentials", "spotify_oauth_provider"]

logger = get_logger(__name__)

# What the Spotify toolkit reads and changes: the profile, playback, top items, and playlists.
SPOTIFY_SCOPES = (
    "user-read-private",
    "user-read-email",
    "user-read-playback-state",
    "user-read-currently-playing",
    "user-top-read",
    "playlist-read-private",
    "playlist-modify-public",
    "playlist-modify-private",
    "user-modify-playback-state",
)


def spotify_oauth_provider() -> OAuthProvider:
    """Return the built-in Spotify OAuth provider definition."""
    return OAuthProvider(
        id="spotify",
        display_name="Spotify",
        authorization_url="https://accounts.spotify.com/authorize",
        token_url="https://accounts.spotify.com/api/token",  # noqa: S106
        scopes=SPOTIFY_SCOPES,
        credential_service="spotify_oauth",
        tool_config_service="spotify",
        client_config_services=("spotify_oauth_client",),
        # Spotify's token endpoint authenticates the client with HTTP Basic credentials.
        token_endpoint_auth_method="client_secret_basic",  # noqa: S106
        legacy_credentials=LEGACY_SPOTIFY_CREDENTIALS,
    )


def _legacy_scopes(root: Path, config: Config) -> list[str | None]:
    names = set(config.agents)
    try:
        names.update(
            name for name in verifiable_primary_runtime_agent_scopes(root) if AGENT_NAME_PATTERN.fullmatch(name)
        )
    except (OSError, RuntimeError) as exc:
        logger.warning("Could not discover legacy Spotify credential scopes", error_type=type(exc).__name__)
    found = []
    for name in (None, *sorted(names)):
        try:
            path = primary_runtime_credential_document_path(root, "spotify", agent_name=name)
            if path.is_file(follow_symlinks=False) and path.resolve() == path:
                found.append(name)
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not check for legacy Spotify credentials", agent=name, error_type=type(exc).__name__)
    return found


async def migrate_legacy_spotify_credentials(runtime_paths: RuntimePaths, config: Config) -> int:
    """Adopt or clear old Spotify tokens in the scopes the dashboard could write; return scopes converged."""
    scopes = await run_blocking_until_complete(_legacy_scopes, runtime_paths.storage_root, config)
    migrated = 0
    for name in scopes:
        try:
            manager = await run_blocking_until_complete(get_runtime_credentials_manager, runtime_paths)
            target = (
                None
                if name is None
                else build_worker_target_from_runtime_env(
                    "shared",
                    name,
                    execution_identity=build_requester_execution_identity(
                        agent_name=name,
                        runtime_paths=runtime_paths,
                        requester_id=None,
                    ),
                    runtime_paths=runtime_paths,
                )
            )
            context = resolve_oauth_credential_context(spotify_oauth_provider(), runtime_paths, manager, target)
            if await run_blocking_until_complete(LEGACY_SPOTIFY_CREDENTIALS.read, context) is None:
                continue
            async with oauth_credential_transaction(context) as txn:
                stored = await txn.snapshot()
                await txn.commit()
            if stored.credentials is not None:
                # Initialization removes an adopted copy; an already connected scope may still have a stale copy.
                await run_blocking_until_complete(LEGACY_SPOTIFY_CREDENTIALS.remove, context)
                migrated += 1
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            logger.warning(
                "Legacy Spotify credential migration skipped a scope",
                agent=name,
                error_type=type(exc).__name__,
            )
    return migrated
