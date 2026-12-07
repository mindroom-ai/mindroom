"""Spotify tokens the dashboard's own Spotify routes stored before Spotify became an OAuth provider."""

# LEGACY_COMPAT: Spotify tokens saved by the former `/api/integrations/spotify` routes.
# Legacy format: a `spotify` credential document holding `access_token`, `refresh_token`, `expires_at`, `username`, and `_source: "ui"` in the store of the unscoped or `shared` scope the dashboard selected (Spotify only ever ran on those); tests/fixtures/legacy_spotify_credentials.json records one.
# Last legacy release: v2026.10.729, whose Spotify routes wrote it; replacement: the next release connects Spotify through the `spotify` OAuth provider, which stores tokens under `spotify_oauth` and the client under `spotify_oauth_client`.
# Handling: a scope's `spotify_oauth` store starts with the converted tokens when it is created, read from the exact store the old routes wrote; the issuing client is recorded from `SPOTIFY_CLIENT_ID`, the client the old routes renewed those tokens with, read here only and only while it is still set.
# After the new store commits, the token fields leave the `spotify` document, which keeps any tool settings, so the conversion runs once per scope; a removal that fails leaves a copy nothing reads.
# A connection whose client is unknown, or differs from the configured `spotify_oauth_client`, reads as not connected and needs a reconnect.
# Coverage: tests/test_spotify_oauth.py::test_a_legacy_connection_carries_over_into_the_oauth_store,
# tests/test_spotify_oauth.py::test_the_conversion_keeps_the_tool_settings_and_runs_once,
# tests/test_spotify_oauth.py::test_a_listing_shows_a_legacy_connection_as_connected,
# tests/test_spotify_oauth.py::test_a_legacy_connection_without_a_known_client_needs_a_reconnect.

from __future__ import annotations

import sqlite3
import stat
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import AGENT_NAME_PATTERN
from mindroom.credentials.manager import (
    CredentialsUnreadableError,
    get_runtime_credentials_manager,
    primary_runtime_credential_document_path,
    verifiable_primary_runtime_agent_scopes,
)
from mindroom.logging_config import get_logger
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.credential_store import oauth_credential_transaction
from mindroom.oauth.providers import OAuthLegacyCredentials
from mindroom.tool_system.worker_routing import build_requester_execution_identity, build_worker_target_from_runtime_env

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.oauth.credential_store_types import OAuthCredentialStoreContext
    from mindroom.oauth.providers import OAuthProvider

__all__ = ["LEGACY_SPOTIFY_CREDENTIALS", "migrate_legacy_spotify_credentials_for_provider"]

logger = get_logger(__name__)

_SERVICE = "spotify"
_TOKEN_FIELDS = frozenset({"access_token", "refresh_token", "expires_at", "username"})


def _legacy_store(context: OAuthCredentialStoreContext) -> CredentialsManager | None:
    """Return the store the old routes wrote this scope's tokens to: the primary's own, or the agent's shared one."""
    target = context.worker_target
    if target is None or target.worker_scope is None:
        return context.credentials_manager
    if target.worker_scope != "shared" or not target.routing_agent_name:
        # Spotify only ever ran unscoped or on the shared scope.
        return None
    return context.credentials_manager.for_primary_runtime_agent_scope(target.routing_agent_name)


def _legacy_document(store: CredentialsManager | None, *, blockers: list[str] | None = None) -> dict[str, Any] | None:
    if store is None:
        return None
    try:
        return store.read_saved_credentials(_SERVICE)
    except (CredentialsUnreadableError, OSError, TypeError, ValueError) as exc:
        if blockers is not None:
            blockers.append(f"spotify_credentials: could not read {store.get_credentials_path(_SERVICE)}")
        # An unreadable old document must not keep the scope from connecting again.
        logger.warning("Legacy Spotify credentials could not be read", error_type=type(exc).__name__)
        return None


def _read(context: OAuthCredentialStoreContext, *, blockers: list[str] | None = None) -> dict[str, Any] | None:
    """Return the scope's legacy tokens in the OAuth store's format, or None when it holds none."""
    document = _legacy_document(_legacy_store(context), blockers=blockers) or {}
    access_token = document.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        return None
    credentials: dict[str, Any] = {
        "token": access_token,
        "scopes": list(context.provider.scopes),
        "token_uri": context.provider.token_url,
        "_source": "oauth",
        "_oauth_provider": context.provider.id,
    }
    refresh_token = document.get("refresh_token")
    if isinstance(refresh_token, str) and refresh_token:
        credentials["refresh_token"] = refresh_token
    expires_at = document.get("expires_at")
    if isinstance(expires_at, int | float) and not isinstance(expires_at, bool):
        credentials["expires_at"] = expires_at
    client_id = context.runtime_paths.env_value("SPOTIFY_CLIENT_ID")
    if client_id:
        credentials["client_id"] = client_id
    return credentials


def _remove(context: OAuthCredentialStoreContext) -> None:
    """Drop the converted token fields from the scope's `spotify` document, keeping its tool settings."""
    store = _legacy_store(context)
    document = _legacy_document(store)
    if store is None or document is None or not (_TOKEN_FIELDS & document.keys()):
        return
    settings = {key: value for key, value in document.items() if key not in _TOKEN_FIELDS}
    try:
        if settings.keys() - {"_source"}:
            store.save_credentials(_SERVICE, settings)
        else:
            store.delete_credentials(_SERVICE)
    except OSError as exc:
        logger.warning("Converted legacy Spotify tokens could not be removed", error_type=type(exc).__name__)


LEGACY_SPOTIFY_CREDENTIALS = OAuthLegacyCredentials(read=_read, remove=_remove)


def _legacy_scopes(root: Path, config: Config, blockers: list[str] | None) -> list[str | None]:
    names = set(config.agents)
    try:
        names.update(
            name for name in verifiable_primary_runtime_agent_scopes(root) if AGENT_NAME_PATTERN.fullmatch(name)
        )
    except (OSError, RuntimeError) as exc:
        if blockers is not None:
            blockers.append("spotify_credentials: could not discover credential scopes")
        logger.warning("Could not discover legacy Spotify credential scopes", error_type=type(exc).__name__)
    found = []
    for name in (None, *sorted(names)):
        try:
            path = primary_runtime_credential_document_path(root, _SERVICE, agent_name=name)
            if stat.S_ISREG(path.lstat().st_mode) and path.resolve() == path:
                found.append(name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, RuntimeError) as exc:
            if blockers is not None:
                blockers.append(f"spotify_credentials: could not check scope {name or 'primary'}")
            logger.warning("Could not check for legacy Spotify credentials", agent=name, error_type=type(exc).__name__)
    return found


async def migrate_legacy_spotify_credentials_for_provider(
    provider: OAuthProvider,
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> int:
    """Adopt or clear old Spotify tokens in the scopes the dashboard could write; return scopes converged."""
    scopes = await run_blocking_until_complete(_legacy_scopes, runtime_paths.storage_root, config, blockers)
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
            context = resolve_oauth_credential_context(provider, runtime_paths, manager, target)
            if await run_blocking_until_complete(partial(_read, context, blockers=blockers)) is None:
                continue
            async with oauth_credential_transaction(context) as txn:
                stored = await txn.snapshot()
                await txn.commit()
            if stored.credentials is not None:
                # Initialization removes an adopted copy; an already connected scope may still have a stale copy.
                await run_blocking_until_complete(LEGACY_SPOTIFY_CREDENTIALS.remove, context)
                migrated += 1
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            if blockers is not None:
                blockers.append(f"spotify_credentials: skipped scope {name or 'primary'} ({type(exc).__name__})")
            logger.warning(
                "Legacy Spotify credential migration skipped a scope",
                agent=name,
                error_type=type(exc).__name__,
            )
    return migrated
