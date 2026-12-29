"""Built-in Spotify OAuth provider."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.oauth.legacy_spotify_credentials import (
    LEGACY_SPOTIFY_CREDENTIALS,
    migrate_legacy_spotify_credentials_for_provider,
)
from mindroom.oauth.providers import OAuthProvider

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["migrate_legacy_spotify_credentials", "spotify_oauth_provider"]

# What the Spotify toolkit reads and changes: the profile, playback, top items, and playlists.
_SPOTIFY_SCOPES = (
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
        scopes=_SPOTIFY_SCOPES,
        credential_service="spotify_oauth",
        tool_config_service="spotify",
        client_config_services=("spotify_oauth_client",),
        # Spotify's token endpoint authenticates the client with HTTP Basic credentials.
        token_endpoint_auth_method="client_secret_basic",  # noqa: S106
        legacy_credentials=LEGACY_SPOTIFY_CREDENTIALS,
    )


async def migrate_legacy_spotify_credentials(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> int:
    """Converge legacy Spotify credential scopes during startup."""
    return await migrate_legacy_spotify_credentials_for_provider(
        spotify_oauth_provider(),
        runtime_paths,
        config,
        blockers=blockers,
    )
