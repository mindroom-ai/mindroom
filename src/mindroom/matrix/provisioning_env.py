"""Environment readers that decide how hosted installs register Matrix accounts, and their client-credential headers.

This module stays free of Matrix and HTTP client imports because `mindroom service status` checks pairing on every poll.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mindroom.constants import (
    DEFAULT_MATRIX_HOMESERVER,
    is_hosted_matrix_homeserver,
    read_secret_file,
    runtime_env_path,
    runtime_matrix_homeserver,
)
from mindroom.runtime_env_policy import is_unset_env_value

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "ensure_registration_token_destination",
    "local_client_headers",
    "local_pairing_required",
    "local_provisioning_client_credentials_from_env",
    "provisioning_url_from_env",
    "registration_shared_secret_from_env",
    "registration_token_from_env",
]


def _permanent_startup_error(message: str) -> ValueError:
    """Return the permanent Matrix startup error without importing the Matrix client at module load."""
    from mindroom.matrix.client_session import matrix_startup_error  # noqa: PLC0415

    return matrix_startup_error(message, permanent=True)


def provisioning_url_from_env(runtime_paths: RuntimePaths) -> str | None:
    """Get the configured provisioning URL, defaulting to hosted provisioning for MindRoom Chat."""
    url = (runtime_paths.env_value("MINDROOM_PROVISIONING_URL") or "").strip()
    if url:
        return url.rstrip("/") or None
    homeserver = runtime_matrix_homeserver(runtime_paths).strip()
    return DEFAULT_MATRIX_HOMESERVER if is_hosted_matrix_homeserver(homeserver) else None


def registration_token_from_env(runtime_paths: RuntimePaths) -> str | None:
    """Get MATRIX_REGISTRATION_TOKEN from environment if configured."""
    token = runtime_paths.env_value("MATRIX_REGISTRATION_TOKEN")
    return None if token is None else token.strip()


def _normalized_homeserver(url: str) -> tuple[str, str, int, str, str, str] | None:
    """Compare valid HTTP(S) destinations without conflating distinct paths or non-default ports."""
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return None
    default_port = {"http": 80, "https": 443}.get(parsed.scheme)
    if default_port is None or not parsed.hostname or parsed.username is not None:
        return None
    return (
        parsed.scheme,
        parsed.hostname,
        default_port if port is None else port,
        parsed.path.rstrip("/"),
        parsed.query,
        parsed.fragment,
    )


# The unconfigured self-hosted CLI starter URL does not bind a token to a real homeserver.
_PLACEHOLDER_HOMESERVER = _normalized_homeserver("https://matrix.example.com")


def ensure_registration_token_destination(runtime_paths: RuntimePaths, homeserver: str) -> None:
    """Refuse to send a file-sourced token to a homeserver other than the file's intended destination."""
    resolved = runtime_paths.plain_env_value_with_source(("MATRIX_REGISTRATION_TOKEN",))
    if resolved is None or resolved[2] != "env_file":
        return

    file_url = runtime_paths.env_file_values.get("MATRIX_HOMESERVER", "")
    if is_unset_env_value("MATRIX_HOMESERVER", file_url):
        file_url = DEFAULT_MATRIX_HOMESERVER
    file_destination = _normalized_homeserver(file_url)
    if (
        file_destination is not None
        and file_destination != _PLACEHOLDER_HOMESERVER
        and file_destination == _normalized_homeserver(homeserver)
    ):
        return
    msg = (
        "The .env MATRIX_REGISTRATION_TOKEN belongs to a different homeserver than the registration URL. "
        "Export MATRIX_REGISTRATION_TOKEN for the target homeserver, unset the MATRIX_HOMESERVER override, "
        "or update .env."
    )
    raise _permanent_startup_error(msg)


def registration_shared_secret_from_env(runtime_paths: RuntimePaths) -> str | None:
    """Get Synapse shared-secret registration credentials from env or file."""
    secret = runtime_paths.env_value("MATRIX_REGISTRATION_SHARED_SECRET")
    if secret is not None:
        return secret.strip()

    file_path = runtime_env_path(runtime_paths, "MATRIX_REGISTRATION_SHARED_SECRET_FILE")
    if file_path is None:
        return None
    try:
        return read_secret_file(file_path) or None
    except OSError as exc:
        msg = f"MATRIX_REGISTRATION_SHARED_SECRET_FILE is not readable: {file_path}"
        raise _permanent_startup_error(msg) from exc


def local_provisioning_client_credentials_from_env(
    runtime_paths: RuntimePaths,
) -> tuple[str, str] | None:
    """Get local provisioning client credentials from environment if configured."""
    client_id = (runtime_paths.env_value("MINDROOM_LOCAL_CLIENT_ID") or "").strip()
    client_secret = (runtime_paths.env_value("MINDROOM_LOCAL_CLIENT_SECRET") or "").strip()
    if not client_id and not client_secret:
        return None
    if not client_id or not client_secret:
        msg = (
            "Provisioning credentials are incomplete. "
            "Set both MINDROOM_LOCAL_CLIENT_ID and MINDROOM_LOCAL_CLIENT_SECRET, "
            "or run `mindroom connect` again."
        )
        raise _permanent_startup_error(msg)
    return client_id, client_secret


def local_client_headers(client_id: str, client_secret: str) -> dict[str, str]:
    """Return the headers that authenticate a paired install to the provisioning service."""
    return {
        "X-Local-MindRoom-Client-Id": client_id,
        "X-Local-MindRoom-Client-Secret": client_secret,
    }


def local_pairing_required(runtime_paths: RuntimePaths) -> bool:
    """Return whether hosted registration needs this install to pair before startup."""
    return (
        provisioning_url_from_env(runtime_paths) is not None
        and registration_token_from_env(runtime_paths) is None
        and registration_shared_secret_from_env(runtime_paths) is None
        and local_provisioning_client_credentials_from_env(runtime_paths) is None
    )
