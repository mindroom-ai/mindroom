"""One foreground notice per disconnected provider account, reset when its credentials change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.origins import configured_public_url

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

__all__ = [
    "FallbackLoginNotice",
    "claim_disconnected_notice",
    "connections_model_accounts_url",
    "format_fallback_login_notice",
    "reset_disconnected_notice",
]

_notified: set[tuple[Path, str, str]] = set()


@dataclass(frozen=True, slots=True)
class FallbackLoginNotice:
    """A successful fallback from a route requiring the requester's sign-in."""

    provider: str
    primary_model: str
    fallback_model: str


def claim_disconnected_notice(storage_root: Path, user_id: str, provider: str) -> bool:
    """Claim this account's first notice for the current disconnected episode."""
    key = (storage_root, user_id, provider)
    if key in _notified:
        return False
    _notified.add(key)
    return True


def reset_disconnected_notice(storage_root: Path, user_id: str, provider: str) -> None:
    """Let a new disconnected episode notify the user after their credentials change."""
    _notified.discard((storage_root, user_id, provider))


def connections_model_accounts_url(runtime_paths: RuntimePaths | None) -> str | None:
    """Return the configured public link to model accounts, when available."""
    public_url = configured_public_url(runtime_paths) if runtime_paths is not None else None
    return f"{public_url}/connections/#model-accounts" if public_url else None


def format_fallback_login_notice(
    notice: FallbackLoginNotice,
    *,
    fallback_label: str,
    connections_url: str | None,
) -> str:
    """Explain which model answered and how to connect the original provider."""
    provider = notice.provider.title()
    connect = (
        f"[Connect {provider}]({connections_url}) for future replies."
        if connections_url
        else f"Open your MindRoom Connections page to connect {provider} for future replies."
    )
    return f"{provider} isn't connected for your account, so I used {fallback_label} for this reply. {connect}"
