"""One foreground notice per disconnected provider account, reset when its credentials change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.origins import configured_public_url
from mindroom.providers.key_checks import PROVIDER_KEY_CHECKS, model_uses_probe_origin
from mindroom.providers.names import display_provider_name, provider_route

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelSelected

__all__ = [
    "FallbackLoginCapture",
    "FallbackLoginNotice",
    "connections_model_accounts_url",
    "disconnected_notice_sent",
    "fallback_provider_for_model",
    "format_fallback_login_notice",
    "mark_disconnected_notice_sent",
    "reset_disconnected_notice",
]

_notified: set[tuple[Path, str, str, str | None]] = set()


@dataclass(frozen=True, slots=True)
class FallbackLoginNotice:
    """A successful fallback from a route requiring the requester's sign-in."""

    provider: str
    fallback_model: str
    connection: str | None = None


@dataclass(slots=True)
class FallbackLoginCapture:
    """Remember the last completed login fallback within one reply attempt."""

    notice: FallbackLoginNotice | None = None

    def note(self, selected: ModelSelected) -> None:
        """Capture the provider that needed login and the model that answered instead."""
        provider = selected.login_required_provider
        self.notice = (
            FallbackLoginNotice(provider, selected.model_name, selected.login_required_connection)
            if provider is not None
            else None
        )


def disconnected_notice_sent(storage_root: Path, user_id: str, provider: str, connection: str | None = None) -> bool:
    """Check whether this account has been notified in the current disconnected episode."""
    return (storage_root.resolve(), user_id, provider, connection) in _notified


def mark_disconnected_notice_sent(
    storage_root: Path,
    user_id: str,
    provider: str,
    connection: str | None = None,
) -> None:
    """Suppress more notices for this account after a successful send."""
    _notified.add((storage_root.resolve(), user_id, provider, connection))


def reset_disconnected_notice(storage_root: Path, user_id: str, provider: str, connection: str | None = None) -> None:
    """Let a new disconnected episode notify the user after their credentials change."""
    _notified.discard((storage_root.resolve(), user_id, provider, connection))


def connections_model_accounts_url(runtime_paths: RuntimePaths | None) -> str | None:
    """Return the configured public link to model accounts, when available."""
    public_url = configured_public_url(runtime_paths) if runtime_paths is not None else None
    return f"{public_url}/connections/#model-accounts" if public_url else None


def fallback_provider_for_model(model: ModelConfig | None, *, runtime_paths: RuntimePaths | None = None) -> str | None:
    """Return the fallback provider without attributing a custom endpoint to the adapter's vendor."""
    if model is None:
        return None
    route = provider_route(model.provider)
    if route in PROVIDER_KEY_CHECKS and not model_uses_probe_origin(model, route, runtime_paths=runtime_paths):
        return None
    return model.provider


def format_fallback_login_notice(
    notice: FallbackLoginNotice,
    *,
    fallback_label: str,
    connections_url: str | None,
    fallback_provider: str | None = None,
) -> str:
    """Explain which model answered and how to connect the original provider."""
    fallback_provider_name = display_provider_name(fallback_provider)
    if fallback_provider_name and fallback_provider_name.casefold() not in fallback_label.casefold():
        fallback_label = f"{fallback_label} ({fallback_provider_name})"
    provider = notice.provider.title()
    subject = f"The requested {provider} sign-in" if notice.connection is not None else provider
    connect = (
        f"[Connect {provider}]({connections_url}) for future replies."
        if connections_url
        else f"Open your MindRoom Connections page to connect {provider} for future replies."
    )
    return f"{subject} isn't connected for your account, so I used {fallback_label} for this reply. {connect}"
