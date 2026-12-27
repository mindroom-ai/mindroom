"""Dependency-light registration gate shared by config and the local Ultra login."""

from dataclasses import dataclass, field
from typing import Final

from mindroom.model_defaults import GOOGLE_GEMINI_HELIUM

ULTRA_AUTH_MODE = "google_ai_ultra"
ULTRA_MODELS = frozenset(
    {
        GOOGLE_GEMINI_HELIUM,
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
    },
)


class PartnerUnavailableError(ValueError):
    """An approved Google AI Ultra registration is absent from this build."""


@dataclass(frozen=True, slots=True)
class PartnerClient:
    """A MindRoom registration, available only to synthetic fixtures in this draft."""

    client_id: str = field(repr=False)


_PARTNER_CLIENT: Final[PartnerClient | None] = None


def require_partner() -> PartnerClient:
    """Fail before opening a browser, reading credentials, or sending any HTTP request."""
    if _PARTNER_CLIENT is None:
        msg = "Google AI Ultra is disabled pending partner approval."
        raise PartnerUnavailableError(msg)
    return _PARTNER_CLIENT


__all__ = ["ULTRA_AUTH_MODE", "ULTRA_MODELS", "PartnerClient", "PartnerUnavailableError", "require_partner"]
