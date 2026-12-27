"""Synthetic Ultra registration for offline provider fixtures only."""

import pytest

from mindroom.providers.gemini import ultra_registration


@pytest.fixture
def _synthetic_partner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply a non-operational registration without exposing an application override."""
    monkeypatch.setattr(
        ultra_registration,
        "_PARTNER_CLIENT",
        ultra_registration.PartnerClient("synthetic-client.invalid"),
    )
