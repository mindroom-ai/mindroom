"""Compatibility normalization for persisted Matrix state."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mindroom.matrix.state import MatrixState

__all__ = ["normalize_legacy_matrix_state"]


# LEGACY_COMPAT: Persisted Matrix accounts without a homeserver domain.
# Legacy format: Persisted Matrix accounts had no homeserver domain.
# Last legacy release: v2026.4.211; replacement: v2026.4.212 persisted the provisioned account domain.
# Handling: Backfill only missing domains from current runtime configuration and rewrite the normalized state once.
# Coverage: tests/test_matrix_identity.py::TestHelperFunctions::test_matrix_state_load_migrates_legacy_accounts_to_current_schema.


def normalize_legacy_matrix_state(
    state: MatrixState,
    raw_data: object,
    *,
    current_domain: str,
) -> dict[str, object] | None:
    """Backfill historical account domains and return a rewrite only when needed."""
    for account in state.accounts.values():
        if account.domain is None:
            account.domain = current_domain

    normalized_data = state.model_dump(mode="json")
    return normalized_data if raw_data != normalized_data else None
