"""Shared fixtures for the SaaS backend tests."""

import os
from unittest.mock import AsyncMock, MagicMock, patch

# An empty kubeconfig keeps any unmocked kubectl or helm call off real clusters.
os.environ["KUBECONFIG"] = os.devnull

import backend.auth_monitor  # noqa: E402
import pytest  # noqa: E402
from backend.deps import limiter  # noqa: E402
from tests.fake_supabase import FakeSupabase  # noqa: E402


@pytest.fixture
def reopen_hosted_purchases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise first-purchase checkout mechanics with the temporary pause lifted."""
    monkeypatch.setattr("backend.routes.stripe_routes._NEW_HOSTED_PURCHASES_PAUSED", False)


@pytest.fixture
def byok_start_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give route tests stopped deployments without platform-paid keys."""
    db = FakeSupabase({"instances": [{"instance_id": number, "tier": "byok"} for number in (1, 2, 123, 555)]})
    monkeypatch.setattr("backend.services.provisioner_service.ensure_supabase", lambda: db)


@pytest.fixture(autouse=True)
def reset_limiter():
    """Reset the in-memory limiter before each test."""
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture(autouse=True)
def reset_auth_lockout():
    """Forget failed authentications, which every test client shares one address for, before each test."""
    backend.auth_monitor.failed_attempts.clear()
    backend.auth_monitor.blocked_ips.clear()


@pytest.fixture
def stub_uninstall_cleanup():
    """Stub the kubectl, Supabase, and OpenRouter side effects of uninstall_instance beyond Helm."""
    with (
        patch("backend.services.provisioner_service.run_kubectl", new=AsyncMock(return_value=(0, "", ""))) as kubectl,
        patch("backend.services.provisioner_service.ensure_supabase", return_value=MagicMock()),
        patch("backend.services.provisioner_service.get_instance", return_value=None),
    ):
        yield kubectl
