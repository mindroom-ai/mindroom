"""Comprehensive HTTP API tests for subscriptions endpoints."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, Mock, patch

import pytest
from backend.services.instance_lifecycle import DELETION_BILLING_MARKER
from fastapi.testclient import TestClient

from tests.fake_supabase import FakeQuery, FakeResult, FakeSupabase


class TestSubscriptionsEndpoints:
    """Test subscriptions endpoints via HTTP API."""

    @pytest.fixture
    def client(self) -> TestClient:
        """Create test client."""
        from main import app  # noqa: PLC0415

        return TestClient(app)

    @pytest.fixture
    def mock_supabase(self):
        """Mock Supabase client."""
        with patch("backend.routes.subscriptions.ensure_supabase") as mock:
            sb = MagicMock()
            mock.return_value = sb
            yield sb

    @pytest.fixture(autouse=True)
    def account_pending_deletion(self):
        """Accounts are not pending deletion unless a test says so."""
        with patch("backend.services.provisioner_service.account_pending_deletion", return_value=False) as pending:
            yield pending

    @pytest.fixture
    def mock_verify_user(self):
        """Mock user verification."""
        from main import app  # noqa: PLC0415
        from backend.deps import verify_user

        def override_verify_user():
            return {"account_id": "acc_test_123", "email": "test@example.com"}

        app.dependency_overrides[verify_user] = override_verify_user
        yield
        app.dependency_overrides.clear()

    @pytest.fixture
    def mock_stripe(self):
        """Mock Stripe client."""
        with patch("backend.routes.subscriptions.stripe") as mock:
            yield mock

    def test_get_user_subscription_success(self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock):
        """Test getting user's subscription successfully."""
        # Setup
        subscription = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "tier": "pro",
            "status": "active",
            "stripe_subscription_id": "stripe_sub_123",
            "billing_cycle": "yearly",
            "price_cents": 192000,
            "current_period_start": datetime.now(UTC).isoformat(),
            "current_period_end": (datetime.now(UTC) + timedelta(days=30)).isoformat(),
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[subscription])

        # Make request
        response = client.get("/my/subscription")

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "sub_123"
        assert data["tier"] == "pro"
        assert data["status"] == "active"
        assert (data["billing_cycle"], data["price_cents"]) == ("yearly", 192000)
        assert data["can_run_instances"] is True
        assert data["stripe_subscription_ended"] is False
        assert data["trial_days_remaining"] is None

    def test_get_user_subscription_auto_creates_free_plan(
        self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock
    ):
        """When no subscription exists we create a real free tier row in Supabase."""
        table = mock_supabase.table.return_value
        table.select.return_value.eq.return_value.limit.return_value.execute.return_value = Mock(data=[])

        inserted_at = datetime.now(UTC).isoformat()
        inserted_row = {
            "id": "sub_auto_123",
            "account_id": "acc_test_123",
            "tier": "free",
            "status": "active",
            "stripe_subscription_id": None,
            "stripe_customer_id": None,
            "current_period_start": None,
            "current_period_end": None,
            "trial_ends_at": None,
            "cancelled_at": None,
            "created_at": inserted_at,
            "updated_at": inserted_at,
        }
        table.insert.return_value.execute.return_value = Mock(data=[inserted_row.copy()])

        response = client.get("/my/subscription")

        assert response.status_code == 200
        data = response.json()

        insert_payload = table.insert.call_args[0][0]
        assert insert_payload["tier"] == "free"
        assert insert_payload["status"] == "active"

        assert data["id"] == inserted_row["id"]
        assert data["tier"] == "free"
        assert data["status"] == "active"
        assert data["can_run_instances"] is False
        assert data["stripe_subscription_ended"] is True
        assert data["trial_days_remaining"] is None
        assert data["created_at"] == inserted_at
        assert data["updated_at"] == inserted_at

    def test_cancel_subscription_success(
        self, client: TestClient, mock_supabase: MagicMock, mock_stripe: Mock, mock_verify_user: Mock
    ):
        """Test canceling subscription successfully."""
        # Setup
        subscription = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "stripe_subscription_id": "stripe_sub_123",
            "status": "active",
        }
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[subscription])

        # Mock Stripe cancellation
        mock_stripe_sub = Mock()
        mock_stripe_sub.status = "canceled"
        mock_stripe_sub.canceled_at = 1700000000
        mock_stripe_sub.id = "stripe_sub_123"
        mock_stripe.Subscription.modify.return_value = mock_stripe_sub

        mock_supabase.table().update().eq().execute.return_value = Mock(data=[{"id": "sub_123", "status": "cancelled"}])

        # Make request with valid JSON body
        response = client.post("/my/subscription/cancel", json={"cancel_at_period_end": True})

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "cancelled" in data["message"] or "canceled" in data["message"]
        # The customer's own cancellation drops a stale account deletion marker, so no later deletion resumes it.
        mock_stripe.Subscription.modify.assert_called_once_with(
            "stripe_sub_123", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: ""}
        )

    def test_cancel_subscription_no_subscription(
        self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock
    ):
        """Test canceling when no subscription exists."""
        # Setup
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[])

        # Make request
        response = client.post("/my/subscription/cancel", json={"cancel_at_period_end": True})

        # Verify
        assert response.status_code == 404
        assert "No subscription found" in response.json()["detail"]

    def test_cancel_subscription_rate_limit(
        self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock
    ) -> None:
        """The HTTP request, not the cancel JSON body, identifies the caller for SlowAPI."""
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[])
        responses = [client.post("/my/subscription/cancel", json={"cancel_at_period_end": True}) for _ in range(6)]
        assert [response.status_code for response in responses] == [404] * 5 + [429]

    def test_cancel_subscription_already_cancelled(
        self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock
    ):
        """Test canceling already cancelled subscription."""
        # Setup
        subscription = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "status": "cancelled",
            "stripe_subscription_id": "stripe_sub_123",
        }
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[subscription])

        # Make request
        response = client.post("/my/subscription/cancel", json={"cancel_at_period_end": True})

        # Verify
        assert response.status_code == 400
        assert "already cancelled" in response.json()["detail"]

    def test_cancel_subscription_stripe_error(
        self, client: TestClient, mock_supabase: MagicMock, mock_stripe: Mock, mock_verify_user: Mock
    ):
        """Test canceling subscription with Stripe error."""
        # Setup
        subscription = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "stripe_subscription_id": "stripe_sub_123",
            "status": "active",
        }
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[subscription])

        # Mock Stripe error
        mock_stripe.Subscription.modify.side_effect = Exception("Stripe error")

        # Make request
        response = client.post("/my/subscription/cancel", json={"cancel_at_period_end": True})

        # Verify
        assert response.status_code == 500
        assert "Failed to cancel" in response.json()["detail"]

    def test_account_pending_deletion_cannot_cancel_its_subscription(
        self,
        client: TestClient,
        mock_supabase: MagicMock,
        mock_stripe: Mock,
        mock_verify_user: Mock,
        account_pending_deletion: Mock,
    ):
        """Teardown cancels the subscription without a refund, so the deletion has to be cancelled first."""
        account_pending_deletion.return_value = True

        response = client.post("/my/subscription/cancel", json={"cancel_at_period_end": False})

        assert response.status_code == 409
        mock_stripe.Subscription.modify.assert_not_called()
        mock_stripe.Subscription.delete.assert_not_called()

    def test_unauthorized_access(self, client: TestClient):
        """Test accessing endpoints without authentication."""
        from main import app  # noqa: PLC0415
        from backend.deps import verify_user
        from fastapi import HTTPException

        def override_verify_user():
            raise HTTPException(status_code=401, detail="Unauthorized")

        app.dependency_overrides[verify_user] = override_verify_user
        try:
            response = client.get("/my/subscription")
            assert response.status_code == 401
        finally:
            app.dependency_overrides.clear()

    def test_subscription_with_trial(self, client: TestClient, mock_supabase: MagicMock, mock_verify_user: Mock):
        """Test getting subscription with trial period."""
        # Setup
        trial_end = datetime.now(UTC) + timedelta(days=7)
        subscription = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "tier": "pro",
            "status": "trialing",
            "trial_ends_at": trial_end.isoformat(),
            "stripe_subscription_id": "stripe_sub_123",
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        mock_supabase.table().select().eq().limit().execute.return_value = Mock(data=[subscription])

        # Make request
        response = client.get("/my/subscription")

        # Verify
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "trialing"
        assert data["trial_ends_at"] is not None
        assert data["can_run_instances"] is True
        assert data["trial_days_remaining"] == 7

    @pytest.mark.parametrize(
        "status", ["paused", "active", "trialing", None], ids=["unchanged", "paid", "extended", "gone"]
    )
    def test_expired_trial_read_respects_concurrent_changes(
        self, client: TestClient, mock_verify_user: Mock, status: str | None
    ) -> None:
        now = datetime.now(UTC)
        expired_trial = {
            "id": "sub_123",
            "account_id": "acc_test_123",
            "tier": "pro",
            "status": "trialing",
            "trial_ends_at": (now - timedelta(days=1)).isoformat(),
            "stripe_subscription_id": None,
            "updated_at": (now - timedelta(days=2)).isoformat(),
        }
        db = FakeSupabase({"subscriptions": [expired_trial]})
        execute = FakeQuery.execute
        attempts = 0

        def update_after_read(query: FakeQuery) -> FakeResult:
            nonlocal attempts
            if query.action == "update":
                attempts += 1
                if status == "active":
                    expired_trial.update(status=status, stripe_subscription_id="sub_paid", updated_at=now.isoformat())
                elif status == "trialing":
                    expired_trial.update(
                        trial_ends_at=(now + timedelta(days=2)).isoformat(), updated_at=now.isoformat()
                    )
                elif status is None:
                    db.tables["subscriptions"].clear()
            return execute(query)

        with (
            patch("backend.routes.subscriptions.ensure_supabase", return_value=db),
            patch.object(FakeQuery, "execute", update_after_read),
        ):
            response = client.get("/my/subscription")

        assert attempts == 1
        if status is None:
            assert response.status_code == 404
            return
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == expired_trial["status"] == status
        assert data["updated_at"] == expired_trial["updated_at"]
        assert data["stripe_subscription_id"] == expired_trial["stripe_subscription_id"]
        assert data["can_run_instances"] is (status != "paused")
        if status == "paused":
            assert data["trial_days_remaining"] == 0
