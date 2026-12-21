"""Hosted Checkout issuance with offline Stripe session and idempotency evidence."""

from unittest.mock import Mock

import pytest
import stripe
from backend.deps import verify_user
from backend.routes import stripe_routes
from backend.services import instance_lifecycle
from fastapi.testclient import TestClient
from main import app

from tests.fake_supabase import FakeSupabase


@pytest.fixture
def hosted_checkout(monkeypatch):
    db = FakeSupabase({"accounts": [{"id": "owner", "stripe_customer_id": "cus_owner"}]})
    monkeypatch.setattr(stripe_routes, "ensure_supabase", lambda: db)
    monkeypatch.setitem(
        app.dependency_overrides, verify_user, lambda: {"account_id": "owner", "email": "owner@example.com"}
    )
    gateway = Mock(
        api_key="test",
        StripeError=stripe.StripeError,
        IdempotencyError=stripe.IdempotencyError,
        InvalidRequestError=stripe.InvalidRequestError,
    )
    monkeypatch.setattr(stripe_routes, "stripe", gateway)
    monkeypatch.setattr(instance_lifecycle, "stripe", gateway)
    gateway.billing_portal.Session.create.return_value = Mock(url="https://billing.stripe.com/test_portal")
    gateway.Subscription.list.return_value.auto_paging_iter.return_value = []
    session_api = gateway.checkout.Session
    unrelated = stripe.checkout.Session.construct_from({"id": "cs_unrelated", "status": "open", "metadata": {}}, "test")
    sessions = {unrelated.id: unrelated}
    cached = {}

    def create(**params):
        key = params.pop("idempotency_key", f"unkeyed_{len(sessions)}")
        if key in cached:
            previous, response = cached[key]
            if previous != params:
                raise stripe.IdempotencyError("Idempotency key already used with different parameters")
            return response
        session_id = f"cs_{len(sessions)}"
        fields = {
            "id": session_id,
            "status": "open",
            "url": f"https://checkout.stripe.com/{session_id}",
            "metadata": params.get("metadata", {}),
            "created": 1_800_000_000,
        }
        sessions[session_id] = stripe.checkout.Session.construct_from(fields, "test")
        # Stripe replays the original body, not the current session.
        cached[key] = (params, stripe.checkout.Session.construct_from(fields, "test"))
        return cached[key][1]

    def expire(session_id):
        sessions[session_id].status = "expired"
        return sessions[session_id]

    session_api.create.side_effect = create
    session_api.expire.side_effect = expire
    session_api.retrieve.side_effect = sessions.__getitem__
    session_api.list.return_value.auto_paging_iter.side_effect = lambda: iter(sessions.values())
    client = TestClient(app)

    def checkout(tier="hobby", cycle="monthly"):
        return client.post("/stripe/checkout", json={"tier": tier, "billing_cycle": cycle})

    return checkout, sessions, db, gateway


@pytest.mark.parametrize("tier", ["byok", "hobby", "pro"])
@pytest.mark.parametrize("cycle", ["monthly", "yearly"])
@pytest.mark.parametrize("customer_id", [None, "cus_owner"])
def test_first_purchase_is_paused_before_customer_or_checkout_operations(hosted_checkout, tier, cycle, customer_id):
    checkout, _, db, gateway = hosted_checkout
    account = db.row("accounts", id="owner")
    account["stripe_customer_id"] = customer_id
    db.tables["subscriptions"] = [{"account_id": "owner", "tier": "free"}]

    response = checkout(tier, cycle)

    assert response.status_code == 403
    assert response.json() == {
        "detail": {
            "code": "hosted_purchases_paused",
            "message": "New hosted subscriptions are temporarily paused. You can self-host MindRoom or try again later.",
        }
    }
    assert account["stripe_customer_id"] == customer_id
    gateway.Customer.create.assert_not_called()
    assert not gateway.checkout.Session.mock_calls
    gateway.billing_portal.Session.create.assert_not_called()


@pytest.fixture
def retained_workspace(hosted_checkout):
    _, _, db, gateway = hosted_checkout
    db.tables["subscriptions"] = [
        {"id": "plan", "account_id": "owner", "tier": "hobby", "stripe_subscription_id": "sub_old"}
    ]
    db.tables["instances"] = [
        {
            "account_id": "owner",
            "subscription_id": "plan",
            "status": "stopped",
            "lifecycle_stopped_at": "2026-12-01T00:00:00Z",
        }
    ]
    gateway.Subscription.list.return_value.auto_paging_iter.return_value = [
        Mock(id="sub_old", status="canceled", trial_start=None)
    ]
    return hosted_checkout


@pytest.mark.parametrize("status", ["canceled", "incomplete_expired"])
@pytest.mark.parametrize("instance_status", ["stopped", "running", "error"])
def test_owner_can_resubscribe_while_workspace_is_retained(retained_workspace, status, instance_status):
    checkout, sessions, db, gateway = retained_workspace
    db.tables["instances"][0]["status"] = instance_status
    gateway.Subscription.list.return_value.auto_paging_iter.return_value[0].status = status

    response = checkout()
    assert response.status_code == 200
    assert response.json() == {"url": sessions["cs_1"].url}
    assert checkout().json() == response.json()
    gateway.checkout.Session.create.assert_called_once()


@pytest.mark.parametrize(
    ("table", "change"),
    [
        ("instances", {"status": "deprovisioned"}),
        ("instances", {"lifecycle_stopped_at": None}),
        ("instances", {"status": "running", "lifecycle_stopped_at": None}),
        ("instances", {"status": "error", "lifecycle_stopped_at": None}),
        ("instances", {"account_id": "other"}),
        ("subscriptions", {"account_id": "other"}),
        ("subscriptions", {"tier": "free"}),
        ("subscriptions", {"stripe_subscription_id": "sub_unrelated"}),
    ],
)
def test_ineligible_recovery_cannot_reuse_or_replace_open_checkout(retained_workspace, table, change):
    checkout, sessions, db, gateway = retained_workspace
    assert checkout().status_code == 200
    db.tables[table][0].update(change)
    gateway.checkout.Session.reset_mock()

    assert checkout().status_code == 403
    assert checkout("pro").status_code == 403
    assert sessions["cs_1"].status == "open"
    assert not gateway.checkout.Session.mock_calls


def test_two_workers_observing_the_same_generation_cannot_issue_two_links(retained_workspace):
    checkout, sessions, _, gateway = retained_workspace
    # Both workers read the same snapshot before either worker issues a session.
    gateway.checkout.Session.list.return_value.auto_paging_iter.side_effect = lambda: iter(())
    first = checkout()
    second = checkout()
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert checkout("pro").status_code == 409
    assert len(sessions) == 2  # One hosted session and the unrelated one.

    sessions["cs_1"].status = "complete"
    assert checkout().status_code == 409  # An idempotent POST replay still claims the session is open.
    assert len(sessions) == 2


@pytest.mark.usefixtures("reopen_hosted_purchases")
def test_price_switch_expires_the_previous_tab_unless_completion_wins(hosted_checkout):
    checkout, sessions, _, gateway = hosted_checkout
    first = checkout()
    assert first.json() == {"url": sessions["cs_1"].url}
    second = checkout("pro")
    assert second.json() == {"url": sessions["cs_2"].url}
    assert sessions["cs_1"].status == "expired"
    assert checkout("pro").json() == second.json()  # Same-second listing puts the expired session first.
    gateway.checkout.Session.expire.assert_called_once_with("cs_1")

    def complete_before_expiration(session_id):
        assert session_id == "cs_2"
        sessions[session_id].status = "complete"
        sessions[session_id].subscription = "sub_pending"
        gateway.Subscription.list.return_value.auto_paging_iter.return_value = [
            stripe.Subscription.construct_from(
                {"id": "sub_pending", "status": "incomplete", "trial_start": None}, "test"
            )
        ]
        raise stripe.InvalidRequestError("Session is no longer open", "session")

    gateway.checkout.Session.expire.side_effect = complete_before_expiration
    assert checkout().json() == {"url": "https://billing.stripe.com/test_portal"}
    assert len(sessions) == 3
    assert sessions["cs_unrelated"].status == "open"

    gateway.Subscription.list.return_value.auto_paging_iter.return_value[0].status = "canceled"
    assert checkout().json() == {"url": sessions["cs_3"].url}


def test_failed_expiration_leaves_only_the_original_checkout_until_it_expires(retained_workspace):
    checkout, sessions, _, gateway = retained_workspace
    assert checkout().status_code == 200
    gateway.checkout.Session.expire.side_effect = stripe.InvalidRequestError("Could not expire session", "session")
    assert checkout("pro").status_code == 409
    assert len(sessions) == 2
    sessions["cs_1"].status = "expired"
    assert checkout("pro").json() == {"url": sessions["cs_2"].url}
    sessions["cs_2"].status = "complete"
    sessions["cs_2"].subscription = "sub_not_listed_yet"
    assert checkout().status_code == 409
    assert len(sessions) == 3


@pytest.mark.usefixtures("reopen_hosted_purchases")
def test_first_checkout_uses_the_customer_that_won_the_account_binding(hosted_checkout):
    checkout, _, db, gateway = hosted_checkout
    account = db.row("accounts", id="owner")
    account["stripe_customer_id"] = None

    def bind_concurrently(**_):
        account["stripe_customer_id"] = "cus_owner"
        return Mock(id="cus_loser")

    gateway.Customer.create.side_effect = bind_concurrently
    assert checkout().status_code == 200
    assert account["stripe_customer_id"] == "cus_owner"
    assert gateway.Customer.create.call_args.kwargs["idempotency_key"] == "mindroom-customer:owner"
    assert gateway.checkout.Session.create.call_args.kwargs["customer"] == "cus_owner"


@pytest.mark.parametrize(("reuse", "hard_delete"), [(False, False), (True, True)])
def test_checkout_expires_its_link_if_deletion_commits_while_opening_it(retained_workspace, reuse, hard_delete):
    checkout, sessions, db, gateway = retained_workspace
    if reuse:
        assert checkout().status_code == 200

    def retrieve_after_deletion(session_id):
        if hard_delete:
            db.tables["accounts"].clear()
        else:
            db.row("accounts", id="owner")["deleted_at"] = "2026-12-18T00:00:00+00:00"
        return sessions[session_id]

    gateway.checkout.Session.retrieve.side_effect = retrieve_after_deletion
    assert checkout().status_code == 409
    assert sessions["cs_1"].status == "expired"
    gateway.checkout.Session.create.assert_called_once()


@pytest.mark.usefixtures("reopen_hosted_purchases")
def test_first_checkout_does_not_bind_customer_after_soft_delete(hosted_checkout):
    checkout, _, db, gateway = hosted_checkout
    account = db.row("accounts", id="owner")
    account["stripe_customer_id"] = None

    def create_after_deletion(**_):
        account["deleted_at"] = "2026-12-18T00:00:00+00:00"
        return Mock(id="cus_late")

    gateway.Customer.create.side_effect = create_after_deletion
    assert checkout().status_code == 409
    assert account["stripe_customer_id"] is None
    gateway.checkout.Session.create.assert_not_called()
