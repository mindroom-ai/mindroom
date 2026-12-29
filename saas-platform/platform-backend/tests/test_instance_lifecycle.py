"""Hosted instances follow their subscription: stop, restart, and tear down."""

from __future__ import annotations

import base64
import contextlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch

import pytest
import stripe
from backend.deps import verify_admin, verify_user, verify_user_allow_deleted
from backend.openrouter import CreatedOpenRouterKey, OpenRouterError, OpenRouterKeyNotFoundError
from backend.pricing import get_plan_details
from backend.routes.webhooks import handle_payment_succeeded
from backend.scripts import invalidate_openrouter_key_limit
from backend.services.instance_lifecycle import (
    DELETION_BILLING_MARKER,
    LifecycleSummary,
    lifecycle_overview,
    reconcile_all_subscriptions,
    reconcile_subscription_instances,
)
from backend.services.provisioner_service import (
    InstanceClaimLostError,
    provision_instance,
    revoke_instance_openrouter_key,
    set_instance_openrouter_key_disabled,
    set_instance_openrouter_key_limit,
)
from backend.tasks.cleanup import run_cleanup_job
from fastapi import HTTPException
from fastapi.testclient import TestClient
from main import app
from supabase import PostgrestAPIError

from tests.fake_supabase import FakeQuery, FakeResult, FakeSupabase

ACCOUNT_ID = "00000000-0000-0000-0000-000000000001"
SUBSCRIPTION_ID = "11111111-1111-1111-1111-111111111111"
MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "supabase/migrations"
LEGACY = "backend.services.legacy_instance_lifecycle"
LIFECYCLE = "backend.services.instance_lifecycle"
SERVICE = "backend.services.provisioner_service"
PERIOD_END = 1_790_000_000


@dataclass
class Platform:
    """Fake database plus the Kubernetes, provisioning, and OpenRouter side effects of the lifecycle."""

    db: FakeSupabase
    kubectl: AsyncMock
    start: AsyncMock
    provision: AsyncMock
    uninstall: AsyncMock
    set_key_disabled: AsyncMock
    limit_key: AsyncMock
    stripe: Mock

    def instance(self) -> dict[str, Any]:
        return self.db.row("instances", instance_id=7)

    def subscription(self) -> dict[str, Any]:
        return self.db.row("subscriptions", id=SUBSCRIPTION_ID)

    def scaled_down(self) -> bool:
        return call(["scale", "deployment/mindroom-7", "--replicas=0"], namespace="mindroom-instances") in (
            self.kubectl.await_args_list
        )


def _subscription(status: str, **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "id": SUBSCRIPTION_ID,
        "account_id": ACCOUNT_ID,
        "stripe_subscription_id": "sub_stripe_1",
        "tier": "hobby",
        "status": status,
        "trial_ends_at": None,
        "updated_at": "2026-09-01T00:00:00+00:00",
        **fields,
    }


def _instance(status: str, **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "id": "instance-row-7",
        "instance_id": 7,
        "subscription_id": SUBSCRIPTION_ID,
        "account_id": ACCOUNT_ID,
        "status": status,
        "tier": "hobby",
        "openrouter_key_hash": "key_hash_7",
        "openrouter_key_limit_usd": get_plan_details("hobby").included_ai_budget_usd,
        "openrouter_key_limit_reset": "monthly",
        "lifecycle_stopped_at": None,
        "teardown_after": None,
        "lifecycle_error": None,
        "lifecycle_error_at": None,
        **fields,
    }


@pytest.fixture
def platform() -> Iterator[Platform]:
    db = FakeSupabase(
        {
            "accounts": [{"id": ACCOUNT_ID, "email": "customer@example.com", "stripe_customer_id": "cus_1"}],
            "subscriptions": [],
            "instances": [],
            # Most lifecycle tests model a paying workspace on the default Stripe subscription.
            "payments": [{"subscription_id": "sub_stripe_1", "amount": 20, "status": "succeeded"}],
            "webhook_events": [],
            "cleanup_runs": [],
        }
    )

    def mark(status: str) -> AsyncMock:
        async def side_effect(instance_id: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
            db.row("instances", instance_id=instance_id)["status"] = status
            return {"success": True, "message": status}

        return AsyncMock(side_effect=side_effect)

    async def provision(
        _sb: Any,  # noqa: ANN401
        *,
        data: dict[str, Any],
        background_tasks: Any,  # noqa: ANN401, ARG001
        resume_lifecycle_hold: bool,  # noqa: ARG001
        expected_status: str | None,  # noqa: ARG001
        now: datetime,  # noqa: ARG001
    ) -> dict[str, Any]:
        # Like provision_instance, a successful deploy records the tier it deployed.
        db.row("instances", instance_id=data["instance_id"]).update(
            {"status": "running", "tier": data["tier"], "openrouter_key_hash": "key_hash_new"}
        )
        return {"success": True}

    platform = Platform(
        db=db,
        kubectl=AsyncMock(return_value=(0, "scaled", "")),
        start=mark("running"),
        provision=AsyncMock(side_effect=provision),
        uninstall=mark("deprovisioned"),
        set_key_disabled=AsyncMock(),
        limit_key=AsyncMock(),
        stripe=Mock(api_key=""),
    )
    platform.stripe.InvalidRequestError = stripe.InvalidRequestError
    platform.stripe.checkout.Session.list.return_value.auto_paging_iter.return_value = []
    platform.stripe.checkout.Session.expire.return_value.status = "expired"
    with (
        patch(f"{LIFECYCLE}.ensure_supabase", return_value=db),
        patch("backend.routes.webhooks.ensure_supabase", return_value=db),
        patch("backend.tasks.cleanup.ensure_supabase", return_value=db),
        patch(f"{LIFECYCLE}.run_kubectl", platform.kubectl),
        patch(f"{LIFECYCLE}.check_deployment_exists", AsyncMock(return_value=True)),
        patch(f"{LEGACY}.check_deployment_exists", AsyncMock(return_value=True)),
        patch(f"{LIFECYCLE}.start_instance", platform.start),
        patch(f"{LIFECYCLE}.provision_instance", platform.provision),
        patch(f"{LIFECYCLE}.uninstall_instance", platform.uninstall),
        patch(f"{LIFECYCLE}.set_instance_openrouter_key_disabled", platform.set_key_disabled),
        patch(f"{LIFECYCLE}.set_instance_openrouter_key_limit", platform.limit_key),
        patch(f"{LIFECYCLE}.stripe", platform.stripe),
        patch("backend.routes.webhooks.STRIPE_WEBHOOK_SECRET", "whsec_test"),
    ):
        yield platform


def _send_webhook(event_type: str, obj: dict[str, Any], *, live_is_payload: bool = True) -> dict[str, Any]:
    event = Mock(id=f"evt_{event_type}", type=event_type)
    event.data.object = obj
    with (
        patch("backend.routes.webhooks.stripe.Webhook.construct_event", return_value=event),
        patch("backend.routes.webhooks.stripe.Subscription.retrieve", return_value=obj)
        if live_is_payload and event_type in {"customer.subscription.created", "customer.subscription.updated"}
        else contextlib.nullcontext(),
    ):
        response = TestClient(app).post("/webhooks/stripe", content=b"{}", headers={"Stripe-Signature": "sig"})
    assert response.status_code == 200
    return response.json()


def _stripe_subscription(status: str, tier: str = "hobby") -> dict[str, Any]:
    return {
        "id": "sub_stripe_1",
        "customer": "cus_1",
        "status": status,
        "items": {"data": [{"price": {"id": f"price_{tier}", "metadata": {"tier": tier, "billing_cycle": "monthly"}}}]},
        "trial_end": None,
        "canceled_at": None,
    }


@pytest.mark.parametrize("payment_first", [True, False], ids=["payment-first", "creation-first"])
def test_first_payment_unlocks_provisioning_without_an_existing_instance(
    platform: Platform, payment_first: bool
) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="free", stripe_subscription_id=None))
    platform.db.tables["payments"].clear()
    creation = _stripe_subscription("incomplete", "byok")
    paid = _stripe_subscription("active", "byok")
    invoice = {
        "id": "in_first",
        "customer": "cus_1",
        "currency": "usd",
        "created": 1_790_000_000,
        "amount_paid": 1000,
        "parent": {"subscription_details": {"subscription": "sub_stripe_1"}},
    }
    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = paid if payment_first else creation
    platform.stripe.Invoice.list.return_value = Mock(data=[])

    with patch("backend.routes.webhooks.stripe.Subscription.retrieve", platform.stripe.Subscription.retrieve):
        if payment_first:
            _send_webhook("invoice.payment_succeeded", invoice)
        _send_webhook("customer.subscription.created", creation, live_is_payload=False)
        if not payment_first:
            assert platform.subscription()["status"] == "incomplete"
            platform.stripe.Subscription.retrieve.return_value = paid
            _send_webhook("invoice.payment_succeeded", invoice | {"id": "in_no_charge", "amount_paid": 0})
            assert platform.subscription()["status"] == "incomplete"
            _send_webhook("invoice.payment_succeeded", invoice)
        assert platform.subscription()["status"] == "active"
        _send_webhook("customer.subscription.created", creation, live_is_payload=False)

    # The dashboard enables the first-start action based on this read, not a provisioning attempt.
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID}
    try:
        with patch("backend.routes.subscriptions.ensure_supabase", return_value=platform.db):
            response = TestClient(app).get("/my/subscription")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["status"] == "active"
    assert response.json()["can_run_instances"] is True
    assert not platform.db.tables["instances"]


def _pro_key() -> dict[str, Any]:
    """Stored metadata of the platform-paid key a pro instance was provisioned with."""
    return {
        "openrouter_key_hash": "key_hash_pro",
        "openrouter_key_limit_usd": get_plan_details("pro").included_ai_budget_usd,
        "openrouter_key_limit_reset": "monthly",
    }


def _held(now: datetime) -> dict[str, Any]:
    return {
        "lifecycle_stopped_at": (now - timedelta(days=2)).isoformat(),
        "teardown_after": (now + timedelta(days=28)).isoformat(),
    }


def _unreachable_cluster() -> AsyncMock:
    return AsyncMock(side_effect=RuntimeError("kubectl get deployment/mindroom-7 failed: connection refused"))


def _pending_deletion(platform: Platform, *, days_ago: float = 1) -> None:
    deleted_at = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()
    platform.db.row("accounts", id=ACCOUNT_ID).update({"deleted_at": deleted_at, "status": "deleted"})


def _stripe_lists(platform: Platform, *subscriptions: Mock) -> None:
    """List the subscriptions for the account's Stripe customer, and none for any other customer."""
    platform.stripe.api_key = "sk_test"
    listed = platform.stripe.Subscription.list.return_value
    listed.auto_paging_iter.return_value = list(subscriptions)
    platform.stripe.Subscription.list.side_effect = lambda *, customer, **_kwargs: (
        listed if customer == "cus_1" else Mock(auto_paging_iter=Mock(return_value=[]))
    )


def _stripe_sub(
    stripe_id: str, status: str, *, ends: bool = False, ends_on: int | None = None, marked: bool = False
) -> MagicMock:
    """A Stripe subscription as the list API returns it, optionally already set to end with its period or on a date.

    Its paid period ends at PERIOD_END. Stripe sets `cancel_at` in both cases, and `cancel_at_period_end` only in the
    first.
    """
    metadata = {DELETION_BILLING_MARKER: "none"} if marked else {}
    cancel_at = PERIOD_END if ends else ends_on
    subscription = MagicMock(id=stripe_id, status=status, cancel_at_period_end=ends, cancel_at=cancel_at)
    subscription.metadata = metadata
    subscription.__getitem__.side_effect = {"items": {"data": [{"current_period_end": PERIOD_END}]}}.__getitem__
    return subscription


def _claimable(platform: Platform) -> None:
    """Let the nightly cleanup claim the pending account, as claim_account_hard_delete does after the grace period."""
    platform.db.rpc_results["claim_account_hard_delete"] = True


def test_webhook_cancel_stops_instance_disables_key_and_schedules_teardown(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))

    _send_webhook("customer.subscription.deleted", {"id": "sub_stripe_1"})

    instance = platform.instance()
    assert platform.subscription()["status"] == "cancelled"
    assert instance["status"] == "stopped"
    assert platform.scaled_down()
    platform.set_key_disabled.assert_awaited_once()
    assert platform.set_key_disabled.await_args.kwargs == {"disabled": True}
    teardown_after = datetime.fromisoformat(instance["teardown_after"])
    assert teardown_after - datetime.fromisoformat(instance["lifecycle_stopped_at"]) == timedelta(days=30)
    platform.uninstall.assert_not_awaited()


def test_stripe_canceled_status_is_stored_as_cancelled_and_stops_instance(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))

    _send_webhook("customer.subscription.updated", _stripe_subscription("canceled"))

    assert platform.subscription()["status"] == "cancelled"
    assert platform.instance()["status"] == "stopped"


def test_webhook_resubscribe_starts_instance_and_reenables_key(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )

    _send_webhook("customer.subscription.created", _stripe_subscription("active"))

    instance = platform.instance()
    platform.start.assert_awaited_once_with(7)
    assert instance["status"] == "running"
    assert platform.set_key_disabled.await_args.kwargs == {"disabled": False}
    assert instance["lifecycle_stopped_at"] is None
    assert instance["teardown_after"] is None


@pytest.mark.asyncio
async def test_resubscribe_after_teardown_reprovisions_instance(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "deprovisioned",
            openrouter_key_hash=None,
            lifecycle_stopped_at=(now - timedelta(days=40)).isoformat(),
            teardown_after=(now - timedelta(days=10)).isoformat(),
        )
    )

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.provision.assert_awaited_once()
    assert platform.provision.await_args.kwargs["data"] == {
        "subscription_id": SUBSCRIPTION_ID,
        "account_id": ACCOUNT_ID,
        "tier": "hobby",
        "instance_id": 7,
    }
    assert platform.instance()["status"] == "running"
    assert platform.instance()["lifecycle_stopped_at"] is None


@pytest.mark.asyncio
async def test_resume_of_a_torn_down_instance_another_replica_claimed_mints_no_key(platform: Platform) -> None:
    """A torn-down instance that another backend replica starts reprovisioning first is not deployed again."""
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "deprovisioned",
            openrouter_key_hash=None,
            lifecycle_stopped_at=(now - timedelta(days=40)).isoformat(),
            teardown_after=(now - timedelta(days=10)).isoformat(),
        )
    )
    read_instances = FakeQuery.execute

    def claim_after_read(query: FakeQuery) -> FakeResult:
        result = read_instances(query)
        if query.table_name == "instances" and query.action == "select":
            platform.instance()["status"] = "provisioning"
        return result

    with (
        patch(f"{LIFECYCLE}.provision_instance", provision_instance),
        patch.object(FakeQuery, "execute", claim_after_read),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.create_openrouter_key") as mint,
    ):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    mint.assert_not_called()
    platform.set_key_disabled.assert_not_awaited()
    assert summary.instances_resumed == 0
    assert summary.errors == []
    assert platform.instance()["status"] == "provisioning"
    assert platform.instance()["lifecycle_stopped_at"] is not None


@pytest.mark.asyncio
async def test_plan_redeploy_never_revokes_the_key_another_replica_recorded_but_has_not_published(
    platform: Platform,
) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="hobby"))
    platform.db.tables["instances"].append(_instance("running", tier="pro", **_pro_key()))
    read_instances = FakeQuery.execute

    def claim_after_read(query: FakeQuery) -> FakeResult:
        # Another replica claims the instance right after this run read it, and records its new key before it
        # writes the key into the still empty instance Secret.
        result = read_instances(query)
        if query.table_name == "instances" and query.action == "select":
            platform.instance().update({"status": "provisioning", "openrouter_key_hash": "hash_other"})
        return result

    with (
        patch(f"{LIFECYCLE}.provision_instance", provision_instance),
        patch.object(FakeQuery, "execute", claim_after_read),
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.set_openrouter_key_limit", Mock()),
        patch(f"{SERVICE}.delete_openrouter_key") as delete_key,
        patch(f"{SERVICE}.create_openrouter_key") as mint,
    ):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    delete_key.assert_not_called()
    mint.assert_not_called()
    assert summary.errors == []
    assert platform.instance()["openrouter_key_hash"] == "hash_other"
    assert platform.instance()["status"] == "provisioning"


@pytest.mark.asyncio
async def test_resume_keeps_the_instance_held_when_its_account_deletion_lands_meanwhile(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(now)))
    start = platform.start.side_effect

    async def start_while_the_account_deletion_lands(instance_id: Any) -> dict[str, Any]:  # noqa: ANN401
        # A deletion request on another backend replica marks the account while this replica starts the instance.
        _pending_deletion(platform, days_ago=0)
        return await start(instance_id)

    platform.start.side_effect = start_while_the_account_deletion_lands

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    platform.start.assert_awaited_once_with(7)
    assert summary.instances_resumed == 0
    assert platform.scaled_down()
    assert [key_call.kwargs for key_call in platform.set_key_disabled.await_args_list] == [{"disabled": True}]
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["lifecycle_stopped_at"] is not None


@pytest.mark.asyncio
async def test_resume_keeps_the_instance_held_when_its_account_deletion_lands_while_a_vanished_key_is_replaced(
    platform: Platform,
) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(now)))
    platform.set_key_disabled.side_effect = [OpenRouterKeyNotFoundError("status 404"), None]
    provision = platform.provision.side_effect

    async def provision_while_the_account_deletion_lands(*args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        # A deletion request on another backend replica marks the account while this replica replaces the key.
        _pending_deletion(platform, days_ago=0)
        return await provision(*args, **kwargs)

    platform.provision.side_effect = provision_while_the_account_deletion_lands

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    platform.provision.assert_awaited_once()
    assert summary.instances_resumed == 0
    assert platform.scaled_down()
    assert [key_call.kwargs for key_call in platform.set_key_disabled.await_args_list] == [
        {"disabled": False},
        {"disabled": True},
    ]
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["lifecycle_stopped_at"] is not None


@pytest.mark.asyncio
async def test_resume_keeps_the_replacement_key_another_run_recorded_after_the_old_one_vanished(
    platform: Platform,
) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(now)))

    async def key_gone(_instance_row: dict[str, Any], *, disabled: bool) -> None:
        if not disabled:
            # Another run that found the key gone too recorded its replacement and claimed the redeploy first.
            platform.instance()["openrouter_key_hash"] = "hash_other"
            msg = "OpenRouter key not found"
            raise OpenRouterKeyNotFoundError(msg)

    platform.set_key_disabled.side_effect = key_gone
    platform.provision.side_effect = InstanceClaimLostError

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    assert platform.instance()["openrouter_key_hash"] == "hash_other"


def test_manually_stopped_instance_of_entitled_subscription_stays_stopped(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped"))

    _send_webhook("customer.subscription.updated", _stripe_subscription("active"))

    platform.start.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"


def test_webhook_succeeds_when_kubernetes_is_down_and_records_error(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.kubectl.return_value = (1, "", "Unable to connect to the server")

    body = _send_webhook("customer.subscription.deleted", {"id": "sub_stripe_1"})

    instance = platform.instance()
    assert body == {"received": True, "error": None}
    assert instance["status"] == "running"
    assert "Unable to connect to the server" in instance["lifecycle_error"]
    assert instance["teardown_after"] is not None


@pytest.mark.asyncio
async def test_nightly_job_catches_missed_cancellation_and_records_run(platform: Platform) -> None:
    # The DB says cancelled, but no webhook stopped the instance, and its status was left as error.
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("error"))

    with (
        patch(
            "backend.tasks.cleanup.cleanup_soft_deleted_accounts", return_value={"accounts_deleted": 0, "errors": []}
        ),
        patch("backend.tasks.cleanup.cleanup_old_audit_logs", return_value={"audit_logs_deleted": 0}),
    ):
        run = await run_cleanup_job()

    assert run["ok"] is True
    assert platform.scaled_down()
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["teardown_after"] is not None
    assert run["summary"]["instance_lifecycle"]["instances_stopped"] == 1
    assert platform.db.tables["cleanup_runs"] == [{**run, "id": platform.db.tables["cleanup_runs"][0]["id"]}]


@pytest.mark.asyncio
async def test_nightly_job_reports_a_pending_scan_failure_without_skipping_existing_instances(
    platform: Platform,
) -> None:
    platform.db.tables["subscriptions"].append(_subscription("unpaid"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")
    execute = FakeQuery.execute

    def fail_on_later_page(query: FakeQuery) -> FakeResult:
        if query.table_name == "subscriptions" and query.row_range and query.row_range[0] > 0:
            msg = "pending page unavailable"
            raise RuntimeError(msg)
        return execute(query)

    with _cleanup_with_other_tasks_stubbed(), patch.object(FakeQuery, "execute", fail_on_later_page):
        run = await run_cleanup_job()

    assert platform.instance()["status"] == "stopped"
    assert run["ok"] is False
    assert run["summary"]["instance_lifecycle"]["errors"] == [
        "pending Stripe subscription scan: pending page unavailable"
    ]


@pytest.mark.asyncio
async def test_past_due_subscription_keeps_instance_running(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("past_due"))
    platform.db.tables["instances"].append(_instance("running"))

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.kubectl.assert_not_awaited()
    platform.set_key_disabled.assert_not_awaited()
    platform.limit_key.assert_not_awaited()
    assert platform.instance()["status"] == "running"
    assert platform.instance()["teardown_after"] is None
    assert summary.errors == []


def test_payment_failure_does_not_make_incomplete_subscription_past_due(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("incomplete"))

    _send_webhook(
        "invoice.payment_failed",
        {"id": "in_1", "customer": "cus_1", "parent": {"subscription_details": {"subscription": "sub_stripe_1"}}},
    )

    assert platform.subscription()["status"] == "incomplete"


@pytest.mark.asyncio
async def test_teardown_waits_for_grace_period(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=29)).isoformat(),
            teardown_after=(now + timedelta(days=1)).isoformat(),
        )
    )

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)
    platform.uninstall.assert_not_awaited()

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now + timedelta(days=1, minutes=1))
    platform.uninstall.assert_awaited_once_with(7)
    assert platform.instance()["status"] == "deprovisioned"
    assert summary.instances_torn_down == 1


@pytest.mark.asyncio
async def test_teardown_skipped_when_subscription_became_entitled(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=31)).isoformat(),
            teardown_after=(now - timedelta(days=1)).isoformat(),
        )
    )

    async def resubscribe_while_stopping(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:  # noqa: ANN401
        platform.subscription()["status"] = "active"
        return 0, "scaled", ""

    platform.kubectl.side_effect = resubscribe_while_stopping

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    platform.uninstall.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["active", "unpaid", "stripe-unavailable"])
async def test_due_teardown_verifies_pending_payment_after_holding_instance(platform: Platform, outcome: str) -> None:
    now = datetime.now(UTC)
    platform.db.tables["payments"].clear()
    platform.db.tables["subscriptions"].append(_subscription("incomplete"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(now - timedelta(days=30))))
    platform.stripe.api_key = "test"
    stripe_status = "unpaid" if outcome == "unpaid" else "active"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription(stripe_status)
    platform.stripe.Invoice.list.return_value = Mock(data=[])

    async def record_payment_while_holding(_instance: dict[str, Any], *, disabled: bool) -> None:
        # The webhook's write needs no lifecycle lock, but its follow-up reconciliation does.
        assert disabled and platform.subscription()["status"] in {"incomplete", "unpaid"}
        handle_payment_succeeded(
            {
                "id": "in_paid",
                "customer": "cus_1",
                "currency": "usd",
                "created": int(now.timestamp()),
                "amount_paid": 1000,
                "parent": {"subscription_details": {"subscription": "sub_stripe_1"}},
            }
        )
        if outcome == "stripe-unavailable":
            platform.stripe.Subscription.retrieve.side_effect = stripe.APIConnectionError("Stripe unavailable")

    platform.set_key_disabled.side_effect = record_payment_while_holding
    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    if outcome == "unpaid":
        platform.uninstall.assert_awaited_once_with(7)
        assert summary.instances_torn_down == 1
    else:
        platform.uninstall.assert_not_awaited()
    if outcome == "stripe-unavailable":
        assert "Stripe unavailable" in platform.instance()["lifecycle_error"]
    else:
        assert platform.subscription()["status"] == outcome
        assert summary.errors == []


@pytest.mark.asyncio
async def test_one_failing_cleanup_task_does_not_skip_the_others(platform: Platform) -> None:
    audit_logs = Mock(return_value={"audit_logs_deleted": 3})
    reconcile = AsyncMock(return_value=LifecycleSummary())
    with (
        patch("backend.tasks.cleanup.cleanup_soft_deleted_accounts", side_effect=RuntimeError("rpc denied")),
        patch("backend.tasks.cleanup.cleanup_old_audit_logs", audit_logs),
        patch("backend.tasks.cleanup.reconcile_all_subscriptions", reconcile),
    ):
        run = await run_cleanup_job()

    audit_logs.assert_called_once()
    reconcile.assert_awaited_once()
    assert run["ok"] is False
    assert run["summary"]["accounts"] == {"error": "rpc denied"}
    assert platform.db.tables["cleanup_runs"][0]["ok"] is False


def test_provision_route_restarts_held_instance(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with patch("backend.routes.instances.ensure_supabase", return_value=platform.db):
            response = TestClient(app).post("/my/instances/provision")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["message"] == "Instance restarted"
    platform.start.assert_awaited_once_with(7)


def test_admin_lifecycle_overview_reports_last_run_pending_and_stuck(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].extend(
        [_subscription("cancelled"), _subscription("cancelled", id="sub-2", account_id=ACCOUNT_ID)]
    )
    platform.db.tables["instances"].extend(
        [
            _instance(
                "stopped",
                **_held(now),
            ),
            _instance("running", id="instance-row-8", instance_id=8, subscription_id="sub-2"),
        ]
    )
    platform.db.tables["cleanup_runs"].append(
        {"id": "run-1", "started_at": now.isoformat(), "finished_at": now.isoformat(), "ok": True, "summary": {}}
    )
    app.dependency_overrides[verify_admin] = lambda: {"user_id": "admin", "email": "admin@example.com"}
    try:
        with patch("backend.routes.admin.ensure_supabase", return_value=platform.db):
            response = TestClient(app).get("/admin/instance-lifecycle")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["teardown_grace_days"] == 30
    assert body["last_run"]["ok"] is True
    assert [row["instance_id"] for row in body["pending_teardown"]] == [7]
    assert body["pending_teardown"][0]["account_email"] == "customer@example.com"
    assert [(row["instance_id"], row["problem"]) for row in body["stuck"]] == [
        (8, "Subscription is not entitled but the instance is not scheduled for teardown")
    ]


@pytest.mark.parametrize(
    "refusal_path",
    ["/my/instances/provision", "/admin/instances/7/provision", "/system/provision"],
    ids=["self-service", "admin", "system"],
)
def test_self_service_can_retry_trial_reprovision_after_payment(platform: Platform, refusal_path: str) -> None:
    now = datetime.now(UTC)
    trial_end = now + timedelta(days=1)
    issued_at = (trial_end - timedelta(days=3)).isoformat()
    platform.db.tables["subscriptions"].append(_subscription("trialing", trial_ends_at=trial_end.isoformat()))
    platform.db.tables["instances"].append(
        _instance(
            "deprovisioned",
            openrouter_key_hash=None,
            openrouter_key_created_at=issued_at,
            openrouter_key_limit_usd=None,
            openrouter_key_limit_reset=None,
        )
    )
    platform.db.tables["payments"].clear()
    platform.stripe.api_key = "test"
    trial = _stripe_subscription("trialing") | {"trial_end": int(trial_end.timestamp())}
    platform.stripe.Subscription.retrieve.return_value = trial
    helm = AsyncMock(return_value=(0, "deployed", ""))
    publish_secret = AsyncMock(return_value="hash")
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    app.dependency_overrides[verify_admin] = lambda: {"user_id": "admin", "email": "admin@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch("backend.routes.admin.ensure_supabase", return_value=platform.db),
            patch("backend.routes.provisioner.ensure_supabase", return_value=platform.db),
            patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-api-key"),
            patch(f"{SERVICE}.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
            patch(f"{SERVICE}._apply_instance_secret", publish_secret),
            patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
            patch(f"{SERVICE}.run_helm", helm),
            patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
            patch(
                f"{SERVICE}.create_openrouter_key",
                return_value=CreatedOpenRouterKey("key_paid", "hash_paid", "paid", 20, "monthly"),
            ) as create_key,
        ):
            client = TestClient(app)
            if refusal_path == "/system/provision":
                refused = client.post(
                    refusal_path,
                    json={"instance_id": 7, "account_id": ACCOUNT_ID, "tier": "hobby", "keep_stopped": True},
                    headers={"Authorization": "Bearer test-api-key"},
                )
            else:
                refused = client.post(refusal_path)
            assert refused.status_code == 409
            assert "cannot replace" in refused.json()["detail"]
            create_key.assert_not_called()
            publish_secret.assert_not_awaited()
            helm.assert_not_awaited()
            assert platform.instance()["openrouter_key_hash"] is None
            assert platform.instance()["openrouter_key_created_at"] == issued_at
            assert platform.instance()["status"] == "deprovisioned"

            platform.stripe.Subscription.retrieve.return_value = trial | {
                "status": "active",
                "trial_end": int(now.timestamp()),
            }
            platform.db.tables["payments"].append(
                {"subscription_id": "sub_stripe_1", "amount": 15, "status": "succeeded"}
            )
            recovered = client.post("/my/instances/provision")
            assert recovered.status_code == 200
            assert recovered.json()["success"]
            create_key.assert_called_once()
            helm.assert_awaited_once()
            assert platform.instance()["openrouter_key_hash"] == "hash_paid"
            assert platform.instance()["status"] == "running"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("status", "held", "expected_status"),
    [("stopped", False, "stopped"), ("stopped", True, "stopped"), ("running", False, "error")],
    ids=["customer-stopped", "held", "running"],
)
def test_operator_trial_key_refusal_preserves_stopped_status(
    platform: Platform, status: str, held: bool, expected_status: str
) -> None:
    hold = _held(datetime.now(UTC)) if held else {"lifecycle_stopped_at": None, "teardown_after": None}
    issued_at = "2026-11-01T00:00:00Z"
    platform.db.tables["subscriptions"].append(_subscription("trialing"))
    platform.db.tables["instances"].append(
        _instance(
            status,
            **hold,
            openrouter_key_created_at=issued_at,
            openrouter_key_limit_usd=5,
            openrouter_key_limit_reset="none",
        )
    )
    with (
        patch("backend.routes.provisioner.ensure_supabase", return_value=platform.db),
        patch("backend.routes.provisioner.PROVISIONER_API_KEY", "test-api-key"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),  # The Secret is missing.
        patch(f"{SERVICE}.run_helm", AsyncMock()) as helm,
        patch(f"{SERVICE}.create_openrouter_key") as create_key,
    ):
        response = TestClient(app).post(
            "/system/provision",
            json={"instance_id": 7, "account_id": ACCOUNT_ID, "tier": "hobby", "keep_stopped": status == "stopped"},
            headers={"Authorization": "Bearer test-api-key"},
        )

    assert response.status_code == 409
    assert "cannot replace" in response.json()["detail"]
    helm.assert_not_awaited()
    create_key.assert_not_called()
    row = platform.instance()
    assert row["openrouter_key_hash"] == "key_hash_7"
    assert row["openrouter_key_created_at"] == issued_at
    assert {field: row[field] for field in hold} == hold
    assert row["status"] == expected_status


@pytest.mark.asyncio
async def test_disabling_a_missing_key_succeeds_but_reenabling_it_raises() -> None:
    missing = Mock(side_effect=OpenRouterKeyNotFoundError("status 404"))
    with patch(f"{SERVICE}.set_openrouter_key_disabled", missing):
        await set_instance_openrouter_key_disabled({"instance_id": 7, "openrouter_key_hash": "gone"}, disabled=True)
        with pytest.raises(OpenRouterKeyNotFoundError):
            await set_instance_openrouter_key_disabled(
                {"instance_id": 7, "openrouter_key_hash": "gone"}, disabled=False
            )
        await set_instance_openrouter_key_disabled({"instance_id": 7, "openrouter_key_hash": None}, disabled=False)

    assert missing.call_count == 2


@pytest.mark.asyncio
async def test_stale_stored_status_is_corrected_from_stripe_instead_of_stopping(platform: Platform) -> None:
    # A late subscription.created (incomplete) overwrote the row after the customer paid again.
    platform.db.tables["subscriptions"].append(_subscription("incomplete"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("active")

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.stripe.Subscription.retrieve.assert_called_once_with("sub_stripe_1")
    assert platform.subscription()["status"] == "active"
    platform.kubectl.assert_not_awaited()
    assert platform.instance()["teardown_after"] is None
    assert summary.errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize("during_teardown", [False, True], ids=["initial-refresh", "final-verification"])
async def test_resubscription_during_stripe_refresh_is_not_overwritten(
    platform: Platform, during_teardown: bool
) -> None:
    now = datetime.now(UTC)
    # Stored as active, so the old subscription's "canceled" from Stripe would be written as a correction.
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=31)).isoformat(),
            teardown_after=(now - timedelta(days=1)).isoformat(),
        )
    )
    platform.stripe.api_key = "sk_test"

    def retrieve(stripe_subscription_id: str) -> dict[str, Any]:
        if stripe_subscription_id == "sub_stripe_1":
            if during_teardown and not platform.set_key_disabled.await_count:
                return _stripe_subscription("unpaid")  # The first refresh still sees the old, lapsed subscription.
            # The resubscription webhook rebinds the row while the old subscription is being fetched.
            platform.subscription().update({"stripe_subscription_id": "sub_stripe_2", "status": "active"})
            platform.db.tables["payments"].append(
                {"subscription_id": "sub_stripe_2", "amount": 20, "status": "succeeded"}
            )
            return _stripe_subscription("canceled")
        return {**_stripe_subscription("active"), "id": stripe_subscription_id}

    platform.stripe.Subscription.retrieve.side_effect = retrieve

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    assert platform.subscription()["status"] == "active"
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_2"
    platform.uninstall.assert_not_awaited()
    if during_teardown:
        assert platform.instance()["status"] == "stopped"  # Leave the new binding to its own reconciliation.
    else:
        platform.start.assert_awaited_once_with(7)


@pytest.mark.asyncio
async def test_payment_recovery_during_stripe_refresh_is_not_overwritten(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=31)).isoformat(),
            teardown_after=(now - timedelta(days=1)).isoformat(),
        )
    )
    platform.stripe.api_key = "sk_test"
    responses = iter([_stripe_subscription("unpaid"), _stripe_subscription("active")])

    def retrieve(_stripe_subscription_id: str) -> dict[str, Any]:
        response = next(responses)
        if response["status"] == "unpaid":
            # A newer webhook for the same Stripe subscription lands while the older state is fetched.
            platform.subscription().update({"status": "active", "updated_at": "2026-09-02T00:00:00+00:00"})
        return response

    platform.stripe.Subscription.retrieve.side_effect = retrieve

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    assert platform.subscription()["status"] == "active"
    platform.uninstall.assert_not_awaited()
    platform.start.assert_awaited_once_with(7)


@pytest.mark.asyncio
async def test_nightly_run_stops_instance_restarted_by_a_stale_active_event(platform: Platform) -> None:
    # A delayed "active" update after the cancellation resumed the instance and left the row active.
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")

    summary = await reconcile_all_subscriptions()

    assert platform.subscription()["status"] == "cancelled"
    assert platform.scaled_down()
    assert platform.instance()["status"] == "stopped"
    assert summary.instances_stopped == 1


@pytest.mark.asyncio
async def test_nightly_run_reprovisions_torn_down_instance_after_a_missed_payment_update(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("unpaid"))
    platform.db.tables["instances"].append(
        _instance(
            "deprovisioned",
            openrouter_key_hash=None,
            lifecycle_stopped_at=(now - timedelta(days=40)).isoformat(),
            teardown_after=(now - timedelta(days=10)).isoformat(),
        )
    )
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("active")

    await reconcile_all_subscriptions()

    assert platform.subscription()["status"] == "active"
    platform.provision.assert_awaited_once()
    assert platform.instance()["status"] == "running"


@pytest.mark.asyncio
async def test_held_instance_is_not_resumed_on_a_stale_active_status(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.start.assert_not_awaited()
    assert platform.subscription()["status"] == "cancelled"
    assert platform.instance()["status"] == "stopped"


def test_failed_binding_lookup_asks_stripe_to_redeliver(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("cancelled", stripe_subscription_id="sub_stripe_old"))
    newer = {**_stripe_subscription("active"), "created": 1_750_000_000}
    event = Mock(id="evt_created", type="customer.subscription.created")
    event.data.object = newer
    client = TestClient(app)

    with (
        patch("backend.routes.webhooks.stripe.Webhook.construct_event", return_value=event),
        patch("backend.routes.webhooks.stripe.Subscription.retrieve", side_effect=RuntimeError("stripe 503")),
    ):
        failed = client.post("/webhooks/stripe", content=b"{}", headers={"Stripe-Signature": "sig"})

    assert failed.status_code == 500
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_old"
    assert platform.db.tables["webhook_events"] == []

    with (
        patch("backend.routes.webhooks.stripe.Webhook.construct_event", return_value=event),
        patch("backend.routes.webhooks.stripe.Subscription.retrieve", side_effect=[{"created": 1_700_000_000}, newer]),
    ):
        retried = client.post("/webhooks/stripe", content=b"{}", headers={"Stripe-Signature": "sig"})

    assert retried.status_code == 200
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_1"
    assert platform.subscription()["status"] == "active"


def test_transient_db_failure_in_created_handler_is_redelivered(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("cancelled", stripe_subscription_id="sub_stripe_old"))
    newer = {**_stripe_subscription("active"), "created": 1_750_000_000}
    event = Mock(id="evt_created", type="customer.subscription.created")
    event.data.object = newer
    client = TestClient(app)
    real_table = platform.db.table

    def failing_subscription_writes(name: str) -> Any:  # noqa: ANN401
        query = real_table(name)
        if name == "subscriptions":
            query.update = Mock(side_effect=RuntimeError("connection reset"))
        return query

    with (
        patch("backend.routes.webhooks.stripe.Webhook.construct_event", return_value=event),
        patch(
            "backend.routes.webhooks.stripe.Subscription.retrieve", side_effect=[{"created": 1_700_000_000}, newer] * 2
        ),
    ):
        with patch.object(platform.db, "table", side_effect=failing_subscription_writes):
            failed = client.post("/webhooks/stripe", content=b"{}", headers={"Stripe-Signature": "sig"})
        retried = client.post("/webhooks/stripe", content=b"{}", headers={"Stripe-Signature": "sig"})

    assert failed.status_code == 500
    assert retried.status_code == 200
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_1"
    assert platform.subscription()["status"] == "active"
    assert len(platform.db.tables["webhook_events"]) == 1


def test_deletion_of_a_superseded_subscription_is_a_no_op(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", stripe_subscription_id="sub_stripe_new"))
    platform.db.tables["payments"][0]["subscription_id"] = "sub_stripe_new"
    platform.db.tables["instances"].append(_instance("running"))

    body = _send_webhook("customer.subscription.deleted", {"id": "sub_stripe_old"})

    assert body == {"received": True, "error": None}
    assert platform.subscription()["status"] == "active"
    assert platform.instance()["status"] == "running"


@pytest.mark.asyncio
async def test_resume_after_a_failed_secret_publication_reprovisions(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    platform.set_key_disabled.side_effect = [OpenRouterKeyNotFoundError("status 404"), None]
    provision = platform.provision.side_effect
    attempts = 0

    async def secret_fails_once(*args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # The replacement key is created and its hash saved, then publishing the Secret fails.
            platform.instance()["openrouter_key_hash"] = "key_hash_unpublished"
            msg = "Failed to apply instance Secret mindroom-api-keys-7"
            raise RuntimeError(msg)
        return await provision(*args, **kwargs)

    platform.provision.side_effect = secret_fails_once

    first = await reconcile_subscription_instances(SUBSCRIPTION_ID)
    assert first.errors
    assert platform.instance()["lifecycle_stopped_at"] is not None

    second = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert second.errors == []
    assert attempts == 2
    assert platform.start.await_count == 1  # only the first run started; the retry reprovisioned
    assert platform.instance()["openrouter_key_hash"] == "key_hash_new"
    assert platform.instance()["lifecycle_stopped_at"] is None
    assert platform.instance()["lifecycle_error"] is None


def test_delayed_creation_of_an_older_subscription_keeps_the_newer_binding(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", stripe_subscription_id="sub_stripe_new"))
    platform.db.tables["instances"].append(_instance("running"))
    old_created = {**_stripe_subscription("incomplete"), "created": 1_700_000_000}

    with patch(
        "backend.routes.webhooks.stripe.Subscription.retrieve", return_value={"created": 1_750_000_000}
    ) as retrieve:
        _send_webhook("customer.subscription.created", old_created, live_is_payload=False)

    retrieve.assert_called_once_with("sub_stripe_new")
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_new"
    assert platform.subscription()["status"] == "active"
    assert platform.instance()["status"] == "running"


def test_creation_of_a_newer_subscription_replaces_the_old_binding(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("cancelled", stripe_subscription_id="sub_stripe_old"))
    newer = {**_stripe_subscription("active"), "created": 1_750_000_000}

    with patch("backend.routes.webhooks.stripe.Subscription.retrieve", side_effect=[{"created": 1_700_000_000}, newer]):
        _send_webhook("customer.subscription.created", newer, live_is_payload=False)

    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_1"
    assert platform.subscription()["status"] == "active"


@pytest.mark.asyncio
async def test_expired_trial_stops_instance_and_pauses_subscription(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(
        _subscription(
            "trialing", tier="byok", stripe_subscription_id=None, trial_ends_at=(now - timedelta(days=1)).isoformat()
        )
    )
    platform.db.tables["instances"].append(_instance("running", tier="byok", openrouter_key_hash=None))

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    platform.kubectl.assert_has_awaits(
        [
            call(["scale", "deployment/mindroom-7", "--replicas=0"], namespace="mindroom-instances"),
            call(["scale", "deployment/tuwunel-7", "--replicas=0"], namespace="mindroom-instances"),
        ]
    )
    assert platform.instance()["status"] == "stopped"
    assert platform.subscription()["status"] == "paused"
    assert summary == LifecycleSummary(subscriptions_checked=1, instances_stopped=1, subscriptions_paused=1)
    assert await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now) == LifecycleSummary(subscriptions_checked=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("stripe_id", [None, "sub_stripe_1"], ids=["platform-trial", "stripe-trial"])
async def test_trial_conversion_during_hold_is_not_overwritten(platform: Platform, stripe_id: str | None) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(
        _subscription("trialing", stripe_subscription_id=stripe_id, trial_ends_at=(now - timedelta(days=1)).isoformat())
    )
    platform.db.tables["instances"].append(_instance("running"))

    async def convert_while_holding(_instance: dict[str, Any], *, disabled: bool) -> None:
        if disabled:
            # The webhook writes before its follow-up reconciliation can acquire the lifecycle lock.
            platform.subscription().update(
                status="active", stripe_subscription_id="sub_stripe_1", updated_at=now.isoformat()
            )

    platform.set_key_disabled.side_effect = convert_while_holding
    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    assert platform.subscription()["status"] == "active"
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_1"
    assert platform.instance()["status"] == "stopped"
    assert summary == LifecycleSummary(subscriptions_checked=1, instances_stopped=1)

    assert await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now) == LifecycleSummary(
        subscriptions_checked=1, instances_resumed=1
    )
    assert platform.instance()["status"] == "running"
    assert platform.instance()["lifecycle_stopped_at"] is None
    assert platform.instance()["teardown_after"] is None
    assert platform.set_key_disabled.await_args_list == [call(ANY, disabled=True), call(ANY, disabled=False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("stripe_id", [None, "sub_stripe_1"], ids=["platform-trial", "stripe-trial"])
async def test_unexpired_trial_keeps_running(platform: Platform, stripe_id: str | None) -> None:
    now = datetime.now(UTC)
    trial_end = (now + timedelta(days=2)).replace(microsecond=0)
    platform.db.tables["payments"].clear()
    platform.db.tables["subscriptions"].append(
        _subscription("trialing", tier="byok", stripe_subscription_id=stripe_id, trial_ends_at=trial_end.isoformat())
    )
    platform.db.tables["instances"].append(_instance("running", tier="byok", openrouter_key_hash=None))
    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("trialing", "byok") | {
        "trial_end": int(trial_end.timestamp())
    }

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now, refresh_from_stripe=True)

    platform.kubectl.assert_not_awaited()
    assert platform.instance()["status"] == "running"
    assert platform.subscription()["status"] == "trialing"
    assert platform.subscription()["trial_ends_at"] == trial_end.isoformat()
    platform.stripe.Invoice.list.assert_not_called()
    assert summary.errors == []
    assert summary.subscriptions_paused == 0


@pytest.mark.asyncio
async def test_failed_tenant_scale_down_records_error_without_marking_stopped(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(
        _subscription(
            "trialing", tier="byok", stripe_subscription_id=None, trial_ends_at=(now - timedelta(days=1)).isoformat()
        )
    )
    platform.db.tables["instances"].append(_instance("running", tier="byok", openrouter_key_hash=None))
    platform.kubectl.side_effect = [(0, "scaled", ""), (1, "", "tuwunel scale forbidden")]

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    instance = platform.instance()
    assert instance["status"] == "running"
    assert "tuwunel scale forbidden" in instance["lifecycle_error"]
    assert instance["teardown_after"] is not None
    assert summary.errors == ["instance 7: kubectl scale failed for deployment/tuwunel-7: tuwunel scale forbidden"]


@pytest.mark.asyncio
async def test_stripe_outage_stops_nothing(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.side_effect = RuntimeError("stripe unavailable")

    with pytest.raises(RuntimeError, match="stripe unavailable"):
        await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.kubectl.assert_not_awaited()
    assert platform.instance()["status"] == "running"


@pytest.mark.asyncio
async def test_resume_replaces_a_key_that_openrouter_deleted(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    platform.set_key_disabled.side_effect = [OpenRouterKeyNotFoundError("status 404"), None]

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.start.assert_awaited_once_with(7)
    platform.provision.assert_awaited_once()
    assert platform.instance()["openrouter_key_hash"] == "key_hash_new"
    assert platform.instance()["lifecycle_stopped_at"] is None
    assert summary.errors == []


@pytest.mark.asyncio
async def test_failed_key_replacement_is_retried_by_reprovisioning(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    platform.set_key_disabled.side_effect = [OpenRouterKeyNotFoundError("status 404"), None]
    provision = platform.provision.side_effect
    attempts = 0

    async def flaky_provision(*args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            msg = "OpenRouter key creation failed with status 502"
            raise RuntimeError(msg)
        return await provision(*args, **kwargs)

    platform.provision.side_effect = flaky_provision

    first = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert first.errors
    assert platform.instance()["openrouter_key_hash"] is None
    assert platform.instance()["lifecycle_stopped_at"] is not None

    second = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert second.errors == []
    assert attempts == 2
    assert platform.instance()["openrouter_key_hash"] == "key_hash_new"
    assert platform.instance()["lifecycle_stopped_at"] is None
    assert platform.instance()["lifecycle_error"] is None


def test_update_for_a_superseded_stripe_subscription_is_ignored(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", stripe_subscription_id="sub_stripe_new"))
    platform.db.tables["instances"].append(_instance("running"))

    _send_webhook("customer.subscription.updated", _stripe_subscription("canceled"))

    assert platform.subscription()["status"] == "active"
    assert platform.instance()["status"] == "running"


def test_customer_start_of_held_instance_resumes_through_lifecycle(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.start_instance", platform.start),
        ):
            response = TestClient(app).post("/my/instances/7/start")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert platform.set_key_disabled.await_args.kwargs == {"disabled": False}
    assert platform.instance()["lifecycle_stopped_at"] is None


@pytest.mark.asyncio
async def test_operator_reprovision_keeps_held_instance_stopped() -> None:
    db = FakeSupabase(
        {
            "instances": [
                _instance(
                    "stopped", tier="byok", openrouter_key_hash=None, lifecycle_stopped_at="2026-09-20T03:00:00+00:00"
                )
            ]
        }
    )
    kubectl = AsyncMock(return_value=(0, "", ""))
    wait_ready = AsyncMock(return_value=True)
    with (
        patch(f"{SERVICE}.run_kubectl", kubectl),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(0, "deployed", ""))),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(return_value="hash")),
        patch(f"{SERVICE}.wait_for_deployment_ready", wait_ready),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
    ):
        result = await provision_instance(
            db,
            data={"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "byok", "instance_id": 7},
            background_tasks=None,
        )

    assert "kept stopped" in result["message"]
    assert call(["scale", "deployment/mindroom-7", "--replicas=0"], namespace="mindroom-instances") in (
        kubectl.await_args_list
    )
    wait_ready.assert_not_awaited()
    assert db.row("instances", instance_id=7)["status"] == "stopped"


def test_customer_start_is_refused_when_stripe_contradicts_the_stored_active_status(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.start_instance", platform.start),
        ):
            response = TestClient(app).post("/my/instances/7/start")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 402
    platform.start.assert_not_awaited()
    assert platform.subscription()["status"] == "cancelled"
    assert platform.instance()["status"] == "stopped"


@pytest.mark.asyncio
async def test_failed_secret_publication_never_leaves_stored_metadata_naming_an_unpublished_key() -> None:
    hobby_budget = get_plan_details("hobby").included_ai_budget_usd
    # The stored key needs a lower limit; a failed Secret publication must preserve its identity.
    db = FakeSupabase(
        {
            "instances": [
                _instance(
                    "stopped",
                    openrouter_key_hash="hash_A",
                    openrouter_key_limit_usd=hobby_budget + 1,
                    openrouter_key_limit_reset="monthly",
                )
            ]
        }
    )
    published = {"openrouter_key": "key_A"}
    alive = {"hash_A"}
    minted = iter(["B", "C"])
    apply_attempts = 0

    def create_key(*, management_api_key: str, plan: Any) -> CreatedOpenRouterKey:  # noqa: ARG001
        suffix = next(minted)
        alive.add(f"hash_{suffix}")
        return CreatedOpenRouterKey(f"key_{suffix}", f"hash_{suffix}", plan.name, plan.limit_usd, plan.limit_reset)

    def delete_key(*, management_api_key: str, key_hash: str) -> None:  # noqa: ARG001
        alive.discard(key_hash)

    async def apply_secret(_instance_id: str, _namespace: str, secret_data: dict[str, str]) -> str:
        nonlocal apply_attempts
        apply_attempts += 1
        if apply_attempts == 1:
            msg = "Failed to apply instance Secret mindroom-api-keys-7"
            raise RuntimeError(msg)
        published.update(secret_data)
        return "hash"

    async def kubectl(args: list[str], namespace: str | None = None) -> tuple[int, str, str]:  # noqa: ARG001
        for key, value in published.items():
            if f"-o=jsonpath={{.data.{key}}}" in args:
                return 0, base64.b64encode(value.encode()).decode(), ""
        return 0, "", ""

    data = {"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "hobby", "instance_id": 7}
    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", create_key),
        patch(f"{SERVICE}.delete_openrouter_key", delete_key),
        patch(f"{SERVICE}.set_openrouter_key_limit", Mock()),
        patch(f"{SERVICE}._apply_instance_secret", apply_secret),
        patch(f"{SERVICE}.run_kubectl", kubectl),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(0, "deployed", ""))),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
    ):
        with pytest.raises(HTTPException):
            await provision_instance(db, data=data, background_tasks=None, resume_lifecycle_hold=True)
        # The limit changed, but the published key and stored identity survive.
        assert db.row("instances", instance_id=7)["openrouter_key_hash"] == "hash_A"
        assert alive == {"hash_A"}
        await provision_instance(db, data=data, background_tasks=None, resume_lifecycle_hold=True)

    assert published["openrouter_key"] == "key_A"
    assert db.row("instances", instance_id=7)["openrouter_key_hash"] == "hash_A"
    assert alive == {"hash_A"}


@pytest.mark.asyncio
async def test_concurrent_redeploys_keep_only_the_first_recorded_key() -> None:
    db = FakeSupabase({"instances": [_instance("running", tier="byok", openrouter_key_hash=None)]})
    alive: set[str] = set()
    published: dict[str, str] = {}

    def create_key(*, management_api_key: str, plan: Any) -> CreatedOpenRouterKey:  # noqa: ARG001
        # A redeploy on another backend replica, which claimed the instance at the same time, records and publishes
        # its key first.
        alive.update({"hash_other", "hash_ours"})
        db.row("instances", instance_id=7)["openrouter_key_hash"] = "hash_other"
        published["openrouter_key"] = "key_other"
        return CreatedOpenRouterKey("key_ours", "hash_ours", plan.name, plan.limit_usd, plan.limit_reset)

    def delete_key(*, management_api_key: str, key_hash: str) -> None:  # noqa: ARG001
        alive.discard(key_hash)

    async def apply_secret(_instance_id: str, _namespace: str, secret_data: dict[str, str]) -> str:
        published.update(secret_data)
        return "hash"

    helm = AsyncMock(return_value=(0, "deployed", ""))
    data = {"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "hobby", "instance_id": 7}
    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", create_key),
        patch(f"{SERVICE}.delete_openrouter_key", delete_key),
        patch(f"{SERVICE}._apply_instance_secret", apply_secret),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.run_helm", helm),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
        pytest.raises(InstanceClaimLostError),
    ):
        await provision_instance(db, data=data, background_tasks=None)

    assert alive == {"hash_other"}
    assert db.row("instances", instance_id=7)["openrouter_key_hash"] == "hash_other"
    assert published["openrouter_key"] == "key_other"
    assert db.row("instances", instance_id=7)["status"] == "provisioning"
    helm.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("previous_created_at", "replaced_during_publication"),
    [
        pytest.param(None, False, id="first-trial-retries"),
        pytest.param("2026-10-01T00:00:00Z", False, id="earlier-grant"),
        pytest.param("2026-10-01T00:00:00Z", True, id="replaced-by-another-run"),
    ],
)
async def test_a_recorded_key_whose_secret_publication_fails_is_deleted_and_forgotten(
    previous_created_at: str | None, replaced_during_publication: bool
) -> None:
    db = FakeSupabase(
        {
            "instances": [
                _instance("provisioning", openrouter_key_hash=None, openrouter_key_created_at=previous_created_at)
            ],
            "subscriptions": [_subscription("active" if previous_created_at else "trialing")],
            "payments": [{"subscription_id": "sub_stripe_1", "amount": 15, "status": "succeeded"}]
            if previous_created_at
            else [],
        }
    )
    alive: set[str] = set()
    minted = iter(["ours", "retry"])
    other_created_at = "2026-11-01T00:00:00Z"
    published: dict[str, str] = {}
    recorded_at_publication: list[str | None] = []

    def create_key(*, management_api_key: str, plan: Any) -> CreatedOpenRouterKey:  # noqa: ARG001
        suffix = next(minted)
        alive.add(f"hash_{suffix}")
        return CreatedOpenRouterKey(f"key_{suffix}", f"hash_{suffix}", plan.name, plan.limit_usd, plan.limit_reset)

    def delete_key(*, management_api_key: str, key_hash: str) -> None:  # noqa: ARG001
        alive.discard(key_hash)

    async def apply_secret(_instance_id: str, _namespace: str, secret_data: dict[str, str]) -> str:
        if recorded_at_publication:
            published.update(secret_data)
            return "hash"
        row = db.row("instances", instance_id=7)
        recorded_at_publication.append(row["openrouter_key_hash"])
        if replaced_during_publication:
            # Another run revoked this key and recorded its own replacement.
            row.update(openrouter_key_hash="hash_other", openrouter_key_created_at=other_created_at)
        msg = "Failed to apply instance Secret mindroom-api-keys-7"
        raise RuntimeError(msg)

    helm = AsyncMock(return_value=(0, "deployed", ""))
    data = {"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "hobby", "instance_id": 7}
    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", create_key),
        patch(f"{SERVICE}.delete_openrouter_key", delete_key),
        patch(f"{SERVICE}._apply_instance_secret", apply_secret),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.run_helm", helm),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
    ):
        with pytest.raises(HTTPException, match="Failed to apply instance Secret"):
            await provision_instance(db, data=data, background_tasks=None)

        assert recorded_at_publication == ["hash_ours"]
        assert alive == set()
        assert not published
        helm.assert_not_awaited()
        row = db.row("instances", instance_id=7)
        assert row["openrouter_key_hash"] == ("hash_other" if replaced_during_publication else None)
        restored_created_at = row["openrouter_key_created_at"]
        if previous_created_at is None:
            await provision_instance(db, data=data, background_tasks=None)
            assert alive == {"hash_retry"}
            assert published["openrouter_key"] == "key_retry"
            assert row["openrouter_key_limit_usd"] == 5
            assert row["openrouter_key_limit_reset"] == "none"
            helm.assert_awaited_once()

    assert restored_created_at == (other_created_at if replaced_during_publication else previous_created_at)


@pytest.mark.asyncio
async def test_revoking_a_key_keeps_the_replacement_another_run_recorded_meanwhile() -> None:
    db = FakeSupabase({"instances": [_instance("running", openrouter_key_hash="hash_old")]})

    def delete_key(*, management_api_key: str, key_hash: str) -> None:  # noqa: ARG001
        # Another provision, which also found the old key gone, records its replacement while this delete runs.
        db.row("instances", instance_id=7)["openrouter_key_hash"] = "hash_new"

    with patch(f"{SERVICE}.delete_openrouter_key", delete_key):
        await revoke_instance_openrouter_key(db, 7)

    assert db.row("instances", instance_id=7)["openrouter_key_hash"] == "hash_new"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delete_error", "expected_hash"),
    [
        pytest.param(OpenRouterError("OpenRouter key deletion failed with status 503"), "hash_ours", id="delete-fails"),
        pytest.param(OpenRouterKeyNotFoundError("OpenRouter key deletion failed with status 404"), None, id="gone"),
    ],
)
async def test_a_recorded_key_whose_secret_publication_fails_stays_recorded_until_it_is_gone(
    delete_error: OpenRouterError, expected_hash: str | None
) -> None:
    db = FakeSupabase({"instances": [_instance("running", tier="byok", openrouter_key_hash=None)]})

    def create_key(*, management_api_key: str, plan: Any) -> CreatedOpenRouterKey:  # noqa: ARG001
        return CreatedOpenRouterKey("key_ours", "hash_ours", plan.name, plan.limit_usd, plan.limit_reset)

    data = {"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "hobby", "instance_id": 7}
    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", create_key),
        patch(f"{SERVICE}.delete_openrouter_key", Mock(side_effect=delete_error)),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(side_effect=RuntimeError("Secret apply failed"))),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(0, "deployed", ""))),
        pytest.raises(HTTPException),
    ):
        await provision_instance(db, data=data, background_tasks=None)

    # A key that may still be live keeps its record, so disabling or revoking the instance's key can reach it.
    row = db.row("instances", instance_id=7)
    assert row["openrouter_key_hash"] == expected_hash
    assert bool(row["openrouter_key_created_at"]) == (expected_hash is not None)


def test_lifecycle_migration_is_idempotent_and_service_role_only() -> None:
    migration = (MIGRATIONS_DIR / "004_instance_lifecycle.sql").read_text(encoding="utf-8")
    baseline = (MIGRATIONS_DIR / "000_consolidated_complete_schema.sql").read_text(encoding="utf-8")

    assert migration.lstrip().startswith("--")
    assert "BEGIN;" in migration
    assert migration.rstrip().endswith("COMMIT;")
    assert "CREATE TABLE IF NOT EXISTS cleanup_runs" in migration
    for column in ("lifecycle_stopped_at", "teardown_after", "lifecycle_error", "lifecycle_error_at"):
        assert f"ADD COLUMN IF NOT EXISTS {column}" in migration
        assert column in baseline
    for sql in (migration, baseline):
        assert "ALTER TABLE cleanup_runs ENABLE ROW LEVEL SECURITY;" in sql
        assert "REVOKE ALL ON TABLE cleanup_runs FROM PUBLIC, anon, authenticated;" in sql
        assert "GRANT ALL ON TABLE cleanup_runs TO service_role;" in sql
        assert "'incomplete', 'incomplete_expired', 'unpaid'" in sql


def _request_deletion(platform: Platform) -> Any:  # noqa: ANN401
    # The soft_delete_account RPC is recorded, not run, so the account is marked pending deletion up front.
    _pending_deletion(platform, days_ago=0)
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with patch("backend.routes.gdpr.ensure_supabase", return_value=platform.db):
            return TestClient(app).post("/my/gdpr/request-deletion", json={"confirmation": True})
    finally:
        app.dependency_overrides.clear()


def _listed_checkout(platform: Platform, *sessions: Mock) -> Mock:
    checkout = platform.stripe.checkout.Session
    checkout.list.return_value.auto_paging_iter.return_value = sessions
    return checkout


def _hosted_session(session_id: str) -> Mock:
    return Mock(id=session_id, metadata={"mindroom_hosted_checkout_generation": "1"})


@pytest.mark.parametrize("late_status", ["active", "incomplete"])
def test_deletion_drains_old_and_concurrent_hosted_sessions_but_leaves_unrelated_session(
    platform: Platform, late_status: str
) -> None:
    _stripe_lists(platform)
    early = _hosted_session("cs_early")
    late = _hosted_session("cs_late")
    unrelated = Mock(id="cs_other", metadata=None)
    checkout = _listed_checkout(platform)
    checkout.list.return_value.auto_paging_iter.side_effect = [(unrelated, early), (unrelated, late)]

    def expire(session_id: str) -> Mock:
        if session_id == late.id:
            assert platform.db.rpc_calls[0][0] == "soft_delete_account"
            raise stripe.InvalidRequestError("Already complete", "session")
        assert not platform.db.rpc_calls
        return Mock(status="expired")

    checkout.expire.side_effect = expire
    checkout.retrieve.return_value = Mock(status="complete", subscription="sub_late")
    platform.stripe.Subscription.retrieve.return_value = _stripe_sub("sub_late", late_status)
    assert _request_deletion(platform).status_code == 200

    assert checkout.expire.call_args_list == [call(early.id), call(late.id)]
    assert checkout.list.call_args_list == [call(customer="cus_1", status="open", limit=100)] * 2
    if late_status == "active":
        platform.stripe.Subscription.modify.assert_called_once_with(
            "sub_late", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"}
        )
    else:
        platform.stripe.Subscription.cancel.assert_called_once_with("sub_late")


def test_checkout_expiration_outage_aborts_deletion_before_soft_delete(platform: Platform) -> None:
    _stripe_lists(platform)
    checkout = _listed_checkout(platform, _hosted_session("cs_open"))
    checkout.expire.side_effect = stripe.APIConnectionError("Stripe unavailable")
    assert _request_deletion(platform).status_code == 502
    assert not platform.db.rpc_calls
    platform.stripe.Subscription.list.assert_not_called()


def test_deletion_request_stops_instances_and_lets_paid_billing_end_with_its_period(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    _stripe_lists(
        platform,
        _stripe_sub("sub_stripe_1", "active"),
        _stripe_sub("sub_customer_ends", "active", ends=True),
        _stripe_sub("sub_customer_ends_on_date", "active", ends_on=PERIOD_END - 86_400),
        _stripe_sub("sub_unpaid_checkout", "incomplete"),
        _stripe_sub("sub_stripe_old", "canceled"),
    )

    response = _request_deletion(platform)

    assert response.status_code == 200
    assert platform.db.rpc_calls[0][0] == "soft_delete_account"
    # Only the paid subscription that would renew is set to end, and marked so cancelling the deletion undoes it;
    # the customer's own end dates stay.
    platform.stripe.Subscription.modify.assert_called_once_with(
        "sub_stripe_1", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"}
    )
    # A first invoice left unpaid has no period to finish and must not be paid during the grace period.
    platform.stripe.Subscription.cancel.assert_called_once_with("sub_unpaid_checkout")
    assert platform.scaled_down()
    assert platform.set_key_disabled.await_args.kwargs == {"disabled": True}
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["lifecycle_stopped_at"] is not None


@pytest.mark.asyncio
async def test_account_pending_deletion_stays_stopped_while_stripe_still_reports_active(platform: Platform) -> None:
    _pending_deletion(platform)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(datetime.now(UTC))))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("active")

    summary = await reconcile_all_subscriptions()

    platform.stripe.Subscription.retrieve.assert_not_called()
    platform.start.assert_not_awaited()
    platform.provision.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["lifecycle_stopped_at"] is not None
    assert summary.instances_resumed == 0


@pytest.mark.asyncio
async def test_account_pending_deletion_stops_instances_during_a_stripe_outage(platform: Platform) -> None:
    _pending_deletion(platform)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.side_effect = RuntimeError("stripe unavailable")

    summary = await reconcile_all_subscriptions()

    assert summary.errors == []
    assert platform.scaled_down()
    assert platform.instance()["status"] == "stopped"


def _cleanup_with_other_tasks_stubbed() -> Any:  # noqa: ANN401
    return patch("backend.tasks.cleanup.cleanup_old_audit_logs", return_value={"audit_logs_deleted": 0})


@pytest.mark.asyncio
@pytest.mark.parametrize("admin_delete", [False, True], ids=["nightly", "admin"])
@pytest.mark.parametrize("finished", [True, False], ids=["paid", "still-finalizing"])
async def test_complete_deletion_handles_a_checkout_that_won_the_expiration_race(
    platform: Platform, admin_delete: bool, finished: bool
) -> None:
    _pending_deletion(platform, days_ago=8)
    _claimable(platform)
    _stripe_lists(platform)  # The completed session's subscription is not yet listed.
    checkout = _listed_checkout(platform, _hosted_session("cs_open"), _hosted_session("cs_race"))
    checkout.expire.side_effect = [Mock(status="expired"), stripe.InvalidRequestError("Already complete", "session")]
    checkout.retrieve.return_value = Mock(status="complete", subscription="sub_late" if finished else None)
    platform.stripe.Subscription.retrieve.return_value = _stripe_sub("sub_late", "active")

    def cancel(subscription_id: str) -> None:
        assert subscription_id == "sub_late"
        assert checkout.expire.call_args_list == [call("cs_open"), call("cs_race")]
        assert not any(name == "hard_delete_account" for name, _ in platform.db.rpc_calls)

    platform.stripe.Subscription.cancel.side_effect = cancel
    if admin_delete:
        with (
            patch("backend.routes.admin.ensure_supabase", return_value=platform.db),
            patch("backend.routes.admin.audit_log_entry"),
            patch.dict(app.dependency_overrides, {verify_admin: lambda: {"user_id": "admin"}}),
        ):
            result = TestClient(app).delete(f"/admin/accounts/{ACCOUNT_ID}/complete")
        assert result.status_code == (200 if finished else 500)
    else:
        with _cleanup_with_other_tasks_stubbed():
            run = await run_cleanup_job()
        assert run["ok"] is finished

    if finished:
        platform.stripe.Subscription.cancel.assert_called_once_with("sub_late")
        assert not platform.db.tables["accounts"]
    else:
        platform.stripe.Subscription.cancel.assert_not_called()
        assert not any(name == "hard_delete_account" for name, _ in platform.db.rpc_calls)
        assert platform.db.row("accounts", id=ACCOUNT_ID)["stripe_customer_id"] == "cus_1"


@pytest.mark.asyncio
async def test_hard_delete_uninstalls_every_instance_and_cancels_billing_before_deleting_rows(
    platform: Platform,
) -> None:
    _pending_deletion(platform, days_ago=8)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned"))
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "past_due", ends=True, marked=True))
    # The fake RPCs delete no rows, so the nightly lifecycle run after the cleanup still sees the instance.
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")
    order: list[str] = []
    platform.uninstall.side_effect = lambda instance_id: order.append(f"uninstall {instance_id}")
    platform.stripe.Subscription.cancel.side_effect = lambda stripe_id: order.append(f"cancel {stripe_id}")

    _claimable(platform)

    with _cleanup_with_other_tasks_stubbed():
        run = await run_cleanup_job()

    assert order == ["cancel sub_stripe_1", "uninstall 7"]
    assert [name for name, _params in platform.db.rpc_calls] == ["claim_account_hard_delete", "hard_delete_account"]
    # The login goes last and takes the account row with it.
    assert platform.db.auth.admin.deleted_users == [ACCOUNT_ID]
    assert platform.db.tables["accounts"] == []
    assert run["summary"]["accounts"]["accounts_deleted"] == 1
    assert run["ok"] is True


@pytest.mark.asyncio
async def test_failed_auth_user_deletion_is_retried_by_the_next_run(platform: Platform) -> None:
    _pending_deletion(platform, days_ago=8)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    _claimable(platform)
    platform.db.auth.admin.error = RuntimeError("auth unavailable")

    with _cleanup_with_other_tasks_stubbed():
        failed = await run_cleanup_job()
    # The account row, and with it the login, survives the failure, so the next run finds the account again.
    assert platform.db.row("accounts", id=ACCOUNT_ID)["deleted_at"] is not None
    assert failed["summary"]["accounts"]["errors"] == [f"account {ACCOUNT_ID}: auth unavailable"]

    platform.db.auth.admin.error = None
    with _cleanup_with_other_tasks_stubbed():
        retried = await run_cleanup_job()

    assert platform.db.auth.admin.deleted_users == [ACCOUNT_ID]
    assert platform.db.tables["accounts"] == []
    assert retried["summary"]["accounts"]["accounts_deleted"] == 1


@pytest.mark.asyncio
async def test_failed_teardown_keeps_the_account_rows_for_the_next_run(platform: Platform) -> None:
    _pending_deletion(platform, days_ago=8)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("stopped"))
    platform.uninstall.side_effect = HTTPException(status_code=500, detail="Failed to uninstall instance: timeout")
    _claimable(platform)

    with _cleanup_with_other_tasks_stubbed():
        run = await run_cleanup_job()

    assert [name for name, _params in platform.db.rpc_calls] == ["claim_account_hard_delete"]
    assert run["ok"] is False
    assert run["summary"]["accounts"]["accounts_deleted"] == 0
    assert "Failed to uninstall instance: timeout" in run["summary"]["accounts"]["errors"][0]


@pytest.mark.asyncio
async def test_account_the_database_does_not_let_cleanup_claim_is_not_torn_down(platform: Platform) -> None:
    # The backend clock says the grace period ended, but restore_account's clock, the database's, disagrees.
    _pending_deletion(platform, days_ago=7.01)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("stopped"))
    platform.db.rpc_results["claim_account_hard_delete"] = False

    with _cleanup_with_other_tasks_stubbed():
        run = await run_cleanup_job()

    platform.uninstall.assert_not_awaited()
    assert [name for name, _params in platform.db.rpc_calls] == ["claim_account_hard_delete"]
    assert run["summary"]["accounts"] == {**run["summary"]["accounts"], "accounts_deleted": 0, "errors": []}


@pytest.mark.asyncio
async def test_account_inside_its_grace_period_is_not_torn_down(platform: Platform) -> None:
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("stopped"))

    with _cleanup_with_other_tasks_stubbed():
        await run_cleanup_job()

    platform.uninstall.assert_not_awaited()
    assert platform.db.rpc_calls == []


def _cancel_deletion(platform: Platform) -> Any:  # noqa: ANN401
    record_rpc = platform.db.rpc
    platform.db.rpc_results["restore_account"] = True

    def restore_account(name: str, params: dict[str, Any]) -> Any:  # noqa: ANN401
        platform.db.row("accounts", id=ACCOUNT_ID)["deleted_at"] = None
        return record_rpc(name, params)

    app.dependency_overrides[verify_user_allow_deleted] = lambda: {
        "account_id": ACCOUNT_ID,
        "email": "customer@example.com",
    }
    try:
        with (
            patch("backend.routes.gdpr.ensure_supabase", return_value=platform.db),
            patch.object(platform.db, "rpc", side_effect=restore_account),
        ):
            return TestClient(app).post("/my/gdpr/cancel-deletion")
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(("stripe_status", "restarted"), [("canceled", False), ("active", True)])
def test_cancelled_deletion_restarts_instances_only_for_a_subscription_stripe_still_bills(
    platform: Platform, stripe_status: str, *, restarted: bool
) -> None:
    now = datetime.now(UTC)
    _pending_deletion(platform)
    # Stored as active, as the old restore_account wrote it; Stripe decides.
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", **_held(now)))
    _stripe_lists(
        platform,
        _stripe_sub("sub_stripe_1", "active", ends=True, marked=True),
        _stripe_sub("sub_customer_ends", "active", ends=True),
    )
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription(stripe_status)

    response = _cancel_deletion(platform)

    assert response.status_code == 200
    assert platform.db.rpc_calls == [("restore_account", {"target_account_id": ACCOUNT_ID})]
    # Only the billing the deletion set to end renews again; the customer's own cancellation stays.
    platform.stripe.Subscription.modify.assert_called_once_with(
        "sub_stripe_1", cancel_at_period_end=False, metadata={DELETION_BILLING_MARKER: ""}
    )
    assert platform.start.await_count == int(restarted)
    assert (platform.instance()["lifecycle_stopped_at"] is None) is restarted


def test_cancelled_deletion_gives_a_held_instance_its_full_teardown_grace_period_again(platform: Platform) -> None:
    # While the account was pending deletion, the teardown date of the held instance passed before anything moved it.
    now = datetime.now(UTC)
    _pending_deletion(platform, days_ago=3)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=3)).isoformat(),
            teardown_after=(now - timedelta(hours=2)).isoformat(),
        )
    )
    _stripe_lists(platform)
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")

    assert _cancel_deletion(platform).status_code == 200

    platform.uninstall.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"
    assert datetime.fromisoformat(platform.instance()["teardown_after"]) >= now + timedelta(days=30)


def test_fresh_provision_confirms_the_stored_status_with_stripe(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="pro"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("canceled")
    provision = AsyncMock(return_value={"success": True, "customer_id": "7"})
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.provision_instance", provision),
        ):
            response = TestClient(app).post("/my/instances/provision")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 402
    provision.assert_not_awaited()
    assert platform.subscription()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_resume_on_a_cheaper_tier_reprovisions_instead_of_reenabling_the_old_key(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="byok"))
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", **_pro_key(), **_held(datetime.now(UTC))))

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.start.assert_not_awaited()
    platform.provision.assert_awaited_once()
    assert platform.provision.await_args.kwargs["data"]["tier"] == "byok"
    assert platform.provision.await_args.kwargs["resume_lifecycle_hold"] is True
    assert platform.instance()["lifecycle_stopped_at"] is None


def test_start_of_a_stopped_instance_redeploys_it_for_its_tier(platform: Platform) -> None:
    # The pro key was revoked while the customer had it stopped after a downgrade to hobby.
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", openrouter_key_hash=None))
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.start_instance", platform.start),
        ):
            response = TestClient(app).post("/my/instances/7/start")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    platform.start.assert_awaited_once_with(7, background_tasks=ANY)
    platform.provision.assert_awaited_once()
    assert platform.provision.await_args.kwargs["data"]["tier"] == "hobby"


@pytest.mark.asyncio
async def test_tier_change_with_the_same_budget_redeploys_a_running_instance(platform: Platform) -> None:
    # Enterprise and byok both include no AI budget, but run different resource profiles.
    platform.db.tables["subscriptions"].append(_subscription("active", tier="byok"))
    platform.db.tables["instances"].append(_instance("running", tier="enterprise", openrouter_key_hash=None))

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.provision.assert_awaited_once()
    assert platform.provision.await_args.kwargs["data"]["tier"] == "byok"


def test_plan_change_redeploys_a_running_instance_with_the_new_budget(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="pro"))
    platform.db.tables["instances"].append(_instance("running", tier="pro", **_pro_key()))

    _send_webhook("customer.subscription.updated", _stripe_subscription("active", tier="hobby"))

    assert platform.subscription()["tier"] == "hobby"
    platform.provision.assert_awaited_once()
    assert platform.provision.await_args.kwargs["data"]["tier"] == "hobby"
    # Not a resume, so a hold or an account deletion that lands during the redeploy keeps the instance stopped.
    assert platform.provision.await_args.kwargs["resume_lifecycle_hold"] is False
    platform.limit_key.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_after_failure", ["error", "running"])
async def test_failed_plan_redeploy_is_recorded_and_retried(platform: Platform, status_after_failure: str) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="hobby"))
    platform.db.tables["instances"].append(_instance("running", tier="pro", **_pro_key()))
    redeploy = platform.provision.side_effect

    async def helm_fails_once(*args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        if platform.provision.await_count == 1:
            # Like provision_instance, the hobby key is published before Helm fails, which marks the instance
            # errored; a Kubernetes status sync may set it back to running before the next run.
            platform.instance().update(
                {
                    "status": status_after_failure,
                    "openrouter_key_limit_usd": get_plan_details("hobby").included_ai_budget_usd,
                }
            )
            msg = "Helm install failed: timed out"
            raise RuntimeError(msg)
        return await redeploy(*args, **kwargs)

    platform.provision.side_effect = helm_fails_once

    first = await reconcile_subscription_instances(SUBSCRIPTION_ID)
    assert "Helm install failed" in platform.instance()["lifecycle_error"]
    # The tier is recorded only after a successful deploy, so the instance still reads as pro.
    assert platform.instance()["tier"] == "pro"

    second = await reconcile_subscription_instances(SUBSCRIPTION_ID)
    third = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert first.errors
    assert second.errors == third.errors == []
    assert platform.provision.await_count == 2
    assert platform.instance()["tier"] == "hobby"
    assert platform.instance()["lifecycle_error"] is None


@pytest.mark.asyncio
async def test_plan_redeploy_that_another_run_claimed_first_is_skipped_without_an_error(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="hobby"))
    platform.db.tables["instances"].append(_instance("running", tier="pro", **_pro_key()))
    platform.provision.side_effect = InstanceClaimLostError

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.provision.assert_awaited_once()
    assert summary.errors == []
    assert platform.instance()["lifecycle_error"] is None


@pytest.mark.asyncio
async def test_plan_change_limits_a_larger_key_of_a_stopped_instance_without_starting_it(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="byok"))
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", **_pro_key()))

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.limit_key.assert_awaited_once()
    assert platform.limit_key.await_args.args[1]["instance_id"] == 7
    platform.start.assert_not_awaited()
    platform.provision.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"


@pytest.mark.asyncio
async def test_plan_upgrade_keeps_the_smaller_key_of_a_stopped_instance(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="pro"))
    platform.db.tables["instances"].append(_instance("stopped"))

    await reconcile_subscription_instances(SUBSCRIPTION_ID)

    platform.limit_key.assert_not_awaited()
    platform.provision.assert_not_awaited()
    platform.start.assert_not_awaited()


_REPROVISION_7 = {"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "instance_id": 7}


def _pvc_listing(size: str) -> str:
    return json.dumps(
        {
            "items": [
                {"spec": {"storageClassName": "hcloud-volumes", "resources": {"requests": {"storage": size}}}},
                {"spec": {"storageClassName": "hcloud-volumes", "resources": {"requests": {"storage": size}}}},
            ]
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("tier", "limit", "reset"), [("byok", 0, "monthly"), ("hobby", 5, None)])
async def test_reprovisioning_uses_the_claimed_instance_subscription(tier: str, limit: int, reset: str | None) -> None:
    db = FakeSupabase(
        {
            "instances": [_instance("stopped", tier="pro", **_pro_key())],
            "subscriptions": [_subscription("trialing", tier=tier), _subscription("active", id="different", tier=tier)],
        }
    )
    published: dict[str, str] = {}
    set_limit = Mock(return_value=None)

    async def apply_secret(_instance_id: str, _namespace: str, secret_data: dict[str, str]) -> str:
        published.update(secret_data)
        return "hash"

    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", Mock(side_effect=AssertionError("the instance already has a key"))),
        patch(f"{SERVICE}.set_openrouter_key_limit", set_limit),
        patch(f"{SERVICE}._existing_instance_secret_value", AsyncMock(return_value="same-key")),
        patch(f"{SERVICE}._apply_instance_secret", apply_secret),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(0, "deployed", ""))),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
    ):
        await provision_instance(
            db,
            data={**_REPROVISION_7, "tier": tier, "subscription_id": "different"},
            background_tasks=None,
            resume_lifecycle_hold=True,
        )

    set_limit.assert_called_once_with(
        management_api_key="sk-or-v1-management", key_hash="key_hash_pro", limit_usd=limit, limit_reset=reset
    )
    assert published["openrouter_key"] == "same-key"
    row = db.row("instances", instance_id=7)
    assert row["openrouter_key_hash"] == "key_hash_pro"
    assert row["openrouter_key_limit_usd"] == limit
    assert row["openrouter_key_limit_reset"] == (reset or "none")
    assert row["tier"] == tier


@pytest.mark.asyncio
async def test_a_failed_redeploy_keeps_the_previously_deployed_tier() -> None:
    db = FakeSupabase({"instances": [_instance("running", tier="pro", openrouter_key_hash=None)]})
    with (
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(return_value="hash")),
        patch(f"{SERVICE}.run_kubectl", AsyncMock(return_value=(0, "", ""))),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(1, "", "timed out"))),
        pytest.raises(HTTPException),
    ):
        await provision_instance(db, data={**_REPROVISION_7, "tier": "byok"}, background_tasks=None)

    # The lifecycle compares this tier with the subscription's, so it keeps retrying until a deploy succeeds.
    assert db.row("instances", instance_id=7)["tier"] == "pro"
    assert db.row("instances", instance_id=7)["status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tier", "existing_size", "expected_size"),
    [("hobby", "25Gi", "25Gi"), ("pro", "10Gi", "25Gi"), ("pro", "50Gi", "50Gi")],
)
async def test_reprovisioning_never_shrinks_the_instance_volumes(
    tier: str, existing_size: str, expected_size: str
) -> None:
    db = FakeSupabase({"instances": [_instance("running", openrouter_key_hash=None)]})
    helm = AsyncMock(return_value=(0, "deployed", ""))

    async def kubectl(args: list[str], namespace: str | None = None) -> tuple[int, str, str]:  # noqa: ARG001
        return (0, _pvc_listing(existing_size), "") if args[:2] == ["get", "pvc"] else (0, "", "")

    created = CreatedOpenRouterKey("key", "hash_new", "label", get_plan_details(tier).included_ai_budget_usd, "monthly")
    with (
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "sk-or-v1-management"),
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}.create_openrouter_key", Mock(return_value=created)),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(return_value="hash")),
        patch(f"{SERVICE}.run_kubectl", kubectl),
        patch(f"{SERVICE}.run_helm", helm),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
    ):
        await provision_instance(db, data={**_REPROVISION_7, "tier": tier}, background_tasks=None)

    helm_args = helm.await_args.args[0]
    storage_sets = [
        value for flag, value in zip(helm_args, helm_args[1:]) if flag == "--set" and value.startswith("storage=")
    ]
    assert storage_sets[-1] == f"storage={expected_size}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("constraint", "status_code"), [("instances_subscription_id_key", 409), ("instances_subdomain_key", 500)]
)
async def test_a_second_instance_for_one_subscription_is_refused_by_the_database(
    constraint: str, status_code: int
) -> None:
    create_key = Mock()
    helm = AsyncMock()
    duplicate = PostgrestAPIError(
        {"code": "23505", "message": f'duplicate key value violates unique constraint "{constraint}"'}
    )
    with (
        patch(f"{SERVICE}.create_instance", Mock(side_effect=duplicate)),
        patch(f"{SERVICE}.create_openrouter_key", create_key),
        patch(f"{SERVICE}.run_helm", helm),
        pytest.raises(HTTPException) as refused,
    ):
        await provision_instance(
            FakeSupabase({"instances": []}),
            data={"subscription_id": SUBSCRIPTION_ID, "account_id": ACCOUNT_ID, "tier": "pro"},
            background_tasks=None,
        )

    assert refused.value.status_code == status_code
    create_key.assert_not_called()
    helm.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_soft_deleted_instance_that_kept_running_is_held(platform: Platform) -> None:
    # An older soft_delete_account marked the instance deprovisioned without stopping its deployment.
    _pending_deletion(platform)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned"))

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert summary.errors == []
    assert platform.scaled_down()
    assert platform.set_key_disabled.await_args.kwargs == {"disabled": True}
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["teardown_after"] is not None


@pytest.mark.asyncio
async def test_legacy_soft_deleted_instance_of_a_paying_restored_account_runs(platform: Platform) -> None:
    # An older soft delete stored the subscription as cancelled; the account was restored and Stripe still bills.
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned"))
    platform.stripe.api_key = "sk_test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("active")

    await reconcile_all_subscriptions()

    assert platform.subscription()["status"] == "active"
    platform.kubectl.assert_not_awaited()
    assert platform.instance()["status"] == "running"
    assert platform.instance()["lifecycle_stopped_at"] is None


@pytest.mark.asyncio
async def test_failed_legacy_lookup_of_a_torn_down_instance_clears_once_a_lookup_succeeds(platform: Platform) -> None:
    # An admin uninstalled the instance of a lapsed subscription, so it is deprovisioned without a lifecycle hold.
    _pending_deletion(platform)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned", openrouter_key_hash=None))

    with patch(f"{LEGACY}.check_deployment_exists", _unreachable_cluster()):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)
    assert len(summary.errors) == 1
    assert platform.instance()["lifecycle_error"]

    with patch(f"{LEGACY}.check_deployment_exists", AsyncMock(return_value=False)):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert summary.errors == []
    assert platform.instance()["lifecycle_error"] is None
    assert platform.instance()["status"] == "deprovisioned"


@pytest.mark.asyncio
async def test_resume_during_a_cluster_outage_keeps_the_hold_and_redeploys_nothing(platform: Platform) -> None:
    now = datetime.now(UTC)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            **_held(now),
        )
    )

    with patch(f"{LIFECYCLE}.check_deployment_exists", _unreachable_cluster()):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert len(summary.errors) == 1
    platform.provision.assert_not_awaited()
    platform.start.assert_not_awaited()
    instance = platform.instance()
    assert instance["status"] == "stopped"
    assert instance["lifecycle_stopped_at"] is not None
    assert instance["lifecycle_error"]


@pytest.mark.asyncio
async def test_webhook_reconcile_does_not_look_for_legacy_deployments(platform: Platform) -> None:
    # Only the nightly run and accounts pending deletion pay a Kubernetes call per torn-down instance.
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned", openrouter_key_hash=None))
    check = AsyncMock(return_value=True)

    with patch(f"{LEGACY}.check_deployment_exists", check):
        await reconcile_subscription_instances(SUBSCRIPTION_ID)

    check.assert_not_awaited()
    assert platform.instance()["status"] == "deprovisioned"


@pytest.mark.asyncio
async def test_nightly_run_sets_billing_of_accounts_inside_their_grace_period_to_end(platform: Platform) -> None:
    # Deletion was requested before a release that set billing to end at request time.
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "active"), _stripe_sub("sub_unpaid", "incomplete"))
    checkout = _listed_checkout(platform, _hosted_session("cs_missed"))

    with _cleanup_with_other_tasks_stubbed():
        run = await run_cleanup_job()

    platform.stripe.Subscription.modify.assert_called_once_with(
        "sub_stripe_1", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"}
    )
    # Also a retry for a cancellation the deletion request could not finish.
    platform.stripe.Subscription.cancel.assert_called_once_with("sub_unpaid")
    checkout.expire.assert_called_once_with("cs_missed")
    assert platform.db.rpc_calls == []
    assert run["summary"]["accounts"]["errors"] == []


@pytest.mark.asyncio
async def test_nightly_retries_checkout_expiration_and_cancels_an_unlisted_first_invoice(platform: Platform) -> None:
    _pending_deletion(platform, days_ago=2)
    _stripe_lists(platform)
    checkout = _listed_checkout(platform, _hosted_session("cs_missed"))
    checkout.expire.side_effect = [
        stripe.APIConnectionError("Stripe unavailable"),
        stripe.InvalidRequestError("Already complete", "session"),
    ]
    checkout.retrieve.return_value = Mock(status="complete", subscription="sub_late")
    platform.stripe.Subscription.retrieve.return_value = _stripe_sub("sub_late", "incomplete")

    with _cleanup_with_other_tasks_stubbed():
        assert not (await run_cleanup_job())["ok"]
        assert (await run_cleanup_job())["ok"]

    platform.stripe.Subscription.cancel.assert_called_once_with("sub_late")
    assert not platform.db.rpc_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("restored", ["before the billing change", "during the billing change"])
async def test_nightly_billing_change_leaves_an_account_restored_meanwhile_billed(
    platform: Platform, restored: str
) -> None:
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "active"), _stripe_sub("sub_unpaid", "incomplete"))
    account = platform.db.row("accounts", id=ACCOUNT_ID)
    real_table = platform.db.table
    listed = False

    def restore_after_listing(name: str) -> Any:  # noqa: ANN401
        # The customer cancels the deletion right after the nightly job listed the pending accounts.
        nonlocal listed
        query = real_table(name)
        if name == "accounts" and not listed and restored == "before the billing change":
            listed = True
            execute = query.execute

            def execute_then_restore() -> Any:  # noqa: ANN401
                result = execute()
                account["deleted_at"] = None
                return result

            query.execute = execute_then_restore
        return query

    def modify(_stripe_id: str, **params: Any) -> None:  # noqa: ANN401
        if params["cancel_at_period_end"] and restored == "during the billing change":
            account["deleted_at"] = None

    platform.stripe.Subscription.modify.side_effect = modify

    with _cleanup_with_other_tasks_stubbed(), patch.object(platform.db, "table", side_effect=restore_after_listing):
        await run_cleanup_job()

    ends = call("sub_stripe_1", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"})
    resumes = call("sub_stripe_1", cancel_at_period_end=False, metadata={DELETION_BILLING_MARKER: ""})
    expected = [] if restored == "before the billing change" else [ends, resumes]
    assert platform.stripe.Subscription.modify.call_args_list == expected
    # A cancellation cannot be undone, so a restored account never loses a subscription to it.
    platform.stripe.Subscription.cancel.assert_not_called()
    platform.stripe.checkout.Session.list.assert_not_called()


@pytest.mark.asyncio
async def test_deprovisioned_instance_without_a_deployment_is_left_alone(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(_instance("deprovisioned", openrouter_key_hash=None))

    with patch(f"{LEGACY}.check_deployment_exists", AsyncMock(return_value=False)):
        await reconcile_all_subscriptions()

    platform.kubectl.assert_not_awaited()
    assert platform.instance()["status"] == "deprovisioned"
    assert platform.instance()["lifecycle_stopped_at"] is None


def test_failed_billing_schedule_undoes_the_subscriptions_it_already_set_to_end(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    _stripe_lists(platform, _stripe_sub("sub_a", "active"), _stripe_sub("sub_b", "trialing"))
    platform.stripe.StripeError = stripe.StripeError

    def modify(stripe_id: str, **params: Any) -> None:  # noqa: ANN401
        if stripe_id == "sub_b" and params["cancel_at_period_end"]:
            msg = "stripe unavailable"
            raise stripe.APIConnectionError(msg)

    platform.stripe.Subscription.modify.side_effect = modify

    response = _request_deletion(platform)

    assert response.status_code == 502
    assert platform.db.rpc_calls == []
    assert platform.stripe.Subscription.modify.call_args_list == [
        call("sub_a", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"}),
        call("sub_b", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"}),
        call("sub_a", cancel_at_period_end=False, metadata={DELETION_BILLING_MARKER: ""}),
    ]
    assert platform.instance()["status"] == "running"


@pytest.mark.parametrize(("path", "instances"), [("/my/instances/provision", []), ("/my/instances/7/start", [7])])
def test_account_pending_deletion_cannot_provision_or_start_instances(
    platform: Platform, path: str, instances: list[int]
) -> None:
    _pending_deletion(platform)
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].extend(_instance("stopped", instance_id=instance_id) for instance_id in instances)
    provision = AsyncMock()
    app.dependency_overrides[verify_user] = lambda: {"account_id": ACCOUNT_ID, "email": "customer@example.com"}
    try:
        with (
            patch("backend.routes.instances.ensure_supabase", return_value=platform.db),
            patch(f"{SERVICE}.provision_instance", provision),
            patch(f"{SERVICE}.start_instance", platform.start),
        ):
            response = TestClient(app).post(path)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 409
    provision.assert_not_awaited()
    platform.start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_lifecycle_hold", [False, True])
async def test_an_instance_provisioned_for_an_account_pending_deletion_stays_stopped(
    *, resume_lifecycle_hold: bool
) -> None:
    # The deletion request's hold ran before this instance row existed, or after a resume read the account, so only
    # the account says to hold it.
    db = FakeSupabase(
        {
            "accounts": [{"id": ACCOUNT_ID, "deleted_at": "2026-09-28T03:00:00+00:00"}],
            "instances": [_instance("running", tier="byok", openrouter_key_hash=None)],
        }
    )
    kubectl = AsyncMock(return_value=(0, "", ""))
    with (
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(return_value="hash")),
        patch(f"{SERVICE}.run_kubectl", kubectl),
        patch(f"{SERVICE}.run_helm", AsyncMock(return_value=(0, "deployed", ""))),
        patch(f"{SERVICE}.wait_for_deployment_ready", AsyncMock(return_value=True)),
    ):
        result = await provision_instance(
            db,
            data={**_REPROVISION_7, "tier": "byok"},
            background_tasks=None,
            resume_lifecycle_hold=resume_lifecycle_hold,
        )

    assert "kept stopped" in result["message"]
    assert db.row("instances", instance_id=7)["status"] == "stopped"


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["helm", "readiness"])
async def test_a_hold_that_lands_while_provisioning_keeps_the_instance_stopped(during: str) -> None:
    db = FakeSupabase({"instances": [_instance("running", tier="byok", openrouter_key_hash=None)]})
    kubectl = AsyncMock(return_value=(0, "", ""))

    def hold_now(step: str) -> None:
        # A webhook reconcile holds the instance concurrently; the provisioning request does not take its lock.
        if step == during:
            db.row("instances", instance_id=7)["lifecycle_stopped_at"] = "2026-09-28T03:00:00+00:00"

    async def helm(_args: list[str]) -> tuple[int, str, str]:
        hold_now("helm")
        return 0, "deployed", ""

    async def wait_ready(*_args: Any, **_kwargs: Any) -> bool:  # noqa: ANN401
        hold_now("readiness")
        return True

    with (
        patch(f"{SERVICE}.PROVISIONER_API_KEY", "test-root-secret"),
        patch(f"{SERVICE}._apply_instance_secret", AsyncMock(return_value="hash")),
        patch(f"{SERVICE}.run_kubectl", kubectl),
        patch(f"{SERVICE}.run_helm", helm),
        patch(f"{SERVICE}.wait_for_deployment_ready", wait_ready),
    ):
        result = await provision_instance(db, data={**_REPROVISION_7, "tier": "byok"}, background_tasks=None)

    assert "kept stopped" in result["message"]
    assert call(["scale", "deployment/mindroom-7", "--replicas=0"], namespace="mindroom-instances") in (
        kubectl.await_args_list
    )
    assert db.row("instances", instance_id=7)["status"] == "stopped"


def test_a_trial_after_an_ended_earlier_trial_ends_at_once(platform: Platform) -> None:
    # A checkout opened before the earlier trial was cancelled still carried a trial.
    platform.db.tables["subscriptions"].append(_subscription("cancelled", stripe_subscription_id="sub_stripe_old"))
    platform.db.tables["payments"][0]["subscription_id"] = "sub_stripe_old"
    trialing = {**_stripe_subscription("trialing"), "created": 1_750_000_000, "trial_start": 1_750_000_000}
    history = [
        Mock(id="sub_stripe_1", status="trialing", created=1_750_000_000, trial_start=1_750_000_000),
        Mock(id="sub_stripe_old", status="canceled", created=1_700_000_000, trial_start=1_700_000_000),
    ]
    ended = {**_stripe_subscription("active"), "trial_start": 1_750_000_000}
    webhooks = "backend.routes.webhooks.stripe.Subscription"

    with (
        patch(f"{webhooks}.list") as list_subscriptions,
        patch(f"{webhooks}.retrieve", side_effect=[{"created": 1_700_000_000}, trialing]),
        patch(f"{webhooks}.modify", return_value=ended) as modify,
    ):
        list_subscriptions.return_value.auto_paging_iter.return_value = history
        _send_webhook("customer.subscription.created", trialing, live_is_payload=False)

    modify.assert_called_once_with("sub_stripe_1", trial_end="now")
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_1"
    assert platform.subscription()["status"] == "incomplete"


def test_a_redelivered_event_for_a_cancelled_duplicate_trial_keeps_the_binding(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("trialing", stripe_subscription_id="sub_stripe_first"))
    later = {**_stripe_subscription("trialing"), "created": 1_750_000_100, "trial_start": 1_750_000_100}
    history = [
        Mock(id="sub_stripe_first", status="trialing", created=1_750_000_000, trial_start=1_750_000_000),
        Mock(id="sub_stripe_1", status="trialing", created=1_750_000_100, trial_start=1_750_000_100),
    ]
    webhooks = "backend.routes.webhooks.stripe.Subscription"
    # Each delivery checks the account's binding, then the new subscription, which the first delivery cancelled.
    cancelled = {**later, "status": "canceled"}
    retrieved = [{"created": 1_750_000_000}, later, {"created": 1_750_000_000}, cancelled]

    with (
        patch(f"{webhooks}.list") as list_subscriptions,
        patch(f"{webhooks}.retrieve", side_effect=retrieved),
        patch(f"{webhooks}.cancel") as cancel,
        patch(f"{webhooks}.modify") as modify,
    ):
        list_subscriptions.return_value.auto_paging_iter.return_value = history
        first = _send_webhook("customer.subscription.created", later, live_is_payload=False)
        redelivered = _send_webhook("customer.subscription.created", later, live_is_payload=False)

    assert first == redelivered == {"received": True, "error": None}
    cancel.assert_called_once_with("sub_stripe_1")
    modify.assert_not_called()
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_first"
    assert platform.subscription()["status"] == "trialing"


def test_a_trial_duplicating_a_running_earlier_trial_is_cancelled_and_not_bound(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("trialing", stripe_subscription_id="sub_stripe_first"))
    later = {**_stripe_subscription("trialing"), "created": 1_750_000_100, "trial_start": 1_750_000_100}
    history = [
        Mock(id="sub_stripe_first", status="trialing", created=1_750_000_000, trial_start=1_750_000_000),
        Mock(id="sub_stripe_1", status="trialing", created=1_750_000_100, trial_start=1_750_000_100),
    ]
    webhooks = "backend.routes.webhooks.stripe.Subscription"

    with (
        patch(f"{webhooks}.list") as list_subscriptions,
        patch(f"{webhooks}.retrieve", side_effect=[{"created": 1_750_000_000}, later]),
        patch(f"{webhooks}.cancel") as cancel,
        patch(f"{webhooks}.modify") as modify,
    ):
        list_subscriptions.return_value.auto_paging_iter.return_value = history
        _send_webhook("customer.subscription.created", later, live_is_payload=False)

    cancel.assert_called_once_with("sub_stripe_1")
    modify.assert_not_called()
    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_first"


def test_an_update_arriving_before_its_creation_never_binds_a_duplicate_trial(platform: Platform) -> None:
    # A first subscriber's free-tier row has no Stripe subscription yet, and Stripe delivers events in any order.
    platform.db.tables["subscriptions"].append(_subscription("active", tier="free", stripe_subscription_id=None))
    first = {
        **_stripe_subscription("trialing"),
        "id": "sub_stripe_first",
        "created": 1_750_000_000,
        "trial_start": 1_750_000_000,
    }
    later = {**_stripe_subscription("trialing"), "created": 1_750_000_100, "trial_start": 1_750_000_100}
    history = [
        Mock(id="sub_stripe_first", status="trialing", created=1_750_000_000, trial_start=1_750_000_000),
        Mock(id="sub_stripe_1", status="trialing", created=1_750_000_100, trial_start=1_750_000_100),
    ]
    webhooks = "backend.routes.webhooks.stripe.Subscription"
    stripe_status = {"status": "trialing"}

    with (
        patch(f"{webhooks}.list") as list_subscriptions,
        patch(
            f"{webhooks}.retrieve",
            side_effect=lambda stripe_id: {**later, **stripe_status} if stripe_id == later["id"] else first,
        ),
        patch(f"{webhooks}.cancel", side_effect=lambda _stripe_id: stripe_status.update(status="canceled")) as cancel,
    ):
        list_subscriptions.return_value.auto_paging_iter.return_value = history
        _send_webhook("customer.subscription.updated", later, live_is_payload=False)
        _send_webhook("customer.subscription.created", later, live_is_payload=False)
        _send_webhook("customer.subscription.created", first, live_is_payload=False)

    assert platform.subscription()["stripe_subscription_id"] == "sub_stripe_first"
    assert platform.subscription()["status"] == "trialing"
    cancel.assert_called_once_with("sub_stripe_1")


def test_the_earliest_of_two_parallel_trials_is_kept(platform: Platform) -> None:
    trialing = {**_stripe_subscription("trialing"), "created": 1_750_000_000, "trial_start": 1_750_000_000}
    webhooks = "backend.routes.webhooks.stripe.Subscription"
    history = [
        Mock(id="sub_stripe_1", status="trialing", created=1_750_000_000, trial_start=1_750_000_000),
        Mock(id="sub_stripe_later", status="trialing", created=1_750_000_100, trial_start=1_750_000_100),
    ]

    with patch(f"{webhooks}.list") as list_subscriptions, patch(f"{webhooks}.modify") as modify:
        list_subscriptions.return_value.auto_paging_iter.return_value = history
        _send_webhook("customer.subscription.created", trialing)

    modify.assert_not_called()
    assert [row["status"] for row in platform.db.tables["subscriptions"]] == ["trialing"]


@pytest.mark.asyncio
async def test_short_teardown_grace_never_uninstalls_inside_the_account_deletion_grace_period(
    platform: Platform,
) -> None:
    # With INSTANCE_TEARDOWN_GRACE_DAYS below 7 the held instance's teardown date comes first; the account's own
    # cleanup, which the customer can still cancel, decides.
    now = datetime.now(UTC)
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=2)).isoformat(),
            teardown_after=(now - timedelta(days=1)).isoformat(),
        )
    )

    await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    platform.uninstall.assert_not_awaited()
    assert platform.instance()["status"] == "stopped"
    # A restored account gets the instance's full teardown grace period again, not a date already past.
    assert datetime.fromisoformat(platform.instance()["teardown_after"]) == now + timedelta(days=30)


def test_admin_overview_does_not_flag_the_deferred_teardown_of_an_account_pending_deletion(
    platform: Platform,
) -> None:
    now = datetime.now(UTC)
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["subscriptions"].append(_subscription("cancelled"))
    platform.db.tables["instances"].append(
        _instance(
            "stopped",
            lifecycle_stopped_at=(now - timedelta(days=9)).isoformat(),
            teardown_after=(now - timedelta(days=3)).isoformat(),
        )
    )

    _pending, stuck = lifecycle_overview(now=now)

    assert stuck == []


def test_deletion_moves_a_later_end_date_to_the_period_end_and_cancelling_it_restores_that_date(
    platform: Platform,
) -> None:
    later = PERIOD_END + 30 * 86_400
    platform.db.tables["subscriptions"].append(_subscription("active"))
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "active", ends_on=later))

    assert _request_deletion(platform).status_code == 200
    platform.stripe.Subscription.modify.assert_called_once_with(
        "sub_stripe_1", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: str(later)}
    )

    platform.stripe.Subscription.modify.reset_mock()
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "active", ends=True, marked=True))
    platform.stripe.Subscription.list.return_value.auto_paging_iter.return_value[0].metadata = {
        DELETION_BILLING_MARKER: str(later)
    }
    assert _cancel_deletion(platform).status_code == 200

    platform.stripe.Subscription.modify.assert_called_once_with(
        "sub_stripe_1", cancel_at=later, metadata={DELETION_BILLING_MARKER: ""}
    )


@pytest.mark.parametrize("ends", [False, True], ids=["renewed-in-the-portal", "still-ending"])
def test_deletion_ends_a_marked_subscription_only_while_it_renews(platform: Platform, *, ends: bool) -> None:
    # A failed resume after a cancelled deletion leaves the marker behind when the customer renews in the portal.
    platform.db.tables["subscriptions"].append(_subscription("active"))
    _stripe_lists(platform, _stripe_sub("sub_stripe_1", "active", ends=ends, marked=True))

    assert _request_deletion(platform).status_code == 200

    expected = (
        [] if ends else [call("sub_stripe_1", cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: "none"})]
    )
    assert platform.stripe.Subscription.modify.call_args_list == expected


def test_unpaid_subscriptions_are_cancelled_only_once_the_deletion_is_recorded(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("incomplete"))
    _stripe_lists(platform, _stripe_sub("sub_unpaid", "incomplete"))
    recorded_first: list[bool] = []
    platform.stripe.Subscription.cancel.side_effect = lambda _stripe_id: recorded_first.append(
        [name for name, _params in platform.db.rpc_calls] == ["soft_delete_account"]
    )

    assert _request_deletion(platform).status_code == 200

    assert recorded_first == [True]


@pytest.mark.asyncio
async def test_nightly_cleanup_pages_through_every_pending_account(platform: Platform) -> None:
    second_account = "00000000-0000-0000-0000-000000000002"
    _pending_deletion(platform, days_ago=2)
    platform.db.tables["accounts"].append(
        {
            "id": second_account,
            "stripe_customer_id": "cus_2",
            "deleted_at": platform.db.row("accounts", id=ACCOUNT_ID)["deleted_at"],
        }
    )
    seen: list[str] = []

    async def record(account_id: str) -> list[Any]:
        seen.append(account_id)
        return []

    with (
        _cleanup_with_other_tasks_stubbed(),
        patch("backend.utils.paging._PAGE_SIZE", 1),
        patch("backend.tasks.cleanup.end_account_billing_at_period_end", side_effect=record),
        patch("backend.tasks.cleanup.cancel_unpaid_subscriptions", AsyncMock()),
    ):
        await run_cleanup_job()

    assert sorted(seen) == sorted([ACCOUNT_ID, second_account])


@pytest.mark.asyncio
@pytest.mark.parametrize("status,stored_status", [("canceled", "cancelled"), ("unpaid", "unpaid")])
async def test_unknown_price_still_holds_inactive_subscription(
    platform: Platform, status: str, stored_status: str
) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active"))
    platform.db.tables["instances"].append(_instance("running"))
    remote = _stripe_subscription(status)
    remote["items"]["data"][0]["price"] = {"id": "price_retired_unknown"}
    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = remote

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, refresh_from_stripe=True)

    assert summary.errors == []
    assert platform.subscription()["status"] == stored_status
    assert platform.subscription()["tier"] == "hobby"
    assert platform.scaled_down()
    assert platform.instance()["lifecycle_stopped_at"] is not None


@pytest.mark.asyncio
async def test_stopped_instance_clears_a_deleted_key_when_lowering_its_limit(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="byok"))
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", **_pro_key()))
    platform.limit_key.side_effect = OpenRouterKeyNotFoundError("key gone")
    with patch(f"{SERVICE}.delete_openrouter_key", side_effect=OpenRouterKeyNotFoundError("key gone")):
        first = await reconcile_subscription_instances(SUBSCRIPTION_ID)
        second = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert first.errors == second.errors == []
    assert platform.instance()["openrouter_key_hash"] is None
    assert platform.instance()["openrouter_key_limit_usd"] is None
    assert platform.instance()["status"] == "stopped"
    platform.limit_key.assert_awaited_once()
    platform.start.assert_not_awaited()
    platform.provision.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_missing_key_never_clears_the_replacement_another_run_recorded(platform: Platform) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", tier="byok"))
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", **_pro_key()))

    async def replaced_meanwhile(*_args: object, **_kwargs: object) -> None:
        platform.instance()["openrouter_key_hash"] = "key_hash_replacement"
        msg = "key gone"
        raise OpenRouterKeyNotFoundError(msg)

    platform.limit_key.side_effect = replaced_meanwhile
    delete = Mock()
    with patch(f"{SERVICE}.delete_openrouter_key", delete):
        summary = await reconcile_subscription_instances(SUBSCRIPTION_ID)

    assert summary.errors == []
    assert platform.instance()["openrouter_key_hash"] == "key_hash_replacement"
    delete.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [False, True], ids=["alignment", "resume"])
async def test_missing_trial_key_cannot_be_forgotten_and_replaced(platform: Platform, held: bool) -> None:
    now = datetime(2026, 11, 1, tzinfo=UTC)
    platform.db.tables["subscriptions"].append(_subscription("trialing", trial_ends_at="2026-11-03T00:00:00Z"))
    hold = _held(now)
    issued_at = "2026-10-30T00:00:00Z"
    if held:
        platform.db.tables["instances"].append(
            _instance(
                "stopped",
                **hold,
                openrouter_key_created_at=issued_at,
                openrouter_key_limit_usd=5,
                openrouter_key_limit_reset="none",
            )
        )
        platform.set_key_disabled.side_effect = OpenRouterKeyNotFoundError("key gone")
    else:
        platform.db.tables["instances"].append(_instance("running"))
        platform.limit_key.side_effect = OpenRouterKeyNotFoundError("key gone")

    summary = await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)

    assert summary.errors
    assert platform.instance()["openrouter_key_hash"] == "key_hash_7"
    platform.provision.assert_not_awaited()
    if held:
        # The Start stub marks the instance running before the attempt to enable its key.
        platform.start.assert_awaited_once_with(7)
        assert platform.scaled_down()
        assert platform.instance()["status"] == "stopped"
        assert platform.instance()["openrouter_key_created_at"] == issued_at
        assert {field: platform.instance()[field] for field in hold} == hold


_UTC_MONTH_START = datetime(2026, 11, 1, tzinfo=UTC)


@pytest.fixture
def key_requests() -> Iterator[Mock]:
    """Run budget changes through the real reconciler and client, stopping at the provider transport."""
    with (
        patch(f"{LIFECYCLE}.set_instance_openrouter_key_limit", set_instance_openrouter_key_limit),
        patch(f"{SERVICE}.OPENROUTER_PROVISIONING_API_KEY", "test-management"),
        patch("backend.openrouter._send_http_request", return_value=(200, b"{}")) as requests,
    ):
        yield requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "deployed_tier", "tier", "stale_limit"),
    [("running", "pro", "pro", 150), ("stopped", "hobby", "hobby", 15), ("stopped", "pro", "hobby", 5)],
)
async def test_live_trial_cap_converges_and_does_not_reset_at_month_boundary(
    platform: Platform, key_requests: Mock, status: str, deployed_tier: str, tier: str, stale_limit: int
) -> None:
    platform.db.tables["subscriptions"].append(
        _subscription("trialing", tier=tier, trial_ends_at="2026-11-02T00:00:00Z")
    )
    platform.db.tables["instances"].append(_instance(status, tier=deployed_tier, openrouter_key_limit_usd=stale_limit))

    for now in (_UTC_MONTH_START - timedelta(hours=1), _UTC_MONTH_START):
        assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)).errors
        assert platform.instance()["openrouter_key_limit_usd"] == 5
        assert platform.instance()["openrouter_key_limit_reset"] == "none"

    key_requests.assert_called_once()
    method, url, _, body = key_requests.call_args.args
    assert (method, url.rsplit("/", 1)[1], json.loads(body)) == (
        "PATCH",
        "key_hash_7",
        {"limit": 5, "limit_reset": None},
    )
    assert platform.instance()["status"] == status
    platform.provision.assert_not_awaited()
    platform.start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("payment", [None, (0, "succeeded"), (10, "failed")], ids=["draft", "zero", "failed"])
async def test_converted_trial_without_positive_payment_is_held(
    platform: Platform, key_requests: Mock, payment: tuple[int, str] | None
) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", trial_ends_at=_UTC_MONTH_START.isoformat()))
    platform.db.tables["instances"].append(
        _instance("running", openrouter_key_limit_usd=5, openrouter_key_limit_reset="none")
    )
    platform.db.tables["payments"] = []
    if payment is not None:
        amount, status = payment
        platform.db.tables["payments"].append({"subscription_id": "sub_stripe_1", "amount": amount, "status": status})

    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = _stripe_subscription("active") | {
        "trial_end": int(_UTC_MONTH_START.timestamp())
    }
    platform.stripe.Invoice.list.return_value = Mock(data=[])
    assert not (
        await reconcile_subscription_instances(SUBSCRIPTION_ID, now=_UTC_MONTH_START, refresh_from_stripe=True)
    ).errors
    assert platform.subscription()["status"] == "incomplete"
    assert platform.instance()["status"] == "stopped"
    assert platform.scaled_down()
    platform.set_key_disabled.assert_awaited_once()
    assert platform.set_key_disabled.await_args_list[0].kwargs == {"disabled": True}
    key_requests.assert_not_called()
    platform.provision.assert_not_awaited()


@pytest.mark.asyncio
async def test_zero_dollar_recheckout_waits_for_positive_payment_on_the_new_subscription(platform: Platform) -> None:
    now = datetime.now(UTC)
    timestamp = int(now.timestamp())
    stripe_id = "sub_recheckout"
    platform.db.tables["subscriptions"].append(_subscription("cancelled", trial_ends_at=now.isoformat()))
    # Recheckout arrives before the instance has been held; its key still has the non-resetting trial cap.
    platform.db.tables["instances"].append(
        _instance("running", openrouter_key_limit_usd=5, openrouter_key_limit_reset="none")
    )
    platform.db.tables["payments"] = [{"subscription_id": "sub_stripe_1", "amount": 15, "status": "succeeded"}]
    remote = _stripe_subscription("active") | {"id": stripe_id, "created": timestamp}
    free_invoice = {
        "id": "in_discounted",
        "customer": "cus_1",
        "currency": "usd",
        "created": timestamp,
        "amount_paid": 0,
        "parent": {"subscription_details": {"subscription": stripe_id}},
    }
    platform.stripe.api_key = "test"
    platform.stripe.Subscription.retrieve.return_value = remote
    platform.stripe.Invoice.list.return_value = Mock(data=[free_invoice])
    with patch(
        "backend.routes.webhooks.stripe.Subscription.retrieve", side_effect=[{"created": timestamp - 1}, remote]
    ):
        _send_webhook("customer.subscription.created", remote, live_is_payload=False)
    _send_webhook("invoice.payment_succeeded", free_invoice)

    subscription = platform.subscription()
    assert (subscription["stripe_subscription_id"], subscription["status"], subscription["trial_ends_at"]) == (
        stripe_id,
        "incomplete",
        None,
    )
    assert platform.db.row("payments", invoice_id="in_discounted")["amount"] == 0
    assert platform.instance()["status"] == "stopped"
    assert platform.instance()["lifecycle_stopped_at"] is not None
    platform.start.assert_not_awaited()
    platform.provision.assert_not_awaited()
    assert platform.instance()["openrouter_key_limit_usd"] == 5

    # The next invoice charges the customer, but its payment webhook never arrives.
    paid_at = now + timedelta(days=30)
    paid_invoice = free_invoice | {"id": "in_paid", "amount_paid": 1500, "created": int(paid_at.timestamp())}
    platform.stripe.Invoice.list.return_value = Mock(data=[paid_invoice])
    assert not (await reconcile_all_subscriptions(now=paid_at)).errors
    platform.stripe.Invoice.list.assert_called_with(subscription=stripe_id, status="paid", limit=10)
    assert platform.db.row("payments", invoice_id="in_paid")["subscription_id"] == stripe_id
    assert platform.subscription()["status"] == "active"
    platform.provision.assert_awaited_once()
    assert platform.provision.await_args_list[0].kwargs["resume_lifecycle_hold"] is True
    assert platform.instance()["status"] == "running"
    assert platform.instance()["lifecycle_stopped_at"] is None
    assert platform.set_key_disabled.await_args_list[-1].kwargs == {"disabled": False}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tier", "trial_aligned", "usage", "usage_monthly", "expected_limit"),
    [
        pytest.param("hobby", True, 2.1, 2.1, 20, id="new-trial"),
        pytest.param("hobby", True, 7.3, 7.3, 23, id="legacy-cap-before-conversion"),
        pytest.param("hobby", False, 7.3, 7.3, 23, id="legacy-cap-after-conversion"),
        pytest.param("pro", False, 42.1, 42.1, 193, id="stale-pro-metadata"),
        pytest.param("hobby", False, 42.1, 42.1, 30, id="bounded-carryover"),
        # A trial that began in October spent $11.20 then and $7.30 in November before the cap was applied.
        pytest.param("hobby", False, 18.5, 7.3, 23, id="legacy-trial-crosses-month-boundary"),
    ],
)
async def test_trial_conversion_preserves_key_and_bounds_carryover_until_next_month(
    platform: Platform,
    key_requests: Mock,
    tier: str,
    trial_aligned: bool,
    usage: float,
    usage_monthly: float,
    expected_limit: int,
) -> None:
    budget = get_plan_details(tier).included_ai_budget_usd
    platform.db.tables["subscriptions"].append(_subscription("active", tier=tier, trial_ends_at="2026-11-02T00:00:00Z"))
    platform.db.tables["payments"] = [{"subscription_id": "sub_stripe_1", "amount": 20, "status": "succeeded"}]
    platform.db.tables["instances"].append(
        _instance(
            "running",
            tier=tier,
            openrouter_key_limit_usd=5 if trial_aligned else budget,
            openrouter_key_limit_reset="none" if trial_aligned else "monthly",
        )
    )
    # OpenRouter may already have a cap while the DB still reports the former trial limit.
    key_requests.side_effect = [
        (200, json.dumps({"data": {"limit": 5, "usage": usage, "usage_monthly": usage_monthly}}).encode()),
        (200, b"{}"),
        (200, b"{}"),
    ]
    url = "https://openrouter.ai/api/v1/keys/key_hash_7"
    headers = {"Authorization": "Bearer test-management", "Content-Type": "application/json"}
    now = datetime(2026, 11, 2, 1, tzinfo=UTC)

    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)).errors
    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)).errors
    assert (platform.instance()["openrouter_key_limit_usd"], platform.instance()["openrouter_key_limit_reset"]) == (
        expected_limit,
        "monthly",
    )
    assert key_requests.call_args_list == [
        call("GET", url, headers, None),
        call("PATCH", url, headers, json.dumps({"limit": expected_limit, "limit_reset": "monthly"}).encode()),
    ]

    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=datetime(2026, 12, 1, tzinfo=UTC))).errors
    assert key_requests.call_count == 3
    assert json.loads(key_requests.call_args.args[3]) == {"limit": budget, "limit_reset": "monthly"}
    assert platform.instance()["openrouter_key_limit_usd"] == budget
    assert platform.instance()["openrouter_key_hash"] == "key_hash_7"
    platform.provision.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trial_end", "stripe_id", "instance_status"),
    [
        pytest.param("2026-11-30T23:59:00Z", "sub_stripe_1", "running", id="payment-after-month-boundary"),
        pytest.param(None, "sub_stripe_recheckout", "stopped", id="paid-recheckout"),
        pytest.param(None, None, "running", id="non-stripe"),
    ],
)
async def test_paid_subscription_restores_manually_capped_key_once(
    platform: Platform, key_requests: Mock, trial_end: str | None, stripe_id: str | None, instance_status: str
) -> None:
    platform.db.tables["subscriptions"].append(
        _subscription("active", trial_ends_at=trial_end, stripe_subscription_id=stripe_id)
    )
    platform.db.tables["payments"] = []
    if stripe_id:
        platform.db.tables["payments"].append({"subscription_id": stripe_id, "amount": 15, "status": "succeeded"})
    # The live key is capped at $5 out of band, but the row still says $15/monthly.
    platform.db.tables["instances"].append(_instance(instance_status))
    with patch.object(invalidate_openrouter_key_limit, "ensure_supabase", return_value=platform.db):
        invalidate_openrouter_key_limit.main(["7", "key_hash_7"])
    key_requests.assert_not_called()
    assert platform.instance()["openrouter_key_limit_usd"] is None
    assert platform.instance()["openrouter_key_limit_reset"] is None

    now = datetime(2026, 12, 1, tzinfo=UTC)
    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)).errors
    key_requests.assert_called_once()
    method, url, _, body = key_requests.call_args.args
    assert (method, url.rsplit("/", 1)[1], json.loads(body)) == (
        "PATCH",
        "key_hash_7",
        {"limit": 15, "limit_reset": "monthly"},
    )
    assert platform.instance()["openrouter_key_hash"] == "key_hash_7"
    assert platform.instance()["openrouter_key_limit_usd"] == 15
    assert platform.instance()["openrouter_key_limit_reset"] == "monthly"

    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=now)).errors
    key_requests.assert_called_once()
    assert platform.instance()["status"] == instance_status
    platform.provision.assert_not_awaited()
    platform.start.assert_not_awaited()


def test_cache_invalidation_cannot_touch_a_replacement_key(platform: Platform) -> None:
    row = _instance("running", openrouter_key_hash="replacement_hash")
    platform.db.tables["instances"].append(row.copy())

    with (
        patch.object(invalidate_openrouter_key_limit, "ensure_supabase", return_value=platform.db),
        pytest.raises(SystemExit, match="nothing was changed"),
    ):
        invalidate_openrouter_key_limit.main(["7", "key_hash_7"])

    assert platform.instance() == row


@pytest.mark.asyncio
async def test_conversion_month_downgrade_clamps_without_reading_usage(platform: Platform, key_requests: Mock) -> None:
    platform.db.tables["subscriptions"].append(_subscription("active", trial_ends_at="2026-11-04T00:00:00Z"))
    platform.db.tables["payments"] = [{"subscription_id": "sub_stripe_1", "amount": 20, "status": "succeeded"}]
    platform.db.tables["instances"].append(_instance("stopped", tier="pro", **_pro_key()))

    assert not (await reconcile_subscription_instances(SUBSCRIPTION_ID, now=datetime(2026, 11, 5, tzinfo=UTC))).errors

    key_requests.assert_called_once()
    assert key_requests.call_args.args[0] == "PATCH"
    assert json.loads(key_requests.call_args.args[3]) == {"limit": 20, "limit_reset": "monthly"}
    assert platform.instance()["status"] == "stopped"
    platform.provision.assert_not_awaited()
