"""Shared projection of Stripe subscriptions into hosted billing records."""

from datetime import UTC, datetime
from typing import Any, NotRequired, TypedDict, cast, get_args

from backend.config import logger
from backend.entitlements import SERVICE_STATUSES, db_subscription_status
from backend.pricing import BillingCycle, get_stripe_price_match


class PermanentEventError(ValueError):
    """The event can never be applied (for example a price without tier metadata); record it instead of retrying."""


def timestamp_to_iso(timestamp: float) -> str:
    """Convert Unix timestamp to ISO format string."""
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def maybe_timestamp_to_iso(timestamp: float | None) -> str | None:
    """Convert Unix timestamp to ISO format string, or None if timestamp is None."""
    return timestamp_to_iso(timestamp) if timestamp is not None else None


def plan_from_price(price: dict) -> tuple[str, BillingCycle]:
    """Return the canonical tier and billing cycle of a Stripe price, from the pricing config or its metadata."""
    if match := get_stripe_price_match(price.get("id")):
        return match.tier, match.billing_cycle

    metadata = price.get("metadata") or {}
    if not (tier := metadata.get("tier")):
        msg = (
            f"Unable to determine tier from price. "
            f"Price metadata: {price.get('metadata')}, "
            f"lookup_key: {price.get('lookup_key')}"
        )
        raise PermanentEventError(msg)
    if (billing_cycle := metadata.get("billing_cycle")) not in get_args(BillingCycle):
        msg = f"Unable to determine billing cycle from price. Price metadata: {price.get('metadata')}"
        raise PermanentEventError(msg)
    return tier, cast("BillingCycle", billing_cycle)


class _SubscriptionFields(TypedDict):
    """Shared subscription persistence fields and event-specific additions."""

    stripe_subscription_id: str
    stripe_price_id: str | None
    tier: str
    billing_cycle: BillingCycle
    price_cents: int | None
    status: str
    trial_ends_at: str | None
    updated_at: str
    current_period_start: NotRequired[str]
    current_period_end: NotRequired[str]
    account_id: NotRequired[str]
    cancelled_at: NotRequired[str | None]


def subscription_fields(sb: Any, subscription: dict) -> _SubscriptionFields:
    """Project the fields shared by subscription creation and update events."""
    item = subscription["items"]["data"][0] if subscription.get("items", {}).get("data") else {}
    price_data = item["price"] if item else {}
    tier, billing_cycle = plan_from_price(price_data)

    subscription_data: _SubscriptionFields = {
        "stripe_subscription_id": subscription["id"],
        "stripe_price_id": price_data.get("id"),
        "tier": tier,
        "billing_cycle": billing_cycle,
        # Amount Stripe bills each billing cycle, in cents; null for tiered, pay-what-you-want, and sub-cent prices.
        "price_cents": price_data.get("unit_amount"),
        "status": subscription_status(sb, subscription["status"], subscription["id"]),
        "trial_ends_at": maybe_timestamp_to_iso(subscription.get("trial_end")),
        "updated_at": datetime.now(UTC).isoformat(),
    }

    # Since Stripe API version 2025-03-31.basil the billing period lives on each subscription item, not on the
    # subscription; our subscriptions have a single item.
    if start := item.get("current_period_start"):
        subscription_data["current_period_start"] = timestamp_to_iso(start)
    if end := item.get("current_period_end"):
        subscription_data["current_period_end"] = timestamp_to_iso(end)
    return subscription_data


def has_paid_subscription_payment(sb: Any, stripe_subscription_id: str) -> bool:
    """Return whether a successful payment charged a positive amount on this Stripe subscription."""
    return bool(
        sb.table("payments")
        .select("id")
        .eq("subscription_id", stripe_subscription_id)
        .eq("status", "succeeded")
        .gt("amount", 0)
        .limit(1)
        .execute()
        .data
    )


def subscription_status(sb: Any, status: str, stripe_subscription_id: str) -> str:
    """Only grant nontrial service or renewal grace once this Stripe subscription has paid."""
    if status in SERVICE_STATUSES and not has_paid_subscription_payment(sb, stripe_subscription_id):
        return "incomplete" if status == "active" else "unpaid"
    return db_subscription_status(status)


def account_id_for_stripe_subscription(sb: Any, stripe_subscription_id: str) -> str | None:
    """Return the account bound to a Stripe subscription, or None when no row uses it (for example a superseded one)."""
    rows = (
        sb.table("subscriptions")
        .select("account_id")
        .eq("stripe_subscription_id", stripe_subscription_id)
        .limit(1)
        .execute()
        .data
    )
    return rows[0]["account_id"] if rows else None


def invoice_subscription_id(invoice: dict) -> str | None:
    """Return the Stripe subscription an invoice bills, or None for a one-off invoice.

    Since Stripe API version 2025-03-31.basil the subscription lives under ``parent.subscription_details``;
    the top-level ``invoice.subscription`` field no longer exists.
    """
    details = (invoice.get("parent") or {}).get("subscription_details") or {}
    return details.get("subscription")


def payment_row(sb: Any, invoice: dict) -> dict[str, Any] | None:
    """Build the ``payments`` row for a paid invoice, or None for a one-off invoice or one no account owns.

    Shared by webhook delivery, Stripe refresh, and payment backfill.
    """
    # Skip if no subscription (one-time payments)
    subscription_id = invoice_subscription_id(invoice)
    if not subscription_id:
        return None

    # Get account from customer, falling back to the account bound to the subscription
    customer_id = invoice["customer"]
    accounts = sb.table("accounts").select("id").eq("stripe_customer_id", customer_id).limit(1).execute().data
    account_id = accounts[0]["id"] if accounts else account_id_for_stripe_subscription(sb, subscription_id)
    if account_id is None:
        logger.warning("No account found for customer %s in payment %s", customer_id, invoice["id"])
        return None

    paid_at = (invoice.get("status_transitions") or {}).get("paid_at") or invoice["created"]
    return {
        "invoice_id": invoice["id"],
        "subscription_id": subscription_id,
        "customer_id": customer_id,
        "account_id": account_id,  # Tenant isolation
        "amount": invoice["amount_paid"] / 100,
        "currency": invoice["currency"],
        "status": "succeeded",
        "created_at": timestamp_to_iso(paid_at),
    }


def upsert_payment(sb: Any, row: dict[str, Any]) -> None:
    """Write a payment row; upserting on ``invoice_id`` keeps one row per invoice however often it is written."""
    sb.table("payments").upsert(row, on_conflict="invoice_id").execute()
