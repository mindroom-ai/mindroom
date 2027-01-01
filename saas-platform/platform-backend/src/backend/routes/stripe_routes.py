"""Stripe payment and subscription routes."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

from backend.config import PLATFORM_DOMAIN, logger, stripe
from backend.deps import ensure_supabase, limiter, verify_user
from backend.entitlements import ENDED_STRIPE_STATUSES, PAID_TIERS
from backend.models import UrlResponse
from backend.pricing import get_plan_details, get_stripe_price_id, get_trial_days, is_trial_enabled_for_plan
from backend.services import provisioner_service
from backend.services.instance_lifecycle import (
    HOSTED_CHECKOUT_GENERATION_KEY,
    PENDING_DELETION_BILLING_DETAIL,
    expire_hosted_checkout_session,
)
from backend.services.subscription_projection import PermanentEventError, plan_from_price
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

if TYPE_CHECKING:
    from stripe.params.checkout import SessionCreateParams
    from supabase import Client

router = APIRouter()
_HOSTED_PRICE = "mindroom_hosted_checkout_price"
_CHECKOUT_CHANGED = "Checkout changed while you were opening it; please try again"
_NEW_HOSTED_PURCHASES_PAUSED = True
_PURCHASE_PAUSED_DETAIL = {
    "code": "hosted_purchases_paused",
    "message": "New hosted subscriptions are temporarily paused. You can self-host MindRoom or try again later.",
}


@dataclass(frozen=True)
class _CustomerSubscriptions:
    """What checkout needs from a Stripe customer's subscription history."""

    unended_subscription: Any | None
    had_trial: bool
    ended_ids: frozenset[str]


def _subscription_history(
    customer_id: str, predecessor: stripe.checkout.Session | None = None
) -> _CustomerSubscriptions:
    unended_subscription = None
    had_trial = False
    ended_ids = set()
    completion_seen = predecessor is None or predecessor.status != "complete"
    for sub in stripe.Subscription.list(customer=customer_id, status="all", limit=100).auto_paging_iter():
        had_trial = had_trial or sub.trial_start is not None
        if not completion_seen and predecessor is not None and sub.id == predecessor.subscription:
            completion_seen = True
        # A past_due, unpaid, paused, or incomplete subscription can still be paid or resumed, so checkout
        # would start a second one; only canceled and incomplete_expired subscriptions are over.
        if sub.status in ENDED_STRIPE_STATUSES:
            ended_ids.add(sub.id)
        elif unended_subscription is None:
            unended_subscription = sub
    # A completed session is not proof that its subscription already appears in the history.
    if not completion_seen and unended_subscription is None:
        raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED)
    return _CustomerSubscriptions(unended_subscription, had_trial, frozenset(ended_ids))


def _can_recover_workspace(sb: "Client", account_id: str, ended_ids: frozenset[str]) -> bool:
    """Only owners of a workspace still held for an ended Stripe plan can resubscribe during the pause."""
    if not ended_ids:
        return False
    # The lifecycle records the hold before scale-down can fail and leaves it in place after teardown.
    instances = (
        sb.table("instances")
        .select("subscription:subscriptions(account_id,tier,stripe_subscription_id)")
        .eq("account_id", account_id)
        .neq("status", "deprovisioned")
        .not_.is_("lifecycle_stopped_at", "null")
        .execute()
        .data
    )
    return any(
        (sub := row["subscription"])
        and sub["account_id"] == account_id
        and sub["tier"] in PAID_TIERS
        and sub["stripe_subscription_id"] in ended_ids
        for row in instances
    )


def _hosted_checkout_predecessor(customer_id: str, price_id: str) -> tuple[int, stripe.checkout.Session | None]:
    sessions = stripe.checkout.Session.list(customer=customer_id, limit=100).auto_paging_iter()
    # Do not order by created time or Stripe ID: replacements can be issued in the same second.
    generation, predecessor = max(
        (
            (int(s.metadata[HOSTED_CHECKOUT_GENERATION_KEY]), s)
            for s in sessions
            if s.metadata and HOSTED_CHECKOUT_GENERATION_KEY in s.metadata
        ),
        key=lambda entry: entry[0],
        default=(0, None),
    )
    if predecessor is not None and predecessor.status == "open":
        if (predecessor.metadata or {}).get(_HOSTED_PRICE) != price_id:
            try:
                return generation, stripe.checkout.Session.expire(predecessor.id)
            except stripe.InvalidRequestError:
                # Expiration may have lost to completion or expiration by another request.
                pass
        predecessor = stripe.checkout.Session.retrieve(predecessor.id)
    return generation, predecessor


# Identifies the portal configuration created for one plan's prices.
_PLAN_PORTAL_METADATA_KEY = "mindroom_upgrade_prices"


def _plan_portal_configuration(tier: str) -> str:
    """Return the portal configuration that offers only `tier`'s prices, creating it on first use.

    Every plan's prices share one Stripe product, and a portal configuration may list only one price per billing
    interval for each product, so the default configuration cannot offer plan changes and each plan gets its own.
    """
    prices = [price for cycle in ("monthly", "yearly") if (price := get_stripe_price_id(tier, cycle))]
    key = ",".join(prices)
    params = {
        "business_profile": {"headline": "Change your MindRoom plan"},
        "default_return_url": f"https://app.{PLATFORM_DOMAIN}/dashboard/billing",
        "features": {
            "subscription_update": {
                "enabled": True,
                "default_allowed_updates": ["price"],
                "products": [{"product": stripe.Price.retrieve(prices[0]).product, "prices": prices}],
                # The new plan starts a full billing period now, charged at once less the unused time of the old one,
                # because its whole monthly AI budget is available at once; a trial ends.
                "billing_cycle_anchor": "now",
                "proration_behavior": "always_invoice",
                "trial_update_behavior": "end_trial",
            },
            "payment_method_update": {"enabled": True},
            "invoice_history": {"enabled": True},
        },
    }
    for configuration in stripe.billing_portal.Configuration.list(active=True, limit=100).auto_paging_iter():
        if configuration.metadata.get(_PLAN_PORTAL_METADATA_KEY) == key:
            # Rewritten on each use, so a configuration an earlier release created gets these parameters.
            return stripe.billing_portal.Configuration.modify(configuration.id, **params).id
    return stripe.billing_portal.Configuration.create(**params, metadata={_PLAN_PORTAL_METADATA_KEY: key}).id


def _plan_change_portal_options(subscription: Any, tier: str, price_id: str) -> dict[str, Any]:
    """Return portal session options that open the confirmation of an upgrade to `price_id`.

    A subscription that is not active or trialing, or is set to cancel, gets none and opens on the portal home, where
    it can be paid or renewed first; so does one the portal cannot update (a schedule, invoices paid by hand, several
    items). So does a move to a plan that does not cost more: a downgrade would credit the unused time of a plan whose
    AI budget may already be spent.
    """
    if (
        subscription["status"] not in {"active", "trialing"}
        or subscription.get("cancel_at")
        or subscription.get("cancel_at_period_end")
        or subscription.get("schedule")
        or subscription.get("collection_method") == "send_invoice"
        or len(subscription["items"]["data"]) != 1
    ):
        return {}
    item = subscription["items"]["data"][0]
    try:
        # A price no longer in the pricing config still names its plan in its metadata.
        current_tier, _ = plan_from_price(item["price"])
    except PermanentEventError:
        return {}
    current_plan = get_plan_details(current_tier)
    plan = get_plan_details(tier)
    if not (
        current_plan
        and plan
        and isinstance(current_plan.price_monthly, int)
        and isinstance(plan.price_monthly, int)
        and plan.price_monthly > current_plan.price_monthly
    ):
        return {}
    return {
        "configuration": _plan_portal_configuration(tier),
        "flow_data": {
            "type": "subscription_update_confirm",
            "subscription_update_confirm": {
                "subscription": subscription["id"],
                "items": [{"id": item["id"], "price": price_id, "quantity": 1}],
            },
            "after_completion": {
                "type": "redirect",
                "redirect": {"return_url": f"https://app.{PLATFORM_DOMAIN}/dashboard/billing"},
            },
        },
    }


class CheckoutRequest(BaseModel):
    """Request model for creating Stripe checkout sessions."""

    tier: str
    billing_cycle: str = "monthly"  # monthly or yearly


@router.post("/stripe/checkout", response_model=UrlResponse)
@limiter.limit("5/minute")
def create_checkout_session(
    request: Request,  # noqa: ARG001
    payload: CheckoutRequest,
    user: Annotated[dict, Depends(verify_user)],
) -> dict[str, Any]:
    """Create Stripe checkout session for subscription."""
    if not stripe.api_key:
        raise HTTPException(status_code=500, detail="Stripe not configured")

    # Get price ID from config
    price_id = get_stripe_price_id(payload.tier, payload.billing_cycle)
    if not price_id:
        raise HTTPException(status_code=400, detail=f"No price found for {payload.tier} ({payload.billing_cycle})")

    try:
        return {"url": _checkout_url(user, payload, price_id)}
    except stripe.StripeError as e:
        if e.http_status == 409 or isinstance(e, stripe.IdempotencyError):
            raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED) from e
        logger.exception("Error opening checkout")
        raise HTTPException(status_code=500, detail="Failed to create checkout session") from e


def _checkout_customer_id(sb: "Client", account_id: str, expected_customer_id: str | None = None) -> str | None:
    rows = sb.table("accounts").select("stripe_customer_id,deleted_at").eq("id", account_id).limit(1).execute().data
    if not rows or rows[0].get("deleted_at") is not None:
        raise HTTPException(status_code=409, detail=PENDING_DELETION_BILLING_DETAIL)
    customer_id = rows[0].get("stripe_customer_id")
    if expected_customer_id is not None and customer_id != expected_customer_id:
        raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED)
    return customer_id


def _open_checkout_url(sb: "Client", account_id: str, customer_id: str, session: stripe.checkout.Session) -> str:
    if session.status != "open" or not session.url:
        raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED)
    try:
        _checkout_customer_id(sb, account_id, expected_customer_id=customer_id)
    except HTTPException:
        # The deletion may have drained Stripe before this request published its session.
        expire_hosted_checkout_session(session.id)
        raise
    return session.url


def _checkout_url(user: dict, payload: CheckoutRequest, price_id: str) -> str:
    sb = ensure_supabase()
    account_id = user["account_id"]
    customer_id = _checkout_customer_id(sb, account_id)
    if not customer_id:
        if _NEW_HOSTED_PURCHASES_PAUSED:
            raise HTTPException(status_code=403, detail=_PURCHASE_PAUSED_DETAIL)
        customer = stripe.Customer.create(
            email=user["email"],
            metadata={"supabase_user_id": account_id},
            idempotency_key=f"mindroom-customer:{account_id}",
        )
        sb.table("accounts").update({"stripe_customer_id": customer.id}).eq("id", account_id).is_(
            "stripe_customer_id", "null"
        ).is_("deleted_at", "null").execute()
        customer_id = _checkout_customer_id(sb, account_id)
        if not customer_id:
            raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED)

    history = _subscription_history(customer_id)
    generation, predecessor = 0, None
    if history.unended_subscription is None:
        if _NEW_HOSTED_PURCHASES_PAUSED and not _can_recover_workspace(sb, account_id, history.ended_ids):
            raise HTTPException(status_code=403, detail=_PURCHASE_PAUSED_DETAIL)
        generation, predecessor = _hosted_checkout_predecessor(customer_id, price_id)
        if predecessor is not None:
            # The customer could have paid or entered payment processing since the first history check.
            history = _subscription_history(customer_id, predecessor)
    if history.unended_subscription is not None:
        # A second checkout would start a second subscription, so the portal changes the existing one instead.
        logger.info(
            "Customer %s already has an unended subscription %s, redirecting to portal",
            customer_id,
            history.unended_subscription.id,
        )
        options = _plan_change_portal_options(history.unended_subscription, payload.tier, price_id)
        portal_session = stripe.billing_portal.Session.create(
            customer=customer_id, return_url=f"https://app.{PLATFORM_DOMAIN}/dashboard/billing", **options
        )
        return portal_session.url

    if predecessor is not None and predecessor.status not in {"expired", "complete"}:
        if (predecessor.metadata or {}).get(_HOSTED_PRICE) == price_id:
            return _open_checkout_url(sb, account_id, customer_id, predecessor)
        raise HTTPException(status_code=409, detail=_CHECKOUT_CHANGED)

    generation += 1
    checkout_params: SessionCreateParams = {
        # All workers observing this generation share the key, even for different prices.
        "idempotency_key": f"mindroom-hosted-checkout:{customer_id}:{generation}",
        "customer": customer_id,
        "metadata": {HOSTED_CHECKOUT_GENERATION_KEY: str(generation), _HOSTED_PRICE: price_id},
        "line_items": [{"price": price_id, "quantity": 1}],
        "mode": "subscription",
        "success_url": f"https://app.{PLATFORM_DOMAIN}/dashboard?success=true&session_id={{CHECKOUT_SESSION_ID}}",
        "cancel_url": f"https://app.{PLATFORM_DOMAIN}/dashboard/billing/upgrade?cancelled=true",
        "billing_address_collection": "required",
        "subscription_data": {
            "metadata": {
                "tier": payload.tier,
                "billing_cycle": payload.billing_cycle,
                "supabase_user_id": account_id,
            }
        },
    }

    # Add trial period if enabled for this plan; each customer gets one trial, since cancelling keeps it in Stripe
    if is_trial_enabled_for_plan(payload.tier) and not history.had_trial:
        checkout_params["subscription_data"]["trial_period_days"] = get_trial_days()

    created = stripe.checkout.Session.create(**checkout_params)
    # An idempotent replay returns the original POST body even if the session has since closed.
    return _open_checkout_url(sb, account_id, customer_id, stripe.checkout.Session.retrieve(created.id))


@router.post("/stripe/portal", response_model=UrlResponse)
@limiter.limit("10/minute")
async def create_portal_session(request: Request, user: Annotated[dict, Depends(verify_user)]) -> dict[str, Any]:  # noqa: ARG001
    """Create Stripe customer portal session for subscription management."""
    if not stripe.api_key:
        raise HTTPException(status_code=500, detail="Stripe not configured")
    sb = ensure_supabase()
    provisioner_service.refuse_pending_deletion(sb, user["account_id"], PENDING_DELETION_BILLING_DETAIL)

    # Stripe customer ID is stored on the accounts table
    result = sb.table("accounts").select("stripe_customer_id").eq("id", user["account_id"]).single().execute()
    if not result.data or not result.data.get("stripe_customer_id"):
        raise HTTPException(status_code=404, detail="No Stripe customer found")

    try:
        session = stripe.billing_portal.Session.create(
            customer=result.data["stripe_customer_id"],
            return_url=f"https://app.{PLATFORM_DOMAIN}/dashboard/billing?return=true",
        )
    except Exception as e:
        logger.exception("Error creating portal session")
        raise HTTPException(status_code=500, detail="Failed to create portal session") from e

    return {"url": session.url}
