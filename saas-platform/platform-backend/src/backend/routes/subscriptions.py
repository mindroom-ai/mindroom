"""Subscription management routes."""

from datetime import UTC, datetime
from typing import Annotated, Any

from backend.config import logger, stripe
from backend.deps import ensure_supabase, limiter, verify_user
from backend.entitlements import PAYMENT_PENDING_STATUSES, decorate_subscription_for_response, is_expired_trial
from backend.models import SubscriptionCancelResponse, SubscriptionOut
from backend.services import provisioner_service
from backend.services.instance_lifecycle import (
    DELETION_BILLING_MARKER,
    PENDING_DELETION_BILLING_DETAIL,
    verified_subscription,
)
from backend.services.subscription_projection import has_paid_subscription_payment
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

router = APIRouter()


class CancelSubscriptionRequest(BaseModel):
    """Request model for canceling subscription."""

    cancel_at_period_end: bool = True


@router.get("/my/subscription", response_model=SubscriptionOut)
@limiter.limit("30/minute")  # Reading subscription info
async def get_user_subscription(request: Request, user: Annotated[dict, Depends(verify_user)]) -> dict[str, Any]:
    """Get current user's subscription."""
    sb = ensure_supabase()

    account_id = user["account_id"]
    result = sb.table("subscriptions").select("*").eq("account_id", account_id).limit(1).execute()
    if not result.data:
        # Auto-create a real free subscription for new users
        logger.info(f"No subscription found for account {account_id}, creating free tier")
        subscription_data = {
            "account_id": account_id,
            "tier": "free",
            "status": "active",
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        create_result = sb.table("subscriptions").insert(subscription_data).execute()
        if create_result.data:
            subscription = create_result.data[0]
            return decorate_subscription_for_response(subscription)

        logger.error(f"Failed to create subscription for account {account_id}")
        raise HTTPException(status_code=500, detail="Failed to create subscription")

    subscription = result.data[0]
    # The dashboard polls this route even before an instance exists. A payment webhook can have recorded the
    # payment but failed to refresh the subscription after acknowledging delivery.
    if (
        subscription["status"] in PAYMENT_PENDING_STATUSES
        and (stripe_id := subscription.get("stripe_subscription_id"))
        and has_paid_subscription_payment(sb, stripe_id)
    ):
        try:
            refreshed = await verified_subscription(sb, subscription["id"])
        except stripe.StripeError:
            logger.warning("Could not refresh subscription %s from Stripe; retrying on next read", subscription["id"])
        else:
            if refreshed is None:
                raise HTTPException(status_code=404, detail="No subscription found")
            subscription = refreshed

    if is_expired_trial(subscription):
        now_iso = datetime.now(UTC).isoformat()
        sb.table("subscriptions").update({"status": "paused", "updated_at": now_iso}).eq(
            "id", subscription["id"]
        ).execute()
        subscription["status"] = "paused"
        subscription["updated_at"] = now_iso

    return decorate_subscription_for_response(subscription)


@router.post("/my/subscription/cancel", response_model=SubscriptionCancelResponse)
@limiter.limit("5/minute")  # Sensitive operation
async def cancel_subscription(
    req: Request, request: CancelSubscriptionRequest, user: Annotated[dict, Depends(verify_user)]
) -> dict[str, Any]:
    """Cancel subscription."""
    sb = ensure_supabase()
    account_id = user["account_id"]
    provisioner_service.refuse_pending_deletion(sb, account_id, PENDING_DELETION_BILLING_DETAIL)

    # Get current subscription
    sub_result = sb.table("subscriptions").select("*").eq("account_id", account_id).limit(1).execute()

    if not sub_result.data:
        raise HTTPException(status_code=404, detail="No subscription found")

    subscription = sub_result.data[0]
    if subscription.get("status") == "cancelled":
        raise HTTPException(status_code=400, detail="Subscription is already cancelled")

    if not subscription.get("stripe_subscription_id"):
        raise HTTPException(status_code=400, detail="No active subscription found")

    stripe_sub_id = subscription["stripe_subscription_id"]
    if not stripe.api_key:
        raise HTTPException(status_code=500, detail="Stripe not configured")

    try:
        if request.cancel_at_period_end:
            # Cancel at end of billing period
            # The customer's own cancellation is theirs to keep, so a later deletion must not resume it.
            cancelled_sub = stripe.Subscription.modify(
                stripe_sub_id, cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: ""}
            )
        else:
            # Cancel immediately
            cancelled_sub = stripe.Subscription.delete(stripe_sub_id)

        # Update local database will happen via webhook
        return {  # noqa: TRY300
            "success": True,
            "message": "Subscription cancelled successfully",
            "cancel_at_period_end": request.cancel_at_period_end,
            "subscription_id": cancelled_sub.id,
        }

    except Exception:
        logger.exception("Error cancelling subscription")
        raise HTTPException(status_code=500, detail="Failed to cancel subscription")
