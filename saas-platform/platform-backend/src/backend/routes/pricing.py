"""Pricing information routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.models import PricingConfigResponse
from backend.pricing import PRICING_CONFIG_MODEL, get_stripe_price_id

router = APIRouter()


@router.get("/pricing/config", response_model=PricingConfigResponse)
async def get_pricing_config() -> dict[str, Any]:
    """Get the current pricing configuration.

    This returns the pricing plans and their features.
    Stripe price IDs are only included if they are configured.
    """
    config_model = PRICING_CONFIG_MODEL

    # Build response using the Pydantic model
    config = {
        "product": {
            "name": config_model.product.name,
            "description": config_model.product.description,
            "metadata": {"platform": config_model.product.metadata.platform},
        },
        "plans": {},
        "trial": {
            "enabled": config_model.trial.enabled,
            "days": config_model.trial.days,
            "applicable_plans": config_model.trial.applicable_plans,
        },
        "discounts": {"annual_percentage": config_model.discounts.annual_percentage},
    }

    # Process each plan
    for plan_key, plan_data in config_model.plans.items():
        # Convert cents to dollar strings for frontend
        price_monthly = plan_data.price_monthly
        price_yearly = plan_data.price_yearly

        config["plans"][plan_key] = {
            "name": plan_data.name,
            "price_monthly": f"${price_monthly / 100:.0f}"
            if isinstance(price_monthly, (int, float))
            else price_monthly,
            "price_yearly": f"${price_yearly / 100:.0f}" if isinstance(price_yearly, (int, float)) else price_yearly,
            "description": plan_data.description,
            "features": plan_data.features,
            "recommended": plan_data.recommended,
            "included_ai_budget_usd": plan_data.included_ai_budget_usd,
            "requires_customer_provider_keys": plan_data.requires_customer_provider_keys,
            "resource_profile": plan_data.resource_profile,
            "max_members": plan_data.max_members,
            "stripe_price_id_monthly": get_stripe_price_id(plan_key, "monthly"),
            "stripe_price_id_yearly": get_stripe_price_id(plan_key, "yearly"),
        }

    return config
