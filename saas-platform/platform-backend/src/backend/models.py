"""Data models for the platform backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, EmailStr

from backend.pricing import BillingCycle, Discounts, Product


class InstanceOut(BaseModel):
    """Instance information output model."""

    id: str
    instance_id: int | str
    subscription_id: str
    subdomain: str | None = None
    status: Literal["provisioning", "running", "stopped", "failed", "error", "deprovisioned", "restarting"]
    frontend_url: str | None = None
    backend_url: str | None = None
    matrix_server_url: str | None = None
    tier: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    kubernetes_synced_at: str | None = None
    status_hint: str | None = None
    lifecycle_stopped_at: str | None = None
    teardown_after: str | None = None


class InstancesResponse(BaseModel):
    """Response model for listing multiple instances."""

    instances: list[InstanceOut]


class InviteMember(BaseModel):
    """The platform email address to invite to a workspace."""

    email: EmailStr


class InstanceMemberOut(BaseModel):
    """An identity on the workspace's Matrix homeserver, visible to its owner."""

    id: str
    account_id: str | None = None
    role: Literal["owner", "member"]
    status: Literal["invited", "active", "revoked"]
    invited_email: str
    matrix_localpart: str
    matrix_user_id: str
    chat_login_url: str
    invited_at: str
    joined_at: str | None = None
    revoked_at: str | None = None


class MembersOut(BaseModel):
    """The owner roster and workspace seat limit."""

    instance_id: int
    max_members: int | None
    seats_used: int
    active_seats: int
    multi_user_ready: bool
    chat_login_url: str
    members: list[InstanceMemberOut]


class RemoveMemberOut(BaseModel):
    """Result of removing an invite or revoking a member."""

    success: bool
    message: str
    active_session_warning: str | None


class SharedWorkspace(BaseModel):
    """Only the Matrix entry point for a workspace shared with the caller."""

    instance_id: int
    name: str | None
    status: str
    matrix_server_url: str
    matrix_localpart: str
    matrix_user_id: str
    role: Literal["member"]
    membership_status: Literal["invited", "active"]


class MembershipsOut(BaseModel):
    """The caller's shared workspaces, excluding workspaces they own."""

    memberships: list[SharedWorkspace]


class SubscriptionOut(BaseModel):
    """Subscription information output model."""

    id: str
    account_id: str
    tier: str
    max_members: int | None = 1
    status: Literal[
        "active", "cancelled", "past_due", "trialing", "paused", "incomplete", "incomplete_expired", "unpaid"
    ]
    stripe_subscription_id: str | None = None
    stripe_customer_id: str | None = None
    # The subscription's Stripe price, None before one is recorded; `price_cents` is also None for a price without
    # a unit amount.
    billing_cycle: BillingCycle | None = None
    price_cents: int | None = None
    current_period_start: str | None = None
    current_period_end: str | None = None
    trial_ends_at: str | None = None
    cancelled_at: str | None = None
    can_run_instances: bool
    stripe_subscription_ended: bool
    trial_days_remaining: int | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ActionResult(BaseModel):
    """Result model for action operations."""

    success: bool
    message: str


class ProvisionResponse(BaseModel):
    """Response model for provisioning operations."""

    success: bool
    message: str
    customer_id: int | str
    frontend_url: str | None = None
    api_url: str | None = None
    matrix_url: str | None = None


class UrlResponse(BaseModel):
    """Response model containing a URL."""

    url: str


class AdminStatusOut(BaseModel):
    """Admin status response model."""

    is_admin: bool


class StatusResponse(BaseModel):
    """Generic status response model."""

    status: str


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str
    supabase: bool
    stripe: bool


class SyncUpdateOut(BaseModel):
    """Sync update information model."""

    instance_id: int | str
    old_status: str
    new_status: str
    reason: str


class SyncResult(BaseModel):
    """Sync operation result model."""

    total: int
    synced: int
    errors: int
    updates: list[SyncUpdateOut]


class UpdateAccountStatusResponse(BaseModel):
    """Update account status response model."""

    status: str
    account_id: str
    new_status: str


# Account Models
class AccountWithRelationsOut(BaseModel):
    """Account with subscriptions and instances."""

    id: str
    email: str
    full_name: str | None = None  # Genuinely optional
    company_name: str | None = None  # Genuinely optional
    is_admin: bool  # Required, no default
    status: str  # Required, no default
    stripe_customer_id: str | None = None  # Optional for free users
    created_at: str  # Required, should always exist
    updated_at: str  # Required, should always exist
    deleted_at: str | None = None  # Set while a GDPR deletion is pending
    consent_marketing: bool | None = None
    consent_analytics: bool | None = None
    subscriptions: list[dict[str, Any]] | None = None  # Can be None from DB
    instances: list[dict[str, Any]] | None = None  # Can be None from DB


class AccountSetupResponse(BaseModel):
    """Account setup response model."""

    message: str
    account_id: str
    subscription: SubscriptionOut | None = None


# Subscription Models
class SubscriptionCancelResponse(BaseModel):
    """Subscription cancellation response model."""

    success: bool
    message: str
    cancel_at_period_end: bool | None = None
    subscription_id: str | None = None
    cancelled_at: str | None = None


# Pricing Models
class PublicPlan(BaseModel):
    """One plan as exposed by /pricing/config (prices formatted for display).

    Fields the route always emits are required so the generated frontend types are non-optional.
    """

    name: str
    price_monthly: str
    price_yearly: str
    description: str
    features: list[str]
    recommended: bool
    included_ai_budget_usd: int
    requires_customer_provider_keys: bool
    resource_profile: Literal["small", "pro"]
    max_members: int | None = 1
    stripe_price_id_monthly: str | None = None
    stripe_price_id_yearly: str | None = None


class Trial(BaseModel):
    """Trial configuration."""

    enabled: bool
    days: int
    applicable_plans: list[str]


# Keep the public OpenAPI component name `Trial` separate from the internal pricing model.
PublicTrial = Trial


class PricingConfigResponse(BaseModel):
    """Public pricing configuration response model."""

    product: Product
    plans: dict[str, PublicPlan]
    trial: PublicTrial
    discounts: Discounts


# GDPR Models
class GdprPersonalData(BaseModel):
    """Personal data section of a GDPR export."""

    email: str | None = None
    full_name: str | None = None
    company_name: str | None = None
    created_at: str | None = None
    status: str | None = None
    tier: str | None = None


class GdprThirdPartyProcessor(BaseModel):
    """Third-party processor disclosure in a GDPR export."""

    name: str
    purpose: str
    data_shared: str


class GdprExportResponse(BaseModel):
    """GDPR data export response model."""

    export_date: str
    account_id: str
    personal_data: GdprPersonalData
    subscriptions: list[dict[str, Any]]
    instances: list[dict[str, Any]]
    memberships: list[dict[str, Any]]
    activity_history: list[dict[str, Any]]
    payments: list[dict[str, Any]]
    data_processing_purposes: list[str]
    data_retention_periods: dict[str, str]
    third_party_processors: list[GdprThirdPartyProcessor]


class GdprDeletionResponse(BaseModel):
    """GDPR deletion request response model (confirmation prompt or scheduled deletion)."""

    status: Literal["confirmation_required", "deletion_scheduled"]
    message: str
    warning: str | None = None
    grace_period_days: int | None = None
    deletion_date: str | None = None
    cancellation: str | None = None
    data_deleted: str | None = None
    data_retained: str | None = None


class GdprConsentState(BaseModel):
    """Consent flags echoed back after an update."""

    marketing: bool
    analytics: bool
    essential: bool


class GdprConsentResponse(BaseModel):
    """GDPR consent update response model."""

    status: str
    consent: GdprConsentState
    updated_at: str


class GdprCancelDeletionResponse(BaseModel):
    """GDPR deletion cancellation response model."""

    status: Literal["success", "not_pending"]
    message: str
    account_status: str | None = None


# Admin Models
class AdminListResponse(BaseModel):
    """Admin list response for generic resources."""

    data: list[dict[str, Any]]
    total: int


class AdminGetOneResponse(BaseModel):
    """Admin single item response."""

    data: dict[str, Any]


class AdminCreateResponse(BaseModel):
    """Admin create response."""

    data: dict[str, Any] | None


class AdminUpdateResponse(BaseModel):
    """Admin update response."""

    data: dict[str, Any] | None


class AdminDeleteResponse(BaseModel):
    """Admin delete response."""

    data: dict[str, Any]


class AdminAccountDetailsResponse(BaseModel):
    """Admin account details response."""

    account: dict[str, Any]
    subscription: dict[str, Any] | None
    instances: list[dict[str, Any]]


class AdminDashboardMetricsResponse(BaseModel):
    """Admin dashboard metrics response."""

    total_accounts: int
    active_subscriptions: int
    instances_by_status: dict[str, int]
    subscription_revenue: float
    recent_instances: list[dict[str, Any]]


class CleanupRunOut(BaseModel):
    """One recorded run of the nightly cleanup job."""

    started_at: str
    finished_at: str
    ok: bool
    summary: dict[str, Any]


class LifecycleInstanceOut(BaseModel):
    """An instance as seen by the subscription lifecycle."""

    instance_id: int | str
    account_id: str | None = None
    account_email: str | None = None
    subscription_status: str | None = None
    status: str
    lifecycle_stopped_at: str | None = None
    teardown_after: str | None = None
    lifecycle_error: str | None = None
    lifecycle_error_at: str | None = None
    problem: str | None = None


class AdminInstanceLifecycleResponse(BaseModel):
    """Nightly cleanup health, instances pending teardown, and stuck lifecycle states."""

    cleanup_scheduler_enabled: bool
    teardown_grace_days: int
    last_run: CleanupRunOut | None
    pending_teardown: list[LifecycleInstanceOut]
    stuck: list[LifecycleInstanceOut]


# Webhook Models
class WebhookResponse(BaseModel):
    """Webhook processing response model."""

    received: bool
    error: str | None = None
