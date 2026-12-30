"""Keep hosted instances in line with their subscription.

This module is the single owner of the subscription-driven instance lifecycle.
Stripe webhooks and the nightly cleanup job both call it, so they behave identically:

- Not entitled (including every subscription of an account pending deletion): stop the instance,
  disable its platform-paid OpenRouter key, and schedule teardown.
- Entitled again: start the instance (or reprovision it when it was torn down or its key does not match
  the tier), re-enable the key, and clear the schedule.
- Entitled on a different tier: redeploy a running instance with the tier's key and resources, and lower
  the key limit of an instance that is not running.
- Teardown due and still not entitled: uninstall everything and mark the instance deprovisioned.

Account deletion also runs through this module: a deletion request cancels Stripe billing and holds the
instances, and the GDPR hard delete uninstalls every instance before the account's rows are deleted.

`lifecycle_stopped_at` marks the instances this module holds.
Customer or admin stops never set it, so a manually stopped instance of an entitled subscription is left alone.
Every step is idempotent: the desired state is re-applied on each run, and a failure is stored in
`lifecycle_error` for the next run to retry.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from anyio import to_thread

from backend.config import INSTANCE_TEARDOWN_GRACE_DAYS, logger, stripe
from backend.deps import ensure_supabase
from backend.entitlements import (
    ENDED_STRIPE_STATUSES,
    PAYMENT_PENDING_STATUSES,
    SERVICE_STATUSES,
    is_expired_trial,
    is_subscription_service_active,
    parse_timestamp,
)
from backend.k8s import INSTANCES_NAMESPACE, check_deployment_exists, run_kubectl, tenant_stop_deployment_refs
from backend.openrouter import OpenRouterKeyNotFoundError
from backend.services.instances_data import get_instance, list_instances, update_instance
from backend.services.legacy_instance_lifecycle import (
    adopt_legacy_soft_deleted_instance,
    legacy_soft_deleted_deployment_exists,
)
from backend.services.provisioner_service import (
    CLEARED_OPENROUTER_KEY_METADATA,
    InstanceClaimLostError,
    account_pending_deletion,
    account_row_pending_deletion,
    openrouter_key_exceeds_plan,
    openrouter_key_matches_plan,
    openrouter_key_policy,
    provision_instance,
    set_instance_openrouter_key_disabled,
    set_instance_openrouter_key_limit,
    start_instance,
    uninstall_instance,
)
from backend.services.subscription_projection import (
    PermanentEventError,
    has_paid_subscription_payment,
    maybe_timestamp_to_iso,
    payment_row,
    subscription_fields,
    subscription_status,
    upsert_payment,
)
from backend.utils.paging import select_all_pages

if TYPE_CHECKING:
    from collections.abc import Iterable

    from postgrest import SyncFilterRequestBuilder, SyncSelectRequestBuilder
    from supabase import Client

    from backend.services.provisioner_service import OpenRouterKeyPolicy

LIFECYCLE_INSTANCE_COLUMNS = (
    "instance_id,subscription_id,account_id,status,tier,openrouter_key_hash,openrouter_key_limit_usd,"
    "openrouter_key_limit_reset,lifecycle_stopped_at,teardown_after,lifecycle_error,lifecycle_error_at"
)
_CLEARED_LIFECYCLE_ERROR = {"lifecycle_error": None, "lifecycle_error_at": None}
_STRIPE_REFRESH_ATTEMPTS = 3
# Stripe subscriptions in these states have no paid period to finish, so a recorded account deletion cancels them;
# otherwise a customer could still pay an open first invoice or resume a paused trial during the grace period.
_UNBILLED_STRIPE_STATUSES = frozenset({"incomplete", "paused"})
# Metadata on the Stripe subscriptions an account deletion set to end, so cancelling it resumes only those. Its value
# is the later end date the customer had chosen, as a Unix timestamp, or this word when there was none.
DELETION_BILLING_MARKER = "mindroom_ends_for_account_deletion"
_NO_EARLIER_END = "none"
# Teardown cancels every subscription without a refund, so billing changes wait until a deletion is cancelled.
PENDING_DELETION_BILLING_DETAIL = "Cancel the account deletion before changing billing"
HOSTED_CHECKOUT_GENERATION_KEY = "mindroom_hosted_checkout_generation"
# Serializes webhook-triggered and nightly runs for the same subscription within this process.
_subscription_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


@dataclass(frozen=True)
class ScheduledBillingEnd:
    """A Stripe subscription an account deletion set to end with its paid period, and the end it had before."""

    subscription_id: str
    marker: str  # The DELETION_BILLING_MARKER value, which says how to undo the change


@dataclass
class LifecycleSummary:
    """Counts and errors from one or more reconcile runs."""

    subscriptions_checked: int = 0
    instances_stopped: int = 0
    instances_resumed: int = 0
    instances_torn_down: int = 0
    subscriptions_paused: int = 0
    errors: list[str] = field(default_factory=list)


def _match_subscription_snapshot(
    query: SyncFilterRequestBuilder | SyncSelectRequestBuilder, subscription: dict[str, Any]
) -> SyncFilterRequestBuilder | SyncSelectRequestBuilder:
    query = query.eq("id", subscription["id"])
    for column in ("stripe_subscription_id", "status", "updated_at"):
        value = subscription.get(column)
        query = query.is_(column, "null") if value is None else query.eq(column, value)
    return query


def pause_expired_trial(
    sb: Client, subscription: dict[str, Any], *, now: datetime | None = None
) -> tuple[dict[str, Any] | None, bool]:
    """Return the current row and whether this call paused it, without retrying expiry on a conflict."""
    now = now or datetime.now(UTC)
    if not is_expired_trial(subscription, now=now):
        return subscription, False
    query = sb.table("subscriptions").update({"status": "paused", "updated_at": now.isoformat()})
    if rows := _match_subscription_snapshot(query, subscription).execute().data:
        return rows[0], True
    current = sb.table("subscriptions").select("*").eq("id", subscription["id"]).limit(1).execute().data
    return (current[0] if current else None), False


async def reconcile_subscription_instances(
    subscription_id: str,
    *,
    now: datetime | None = None,
    summary: LifecycleSummary | None = None,
    refresh_from_stripe: bool = False,
) -> LifecycleSummary:
    """Bring every instance of one subscription to the state its entitlement requires.

    The per-subscription lock serializes reconciliation in this process, not webhook writes.
    Trial expiry only updates the subscription if its snapshot still matches after instance work.
    Stripe status is refreshed before instance changes and whenever `refresh_from_stripe` is set (the nightly run)
    to recover from lost or out-of-order webhooks.
    A subscription of an account pending deletion is never entitled, so its instances stop without asking Stripe.
    """
    summary = summary or LifecycleSummary()
    now = now or datetime.now(UTC)
    sb = ensure_supabase()
    async with _subscription_locks[str(subscription_id)]:
        rows = sb.table("subscriptions").select("*").eq("id", subscription_id).limit(1).execute().data
        if not rows:
            return summary
        subscription = rows[0]
        instances = (
            sb.table("instances")
            .select(LIFECYCLE_INSTANCE_COLUMNS)
            .eq("subscription_id", subscription_id)
            .execute()
            .data
            or []
        )
        account_may_run = not account_pending_deletion(sb, subscription["account_id"])
        entitled = account_may_run and is_subscription_service_active(subscription, now=now)
        policy = openrouter_key_policy(sb, subscription["tier"], subscription, now=now) if entitled else None
        # Looking for legacy soft-deleted deployments costs a Kubernetes call per torn-down instance, so only the
        # nightly run and accounts pending deletion, which a legacy soft delete left running, look for them.
        find_legacy = refresh_from_stripe or not account_may_run
        # A first payment can unlock the subscription before there is any instance to reconcile.
        if account_may_run and (
            refresh_from_stripe
            or subscription["status"] in PAYMENT_PENDING_STATUSES
            or any(_needs_change(instance, subscription["tier"], policy) for instance in instances)
        ):
            refreshed = await _refresh_status_from_stripe(sb, subscription_id)
            if refreshed is None:
                return summary
            subscription = refreshed
            policy = (
                openrouter_key_policy(sb, subscription["tier"], subscription, now=now)
                if is_subscription_service_active(subscription, now=now)
                else None
            )
        for instance in instances:
            try:
                if find_legacy and await legacy_soft_deleted_deployment_exists(instance):
                    instance = adopt_legacy_soft_deleted_instance(sb, instance)  # noqa: PLW2901
                if policy is None:
                    await _hold(sb, instance, subscription, now, summary)
                elif instance.get("lifecycle_stopped_at"):
                    await _resume(sb, instance, subscription, policy, now, summary)
                else:
                    await _align_plan(sb, instance, subscription, policy, now)
            except InstanceClaimLostError:
                # The run that claimed the instance first owns its deploy, so this run neither enables a key, clears
                # the hold, nor records an error.
                logger.info("Instance %s is already being reprovisioned; skipping it", instance.get("instance_id"))
            except Exception as exc:  # noqa: BLE001
                _record_error(sb, instance, exc, now, summary)

        _, paused = pause_expired_trial(sb, subscription, now=now)
        if paused:
            summary.subscriptions_paused += 1
    summary.subscriptions_checked += 1
    return summary


async def reconcile_account_instances(account_id: str) -> list[str]:
    """Reconcile the instances of one account's subscriptions and return the errors of the steps that failed.

    Used after Stripe webhooks, deletion changes, and customer starts; it never raises, so webhooks can run it as a
    background task after their response. Instance errors are also stored on the instance and retried nightly.
    """
    summary = LifecycleSummary()
    try:
        sb = ensure_supabase()
        subscriptions = sb.table("subscriptions").select("id").eq("account_id", account_id).execute().data or []
        for subscription in subscriptions:
            await reconcile_subscription_instances(subscription["id"], summary=summary)
    except Exception as exc:
        logger.exception("Instance lifecycle reconcile failed for account %s; the nightly job retries", account_id)
        summary.errors.append(f"account {account_id}: {exc}")
    return summary.errors


async def end_account_billing_at_period_end(
    account_id: str, *, extra_subscription_ids: Iterable[str] = ()
) -> list[ScheduledBillingEnd]:
    """Let each renewing Stripe subscription of the account's customer end with its paid period, for a deletion.

    A subscription the customer already set to end within that period keeps its schedule, and one set to end later
    is moved to the period end. The changed ones are marked so `resume_account_billing` undoes only those, and are
    returned; repeating it changes nothing. A Stripe error propagates after this call's changes are undone, so the
    request can simply be retried. Nothing is cancelled here: `cancel_unpaid_subscriptions` runs once the deletion is
    recorded. A no-op without a Stripe customer or without Stripe.
    """
    if customer_id := _stripe_customer_id(ensure_supabase(), account_id):
        return await to_thread.run_sync(_end_customer_billing_at_period_end, customer_id, extra_subscription_ids)
    return []


async def cancel_unpaid_subscriptions(account_id: str, *, extra_subscription_ids: Iterable[str] = ()) -> None:
    """Cancel the account's subscriptions without a paid period (`incomplete`, `paused`), once its deletion is recorded.

    A Stripe error propagates; the nightly cleanup repeats this for every account inside its grace period.
    """
    await _cancel_stripe_subscriptions(ensure_supabase(), account_id, extra_subscription_ids, _UNBILLED_STRIPE_STATUSES)


async def resume_account_billing(account_id: str) -> None:
    """Undo `end_account_billing_at_period_end` after an account deletion is cancelled; a Stripe error propagates."""
    if customer_id := _stripe_customer_id(ensure_supabase(), account_id):
        await to_thread.run_sync(_resume_customer_billing, customer_id)


def restart_teardown_grace(account_id: str) -> None:
    """Give the held instances of an account whose deletion was cancelled their full teardown grace period again.

    While the account was pending deletion, `_teardown` moved a held instance's date only once it was due, so the date
    may already have passed.
    """
    sb = ensure_supabase()
    if instance_ids := [instance["instance_id"] for instance in _account_instances(sb, account_id)]:
        now = datetime.now(UTC)
        teardown_after = now + timedelta(days=INSTANCE_TEARDOWN_GRACE_DAYS)
        sb.table("instances").update({"teardown_after": teardown_after.isoformat(), "updated_at": now.isoformat()}).in_(
            "instance_id", instance_ids
        ).not_.is_("lifecycle_stopped_at", "null").execute()


async def resume_subscriptions(scheduled: list[ScheduledBillingEnd]) -> None:
    """Undo the end that `end_account_billing_at_period_end` set on exactly these subscriptions."""
    for scheduled_end in scheduled:
        await to_thread.run_sync(_resume_subscription, scheduled_end)


async def tear_down_account(account_id: str) -> None:
    """Cancel billing at once and uninstall every hosted instance of an account being deleted.

    Used by the GDPR cleanup once the grace period ended and by the admin complete deletion.
    Instance rows are the only record tying Helm releases, volumes, Secrets, and OpenRouter keys to their owner,
    so delete the account's rows only after this returns. A failure propagates for the next run to retry, and every
    step tolerates resources that are already gone, including instances a legacy soft delete marked deprovisioned
    without uninstalling them.
    """
    sb = ensure_supabase()
    completed = await expire_hosted_checkout_sessions(account_id)
    await _cancel_stripe_subscriptions(sb, account_id, extra_subscription_ids=completed)
    for instance in _account_instances(sb, account_id):
        async with _subscription_locks[str(instance["subscription_id"])]:
            await uninstall_instance(instance["instance_id"])


async def delete_auth_user(account_id: str) -> None:
    """Delete the account's Supabase auth user through the admin API, the last step of an account deletion.

    The `accounts` row references its auth user with ON DELETE CASCADE, so that row, and anything still pointing at
    it, goes too. Run it only after teardown and the other application rows: a failure propagates and keeps the
    account row, which is what the next attempt retries from.
    """
    sb = ensure_supabase()
    await to_thread.run_sync(sb.auth.admin.delete_user, account_id)


async def verified_subscription(sb: Client, subscription_id: str) -> dict[str, Any] | None:
    """Return a subscription row whose stored status was just confirmed with Stripe, or None when it is gone.

    Used by provisioning to avoid granting resources on stale status, and by the dashboard to catch up after payment.
    """
    async with _subscription_locks[str(subscription_id)]:
        return await _refresh_status_from_stripe(sb, subscription_id)


async def reconcile_all_subscriptions(*, now: datetime | None = None) -> LifecycleSummary:
    """Reconcile subscriptions with instances and retry pending Stripe payments before first provision."""
    summary = LifecycleSummary()
    sb = ensure_supabase()
    subscription_ids = dict.fromkeys(row["subscription_id"] for row in list_instances(sb, "subscription_id"))
    try:
        pending = select_all_pages(
            lambda: (
                sb.table("subscriptions")
                .select("id")
                .in_("status", sorted(PAYMENT_PENDING_STATUSES))
                .not_.is_("stripe_subscription_id", "null")
                .order("id")
            )
        )
    except Exception as exc:
        logger.exception("Could not scan pending Stripe subscriptions; reconciling existing instance owners")
        summary.errors.append(f"pending Stripe subscription scan: {exc}")
    else:
        subscription_ids.update(dict.fromkeys(row["id"] for row in pending))
    for subscription_id in subscription_ids:
        try:
            await reconcile_subscription_instances(subscription_id, now=now, summary=summary, refresh_from_stripe=True)
        except Exception as exc:
            logger.exception("Instance lifecycle reconcile failed for subscription %s", subscription_id)
            summary.errors.append(f"subscription {subscription_id}: {exc}")
    return summary


def _account_instances(sb: Client, account_id: str) -> list[dict[str, Any]]:
    """Return every instance the account's rows own, by account or by subscription."""
    columns = "instance_id,subscription_id"
    rows = sb.table("instances").select(columns).eq("account_id", account_id).execute().data or []
    subscriptions = sb.table("subscriptions").select("id").eq("account_id", account_id).execute().data or []
    if subscriptions:
        subscription_ids = [subscription["id"] for subscription in subscriptions]
        rows += sb.table("instances").select(columns).in_("subscription_id", subscription_ids).execute().data or []
    return list({str(row["instance_id"]): row for row in rows}.values())


def _stripe_customer_id(sb: Client, account_id: str) -> str | None:
    """Return the account's Stripe customer, or None when it has none or Stripe is not configured."""
    rows = sb.table("accounts").select("stripe_customer_id").eq("id", account_id).limit(1).execute().data
    customer_id = rows[0].get("stripe_customer_id") if rows else None
    return customer_id if customer_id and stripe.api_key else None


def expire_hosted_checkout_session(session_id: str) -> stripe.checkout.Session:
    """Close a known hosted session, or return its terminal state if another request closed it first."""
    try:
        return stripe.checkout.Session.expire(session_id)
    except stripe.InvalidRequestError:
        session = stripe.checkout.Session.retrieve(session_id)
        if session.status not in {"complete", "expired"}:
            raise
        return session


def _expire_customer_checkout_sessions(customer_id: str) -> list[str]:
    completed = []
    sessions = stripe.checkout.Session.list(customer=customer_id, status="open", limit=100).auto_paging_iter()
    for session in sessions:
        if HOSTED_CHECKOUT_GENERATION_KEY not in (session.metadata or {}):
            continue
        closed = expire_hosted_checkout_session(session.id)
        if closed.status == "complete":
            if not (subscription := closed.subscription):
                msg = "Hosted checkout completed but its Stripe subscription is still finalizing"
                raise RuntimeError(msg)
            completed.append(subscription if isinstance(subscription, str) else subscription.id)
    return completed


async def expire_hosted_checkout_sessions(account_id: str) -> list[str]:
    """Expire the account's hosted checkout links and return subscriptions that won the expiration race."""
    customer_id = _stripe_customer_id(ensure_supabase(), account_id)
    return await to_thread.run_sync(_expire_customer_checkout_sessions, customer_id) if customer_id else []


async def _cancel_stripe_subscriptions(
    sb: Client, account_id: str, extra_subscription_ids: Iterable[str], statuses: frozenset[str] | None = None
) -> None:
    if customer_id := _stripe_customer_id(sb, account_id):
        await to_thread.run_sync(_cancel_customer_subscriptions, customer_id, extra_subscription_ids, statuses)


def _customer_subscriptions(customer_id: str, extra_subscription_ids: Iterable[str] = ()) -> list[Any]:
    """Return every Stripe subscription of a customer that has not ended."""
    subscriptions = stripe.Subscription.list(customer=customer_id, status="all", limit=100).auto_paging_iter()
    by_id = {subscription.id: subscription for subscription in subscriptions}
    for subscription_id in extra_subscription_ids:
        if subscription_id not in by_id:
            by_id[subscription_id] = stripe.Subscription.retrieve(subscription_id)
    return [subscription for subscription in by_id.values() if subscription.status not in ENDED_STRIPE_STATUSES]


def _cancel_customer_subscriptions(
    customer_id: str, extra_subscription_ids: Iterable[str] = (), statuses: frozenset[str] | None = None
) -> None:
    """Cancel the customer's subscriptions that have not ended, or only those in `statuses`."""
    for subscription in _customer_subscriptions(customer_id, extra_subscription_ids):
        if statuses is None or subscription.status in statuses:
            stripe.Subscription.cancel(subscription.id)
            logger.info("Cancelled Stripe subscription %s of customer %s", subscription.id, customer_id)


def _current_period_end(subscription: Any) -> int | None:  # noqa: ANN401
    """Return when the subscription's paid period ends; since API 2025-03-31.basil that lives on its items."""
    items = subscription["items"]["data"]
    return max(item["current_period_end"] for item in items) if items else None


def _end_customer_billing_at_period_end(
    customer_id: str, extra_subscription_ids: Iterable[str] = ()
) -> list[ScheduledBillingEnd]:
    scheduled: list[ScheduledBillingEnd] = []
    try:
        for subscription in _customer_subscriptions(customer_id, extra_subscription_ids):
            if subscription.status in _UNBILLED_STRIPE_STATUSES:
                continue
            chosen_end = subscription.cancel_at
            if chosen_end is not None:
                period_end = _current_period_end(subscription)
                if period_end is None or chosen_end <= period_end:
                    continue  # It already ends within its paid period, as the customer or an earlier deletion chose.
            marker = _NO_EARLIER_END if chosen_end is None else str(chosen_end)
            stripe.Subscription.modify(
                subscription.id, cancel_at_period_end=True, metadata={DELETION_BILLING_MARKER: marker}
            )
            scheduled.append(ScheduledBillingEnd(subscription.id, marker))
            logger.info("Stripe subscription %s ends at its period end for an account deletion", subscription.id)
    except stripe.StripeError:
        for scheduled_end in scheduled:
            try:
                _resume_subscription(scheduled_end)
            except stripe.StripeError:
                logger.exception(
                    "Could not undo the scheduled end of Stripe subscription %s", scheduled_end.subscription_id
                )
        raise
    return scheduled


def _resume_customer_billing(customer_id: str) -> None:
    for subscription in _customer_subscriptions(customer_id):
        if marker := subscription.metadata.get(DELETION_BILLING_MARKER):
            _resume_subscription(ScheduledBillingEnd(subscription.id, marker))
            logger.info("Resumed Stripe subscription %s after a cancelled account deletion", subscription.id)


def _resume_subscription(scheduled_end: ScheduledBillingEnd) -> None:
    """Put back the end a subscription had before the deletion: none, or the later date the customer chose."""
    cleared = {DELETION_BILLING_MARKER: ""}  # An empty metadata value removes the key.
    if scheduled_end.marker == _NO_EARLIER_END:
        stripe.Subscription.modify(scheduled_end.subscription_id, cancel_at_period_end=False, metadata=cleared)
    else:
        stripe.Subscription.modify(scheduled_end.subscription_id, cancel_at=int(scheduled_end.marker), metadata=cleared)


async def _refresh_status_from_stripe(sb: Client, subscription_id: str) -> dict[str, Any] | None:
    """Return the subscription row with its status refreshed from Stripe, storing any correction.

    Subscriptions without a Stripe id (platform trials, free tier) and deployments without Stripe keep the
    stored status. Any Stripe API error propagates so no instance is stopped on an unverified status.
    A webhook can change the row while Stripe is queried, so the correction is only written while the row is
    unchanged since it was read (same Stripe binding, status, and updated_at); otherwise the refresh restarts.
    """
    for _ in range(_STRIPE_REFRESH_ATTEMPTS):
        rows = sb.table("subscriptions").select("*").eq("id", subscription_id).limit(1).execute().data
        if not rows:
            return None
        subscription = rows[0]
        stripe_subscription_id = subscription.get("stripe_subscription_id")
        if not stripe_subscription_id or not stripe.api_key:
            return subscription
        remote = await to_thread.run_sync(stripe.Subscription.retrieve, stripe_subscription_id)
        if remote["status"] in SERVICE_STATUSES and not has_paid_subscription_payment(sb, stripe_subscription_id):
            # Stripe can report active before the first invoice settles, and its payment webhook can arrive late.
            invoices = await to_thread.run_sync(
                partial(stripe.Invoice.list, subscription=stripe_subscription_id, status="paid", limit=10)
            )
            for invoice in invoices.data:
                if invoice["amount_paid"] > 0 and (row := payment_row(sb, invoice)) is not None:
                    upsert_payment(sb, row)
        try:
            fields: dict[str, Any] = dict(subscription_fields(sb, remote))
            fields.pop("updated_at")
        except PermanentEventError:
            logger.warning("Unknown price for subscription %s; refreshing status and trial end only", subscription_id)
            fields = {
                "status": subscription_status(sb, remote["status"], stripe_subscription_id),
                "trial_ends_at": maybe_timestamp_to_iso(remote.get("trial_end")),
            }
        changed = {
            key: value
            for key, value in fields.items()
            if (
                parse_timestamp(subscription.get(key)) != parse_timestamp(value)
                if key in {"trial_ends_at", "current_period_start", "current_period_end"}
                else subscription.get(key) != value
            )
        }
        query = sb.table("subscriptions")
        query = query.update({**fields, "updated_at": datetime.now(UTC).isoformat()}) if changed else query.select("*")
        current = _match_subscription_snapshot(query, subscription).execute().data
        if current:
            if changed:
                logger.warning(
                    "Corrected subscription %s from Stripe: %s",
                    subscription_id,
                    ", ".join(f"{key} {subscription.get(key)!r} -> {value!r}" for key, value in changed.items()),
                )
            return current[0]
        logger.info("Subscription %s changed while Stripe was queried; refreshing again", subscription_id)
    msg = f"Subscription {subscription_id} kept changing while its Stripe status was refreshed"
    raise RuntimeError(msg)


def lifecycle_overview(*, now: datetime | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return instances pending teardown and instances whose lifecycle looks stuck, for the admin portal.

    Each row carries the instance lifecycle columns, `account_email`, `subscription_status`, and `problem`.
    """
    now = now or datetime.now(UTC)
    rows = list_instances(
        ensure_supabase(),
        f"{LIFECYCLE_INSTANCE_COLUMNS},subscription:subscriptions(*),account:accounts(email,deleted_at)",
    )
    pending: list[dict[str, Any]] = []
    stuck: list[dict[str, Any]] = []
    for row in rows:
        subscription = row.pop("subscription", None) or {}
        account = row.pop("account", None)
        item = {
            **row,
            "account_email": (account or {}).get("email"),
            "subscription_status": subscription.get("status"),
            "problem": _lifecycle_problem(row, subscription, account, now),
        }
        if row.get("lifecycle_stopped_at") and row.get("status") != "deprovisioned":
            pending.append(item)
        if item["problem"]:
            stuck.append(item)
    pending.sort(key=lambda item: item.get("teardown_after") or "")
    return pending, stuck


def _lifecycle_problem(
    instance: dict[str, Any], subscription: dict[str, Any], account: dict[str, Any] | None, now: datetime
) -> str | None:
    """Describe why an instance's lifecycle state disagrees with its subscription, or None when it agrees."""
    if instance.get("lifecycle_error"):
        return f"Last lifecycle step failed: {instance['lifecycle_error']}"
    status = instance.get("status")
    if status == "deprovisioned":
        return None
    held = instance.get("lifecycle_stopped_at") is not None
    entitled = (
        bool(subscription)
        and not account_row_pending_deletion(account)
        and is_subscription_service_active(subscription, now=now)
    )
    if held and entitled:
        return "Subscription is entitled again but the instance is still held"
    if held and status != "stopped":
        return f"Held for an inactive subscription but status is {status}"
    teardown_after = parse_timestamp(instance.get("teardown_after"))
    overdue = teardown_after is not None and teardown_after < now - timedelta(days=1)
    # The account cleanup, not the teardown date, removes an instance of an account pending deletion.
    if held and overdue and not account_row_pending_deletion(account):
        return "Teardown is overdue"
    if not held and not entitled:
        return "Subscription is not entitled but the instance is not scheduled for teardown"
    return None


async def _resume(
    sb: Client,
    instance: dict[str, Any],
    subscription: dict[str, Any],
    policy: OpenRouterKeyPolicy,
    now: datetime,
    summary: LifecycleSummary,
) -> None:
    """Undo a lifecycle hold for an entitled subscription."""
    instance_id = instance["instance_id"]
    torn_down = instance.get("status") == "deprovisioned"
    # Apply the tier's resources and key limit before re-enabling a held instance.
    plan_mismatch = instance.get("tier") != subscription["tier"] or not openrouter_key_matches_plan(instance, policy)
    # After any failed resume or provision, only a full reprovision republishes the key and deployment.
    failed_before = bool(instance.get("lifecycle_error")) or instance.get("status") == "error"
    if torn_down or plan_mismatch or failed_before or not await check_deployment_exists(str(instance_id)):
        await _reprovision(sb, instance, subscription, now, resume_lifecycle_hold=True)
    else:
        await start_instance(instance_id)
    if await _hold_for_pending_deletion(sb, instance_id, subscription, now, summary):
        return
    # Reprovisioning may have minted a new key, so re-read the instance before enabling it.
    current = get_instance(sb, instance_id, columns=LIFECYCLE_INSTANCE_COLUMNS) or {}
    try:
        await set_instance_openrouter_key_disabled(current, disabled=False)
    except OpenRouterKeyNotFoundError:
        if policy.limit_reset is None:
            await _scale_down(instance_id)
            update_instance(sb, instance_id, {"status": "stopped"})
            raise
        # The key is gone on OpenRouter; forget it so reprovisioning mints and mounts a new one, unless another run
        # recorded a replacement meanwhile.
        update_instance(
            sb,
            instance_id,
            CLEARED_OPENROUTER_KEY_METADATA,
            expected_openrouter_key_hash=current["openrouter_key_hash"],
        )
        await _reprovision(sb, current, subscription, now, resume_lifecycle_hold=True)
        if await _hold_for_pending_deletion(sb, instance_id, subscription, now, summary):
            return
    update_instance(sb, instance_id, {"lifecycle_stopped_at": None, "teardown_after": None, **_CLEARED_LIFECYCLE_ERROR})
    summary.instances_resumed += 1
    logger.info("Resumed instance %s for entitled subscription %s", instance_id, subscription["id"])


async def _hold_for_pending_deletion(
    sb: Client, instance_id: Any, subscription: dict[str, Any], now: datetime, summary: LifecycleSummary
) -> bool:
    """Hold a resuming instance again, returning True, when a deletion request on another backend replica marked its
    account while the instance was being started or redeployed."""
    if not account_pending_deletion(sb, subscription["account_id"]):
        return False
    await _hold(sb, get_instance(sb, instance_id, columns=LIFECYCLE_INSTANCE_COLUMNS) or {}, subscription, now, summary)
    return True


def _plan_alignment(
    instance: dict[str, Any], tier: str, policy: OpenRouterKeyPolicy
) -> Literal["redeploy", "limit"] | None:
    """Return how an instance the lifecycle does not hold must change to run only what its tier pays for."""
    status = instance.get("status")
    if status == "error" and instance.get("lifecycle_error"):
        # A redeploy by this function failed, and provisioning marked the instance errored; retry it.
        return "redeploy"
    if instance.get("tier") == tier:
        if openrouter_key_matches_plan(instance, policy):
            return None
        if instance.get("openrouter_key_hash"):
            # Deployed for the tier, so only the key limit differs, as it does around a trial conversion.
            return "limit"
    if status == "running":
        # Provisioning applies the tier's resources and updates the key limit.
        return "redeploy"
    # Any other instance is not redeployed, which would start a customer-stopped one or race a provision; it only
    # gets a lower key limit when required, and the rest follows once it runs again.
    return "limit" if openrouter_key_exceeds_plan(instance, policy) else None


def _needs_change(instance: dict[str, Any], tier: str, policy: OpenRouterKeyPolicy | None) -> bool:
    if policy is None:
        return instance.get("status") != "deprovisioned"
    if instance.get("lifecycle_stopped_at"):
        return True
    return _plan_alignment(instance, tier, policy) is not None


async def _align_plan(
    sb: Client, instance: dict[str, Any], subscription: dict[str, Any], policy: OpenRouterKeyPolicy, now: datetime
) -> None:
    """Keep an entitled instance the lifecycle does not hold on what its subscription tier pays for."""
    instance_id = instance["instance_id"]
    alignment = _plan_alignment(instance, subscription["tier"], policy)
    if alignment == "redeploy":
        logger.info("Redeploying instance %s for the %s tier of its subscription", instance_id, subscription["tier"])
        await _reprovision(sb, instance, subscription, now, resume_lifecycle_hold=False)
    elif alignment == "limit":
        try:
            await set_instance_openrouter_key_limit(sb, instance, policy)
        except OpenRouterKeyNotFoundError:
            if policy.limit_reset is None:
                raise
            # The key is gone on OpenRouter; forget it unless another run recorded a replacement meanwhile, and give a
            # running instance a new key now. A stopped one gets its key when it starts again.
            update_instance(
                sb,
                instance_id,
                CLEARED_OPENROUTER_KEY_METADATA,
                expected_openrouter_key_hash=instance["openrouter_key_hash"],
            )
            if instance.get("status") == "running":
                await _reprovision(sb, instance, subscription, now, resume_lifecycle_hold=False)
    # The instance now carries only what its tier pays for, so an earlier failed step is resolved.
    if instance.get("lifecycle_error"):
        update_instance(sb, instance_id, _CLEARED_LIFECYCLE_ERROR)


async def _reprovision(
    sb: Client, instance: dict[str, Any], subscription: dict[str, Any], now: datetime, *, resume_lifecycle_hold: bool
) -> None:
    """Redeploy an instance for its subscription's tier.

    Every redeploy stays stopped when an account deletion lands while it runs, and one that does not resume a hold
    (`resume_lifecycle_hold`) also when a hold does.
    The redeploy claims the instance only while it still has the status this run read, so instead of overlapping a
    provision that claimed it since, such as a redeploy by another backend replica, it gets `InstanceClaimLostError`.
    """
    await provision_instance(
        sb,
        data={
            "subscription_id": subscription["id"],
            "account_id": subscription["account_id"],
            "tier": subscription["tier"],
            "instance_id": instance["instance_id"],
        },
        background_tasks=None,
        resume_lifecycle_hold=resume_lifecycle_hold,
        expected_status=instance["status"],
        now=now,
    )


async def _hold(
    sb: Client,
    instance: dict[str, Any],
    subscription: dict[str, Any],
    now: datetime,
    summary: LifecycleSummary,
) -> None:
    """Keep an instance of an unentitled subscription stopped, and tear it down once its grace period ends."""
    instance_id = instance["instance_id"]
    if instance.get("status") == "deprovisioned":
        # A torn-down instance has nothing left to hold; a failed legacy lookup is repeated by the next nightly run.
        if instance.get("lifecycle_error"):
            update_instance(sb, instance_id, _CLEARED_LIFECYCLE_ERROR)
        return
    if instance.get("lifecycle_stopped_at") is None:
        hold = {
            "lifecycle_stopped_at": now.isoformat(),
            "teardown_after": (now + timedelta(days=INSTANCE_TEARDOWN_GRACE_DAYS)).isoformat(),
        }
        update_instance(sb, instance_id, hold)
        instance = {**instance, **hold}
        summary.instances_stopped += 1
        logger.info("Stopping instance %s: subscription %s is not entitled", instance_id, subscription["id"])

    await _scale_down(instance_id)
    await set_instance_openrouter_key_disabled(instance, disabled=True)
    if instance.get("status") != "stopped" or instance.get("lifecycle_error"):
        update_instance(sb, instance_id, {"status": "stopped", **_CLEARED_LIFECYCLE_ERROR})

    teardown_after = parse_timestamp(instance.get("teardown_after"))
    if teardown_after is not None and teardown_after <= now:
        await _teardown(sb, instance_id, subscription, now, summary)


async def _teardown(
    sb: Client, instance_id: Any, subscription: dict[str, Any], now: datetime, summary: LifecycleSummary
) -> None:
    """Uninstall an instance whose grace period ended, unless its subscription became entitled or its account is
    pending deletion meanwhile."""
    rows = sb.table("subscriptions").select("*").eq("id", subscription["id"]).limit(1).execute().data
    if not rows:
        return
    current = rows[0]
    deleting = account_pending_deletion(sb, current["account_id"])
    if not deleting:
        stripe_id = subscription.get("stripe_subscription_id")
        if current.get("stripe_subscription_id") != stripe_id:
            return
        if stripe_id and current["status"] in PAYMENT_PENDING_STATUSES:
            # A payment can commit during scale-down while its lifecycle reconcile waits for this lock.
            if not stripe.api_key:
                msg = "Stripe is not configured to verify payment before teardown"
                raise RuntimeError(msg)
            refreshed = await _refresh_status_from_stripe(sb, current["id"])
            if refreshed is None or refreshed.get("stripe_subscription_id") != stripe_id:
                return
            current = refreshed
            deleting = account_pending_deletion(sb, current["account_id"])
    if deleting:
        # The account's own cleanup tears it down once its restore window ends, even when a short teardown grace
        # period would come first. Moving the date keeps the instance's full grace period for a restored account.
        logger.info("Skipping teardown of instance %s: its account is pending deletion", instance_id)
        teardown_after = now + timedelta(days=INSTANCE_TEARDOWN_GRACE_DAYS)
        update_instance(sb, instance_id, {"teardown_after": teardown_after.isoformat()})
        return
    if is_subscription_service_active(current):
        logger.warning(
            "Skipping teardown of instance %s: subscription %s is entitled again", instance_id, current["id"]
        )
        return
    await uninstall_instance(instance_id)
    summary.instances_torn_down += 1
    logger.info("Tore down instance %s after its grace period", instance_id)


async def _scale_down(instance_id: Any) -> None:
    """Scale every tenant deployment to zero; a deployment that does not exist is already stopped."""
    for deployment_ref in tenant_stop_deployment_refs(instance_id):
        code, out, err = await run_kubectl(["scale", deployment_ref, "--replicas=0"], namespace=INSTANCES_NAMESPACE)
        message = (err or out).strip()
        if code != 0 and "notfound" not in message.lower().replace(" ", ""):
            msg = f"kubectl scale failed for {deployment_ref}: {message}"
            raise RuntimeError(msg)


def _record_error(
    sb: Client, instance: dict[str, Any], exc: Exception, now: datetime, summary: LifecycleSummary
) -> None:
    instance_id = instance["instance_id"]
    message = str(exc) or type(exc).__name__
    logger.error("Instance lifecycle step failed for instance %s: %s", instance_id, message, exc_info=exc)
    summary.errors.append(f"instance {instance_id}: {message}")
    try:
        update_instance(sb, instance_id, {"lifecycle_error": message, "lifecycle_error_at": now.isoformat()})
    except Exception:
        logger.exception("Failed to record lifecycle error for instance %s", instance_id)
