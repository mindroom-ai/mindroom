"""Explicit usage ownership for paid runs without their own session storage."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.budgets.pricing import model_prices
from mindroom.constants import resolve_session_state_root
from mindroom.history.storage import new_scope_session
from mindroom.logging_config import get_logger
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.usage.settlement import price_run_usage
from mindroom.usage.storage import SYSTEM_USAGE_OWNER, SYSTEM_USAGE_STORAGE_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime

    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.llm.runs import RunRecord
    from mindroom.llm.usage import HelperUsage
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession
    from mindroom.usage.storage import IndependentUsageKind

__all__ = [
    "HelperUsageOwner",
    "get_helper_usage_owner",
    "helper_usage_context",
    "helper_usage_owner_context",
    "record_budgeted_system_usage",
    "record_helper_usage",
    "record_system_usage",
]


@dataclass(frozen=True)
class HelperUsageOwner:
    """Storage and grouping identity for independently recorded usage."""

    storage_factory: Callable[[], ConversationStore]
    session_id: str
    initial_session: ConversationSession | None = None


_HELPER_USAGE_OWNER: ContextVar[HelperUsageOwner | None] = ContextVar("helper_usage_owner", default=None)
logger = get_logger(__name__)


def get_helper_usage_owner() -> HelperUsageOwner | None:
    """Return only the owner bound by the current conversation response boundary."""
    return _HELPER_USAGE_OWNER.get()


@contextmanager
def helper_usage_context(scope_context: ScopeSessionContext | None) -> Iterator[None]:
    """Bind exact agent or team ownership for one async call, stream pull, or close."""
    owner = None
    if scope_context is not None:
        owner = HelperUsageOwner(
            storage_factory=scope_context.storage_factory,
            session_id=scope_context.session_id,
            initial_session=scope_context.first_session() if not scope_context.session_exists else None,
        )
    with helper_usage_owner_context(owner):
        yield


@contextmanager
def helper_usage_owner_context(owner: HelperUsageOwner | None) -> Iterator[None]:
    """Bind one explicit usage owner for an async call, stream pull, or close."""
    token = _HELPER_USAGE_OWNER.set(owner)
    try:
        yield
    finally:
        _HELPER_USAGE_OWNER.reset(token)


async def record_helper_usage(
    usage: HelperUsage | RunRecord,
    *,
    owner: HelperUsageOwner,
    kind: IndependentUsageKind,
    requester_id: str | None,
) -> None:
    """Record ``usage`` in ``owner``'s conversation for ``requester_id``, as ``kind`` under ``<kind>:<run id>``."""
    await run_session_storage_operation(
        owner.storage_factory,
        lambda storage: storage.save_independent_usage(
            session_id=owner.session_id,
            usage_id=f"{kind}:{usage.run_id}",
            kind=kind,
            requester_id=requester_id,
            usage=usage,
            initial_session=owner.initial_session,
        ),
        session_id=owner.session_id,
    )


async def record_system_usage(
    usage: HelperUsage,
    *,
    runtime_paths: RuntimePaths,
    kind: IndependentUsageKind,
    requester_id: str | None = None,
    config: Config | None = None,
) -> None:
    """Persist a provider result under an admin-only source; pass config when startup hasn't pinned a backend."""
    try:
        session_root = resolve_session_state_root(runtime_paths.storage_root, runtime_paths)
        owner = HelperUsageOwner(
            storage_factory=lambda: create_state_storage(
                SYSTEM_USAGE_STORAGE_NAME,
                session_root / SYSTEM_USAGE_STORAGE_NAME,
                SYSTEM_USAGE_OWNER,
                runtime_paths=runtime_paths,
                config=config,
            ),
            session_id=kind,
            initial_session=new_scope_session(session_id=kind, scope=SYSTEM_USAGE_OWNER),
        )
        await record_helper_usage(usage, owner=owner, kind=kind, requester_id=requester_id)
    except Exception as exc:
        logger.warning("system_usage_recording_failed", kind=kind, error_type=type(exc).__name__)


async def record_budgeted_system_usage(
    usage: HelperUsage,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    kind: IndependentUsageKind,
    requester_id: str | None,
    monitor: BudgetMonitor | None,
    started_at: datetime,
) -> None:
    """Persist independent usage and charge the live budget without attributing it to a reply."""
    try:
        await record_system_usage(
            usage,
            runtime_paths=runtime_paths,
            kind=kind,
            requester_id=requester_id,
            config=config,
        )
    finally:
        # Storage drains an accepted write before propagating cancellation; its live charge must still follow it.
        if monitor is not None and config.budgets is not None:
            cost, unknown, calls = price_run_usage(
                usage.metrics,
                usage.provider_calls,
                model_provider=usage.provider,
                model_id=usage.model,
                prices=model_prices(config),
                requests=usage.requests,
            )
            monitor.response_finished(requester_id, 0.0 if cost is None and calls and not unknown else cost, started_at)
