"""Read the token reports and passively observed limits for one human's Codex connections."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.providers.openai.codex_auth import (
    codex_login_owner,
    codex_login_status,
    user_codex_home,
    user_codex_usage_scope,
)
from mindroom.usage.evidence import attempt_evidence
from mindroom.usage.limit_store import PassiveWindow, format_utc_iso, get_passive_windows, normalize_codex_scope_key
from mindroom.usage.stats_storage import (
    UsageSessionRow,
    UsageStorageDiagnostic,
    discover_requester_usage_sources,
    iter_usage_storage_rows,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.usage import ProviderCall

__all__ = ["CodexConnectionUsage", "read_codex_connection_usage"]


@dataclass(frozen=True, slots=True)
class CodexConnectionUsage:
    """Reported usage is distinct from the current login's passively observed plan allowance."""

    connection: str | None
    reported_tokens_7d: int | None
    windows: tuple[PassiveWindow, ...]
    limits_observed_at: str | None
    incomplete: bool


def _codex_calls(
    config: Config,
    paths: RuntimePaths,
    user_id: str,
    scopes: set[str],
    since: float,
    until: float,
) -> tuple[list[ProviderCall], bool]:
    calls: list[ProviderCall] = []
    incomplete = False
    for source in discover_requester_usage_sources(requester_id=user_id, config=config, runtime_paths=paths):
        if isinstance(source, UsageStorageDiagnostic):
            incomplete |= source.status != "absent"
            continue
        for row in iter_usage_storage_rows(source, since=since):
            if not isinstance(row, UsageSessionRow):
                incomplete |= row.status != "absent"
                continue
            incomplete |= not row.runs_available
            for run in row.runs:
                incomplete |= not run.provider_calls_complete
                calls.extend(
                    call
                    for call in run.provider_calls or ()
                    if call.provider == ROUTE_PROVIDERS["codex"]
                    and call.codex_usage_scope in scopes
                    and since <= call.started_at <= until
                )
    return calls, incomplete


def _limits(
    paths: RuntimePaths,
    user_id: str,
    connection: str | None,
    now: datetime,
) -> tuple[tuple[PassiveWindow, ...], str | None]:
    home = user_codex_home(paths.storage_root, user_id, connection)
    manager = get_runtime_credentials_manager(paths)
    if not codex_login_status(codex_home=home, credentials_manager=manager).signed_in:
        return (), None
    generation = codex_login_owner(codex_home=home, credentials_manager=manager)
    scope = normalize_codex_scope_key(home, generation)
    reading = get_passive_windows("codex", scope)
    if reading is None:
        return (), None
    current = format_utc_iso(now)
    windows = tuple(window for window in reading.windows if window.resets_at is not None and window.resets_at > current)
    return windows, format_utc_iso(reading.observed_at) if windows else None


def read_codex_connection_usage(
    config: Config,
    paths: RuntimePaths,
    user_id: str,
    connections: Iterable[str | None],
) -> list[CodexConnectionUsage]:
    """Count recent, attributed attempts in visible stores, deduplicated across retained runs and helpers.

    Discovery follows current agent configuration; retained sessions from removed agents are not visible here.
    """
    by_scope = {user_codex_usage_scope(user_id, slot): slot for slot in connections}
    if not by_scope:
        return []
    now = datetime.now(UTC)
    since = (now - timedelta(days=7)).timestamp()
    tokens: dict[str, int] = {}
    calls, incomplete = _codex_calls(config, paths, user_id, set(by_scope), since, now.timestamp())
    for attempt in attempt_evidence(calls):
        scope, counts = attempt.call.codex_usage_scope, attempt.call.tokens
        if scope is not None and counts is not None:
            tokens[scope] = tokens.get(scope, 0) + (counts.total_tokens or counts.input_tokens + counts.output_tokens)
    return [
        CodexConnectionUsage(slot, tokens.get(scope), *_limits(paths, user_id, slot, now), incomplete=incomplete)
        for scope, slot in by_scope.items()
    ]
