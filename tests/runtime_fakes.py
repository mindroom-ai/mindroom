"""The runtime a test bot belongs to: the production orchestrator, ready, with test-controlled fleet liveness."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from mindroom.api.config_lifecycle import require_api_state
from mindroom.config.main import Config
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.orchestration.config_updates import configured_entity_names
from mindroom.orchestrator import _MultiAgentOrchestrator

if TYPE_CHECKING:
    from fastapi import FastAPI

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import EventJournalStore


@dataclass
class ReadyRuntime(_MultiAgentOrchestrator):
    """A started, ready runtime whose fleet liveness the test decides.

    Bot tests drive bots without starting them, so liveness does not come from registered bots: every configured
    entity counts as running and first-synced unless `unavailable` or `not_ready` names it, and unknown names stay
    unavailable. Liveness never grants room access; reply membership stays the index's decision. Nor does a room's
    steward come from the bots' room caches: it is the entity `steward` names in every room, the owner account
    unless the test names another or none.
    """

    unavailable: set[str] = field(default_factory=set)
    not_ready: set[str] = field(default_factory=set)
    steward: str | None = ROUTER_AGENT_NAME
    journal_store: EventJournalStore | None = None

    def __post_init__(self) -> None:
        """Mark the runtime started and ready, as it is once startup published its config."""
        super().__post_init__()
        self.running = True
        self._runtime_ready_event.set()
        self.config_reload.status = ConfigReloadStatus(status="applied", fingerprint=self.config.source_fingerprint)

    def running_entity_names(self) -> frozenset[str]:
        """Return every configured entity the test did not mark unavailable."""
        return frozenset(configured_entity_names(self.config)) - self.unavailable

    def entity_first_sync_complete(self, entity_name: str) -> bool | None:
        """Return readiness by the test's marks for configured entities, and None for unknown ones."""
        if entity_name not in configured_entity_names(self.config):
            return None
        return entity_name not in self.unavailable and entity_name not in self.not_ready

    def room_steward(self, room_id: str) -> AgentBot | None:  # noqa: ARG002
        """Return the entity the test made every room's steward: its registered bot, else a stand-in with its name."""
        if self.steward is None:
            return None
        return self.agent_bots.get(self.steward) or cast("AgentBot", SimpleNamespace(agent_name=self.steward))

    def event_journal_store(self) -> EventJournalStore:
        """Return the store the test handed in, or the runtime's own."""
        return self.journal_store if self.journal_store is not None else super().event_journal_store()


@dataclass
class RecordingRouter:
    """A running, synced router bot, recording what each grant refresh's follow-up asks of it."""

    client: object
    config: Config
    running: bool = True
    observes_room_members: bool = True
    accepting_work: bool = True
    follow_ups: list[str] = field(default_factory=list)

    def schedule_pending_invite_reconciliation(self) -> None:
        """Record an invite recheck."""
        self.follow_ups.append("invites")

    def personal_room_reply_memberships_published(self, live_join: tuple[str, str] | None = None) -> None:
        """Ignore personal-room onboarding in this fake."""

    async def revoke_reply_authorized_calls(self) -> None:
        """Record a call revocation."""
        self.follow_ups.append("revoke_calls")

    def schedule_reply_authorized_call_reconciliation(self) -> None:
        """Record a call recheck."""
        self.follow_ups.append("reconcile_calls")

    def schedule_reply_authorized_call_revocation(self) -> None:
        """Record a scheduled call revocation."""
        self.follow_ups.append("scheduled_revoke")

    def release_pending_turn_journal_replay(self) -> None:
        """Release nothing; the turn recovery pass is recorded once it drains."""

    async def recover_pending_turn_journal_events(self) -> None:
        """Record a turn recovery pass."""
        self.follow_ups.append("turns")


def ready_runtime(
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    journal_store: EventJournalStore | None = None,
) -> ReadyRuntime:
    """Build one ready test runtime around ``config``."""
    return ReadyRuntime(runtime_paths=runtime_paths, config=config, journal_store=journal_store)


def bind_test_embedded_runtime(api_app: FastAPI, **overrides: Any) -> None:  # noqa: ANN401
    """Bind what a ready test runtime lends the dashboard API, with ``overrides`` replacing what a test controls.

    The runtime is the production orchestrator on the app's runtime paths, so a bound app holds every capability, as
    under `mindroom run`, the only process that serves the app.
    """
    from mindroom.api.main import bind_embedded_runtime  # noqa: PLC0415

    runtime_paths = require_api_state(api_app).snapshot.runtime_paths
    lent = ready_runtime(Config(), runtime_paths).embedded_runtime()
    # Without a test-owned serving config, use the app's published snapshot instead of the fake's defaults.
    overrides.setdefault("active_config", None)
    bind_embedded_runtime(api_app, replace(lent, **overrides))


def openai_compat_app(runtime_paths: RuntimePaths, **overrides: Any) -> FastAPI:  # noqa: ANN401
    """Return an app serving only the OpenAI-compatible routes, lent a ready test runtime as `mindroom run` lends one."""
    from fastapi import FastAPI  # noqa: PLC0415

    from mindroom.api import openai_compat  # noqa: PLC0415
    from mindroom.api.main import initialize_api_app  # noqa: PLC0415

    app = FastAPI()
    app.include_router(openai_compat.router)
    initialize_api_app(app, runtime_paths)
    bind_test_embedded_runtime(app, **overrides)
    return app
