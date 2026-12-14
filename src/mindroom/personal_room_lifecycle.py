"""Coordinate personal-room triggers, recovery, and retention across live agents."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

import nio

from mindroom.background_tasks import create_background_task
from mindroom.config.personal_agents import read_personal_agent_roster
from mindroom.logging_config import get_logger
from mindroom.matrix.client_room_admin import get_room_members
from mindroom.matrix.personal_room_store import (
    personal_room_cleanup_exclusions,
    personal_room_record_path,
    read_personal_room,
    retained_personal_rooms,
)
from mindroom.matrix.personal_rooms import (
    PersonalRoomLinkError,
    PersonalRoomMembershipPendingError,
    PersonalRoomRosterMismatchError,
    PersonalRoomValidationError,
    is_onboarding_room_member,
)
from mindroom.matrix.state import resolve_room_aliases
from mindroom.personal_agents import is_mindroom_account_id, provision_personal_agent
from mindroom.requester_identity import is_human_requester_id, resolve_human_requester_alias

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.personal_rooms import PersonalRoomsConfig
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.personal_rooms import PersonalRoomService
    from mindroom.matrix.room_member_joins import RoomMemberJoin
    from mindroom.orchestration.config_lifecycle import ConfigReloadLifecycle
    from mindroom.runtime_protocols import SupportsClientConfig

__all__ = ["PersonalRoomLifecycle", "PersonalRoomTarget"]

logger = get_logger(__name__)
_RECONCILIATION_RETRY_SECONDS = 30.0
# A candidate that keeps failing, such as a room waiting for a person to fix its
# membership, is retried after doubling delays up to this cap.
_RECONCILIATION_MAX_RETRY_SECONDS = 3600.0
# A retry usually heals a first failure, so a candidate is an error only once it has failed this many attempts in a row.
_RECONCILIATION_ERROR_FAILURES = 3
# Every bot in a room reports each membership event, so the observing bot drops repeats among this many recent ones.
_RECENT_MEMBERSHIP_EVENTS = 1024


class _TargetNotReadyError(RuntimeError):
    """The personal-room agent is not connected yet."""


class _TargetPendingError(RuntimeError):
    """The requester's own personal agent is not in the live config or not connected yet."""


@dataclass(frozen=True)
class _CandidateBackoff:
    """When a failing candidate is next due."""

    delay_seconds: float
    retry_at: float


def _next_backoff(previous: _CandidateBackoff | None) -> _CandidateBackoff:
    delay = (
        _RECONCILIATION_RETRY_SECONDS
        if previous is None
        else min(2 * previous.delay_seconds, _RECONCILIATION_MAX_RETRY_SECONDS)
    )
    return _CandidateBackoff(delay, monotonic() + delay)


@dataclass(frozen=True)
class _FailureStreak:
    """One candidate's failed reconciliation attempts in a row, the kinds of error they raised, and those logged as errors."""

    failures: int
    error_types: frozenset[type[Exception]]
    logged_error_types: frozenset[type[Exception]]


@dataclass(frozen=True)
class PersonalRoomTarget:
    """A connected owner's service and its separate startup readiness projection."""

    service: PersonalRoomService
    first_sync_complete: bool


@dataclass
class PersonalRoomLifecycle:
    """Own feature policy while consuming narrow runtime and live-service projections."""

    agent_name: str
    runtime: SupportsClientConfig
    runtime_paths: RuntimePaths
    service: PersonalRoomService
    lookup_target: Callable[[str], PersonalRoomTarget | None]
    # Starts a user's agent once provisioning added it to the roster.
    config_reload: ConfigReloadLifecycle
    # Tells every bot that a membership event (room_id, event_id) changed a room, which may unblock a roster.
    report_membership_change: Callable[[str, str], None]
    # Whether this bot is a room's steward now; an onboarding room's steward takes its commands and known rejoins.
    is_steward: Callable[[str], bool]
    # The client that posts in a room for no agent; a retry names its first sender and gets that account or none.
    poster_client: Callable[[str, tuple[str | None, str] | None], nio.AsyncClient | None]
    # The owner account's client while it runs, for the optional admin join and root Space link.
    owner_client: Callable[[], nio.AsyncClient | None]
    lookup_steward: Callable[[str], PersonalRoomLifecycle | None]
    accepting_work: Callable[[], bool] = field(kw_only=True)
    # A live join and a reconciliation pass can both reach one user; only one may register the account.
    _provisioning: set[tuple[str, str]] = field(default_factory=set, init=False)
    _reconciled: bool = field(default=False, init=False)
    # The onboarding rooms this bot stewarded all through the pass that set ``_reconciled``, which read them; a room
    # it takes over after is read by another pass.
    _reconciled_rooms: frozenset[str] = field(default=frozenset(), init=False)
    # The rooms the running pass stewarded at its start that no sync frame has since seen another bot steward.
    _held_through_pass: frozenset[str] = field(default=frozenset(), init=False)
    _config_revision: int = field(default=0, init=False)
    _completed_candidates: set[tuple[str, str]] = field(default_factory=set, init=False)
    _candidate_backoff: dict[tuple[str, str], _CandidateBackoff] = field(default_factory=dict, init=False)
    # Kept across reloads, which each user's provisioning from a template requests, until the candidate succeeds.
    _failure_streaks: dict[tuple[str, str], _FailureStreak] = field(default_factory=dict, init=False)
    # Live triggers that failed, with whether they asked to re-invite a departed owner.
    _retry_candidates: dict[tuple[str, str], bool] = field(default_factory=dict, init=False)
    # The personal room and unattested members each candidate last reported, warned about only when they change.
    # Kept across reloads, which each user's provisioning from a template requests.
    _roster_mismatches: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = field(default_factory=dict, init=False)
    # Grant-blocked candidates, with the room checked (lobby or welcome room) and whether it can now be decided.
    _pending_grants: dict[tuple[str, str], tuple[str, Callable[[], bool]]] = field(default_factory=dict, init=False)
    # Candidates whose personal room's membership changed since their last attempt, retried without their delay.
    _membership_changed: set[tuple[str, str]] = field(default_factory=set, init=False)
    # Recently reported membership events, in arrival order.
    _reported_events: dict[str, None] = field(default_factory=dict, init=False)
    # Rooms whose membership changed during the reconciliation attempt in flight, if one is.
    _changes_during_attempt: set[str] | None = field(default=None, init=False)
    _reconciliation_task: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _next_reconciliation_at: float = field(default=0.0, init=False)
    _rerun_after_pass: bool = field(default=False, init=False)

    def _stewarded_onboarding_rooms(self) -> frozenset[str]:
        """The onboarding rooms this bot stewards, whose recorded intent and backfill its passes settle."""
        settings = self.runtime.config.personal_rooms
        if settings is None:
            return frozenset()
        return frozenset(filter(self.is_steward, resolve_room_aliases(settings.onboarding_rooms, self.runtime_paths)))

    def _settled(self) -> bool:
        """Whether the last pass settled every onboarding room this bot stewards now."""
        return self._reconciled and self._stewarded_onboarding_rooms() <= self._reconciled_rooms

    def onboards_from(self, room_id: str) -> bool:
        """Whether the room is a configured onboarding room, whose joins every bot there enters into their claim."""
        settings = self.runtime.config.personal_rooms
        return settings is not None and room_id in resolve_room_aliases(settings.onboarding_rooms, self.runtime_paths)

    def config_changed(self, *, reconcile: bool = False) -> None:
        """Invalidate old results and revisit queued work under the current configuration."""
        reconcile |= bool(self._pending_grants or self._retry_candidates or self._reconciliation_task)
        self._config_revision += 1
        self._reconciled = False
        self._completed_candidates.clear()
        self._candidate_backoff.clear()
        self._pending_grants.clear()
        self._next_reconciliation_at = 0.0
        if self.runtime.config.personal_rooms is None:
            self._retry_candidates.clear()
        elif reconcile:
            self._reconcile_now()

    def target_ready(self) -> None:
        """Resume onboarding when a serving agent completes its first sync."""
        settings = self.runtime.config.personal_rooms
        if settings is not None and self._uses_template(settings):
            # A pass can skip an unsynced per-user agent, so that user's work needs another look at once.
            self._reconcile_now()
        else:
            # A static target gates the whole pass. Reconsider it without resetting its cooldown or backoffs.
            self.schedule_reconciliation()

    def root_space_ready(self) -> None:
        """Revisit records that may have reconciled before room setup made the root Space available."""
        self.config_changed(reconcile=True)

    def membership_changed(self, room_id: str, event_id: str) -> None:
        """Retry at once each requester whose personal room is this room and failed its imported-roster check.

        Passes this starts have no minimum gap, but at most one runs and one more waits.
        """
        if event_id in self._reported_events:
            return
        self._reported_events[event_id] = None
        if len(self._reported_events) > _RECENT_MEMBERSHIP_EVENTS:
            del self._reported_events[next(iter(self._reported_events))]
        if self._changes_during_attempt is not None:
            self._changes_during_attempt.add(room_id)
        self._retry_at_once({candidate for candidate, (room, _) in self._roster_mismatches.items() if room == room_id})

    def reply_memberships_published(self, live_join: tuple[str, str] | None = None) -> None:
        """Nudge reconciliation when a blocked authorization can now be decided."""
        if live_join is not None:
            pending = self._pending_grants.get(live_join)
            if pending is not None and pending[0] == live_join[1]:
                # Only the exact lobby waiter may be nudged here; don't read policy on the live transition lane.
                asyncio.get_running_loop().call_soon(self._reconcile_now)
        elif any(resolved() for _, resolved in self._pending_grants.values()):
            self._reconcile_now()

    def _wait_for_grant(
        self,
        candidate: tuple[str, str],
        error: PersonalRoomMembershipPendingError,
        revision: int,
    ) -> None:
        if revision == self._config_revision:
            self._pending_grants[candidate] = (error.room_id, error.resolved)
            if not error.resolved():
                return
        # A publication or config reload may have overtaken the attempt as it unwound.
        self._reconcile_now()

    def _retry_at_once(self, candidates: set[tuple[str, str]]) -> None:
        """Mark candidates to retry without their delay, starting a pass only for ones not marked yet."""
        new = candidates - self._membership_changed
        if new:
            self._membership_changed |= new
            self._reconcile_now()

    def _reconcile_now(self) -> None:
        self._reconciled = False
        self._next_reconciliation_at = 0.0
        # A running pass may have read the old state, so another pass follows it without the cooldown.
        self._rerun_after_pass = self._reconciliation_task is not None
        self.schedule_reconciliation()

    def _uses_template(self, settings: PersonalRoomsConfig) -> bool:
        return settings.agent in self.runtime.config.personal_agents

    def _target_name(self, settings: PersonalRoomsConfig, user_id: str) -> str | None:
        """Return the agent that serves one user's personal room, or None before their own agent exists."""
        if not self._uses_template(settings):
            return settings.agent
        return self.runtime.config.personal_agent_name(settings.agent, user_id)

    def _reconciliation_ready(self, settings: PersonalRoomsConfig) -> bool:
        """Whether a pass can start; each user's own agent is checked per candidate instead."""
        if self.runtime.client is None or not self.accepting_work():
            return False
        if self._uses_template(settings):
            return True
        target = self.lookup_target(settings.agent)
        return target is not None and target.first_sync_complete

    def schedule_reconciliation(self) -> None:
        """Start at most one maintenance pass without delaying durable sync admission."""
        settings = self.runtime.config.personal_rooms
        if settings is None:
            # A reload turned the feature off, which ends every trigger still owed a retry.
            self._retry_candidates.clear()
            return
        stewarded = self._stewarded_onboarding_rooms()
        # A settled room seen while another bot stewards it is read again on takeover, as who is in it may change.
        self._reconciled_rooms &= stewarded
        self._held_through_pass &= stewarded
        if (
            self._settled()
            or not (stewarded or self._retry_candidates)
            or self._reconciliation_task is not None
            or monotonic() < self._next_reconciliation_at
        ):
            return
        if not self._reconciliation_ready(settings):
            return
        self._reconciliation_task = create_background_task(
            self._run_reconciliation(),
            name=f"personal_room_reconciliation_{self.agent_name}",
            owner=self.runtime,
        )

    async def _run_reconciliation(self) -> None:
        revision = self._config_revision
        cancelled = False
        try:
            await self._reconcile()
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            nudged, self._rerun_after_pass = self._rerun_after_pass, False
            if not cancelled and not nudged and revision == self._config_revision:
                self._next_reconciliation_at = monotonic() + _RECONCILIATION_RETRY_SECONDS
            self._reconciliation_task = None
            if nudged and not cancelled:
                self._reconcile_now()

    async def cancel_reconciliation(self, *, timeout_seconds: float) -> None:
        """Cancel within the shutdown budget, retaining ownership of unfinished work."""
        task = self._reconciliation_task
        if task is not None:
            task.cancel()
            done, _ = await asyncio.wait((task,), timeout=timeout_seconds)
            if task in done:
                await asyncio.gather(task, return_exceptions=True)
                self._reconciliation_task = None
        self._next_reconciliation_at = 0.0
        await self.service.cancel_guest_removal_retries(timeout_seconds=timeout_seconds)

    async def _onboard(
        self,
        user_id: str,
        source_room_id: str,
        *,
        reinvite_departed_owner: bool = False,
    ) -> None:
        """Forward a trusted observation of an onboarding room, which each caller gates; unavailable owners leave it retryable.

        When personal_rooms.agent names a template, the requester's own agent
        serves the room: a missing one is provisioned only while the requester
        is still in the onboarding room, and until it is in the live config,
        connected, and past its first sync the trigger is pending.
        An unsynced agent's membership changes wait for its sync to catch up,
        which would stall the pass for every other user.
        """
        self._pending_grants.pop((user_id, source_room_id), None)
        settings = self.runtime.config.personal_rooms
        if (
            settings is None
            or source_room_id not in resolve_room_aliases(settings.onboarding_rooms, self.runtime_paths)
            or not is_human_requester_id(user_id, self.runtime.config, self.runtime_paths)
        ):
            return
        # A bridge alias shares its person's agent; the personal room stays keyed by the joining account.
        owner_id = resolve_human_requester_alias(user_id, self.runtime.config, self.runtime_paths)
        target_name = self._target_name(settings, owner_id)
        if target_name is None:
            # A new agent's account can join the lobby before the reload that makes it known.
            if is_mindroom_account_id(user_id, self.runtime_paths):
                logger.debug("MindRoom account gets no personal agent", user_id=user_id, room_id=source_room_id)
                return
            assert self.runtime.client is not None
            if not await is_onboarding_room_member(self.runtime.client, user_id, source_room_id):
                return
            await self._provision_personal_agent(
                settings.agent,
                user_id=owner_id,
                source_user_id=user_id,
                source_room_id=source_room_id,
            )
            msg = "Personal agent is not in the live config yet"
            raise _TargetPendingError(msg)
        target = self.lookup_target(target_name)
        if self._uses_template(settings):
            if target is None or not target.first_sync_complete or self.runtime.client is None:
                msg = "Personal agent is not connected and synced yet"
                raise _TargetPendingError(msg)
        elif target is None or self.runtime.client is None:
            msg = "Personal-room target is not ready"
            raise _TargetNotReadyError(msg)
        try:
            await target.service.ensure(
                user_id,
                source_room_id,
                self.runtime.client,
                reinvite_departed_owner=reinvite_departed_owner,
                poster=partial(self.poster_client, source_room_id),
                admin=self.owner_client(),
            )
        except PersonalRoomLinkError:
            # A link failure must not retry an invitation that already succeeded.
            self._settle_retry((user_id, source_room_id), reinvite_departed_owner=reinvite_departed_owner)
            raise

    async def _provision_personal_agent(
        self,
        template: str,
        *,
        user_id: str,
        source_user_id: str,
        source_room_id: str,
    ) -> None:
        """Create one user's agent from a template and request a reload so the runtime starts it.

        A second call for a user already being provisioned returns at once, so the caller treats the user as pending
        and retries without waiting.
        """
        client = self.runtime.client
        assert client is not None
        key = (template, user_id)
        if key in self._provisioning:
            return
        self._provisioning.add(key)
        try:
            profile = await client.get_displayname(user_id)
            _, changed = await provision_personal_agent(
                self.runtime.config,
                self.runtime_paths,
                template=template,
                user_id=user_id,
                user_display_name=profile.displayname
                if isinstance(profile, nio.ProfileGetDisplayNameResponse)
                else None,
                source_user_id=source_user_id,
                source_room_id=source_room_id,
            )
        finally:
            self._provisioning.discard(key)
        # This runs only while the live config lacks the agent, so an existing entry still needs a reload,
        # but re-requesting a queued one would restart its debounce and response drain on every retry.
        if changed or self.config_reload.status.status != "pending":
            self.config_reload.request_reload()

    async def _onboard_live(
        self,
        user_id: str,
        source_room_id: str,
        *,
        reinvite_departed_owner: bool = False,
    ) -> None:
        """Serve one onboarding-room trigger without letting a broken personal room hold that room's lane.

        A room no retry can fix is logged and the event settles without queuing
        a retry: a room whose reconciliation is still failing keeps retrying
        after doubling delays up to hourly; otherwise the room is checked again
        on restart or configuration reload. Any other failure, such as a
        requester whose server refuses the invite, also settles the event and
        hands the trigger to reconciliation, which retries it after doubling
        delays up to hourly. The journal keeps a trigger for a disconnected
        static target across restarts. A requester's own agent still starting
        or an unresolved reply grant hands the trigger to reconciliation;
        the dependency's owner asks for a pass once it is ready.
        """
        candidate = (user_id, source_room_id)
        revision = self._config_revision
        try:
            await self._onboard(user_id, source_room_id, reinvite_departed_owner=reinvite_departed_owner)
        except _TargetNotReadyError:
            raise
        except _TargetPendingError:
            logger.info("Personal agent is starting", user_id=user_id, room_id=source_room_id)
            self._queue_retry(candidate, reinvite_departed_owner=reinvite_departed_owner)
        except PersonalRoomMembershipPendingError as error:
            self._queue_retry(candidate, reinvite_departed_owner=reinvite_departed_owner)
            self._wait_for_grant(candidate, error, revision)
        except PersonalRoomLinkError:
            # A baseline claim holder need not be the steward that reads recorded intent.
            if (steward := self.lookup_steward(source_room_id)) is not None:
                steward._revisit_recorded_link(candidate)
            return
        except PersonalRoomValidationError as error:
            logger.warning(
                "Personal-room validation failed for an onboarding trigger",
                user_id=user_id,
                room_id=source_room_id,
                error=str(error),
            )
        except Exception as error:
            logger.warning(
                "Personal-room onboarding trigger failed",
                user_id=user_id,
                room_id=source_room_id,
                error_type=type(error).__name__,
                error=str(error),
            )
            self._queue_retry(candidate, reinvite_departed_owner=reinvite_departed_owner)
        else:
            self._roster_mismatches.pop(candidate, None)
            # A trigger without re-invite authority leaves a failing re-invite pending, so it ends no failures.
            if self._settle_retry(candidate, reinvite_departed_owner=reinvite_departed_owner):
                self._end_failure_streak(candidate)

    def _revisit_recorded_link(self, candidate: tuple[str, str]) -> None:
        """Read the current target's records again without granting a new onboarding trigger."""
        self._completed_candidates.discard(candidate)
        self._reconciled = False
        self._rerun_after_pass |= self._reconciliation_task is not None

    def _queue_retry(self, candidate: tuple[str, str], *, reinvite_departed_owner: bool) -> None:
        """Hand a live trigger that did not finish to the next reconciliation pass."""
        if self.runtime.config.personal_rooms is None:
            return
        self._retry_candidates[candidate] = reinvite_departed_owner or self._retry_candidates.get(candidate, False)
        self._completed_candidates.discard(candidate)
        self._reconciled = False

    def _settle_retry(self, candidate: tuple[str, str], *, reinvite_departed_owner: bool) -> bool:
        """Forget a failed trigger's retry once a successful attempt covered it, and say whether it did.

        An attempt without re-invite authority does not cover a stored request
        to re-invite a departed owner, so that request stays pending.
        """
        if self._retry_candidates.get(candidate, False) and not reinvite_departed_owner:
            return False
        self._retry_candidates.pop(candidate, None)
        return True

    async def handle_command(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        requester_user_id: str,
    ) -> bool:
        """Recognize exact self-onboarding commands, typed with `!` or `/`; ``requester_user_id`` is the event's trusted requester.

        Every bot in an onboarding room takes its command as handled, so none answers it as an unknown command, and
        only the room's steward runs it.
        """
        settings = self.runtime.config.personal_rooms
        if settings is None:
            return False
        body = event.body.strip()
        command = f"!{body[1:]}" if body.startswith("/") else body
        # Only a configured command reads the onboarding rooms, which can read saved Matrix state.
        if command not in settings.commands or not self.onboards_from(room.room_id):
            return False
        if (
            self.is_steward(room.room_id)
            and is_human_requester_id(event.sender, self.runtime.config, self.runtime_paths)
            and requester_user_id
            == resolve_human_requester_alias(event.sender, self.runtime.config, self.runtime_paths)
        ):
            await self._onboard_live(event.sender, room.room_id)
        return True

    async def member_event(self, room: nio.MatrixRoom, event: nio.RoomMemberEvent) -> None:
        """Finish local welcomes and route definite joins without bypassing baseline admission.

        An owner's event in a room no retry can fix, such as an imported room holding someone outside its attested
        roster, is logged and settles: raising would hold the room's event lane, so this agent would answer nothing
        there until someone repaired the room. A room whose reconciliation is still failing keeps retrying after
        doubling delays up to hourly; otherwise the room is checked again on restart or configuration reload.
        Any change of membership, unlike a profile update, also tells every bot, so the observing one retries at once onboarding
        that this room's imported roster blocked.
        """
        if event.membership != event.prev_membership:
            self.report_membership_change(room.room_id, event.event_id)
        if event.membership in {"join", "leave", "ban"}:
            try:
                await self.service.owner_membership_event(room.room_id, event.state_key, event.membership)
            except PersonalRoomValidationError as error:
                logger.warning(
                    "Personal-room validation failed for an owner membership event",
                    user_id=event.state_key,
                    room_id=room.room_id,
                    error_type=type(error).__name__,
                    error=str(error),
                )
        await self.service.guest_membership_event(room, event.state_key, event.membership)
        if self.runtime.config.personal_rooms is None or event.membership != "join" or event.prev_membership == "join":
            return
        if self.is_steward(room.room_id) and event.prev_membership is not None:
            await self._onboard_live(
                event.state_key,
                room.room_id,
                reinvite_departed_owner=event.prev_membership == "leave",
            )

    async def baseline_join(self, join: RoomMemberJoin) -> None:
        """Onboard unknown prior membership after the durable baseline gate, as the join claim's holder, steward or not."""
        if join.prev_membership is None:
            await self._onboard_live(join.user_id, join.room_id)

    def _recorded_candidates(self, agent_name: str) -> tuple[set[tuple[str, str]], bool]:
        """Read each retained intent independently; keep damaged files retryable."""
        candidates: set[tuple[str, str]] = set()
        failed = False
        directory = personal_room_record_path(self.runtime_paths, agent_name, "").parent
        try:
            paths = list(directory.glob("*.json"))
        except OSError:
            logger.exception("Personal-room records unavailable", agent=agent_name)
            return candidates, True
        for path in paths:
            try:
                record = read_personal_room(path)
            except Exception:
                logger.exception("Personal-room record invalid", record=path.name)
                failed = True
                continue
            if record is not None:
                candidates.add((record.user_id, record.resume_source_room_id or record.source_room_id))
        return candidates, failed

    def _recorded_intent(self, settings: PersonalRoomsConfig) -> tuple[set[tuple[str, str]], bool]:
        """Collect retained intent of the target, or of every user's own agent from a template."""
        if not self._uses_template(settings):
            return self._recorded_candidates(settings.agent)
        try:
            roster = read_personal_agent_roster(self.runtime_paths)
        except Exception:
            logger.exception("Personal agent roster unavailable")
            return set(), True
        candidates: set[tuple[str, str]] = set()
        failed = False
        for entry in roster:
            if entry.template != settings.agent:
                continue
            # A bridge alias's join is retried for the alias, whose membership is the one that onboarded.
            candidates.add((entry.source_user_id or entry.user_id, entry.source_room_id))
            recorded, recorded_failed = self._recorded_candidates(entry.agent_name)
            candidates.update(recorded)
            failed |= recorded_failed
        return candidates, failed

    async def _backfill_candidates(self, onboarding_rooms: list[str]) -> tuple[set[tuple[str, str]], bool, set[str]]:
        """Collect lobby members without losing recorded intent when a lobby is unavailable; name the lobbies read too."""
        assert self.runtime.client is not None
        candidates: set[tuple[str, str]] = set()
        failed, read = False, set[str]()
        for room_id in filter(self.is_steward, resolve_room_aliases(onboarding_rooms, self.runtime_paths)):
            read.add(room_id)
            try:
                members = await get_room_members(self.runtime.client, room_id)
            except Exception:
                logger.exception("Personal-room backfill failed", room_id=room_id)
                failed = True
                continue
            if members is None:
                logger.error("Personal-room backfill membership unavailable", room_id=room_id)
                failed = True
                continue
            candidates.update((user_id, room_id) for user_id in members)
        return candidates, failed, read

    async def _reconcile(self) -> None:
        """Retry recorded intent and optional lobby backfill once the serving agents have synced.

        A static target must have synced before the pass starts; each user's
        own agent from a template is checked per candidate, which stays
        pending until that agent has synced.
        """
        revision = self._config_revision
        settings = self.runtime.config.personal_rooms
        stewarded = self._stewarded_onboarding_rooms()
        if self._settled() or not (stewarded or self._retry_candidates) or settings is None:
            return
        if not self._reconciliation_ready(settings):
            return
        self._held_through_pass = stewarded
        candidates, failed = await asyncio.to_thread(self._recorded_intent, settings)
        if settings.backfill:
            backfill, backfill_failed, read = await self._backfill_candidates(settings.onboarding_rooms)
            candidates.update(backfill)
            failed |= backfill_failed
            stewarded &= read
        # An onboarding room that another bot stewards is that bot's to read and settle, but not a trigger this bot took.
        candidates = {candidate for candidate in candidates if self.is_steward(candidate[1])}
        # So this pass settles only the rooms it stewarded throughout; one it lost meanwhile is owed a pass on takeover.
        stewarded &= self._stewarded_onboarding_rooms()
        candidates.update(self._retry_candidates)
        if not failed:
            # Forget what requesters whose intent is gone last reported.
            self._roster_mismatches = {key: seen for key, seen in self._roster_mismatches.items() if key in candidates}
            self._failure_streaks = {key: seen for key, seen in self._failure_streaks.items() if key in candidates}
            self._pending_grants = {key: seen for key, seen in self._pending_grants.items() if key in candidates}
            self._membership_changed &= candidates
        for candidate in sorted(candidates - self._completed_candidates):
            if revision != self._config_revision:
                return
            if not await self._reconcile_candidate(candidate, revision):
                failed = True
        # A live trigger that failed during this pass is still owed a retry, and a pass for retries alone read no lobby.
        stewarded &= self._held_through_pass
        if stewarded and not failed and not self._retry_candidates and revision == self._config_revision:
            self._reconciled, self._reconciled_rooms = True, stewarded

    async def _reconcile_candidate(self, candidate: tuple[str, str], revision: int) -> bool:
        """Retry one candidate when due or nudged; False leaves it pending."""
        previous = self._candidate_backoff.get(candidate)
        if previous is not None and monotonic() < previous.retry_at and candidate not in self._membership_changed:
            return False
        # A change during this attempt may come after the state it reads, so it marks the candidate again.
        self._membership_changed.discard(candidate)
        user_id, room_id = candidate
        reinvite_departed_owner = self._retry_candidates.get(candidate, False)
        changed: set[str] = set()
        self._changes_during_attempt = changed
        try:
            await self._onboard(user_id, room_id, reinvite_departed_owner=reinvite_departed_owner)
        except _TargetPendingError:
            # The user's own agent is starting; its first sync asks for the next pass.
            return False
        except PersonalRoomMembershipPendingError as error:
            # Like an agent still starting, this is an outstanding dependency. The grant owner logs failed reads.
            self._wait_for_grant(candidate, error, revision)
            return False
        except Exception as error:
            backoff = _next_backoff(previous)
            if revision == self._config_revision:
                self._candidate_backoff[candidate] = backoff
            streak = self._failure_streaks.get(candidate, _FailureStreak(0, frozenset(), frozenset()))
            failures = streak.failures + 1
            new_error = type(error) not in streak.error_types
            # A roster mismatch waits for a person and never logs an error; from the threshold on, each other kind
            # of error logs one error, and its repeats stay warnings.
            persistent = (
                not isinstance(error, PersonalRoomRosterMismatchError)
                and failures >= _RECONCILIATION_ERROR_FAILURES
                and type(error) not in streak.logged_error_types
            )
            self._failure_streaks[candidate] = _FailureStreak(
                failures,
                streak.error_types | {type(error)},
                streak.logged_error_types | {type(error)} if persistent else streak.logged_error_types,
            )
            retry = {"attempt": failures, "retry_in_seconds": backoff.delay_seconds}
            if isinstance(error, PersonalRoomRosterMismatchError):
                # Expected until a person changes the room, so no traceback, and a warning only when the members change.
                mismatch = (error.room_id, error.unexpected_user_ids)
                unchanged = self._roster_mismatches.get(candidate) == mismatch
                self._roster_mismatches[candidate] = mismatch
                (logger.debug if unchanged else logger.warning)(
                    "Personal-room imported roster has unattested members",
                    user_id=user_id,
                    room_id=room_id,
                    personal_room_id=error.room_id,
                    unexpected_user_ids=error.unexpected_user_ids,
                    **retry,
                )
                if error.room_id in changed:
                    # The room changed while this attempt read it, possibly before the observing bot knew it was this room.
                    self._retry_at_once({candidate})
            else:
                (logger.error if persistent else logger.warning)(
                    "Personal-room reconciliation failed",
                    user_id=user_id,
                    room_id=room_id,
                    error_type=type(error).__name__,
                    error=str(error),
                    exc_info=new_error,
                    **retry,
                )
            return False
        finally:
            self._changes_during_attempt = None
        self._roster_mismatches.pop(candidate, None)
        self._end_failure_streak(candidate)
        # Its own owner invite comes back as a change, and the attempt already validated the room after it.
        self._membership_changed.discard(candidate)
        if revision == self._config_revision:
            self._candidate_backoff.pop(candidate, None)
            # A live trigger can fail during this attempt and ask for a re-invite it did not carry.
            if self._settle_retry(candidate, reinvite_departed_owner=reinvite_departed_owner):
                self._completed_candidates.add(candidate)
        return True

    def _end_failure_streak(self, candidate: tuple[str, str]) -> None:
        """Say once that a candidate whose reconciliation failed has succeeded, so a later failure counts anew."""
        streak = self._failure_streaks.pop(candidate, None)
        if streak is not None:
            user_id, room_id = candidate
            logger.info(
                "Personal-room reconciliation recovered",
                user_id=user_id,
                room_id=room_id,
                failed_attempts=streak.failures,
            )

    def retained_room_ids(self) -> set[str]:
        """Return recorded rejoin authority, including when provisioning is disabled."""
        client = self.runtime.client
        return retained_personal_rooms(
            self.runtime_paths,
            self.agent_name,
            user_id=client.user_id if client is not None else None,
        )

    async def cleanup_exclusions(self) -> set[str]:
        """Protect interrupted creates conservatively without granting rejoin authority."""
        client = self.runtime.client
        if client is None:
            msg = "Matrix client is not ready for personal-room retention"
            raise RuntimeError(msg)
        return await personal_room_cleanup_exclusions(client, self.runtime_paths, self.agent_name)
