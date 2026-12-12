"""Run each agent's enabled automations on their cron schedules.

A shared agent's automations maintain its one workspace; a private agent's run once for each requester whose private
instance the primary recorded an owner for, in that requester's personal room and as that requester.
A generated personal agent with no configured destination uses its recorded owner's personal room and identity.
At a due time the automation's check runs off the event loop; when it returns a prompt, the agent posts it in its
room as a hook-dispatched message, like a todo poke, so the agent answers it with a normal visible run.
When that run's response is final, or after an hour without one, the prompt's continuation runs off the loop and
returns the next prompt or the notice that ends the chain.
The automations of one agent, or of one private instance, do not fire while one of their chains is active.
The runner persists the threads it starts so their exports are not read back as conversations.
A recovered reply can settle its audit entry, but a restart does not resume the automation's continuation.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from croniter import croniter

from mindroom.agent_activity.models import AUTOMATION_RUN_FALLBACK_MS, now_ms
from mindroom.agent_activity.recorder import (
    ActivityContext,
    expire_automation_activity,
    reconcile_delivered_automation_activity,
    record_activity,
    settle_activity,
    settle_recovered_automation_activity,
)
from mindroom.authorization import is_sender_allowed_for_agent_reply_in_room
from mindroom.automations.steps import AUTOMATION_HOOK_PREFIX, Ask, AutomationContext, Done
from mindroom.automations.threads import automations_tracking_root, record_automation_thread
from mindroom.background_tasks import SupervisedLoop, create_background_task
from mindroom.config.automations import PluginAutomation
from mindroom.config.resolution import agent_automations, memory_backend
from mindroom.constants import ORIGINAL_SENDER_KEY, PER_FIRE_THREAD_ROOT_KEY, SKIP_MENTIONS_KEY, primary_records_dir
from mindroom.logging_config import get_logger
from mindroom.matrix.client_room_admin import get_room_members
from mindroom.matrix.personal_room_store import personal_room_record_path, read_personal_room
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.state import resolve_room_id
from mindroom.matrix_content_keys import SCHEDULED_MODEL_KEY
from mindroom.requester_identity import (
    agent_instances,
    is_human_requester_id,
    mindroom_user_id,
    resolve_human_requester_alias,
)
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.thread_summary.notices import ThreadSummaryWriteError, set_manual_thread_summary
from mindroom.thread_tags import RESOLVED_THREAD_TAG, set_thread_tag
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.automations.registry import AutomationDefinition
    from mindroom.bot import AgentBot
    from mindroom.config.automations import Automation
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["AutomationRunner"]

# One agent's state that automations maintain: the agent and, for a private agent, the requester whose instance it is.
type _Instance = tuple[str, str | None]

logger = get_logger(__name__)

_RUN_FALLBACK = timedelta(milliseconds=AUTOMATION_RUN_FALLBACK_MS)
_MAX_SLEEP_SECONDS = 60.0
# Every thread an automation starts carries this tag, so its runs can be found and filtered.
_AUTOMATION_THREAD_TAG = "automation"


@dataclass(frozen=True)
class _Chain:
    """One automation's run of prompts for one agent or private instance, from its check until its last step."""

    key: str
    instance: _Instance
    # The authority the check and prompt use. An owner's generated agent still has just one workspace and schedule.
    requester_id: str | None
    settings: Automation
    room_id: str

    @property
    def agent_name(self) -> str:
        """Return the agent whose automation is running."""
        return self.instance[0]

    @property
    def uses_personal_default(self) -> bool:
        """Whether this single-workspace instance is running as its generated agent's owner."""
        return self.instance[1] is None and self.requester_id is not None

    @property
    def hook_source(self) -> str:
        """Return the hook source the chain's messages carry, which marks the turns they start as automation turns."""
        return f"{AUTOMATION_HOOK_PREFIX}{self.settings.name}"


@dataclass(frozen=True)
class _PendingRun:
    """A posted prompt whose run has not ended yet."""

    chain: _Chain
    thread_id: str
    ask: Ask
    deadline: datetime
    event_id: str
    started_ms: int


def _next_time(cron: str, now: datetime, timezone: str) -> datetime:
    local_now = now.astimezone(ZoneInfo(timezone))
    return croniter(cron, local_now).get_next(datetime).astimezone(UTC)


def _key(instance: _Instance, automation_name: str) -> str:
    agent_name, requester_id = instance
    key = f"{agent_name}:{automation_name}"
    return key if requester_id is None else f"{key}:{requester_id}"


def _instances(config: Config, runtime_paths: RuntimePaths) -> list[_Instance]:
    """Return what every agent with automations maintains: a shared agent's own state, or each private instance."""
    return agent_instances(
        config,
        runtime_paths,
        [agent_name for agent_name in config.agents if agent_automations(config, agent_name)],
    )


def _run_requester(config: Config, instance: _Instance, room: str | None) -> str | None:
    """Use the generated agent's owner only when falling back to the personal room as the default destination."""
    agent_name, requester_id = instance
    if requester_id is not None or room is not None or config.get_agent(agent_name).rooms:
        return requester_id
    personal = config.personal_agent_instance(agent_name)
    return personal.user_id if personal is not None else None


def _room_id(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    requester_id: str | None,
    room: str | None,
) -> str | None:
    """Return where the instance's prompts go: the configured room, or the requester's personal room with the agent."""
    if requester_id is not None:
        # Replies quote the requester's private files, so they go to the requester's personal room, never a shared one.
        record = read_personal_room(personal_room_record_path(runtime_paths, agent_name, requester_id))
        return record.room_id if record is not None else None
    rooms = config.get_agent(agent_name).rooms
    room_key = room if room is not None else (rooms[0] if rooms else None)
    if room_key is None:
        return None
    room_id = resolve_room_id(room_key, runtime_paths)
    return room_id if room_id.startswith("!") else None


def _state_dir(runtime_paths: RuntimePaths, chain: _Chain, state_root: Path) -> Path:
    if chain.instance[1] is None:
        return automations_tracking_root(runtime_paths) / chain.agent_name
    # Keyed by the instance's canonical state root, below the tracking directory that no worker mounts.
    return primary_records_dir(state_root, runtime_paths) / "automations"


def _check(
    config: Config,
    runtime_paths: RuntimePaths,
    chain: _Chain,
    definition: AutomationDefinition,
) -> Ask | None:
    """Run one automation's check; raises ``OSError`` or ``ValueError`` when it cannot read what it checks."""
    agent_name, automation = chain.agent_name, chain.settings
    if definition.requires_file_memory and memory_backend(config, agent_name) != "file":
        logger.warning(
            "Automation needs file memory; skipped",
            agent=agent_name,
            automation=automation.name,
            requester=chain.requester_id,
        )
        return None
    # Use the same requester for the check and the dispatched turn to resolve the same workspace and credentials.
    identity = (
        None
        if chain.requester_id is None
        else build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=chain.requester_id,
        )
    )
    runtime = resolve_agent_runtime(agent_name, config, runtime_paths, execution_identity=identity)
    context = AutomationContext(
        agent_name=agent_name,
        config=config,
        runtime_paths=runtime_paths,
        entry=automation,
        # Each check gets its own copies, so nothing it changes reaches the config or a later check.
        options=MappingProxyType(deepcopy(automation.options) if isinstance(automation, PluginAutomation) else {}),
        settings=MappingProxyType(deepcopy(dict(definition.settings))),
        requester_id=chain.requester_id,
        execution_identity=identity,
        workspace=runtime.workspace.root,
        state_dir=_state_dir(runtime_paths, chain, runtime.state_root),
    )
    return definition.check(context)


async def _cancel_and_join(tasks: set[asyncio.Task[None]]) -> None:
    """Cancel automation work only after it can run its release or settlement finally block."""
    while pending := tuple(tasks):
        await asyncio.sleep(0)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


@dataclass
class AutomationRunner:
    """Own the automation schedule loop, the prompts it posts, and the steps that follow their runs."""

    name = "automations"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    # The automations the active plugin snapshot provides, beside the built-ins, by name.
    definition_provider: Callable[[str], AutomationDefinition | None]
    # Who may use which agent, which a requester must still pass before a run on their behalf.
    agent_reply_memberships: AgentReplyMembershipIndex
    # Each automation's (cron, timezone) and the next time it is due, recomputed when either changes.
    _next_due: dict[str, tuple[tuple[str, str], datetime]] = field(default_factory=dict, init=False)
    # Agents and private instances with an automation between its check and the end of its chain; their automations
    # never overlap, because each one's run can change the memory files the other measures or applies to.
    _active: set[_Instance] = field(default_factory=set, init=False)
    _pending: dict[str, _PendingRun] = field(default_factory=dict, init=False)
    _firings: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    _continuations: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _loop: SupervisedLoop = field(init=False)

    def __post_init__(self) -> None:
        """Create the supervised schedule loop."""
        self._loop = SupervisedLoop("automation_runner", self._run)

    async def sync(self, config: Config) -> None:  # noqa: ARG002 - each tick reads the active config
        """Start the schedule loop once."""
        self._loop.start()

    async def stop(self) -> None:
        """Stop scheduling and join initial firings before the bots they borrow stop."""
        await self._loop.stop()
        await _cancel_and_join(self._firings)

    async def drain_continuations(self) -> None:
        """Cancel and join continuation tasks while the activity recorder still accepts settlements."""
        await self.stop()
        await _cancel_and_join(self._continuations)

    def response_finished(self, source_event_ids: Sequence[str], *, succeeded: bool) -> None:
        """Continue a live automation or settle its audit entry after recovery."""
        for event_id in source_event_ids:
            if (pending := self._pending.pop(event_id, None)) is not None:
                self._continue(pending, succeeded=succeeded, timed_out=False)
            else:
                # A recovered reply has no pending chain. Ordinary replies have no matching row to settle.
                settle_recovered_automation_activity(
                    self.runtime_paths,
                    event_id,
                    "completed" if succeeded else "failed",
                    "Automation run",
                )

    async def reconcile_delivered_responses(
        self,
        agent_name: str,
        acknowledged_outcomes: Callable[[tuple[str, ...]], Awaitable[dict[str, bool]]],
    ) -> None:
        """Reconcile the audit after delivery recovery, without resuming any chain."""
        await reconcile_delivered_automation_activity(self.runtime_paths, agent_name, acknowledged_outcomes)

    async def _tick(self, now: datetime) -> None:
        """Fire every automation that is due at ``now`` and continue prompts whose run never reported back."""
        config = self.config_provider()
        instances = await asyncio.to_thread(_instances, config, self.runtime_paths)
        enabled: set[str] = set()
        # ``now`` is the loop's clock; prompts measure their hour on it from the moment they are delivered.
        clock_offset = now - datetime.now(UTC)
        for instance in instances:
            agent_name, _requester_id = instance
            resolved = config.resolve_agent(agent_name)
            timezone = resolved.timezone
            for automation in resolved.automations:
                key = _key(instance, automation.name)
                enabled.add(key)
                schedule = (automation.cron, timezone)
                scheduled, due = self._next_due.get(key, (("", ""), now))
                if scheduled != schedule:
                    self._next_due[key] = (schedule, _next_time(automation.cron, now, timezone))
                elif due <= now and instance not in self._active:
                    self._next_due[key] = (schedule, _next_time(automation.cron, now, timezone))
                    self._active.add(instance)
                    task = create_background_task(
                        self._fire(config, instance, automation, key, clock_offset),
                        name=f"automation:{key}",
                    )
                    self._firings.add(task)
                    task.add_done_callback(self._firings.discard)
        for key in set(self._next_due) - enabled:
            del self._next_due[key]
        timestamp_ms = int(now.timestamp() * 1000)
        for event_id, pending in list(self._pending.items()):
            if pending.deadline <= now:
                del self._pending[event_id]
                # A timeout is terminal before its asynchronous follow-up runs.
                settle_activity(
                    self.runtime_paths,
                    "automation",
                    (event_id,),
                    "failed",
                    "Automation run",
                    raw_status="expired",
                    duration_ms=max(0, timestamp_ms - pending.started_ms),
                )
                self._continue(pending, succeeded=False, timed_out=True)
        expire_automation_activity(
            self.runtime_paths,
            updated_at_ms=timestamp_ms,
            cutoff_ms=timestamp_ms - AUTOMATION_RUN_FALLBACK_MS,
        )

    def _continue(self, pending: _PendingRun, *, succeeded: bool, timed_out: bool) -> None:
        task = create_background_task(
            self._advance(pending, succeeded=succeeded, timed_out=timed_out),
            name=f"automation_step:{pending.chain.key}",
        )
        self._continuations.add(task)
        task.add_done_callback(self._continuations.discard)

    def _release(self, instance: _Instance) -> None:
        self._active.discard(instance)
        # The instance is free again, so an automation held while a chain was active may be due now.
        self._wake.set()

    async def _run(self) -> None:
        while True:
            now = datetime.now(UTC)
            # Cleared before ticking, so a chain the tick ends still wakes the next pass.
            self._wake.clear()
            await self._tick(now)
            deadlines = [due for _schedule, due in self._next_due.values()] + [
                p.deadline for p in self._pending.values()
            ]
            # A held automation keeps its past due time; ending its chain wakes the loop instead.
            # Keep ticking without deadlines to expire prompts that survived a restart.
            sleep = min([_MAX_SLEEP_SECONDS, *((d - now).total_seconds() for d in deadlines if d > now)])
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=max(sleep, 1.0))
            except TimeoutError:
                continue

    async def _fire(
        self,
        config: Config,
        instance: _Instance,
        automation: Automation,
        key: str,
        clock_offset: timedelta,
    ) -> None:
        agent_name = instance[0]
        posted = False
        try:
            requester_id = _run_requester(config, instance, automation.room)
            room_id = await asyncio.to_thread(
                _room_id,
                config,
                self.runtime_paths,
                agent_name,
                requester_id,
                automation.room,
            )
            if room_id is None and requester_id is not None:
                # A requester who never got a personal room is a normal state, not a misconfiguration.
                logger.info(
                    "Automation requester has no personal room; skipped",
                    agent=agent_name,
                    automation=automation.name,
                    requester=requester_id,
                )
                return
            if room_id is None:
                logger.warning("Automation has no room to post in", agent=agent_name, automation=automation.name)
                return
            bot = self.bot_provider(agent_name)
            if bot is None:
                logger.warning(
                    "Automation agent is not running",
                    agent=agent_name,
                    automation=automation.name,
                    requester=requester_id,
                )
                return
            chain = _Chain(key, instance, requester_id, automation, room_id)
            if not await self._requester_can_run(config, bot, chain):
                logger.info(
                    "Automation requester cannot run in this room; skipped",
                    agent=agent_name,
                    automation=automation.name,
                    requester=requester_id,
                )
                return
            if (definition := self.definition_provider(automation.name)) is None:
                logger.warning(
                    "Automation is not provided by any loaded plugin",
                    agent=agent_name,
                    automation=automation.name,
                    requester=requester_id,
                )
                return
            started = now_ms()
            try:
                step = await asyncio.to_thread(_check, config, self.runtime_paths, chain, definition)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Automation check failed",
                    agent=agent_name,
                    automation=automation.name,
                    requester=requester_id,
                    error=str(exc),
                )
                self._record_pre_post_failure(config, chain, started)
                await self._notify(bot, chain, None, f"⚠️ The {automation.name} automation could not run: {exc}")
                return
            if step is not None:
                posted = await self._post(config, bot, chain, None, step, clock_offset)
                if not posted:
                    self._record_pre_post_failure(config, chain, started)
        finally:
            if not posted:
                self._release(instance)

    async def _advance(self, pending: _PendingRun, *, succeeded: bool, timed_out: bool) -> None:
        """Run the continuation of a prompt whose run ended, then post its next prompt or its notice."""
        chain = pending.chain
        posted = False
        failed = not succeeded
        try:
            config = self.config_provider()
            if pending.ask.then is None:
                return
            bot = self.bot_provider(chain.agent_name)
            if bot is None or (
                chain.uses_personal_default and not await self._can_continue_in_personal_room(config, bot, chain)
            ):
                failed = True
                return
            name = chain.settings.name
            try:
                step = await asyncio.to_thread(pending.ask.then, config, pending.thread_id, timed_out)
            except (OSError, ValueError) as exc:
                failed = True
                logger.warning(
                    "Automation step failed",
                    agent=chain.agent_name,
                    automation=name,
                    requester=chain.requester_id,
                    error=str(exc),
                )
                await self._notify(bot, chain, pending.thread_id, f"⚠️ The {name} automation could not finish: {exc}")
                return
            if isinstance(step, Done):
                if step.on_loop is not None:
                    step.on_loop()
                notice_event = await self._notify(bot, chain, pending.thread_id, step.notice)
                failed = failed or notice_event is None
                for thread_id in step.resolve:
                    await self._tag_thread(bot, chain, thread_id, RESOLVED_THREAD_TAG)
                return
            posted = await self._post(config, bot, chain, pending.thread_id, step, timedelta(0))
            failed = failed or not posted
        except BaseException:
            failed = True
            raise
        finally:
            if not timed_out:
                settle_activity(
                    self.runtime_paths,
                    "automation",
                    (pending.event_id,),
                    "failed" if failed else "completed",
                    "Automation run",
                    duration_ms=max(0, now_ms() - pending.started_ms),
                )
            if not posted:
                self._release(chain.instance)

    def _record_pre_post_failure(self, config: Config, chain: _Chain, started: int) -> None:
        record_activity(
            config,
            self.runtime_paths,
            ActivityContext(chain.agent_name, chain.requester_id, chain.room_id),
            "automation",
            (chain.key, str(started)),
            "failed",
            "Automation run",
            timestamp_ms=started,
            duration_ms=max(0, now_ms() - started),
        )

    async def _requester_can_run(self, config: Config, bot: AgentBot, chain: _Chain) -> bool:
        requester_id = chain.requester_id
        if requester_id is None:
            return True
        # Unresolved reply access counts as no, even if both parties are joined to the room.
        if not is_sender_allowed_for_agent_reply_in_room(
            requester_id,
            chain.agent_name,
            config,
            chain.room_id,
            self.runtime_paths,
            self.agent_reply_memberships,
        ):
            return False
        if not chain.uses_personal_default:
            return True
        client = bot.client
        if (
            client is None
            or not is_human_requester_id(requester_id, config, self.runtime_paths)
            or resolve_human_requester_alias(requester_id, config, self.runtime_paths) != requester_id
        ):
            return False
        # The record pins the room, but neither it nor an explicit reply grant proves current membership.
        members = await get_room_members(client, chain.room_id)
        return members is not None and {requester_id, client.user_id} <= members

    async def _can_continue_in_personal_room(self, config: Config, bot: AgentBot, chain: _Chain) -> bool:
        personal = config.personal_agent_instance(chain.agent_name)
        if personal is None or personal.user_id != chain.requester_id:
            return False
        room_id = await asyncio.to_thread(
            _room_id,
            config,
            self.runtime_paths,
            chain.agent_name,
            chain.requester_id,
            None,
        )
        return room_id == chain.room_id and await self._requester_can_run(config, bot, chain)

    async def _notify(self, bot: AgentBot, chain: _Chain, thread_id: str | None, text: str) -> str | None:
        """Post a notice without starting a run, and return its event ID if delivered."""
        return await bot.hook_context.send_message(
            chain.room_id,
            text,
            thread_id,
            chain.hook_source,
            {SKIP_MENTIONS_KEY: True},
        )

    async def _post(
        self,
        config: Config,
        bot: AgentBot,
        chain: _Chain,
        thread_id: str | None,
        ask: Ask,
        clock_offset: timedelta,
    ) -> bool:
        """Post ``ask`` and wait for its run; return whether it was posted."""
        target_thread = None if ask.new_thread else thread_id
        event_id = await self._post_mention(config, bot, chain, ask.text, target_thread)
        if event_id is None:
            return False
        thread = event_id if target_thread is None else target_thread
        # The run's hour starts once the prompt is delivered, however long the wait, the check, or the send took.
        delivered = datetime.now(UTC) + clock_offset
        pending = _PendingRun(chain, thread, ask, delivered + _RUN_FALLBACK, event_id, now_ms())
        self._pending[event_id] = pending
        # Record the confirmed send before yielding to any cancellable thread bookkeeping.
        record_activity(
            config,
            self.runtime_paths,
            ActivityContext(chain.agent_name, chain.requester_id, chain.room_id, pending.thread_id, pending.event_id),
            "automation",
            (pending.event_id,),
            "running",
            "Automation run",
            timestamp_ms=pending.started_ms,
        )
        self._wake.set()
        if target_thread is None:
            try:
                await asyncio.to_thread(record_automation_thread, self.runtime_paths, event_id)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Automation could not record its thread",
                    agent=chain.agent_name,
                    requester=chain.requester_id,
                    error=str(exc),
                )
            await self._tag_thread(bot, chain, event_id, _AUTOMATION_THREAD_TAG)
        if ask.summary is not None:
            await self._set_summary(config, bot, chain, thread, ask.summary)
        logger.info(
            "Automation prompt posted",
            agent=chain.agent_name,
            automation=chain.settings.name,
            requester=chain.requester_id,
            new_thread=ask.new_thread,
        )
        return True

    async def _set_summary(self, config: Config, bot: AgentBot, chain: _Chain, thread_id: str, summary: str) -> None:
        """Pin ``summary`` as the title of a prompt's thread."""
        if bot.client is None:
            return
        try:
            await set_manual_thread_summary(
                bot.client,
                chain.room_id,
                thread_id,
                summary,
                provenance=SYSTEM_OUTPUT,
                config=config,
                runtime_paths=self.runtime_paths,
                conversation_reader=bot.conversation_reader,
                entity_name=chain.agent_name,
                membership_index=self.agent_reply_memberships,
            )
        except ThreadSummaryWriteError as exc:
            logger.warning(
                "Automation could not set its thread summary",
                agent=chain.agent_name,
                requester=chain.requester_id,
                error=str(exc),
            )

    async def _tag_thread(self, bot: AgentBot, chain: _Chain, thread_id: str, tag: str) -> None:
        """Add ``tag`` to one of a chain's threads."""
        if bot.client is None:
            return
        try:
            await set_thread_tag(bot.client, chain.room_id, thread_id, tag, set_by=bot.client.user_id)
        # Tagging is best effort: a refused write or a failed request must not undo a prompt that was already posted.
        except Exception as exc:
            logger.warning(
                "Automation could not tag its thread",
                agent=chain.agent_name,
                requester=chain.requester_id,
                tag=tag,
                error=str(exc),
            )

    async def _post_mention(
        self,
        config: Config,
        bot: AgentBot,
        chain: _Chain,
        text: str,
        thread_id: str | None,
    ) -> str | None:
        """Post the prompt mentioning the agent so it answers with a normal run, and return the event ID."""
        # The prompt owns its thread, or answers in its chain's thread, and the session that goes with it, even for an
        # agent in room thread mode.
        extra_content: dict[str, str | bool] = {PER_FIRE_THREAD_ROOT_KEY: True}
        # A requester-bound check's message runs as the same requester, so the turn resolves their files and applies
        # their access and budget. Otherwise it runs as MindRoom's internal user, like a requester-less todo poke.
        original_sender = chain.requester_id or mindroom_user_id(config, self.runtime_paths)
        if original_sender is not None:
            extra_content[ORIGINAL_SENDER_KEY] = original_sender
        if chain.settings.model is not None:
            extra_content[SCHEDULED_MODEL_KEY] = chain.settings.model
        return await bot.hook_context.send_message(
            chain.room_id,
            # Only a mentioned agent answers a message in a room with other responders.
            f"@{chain.agent_name} {text}",
            thread_id,
            chain.hook_source,
            extra_content,
            trigger_dispatch=True,
        )
