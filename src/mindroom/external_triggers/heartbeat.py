"""Notify trigger owners when a monitored reusable trigger goes quiet."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mindroom.authorization import is_sender_allowed_for_agent_reply_in_room
from mindroom.background_tasks import SupervisedLoop
from mindroom.external_triggers.executor import (
    is_external_trigger_owner_joined_target_room,
    post_external_trigger_notice,
)
from mindroom.external_triggers.store import (
    ExternalTriggerStore,
    ExternalTriggerStoreError,
    heartbeat_activity_anchor,
    heartbeat_grace_seconds,
    last_heartbeat_or_delivery_at,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.external_triggers.store import ExternalTriggerRecord


class ExternalTriggerHeartbeatMonitor:
    """Post one notice per quiet period to the currently authorized trigger target."""

    name = "external_trigger_heartbeat"

    def __init__(
        self,
        *,
        runtime_paths: RuntimePaths,
        api_enabled: bool,
        config_provider: Callable[[], Config],
        bots: Callable[[], Mapping[str, AgentBot]],
        memberships: AgentReplyMembershipIndex,
        check_interval_seconds: float = 15.0,
    ) -> None:
        self._runtime_paths = runtime_paths
        self._store = (
            ExternalTriggerStore(runtime_paths)
            if api_enabled and runtime_paths.control_state_root is not None
            else None
        )
        self._config_provider = config_provider
        self._bots = bots
        self._memberships = memberships
        self._check_interval_seconds = check_interval_seconds
        self._loop = SupervisedLoop(self.name, self._run)
        self._started_at: int | None = None

    async def sync(self, config: Config) -> None:
        """Run the monitor only when API ingress, the store, and policy are available."""
        if self._store is None or not config.external_trigger_policy.enabled:
            await self.stop()
        elif not self._loop.running:
            self._started_at = int(time.time())
            self._loop.start()

    async def stop(self) -> None:
        """Stop checking triggers and wait for the loop to exit."""
        self._started_at = None
        await self._loop.stop()

    async def _run(self) -> None:
        while True:
            await self.check_once()
            await asyncio.sleep(self._check_interval_seconds)

    async def check_once(self, *, now: int | None = None) -> int:
        """Post notices for triggers past their heartbeat deadline and return the number posted."""
        store = self._store
        if store is None or not self._config_provider().external_trigger_policy.enabled:
            return 0
        current_time = int(time.time()) if now is None else now
        started_at = self._started_at
        posted = 0
        for record in await asyncio.to_thread(store.list_records):
            interval = record.heartbeat_interval_seconds
            if not record.enabled or record.delivery_mode != "reusable" or interval is None:
                continue
            anchor = heartbeat_activity_anchor(record)
            window_start = anchor if started_at is None else max(anchor, started_at)
            deadline = window_start + interval + heartbeat_grace_seconds(interval)
            if record.heartbeat_alerted_at is not None or current_time < deadline:
                continue
            config = self._config_provider()
            if not config.external_trigger_policy.enabled:
                break
            if await self._post_if_still_quiet(store, record, anchor, config):
                await asyncio.to_thread(
                    store.mark_heartbeat_alerted,
                    record.trigger_id,
                    expected_uid=record.uid,
                    expected_anchor=anchor,
                    alerted_at=current_time,
                )
                posted += 1
        return posted

    async def _post_if_still_quiet(
        self,
        store: ExternalTriggerStore,
        record: ExternalTriggerRecord,
        anchor: int,
        config: Config,
    ) -> bool:
        try:
            snapshot = await asyncio.to_thread(
                store.delivery_snapshot,
                record.trigger_id,
                config=config,
                config_generation=0,
            )
        except ExternalTriggerStoreError:
            return False
        if snapshot is None or not snapshot.enabled or snapshot.uid != record.uid:
            return False
        bot = self._bots().get(snapshot.target.agent)
        if bot is None or not bot.running or (client := bot.client) is None:
            return False
        if (
            not is_sender_allowed_for_agent_reply_in_room(
                snapshot.owner_user_id,
                snapshot.target.agent,
                config,
                snapshot.resolved_room_id,
                self._runtime_paths,
                self._memberships,
            )
            or await is_external_trigger_owner_joined_target_room(client, snapshot, config, self._runtime_paths)
            is not True
        ):
            return False
        latest = await asyncio.to_thread(store.get_record, record.trigger_id)
        if (
            latest is None
            or latest.uid != record.uid
            or not latest.enabled
            or latest.heartbeat_alerted_at is not None
            or heartbeat_activity_anchor(latest) != anchor
            or latest.heartbeat_interval_seconds != record.heartbeat_interval_seconds
        ):
            return False
        last_seen = last_heartbeat_or_delivery_at(latest)
        timestamp = datetime.fromtimestamp(last_seen if last_seen is not None else anchor, tz=UTC)
        formatted = timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")
        since = f"received since armed at {formatted}" if last_seen is None else f"since {formatted}"
        event_id = await post_external_trigger_notice(
            client=client,
            snapshot=snapshot,
            text=f"⚠️ Trigger `{latest.trigger_id}` has gone quiet: no heartbeat {since}.",
            conversation_reader=bot.conversation_reader,
            transaction_id=f"mindroom-heartbeat-quiet:{latest.uid}:{anchor}",
        )
        return event_id is not None
