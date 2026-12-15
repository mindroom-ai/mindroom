"""Native todo auto-poke runtime binding for the orchestrator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import nio

from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_responder
from mindroom.background_tasks import SupervisedLoop, run_coroutine_until_complete
from mindroom.constants import ORIGINAL_SENDER_KEY
from mindroom.custom_tools.todo_poke import (
    ThreadHumanActivity,
    TodoPokeDeliveryUnavailableError,
    TodoPokeDeps,
    TodoPokeRequesterKind,
    TodoPokeWorker,
    todo_poke_policy,
)
from mindroom.custom_tools.todo_state import read_json, todo_turn_restrictions, todos_path
from mindroom.custom_tools.todo_state import state_root as todo_state_root
from mindroom.entity_resolution import (
    MissingManagedEntityAccountError,
    current_internal_sender_ids,
    persisted_bot_user_ids,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.client_room_admin import get_joined_rooms
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix_content_keys import SCHEDULED_TASK_EVENT_TYPES, TODO_POKE_CONTENT_KEY, is_member_notification
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.requester_identity import is_human_requester_id, mindroom_user_id
from mindroom.scheduling.tasks import pending_schedule_thread_ids_from_state
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.thread_workflow import suppressed_lifecycle_thread_ids

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.custom_tools.todo_poke import MessageCursor
    from mindroom.event_journal.models import ConversationCursor

__all__ = ["TodoPokeRuntimeCoordinator"]

logger = get_logger(__name__)
_HUMAN_ACTIVITY_WINDOW_MESSAGES = 50
_POKE_SEARCH_CLOCK_SKEW_MS = 60_000


@dataclass
class TodoPokeRuntimeCoordinator:
    """Own the todo poke worker lifecycle and its orchestrator-facing adapters."""

    name = "todo_poke"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    agent_reply_memberships: AgentReplyMembershipIndex
    _loop: SupervisedLoop = field(init=False)

    def __post_init__(self) -> None:
        """Create the supervised worker loop."""
        self._loop = SupervisedLoop("todo_poke_worker", self._run_worker)

    async def sync(self, config: Config) -> None:  # noqa: ARG002 - the runtime env enables pokes, not the config
        """Start or stop the todo poke worker from runtime env policy."""
        if todo_poke_policy(self.runtime_paths).interval_seconds == 0:
            await self.stop()
            return
        self._loop.start()

    async def stop(self) -> None:
        """Stop the todo poke worker once its scan in progress finishes."""
        await self._loop.stop()

    async def _run_worker(self) -> None:
        worker = TodoPokeWorker(
            policy=todo_poke_policy(self.runtime_paths),
            deps=TodoPokeDeps(
                state_root=todo_state_root(self.runtime_paths),
                suppressed_threads_query=self._suppressed_threads_query,
                thread_activity_query=self._thread_activity_query,
                idle_check=self._agent_is_idle,
                sender=self._send_poke,
                requester_kind=self._requester_kind,
                clock=lambda: datetime.now(UTC),
            ),
        )
        # A stop lets the scan in progress finish, so a poke it sent is recorded and never sent again.
        await run_coroutine_until_complete(worker.run(), on_cancelled=worker.stop)

    def _agent_is_idle(self, agent_name: str) -> bool:
        """Return whether an agent and its running configured teams are idle."""
        config = self.config_provider()
        if agent_name not in config.agents:
            return False

        agent_bot = self.bot_provider(agent_name)
        if agent_bot is None or not agent_bot.running or agent_bot.in_flight_response_count != 0:
            return False

        for team_name, team_config in config.teams.items():
            if agent_name not in team_config.agents:
                continue
            team_bot = self.bot_provider(team_name)
            if team_bot is not None and team_bot.running and team_bot.in_flight_response_count != 0:
                return False
        return True

    def _agent_bot(self, agent_name: str) -> AgentBot | None:
        """Return the assigned agent bot when todo poke I/O is ready."""
        agent_bot = self.bot_provider(agent_name)
        if agent_bot is None or not agent_bot.running or not agent_bot.first_sync_complete or agent_bot.client is None:
            return None
        return agent_bot

    async def _joined_agent_bot(
        self,
        room_id: str,
        agent_names: tuple[str, ...],
    ) -> AgentBot | None:
        """Return the first ready candidate with authoritative membership in the target room."""
        for agent_name in agent_names:
            agent_bot = self._agent_bot(agent_name)
            if agent_bot is None:
                continue
            client = agent_bot.client
            if client is None:
                continue
            try:
                joined_room_ids = await get_joined_rooms(client)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "todo_poke_membership_query_failed",
                    assigned_agent=agent_name,
                    room_id=room_id,
                    error=str(exc),
                    exc_info=True,
                )
                continue
            if joined_room_ids is not None and room_id in joined_room_ids:
                return agent_bot
        return None

    async def _suppressed_threads_query(
        self,
        room_id: str,
        agent_names: tuple[str, ...],
    ) -> frozenset[str | None] | None:
        """Read one room state snapshot for schedule and lifecycle suppression."""
        agent_bot = await self._joined_agent_bot(room_id, agent_names)
        if agent_bot is None or agent_bot.client is None:
            return None
        response = await read_filtered_room_state(
            agent_bot.client,
            room_id,
            (*SCHEDULED_TASK_EVENT_TYPES, THREAD_TAGS_EVENT_TYPE),
        )
        if not isinstance(response, nio.RoomGetStateResponse):
            msg = f"Failed to read room state for {room_id}: {response}"
            raise RuntimeError(msg)  # noqa: TRY004 - Matrix returned a read error response.
        return pending_schedule_thread_ids_from_state(
            room_id,
            response,
            self.runtime_paths,
        ) | suppressed_lifecycle_thread_ids(response.events, datetime.now(UTC))

    async def _thread_activity_query(
        self,
        assigned_agent: str,
        room_id: str,
        thread_id: str | None,
        last_poke_event_id: str | None,
        since_ts_ms: int,
    ) -> ThreadHumanActivity | None:
        """Find admitted human activity and the previous poke without hydrating Matrix history."""
        agent_bot = self._agent_bot(assigned_agent)
        if agent_bot is None:
            return None
        config = self.config_provider()
        former_bot_ids = persisted_bot_user_ids(self.runtime_paths)
        before: ConversationCursor | None = None
        latest_human_cursor: MessageCursor | None = None
        poke_cursor: MessageCursor | None = None
        try:
            while True:
                page = await agent_bot.conversation_reader.read(
                    room_id=room_id,
                    thread_id=thread_id,
                    limit=_HUMAN_ACTIVITY_WINDOW_MESSAGES,
                    before=before,
                    exclude_event_types=POLL_START_EVENT_TYPES,
                )
                for msg in reversed(page.messages):
                    cursor = (msg.created_ts, msg.logical_event_id)
                    if poke_cursor is None and msg.logical_event_id == last_poke_event_id:
                        poke_cursor = cursor
                    if (
                        latest_human_cursor is None
                        and not is_member_notification(msg.content)
                        and msg.sender not in former_bot_ids
                        and is_human_requester_id(msg.sender, config, self.runtime_paths)
                        and not carries_agent_authored_marker(msg.content)
                        and msg.content.get("msgtype") != "m.notice"
                        and is_sender_allowed_for_responder(
                            msg.sender,
                            assigned_agent,
                            room_id,
                            config,
                            self.runtime_paths,
                            self.agent_reply_memberships,
                            require_resolved_membership=True,
                        )
                    ):
                        latest_human_cursor = cursor
                    if latest_human_cursor is not None and (poke_cursor is not None or last_poke_event_id is None):
                        return ThreadHumanActivity(latest_human_cursor, poke_cursor)

                next_cursor = page.next_cursor
                if next_cursor is None or next_cursor == before:
                    break
                # When the poke is still missing, allow a little server-clock skew around the local delivery time.
                missing_poke = last_poke_event_id is not None and poke_cursor is None
                human_after_boundary = latest_human_cursor is not None and latest_human_cursor[0] > since_ts_ms
                grace_ms = _POKE_SEARCH_CLOCK_SKEW_MS if missing_poke and not human_after_boundary else 0
                if next_cursor.created_ts < since_ts_ms - grace_ms:
                    break
                before = next_cursor
        except ReplyMembershipPendingError:
            return None
        return ThreadHumanActivity(latest_human_cursor=latest_human_cursor, poke_cursor=poke_cursor)

    def _requester_kind(self, requester_id: str, agent_name: str, room_id: str) -> TodoPokeRequesterKind:
        """Classify a recorded todo requester for one assignee and room under the current config."""
        config = self.config_provider()
        try:
            internal_sender_ids = current_internal_sender_ids(config, self.runtime_paths)
        except MissingManagedEntityAccountError as exc:
            raise TodoPokeDeliveryUnavailableError from exc
        # Work from MindRoom's own accounts runs as the assignee's own turn once the assignee's access admits its author.
        internal = requester_id in internal_sender_ids
        # Ingress promotes only a human or configured bot-account original sender to requester; any other sender would run with the assignee's authority.
        # Other pokes act only for humans, and ingress refuses a human the assignee may not reply to, so such work would only take poke slots.
        if (
            not (internal or is_human_requester_id(requester_id, config, self.runtime_paths))
            or agent_name not in config.agents
        ):
            return TodoPokeRequesterKind.REFUSED
        try:
            allowed = is_sender_allowed_for_responder(
                requester_id,
                agent_name,
                room_id,
                config,
                self.runtime_paths,
                self.agent_reply_memberships,
                require_resolved_membership=True,
            )
        except ReplyMembershipPendingError as exc:
            # Unresolved membership is no refusal, so skip the scan without pruning this requester's dedup state.
            raise TodoPokeDeliveryUnavailableError from exc
        if not allowed:
            return TodoPokeRequesterKind.REFUSED
        return TodoPokeRequesterKind.INTERNAL if internal else TodoPokeRequesterKind.HUMAN

    async def _send_poke(
        self,
        agent_name: str,
        room_id: str,
        body: str,
        thread_id: str | None,
        requester_id: str | None,
        todo_poke_metadata: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Send one assigned-agent todo poke that enters normal dispatch as its human requester or internally."""
        config = self.config_provider()
        agent_bot = await self._joined_agent_bot(room_id, (agent_name,))
        if agent_bot is None or agent_bot.client is None:
            raise TodoPokeDeliveryUnavailableError

        # A human original sender makes the assignee apply its access policy and tool authorization to that human.
        original_sender = requester_id if requester_id is not None else mindroom_user_id(config, self.runtime_paths)
        extra_content: dict[str, Any] = {}
        if original_sender is not None:
            extra_content[ORIGINAL_SENDER_KEY] = original_sender
        if todo_poke_metadata is not None:
            extra_content[TODO_POKE_CONTENT_KEY] = dict(todo_poke_metadata)
        path = todos_path(todo_state_root(self.runtime_paths), room_id, thread_id)
        try:
            data = await asyncio.to_thread(read_json, path)
        except (OSError, ValueError) as exc:
            raise TodoPokeDeliveryUnavailableError from exc
        if not isinstance(data, dict):
            raise TodoPokeDeliveryUnavailableError
        denials = todo_turn_restrictions(data)
        return await agent_bot.hook_context.send_message(
            room_id,
            body,
            thread_id,
            "todo_poke",
            extra_content or None,
            trigger_dispatch=True,
            provenance=TurnOutput(denials) if denials.is_restricted else None,
        )
