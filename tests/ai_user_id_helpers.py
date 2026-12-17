"""Shared helpers for the AI response and response-runner test modules."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypeVar, cast
from unittest.mock import AsyncMock, MagicMock

import nio

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.bot import AgentBot
from mindroom.bot_runtime_view import RunPhase
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import (
    ROUTER_AGENT_NAME,
    RuntimePaths,
    resolve_runtime_paths,
)
from mindroom.delivery_gateway import DeliveryGateway, DeliveryGatewayDeps, SendTextRequest
from mindroom.event_journal.approval_store import ApprovalStore
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.store import EventJournalStore
from mindroom.history.session_context import resolve_bound_team_scope
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import HookContextSupport
from mindroom.hooks.ingress import IngressHookRunner
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.knowledge.utils import KnowledgeAvailabilityDetail, _KnowledgeResolution
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.message_target import MessageTarget
from mindroom.post_response_effects import PostResponseEffectsDeps, PostResponseEffectsSupport
from mindroom.reply_presentation import Segment
from mindroom.reply_scope import ReplyRuntime
from mindroom.reply_turn.locked_turn import ReplyTurnDeps
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_admission import ResponseAdmissionGate
from mindroom.response_lifecycle import ResponseHookService
from mindroom.response_payload_preparation import ResponsePayloadPreparer
from mindroom.response_sources import ResponseSources
from mindroom.streaming import StreamCompletion
from mindroom.tool_system.runtime_context import (
    ToolRuntimeSupport,
)
from tests.access_schema_support import with_current_room_member_access
from tests.reply_span_helpers import no_reply_jobs
from tests.reply_turn_helpers import runner_for
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.support.delivery import make_membership_stub
from tests.support.outbox import ignore_final_delivery_handoff
from tests.support.turn_inputs import request_envelope

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    from mindroom.knowledge.search import AgentKnowledge
    from mindroom.media_inputs import MediaInputs
    from mindroom.reply_scope import SpanSlot
    from mindroom.response_runner import ResponseRunner


T = TypeVar("T")


def _set_gateway_method(gateway: DeliveryGateway, name: str, value: T) -> T:
    object.__setattr__(gateway, name, value)
    return value


def _runtime_paths(tmp_path: Path, *, config_path: Path | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=config_path or tmp_path / "config.yaml",
        storage_path=tmp_path,
    )


def _config() -> Config:
    return with_current_room_member_access(
        Config(
            agents={"general": AgentConfig(display_name="General")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
    )


def _config_with_matrix_message() -> Config:
    config = _config()
    config.agents["general"].tools = ["matrix_message"]
    return config


def _config_with_team() -> Config:
    return with_current_room_member_access(
        Config(
            agents={"general": AgentConfig(display_name="General")},
            teams={
                "ultimate": TeamConfig(
                    display_name="Ultimate",
                    role="Coordinate the team",
                    agents=["general"],
                    mode="coordinate",
                ),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
        ),
    )


def _config_with_team_matrix_message() -> Config:
    config = _config_with_team()
    config.agents["general"].tools = ["matrix_message"]
    return config


def _metadata_config(provider: str, model_id: str) -> Config:
    return Config(
        agents={"general": AgentConfig(display_name="General")},
        models={"default": ModelConfig(provider=provider, id=model_id, context_window=200_000)},
    )


def _mark_requester_online(client: AsyncMock, user_id: str) -> None:
    """Make the homeserver report the requester as online.

    ``should_use_streaming`` asks the homeserver for presence, so this drives
    the streaming decision through its real input instead of a patch.
    """
    client.get_presence.return_value = nio.PresenceGetResponse(user_id, "online", None, True, None)


def _make_bot(
    tmp_path: Path,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str = "general",
) -> MagicMock:
    bot = MagicMock(spec=AgentBot)
    bot.logger = MagicMock()
    bot.client = AsyncMock()
    bot.client.rooms = {}
    bot.agent_name = agent_name
    bot.storage_path = tmp_path
    bot.config = config
    bot.runtime_paths = runtime_paths
    bot._knowledge_access_support = _knowledge_access_support()
    return bot


def _knowledge_access_support(
    knowledge: object | None = None,
    unavailable: dict[str, KnowledgeAvailabilityDetail] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        resolve_for_agent_async=AsyncMock(
            return_value=_KnowledgeResolution(
                knowledge=cast("AgentKnowledge | None", knowledge),
                unavailable=unavailable or {},
            ),
        ),
    )


def team_orchestrator(config: Config, runtime_paths: RuntimePaths) -> SimpleNamespace:
    """Return a stand-in orchestrator with what a team reply reads from one: config, paths, hooks, and budgets."""
    matrix_admin = object()
    knowledge_refresh_scheduler = SimpleNamespace(
        schedule_refresh=lambda _base_id: None,
        is_refreshing=lambda _base_id: False,
    )
    return SimpleNamespace(
        config=config,
        runtime_paths=runtime_paths,
        knowledge_refresh_scheduler=knowledge_refresh_scheduler,
        # An owner account whose admin the team's hooks receive, in rooms with no other bot to send or hold state.
        agent_bots={
            ROUTER_AGENT_NAME: SimpleNamespace(hook_context=SimpleNamespace(matrix_admin=lambda: matrix_admin)),
        },
        room_poster=lambda _room_id: None,
        room_steward=lambda _room_id: None,
        budgets=BudgetMonitor(runtime_paths=runtime_paths, config_provider=lambda: config),
        running_entity_names=lambda: frozenset({*config.agents, *config.teams}),
        response_admission_gate=ResponseAdmissionGate(),
    )


class _StartedReplyRuntime(ReplyRuntime):
    """A bot instance's reply records, owned from the first span on, as a started bot owns them."""

    _started: bool = False

    @asynccontextmanager
    async def span_scope(self) -> AsyncIterator[SpanSlot]:
        if not self._started:
            self._started = True
            await self.start()
        async with super().span_scope() as slot:
            yield slot


def _build_response_runner(
    bot: MagicMock,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    storage_path: Path,
    hook_registry: HookRegistry | None = None,
    history_storage: object | None = None,
    team_history_storage: object | None = None,
    message_target: MessageTarget | None = None,
    orchestrator: object | None = None,
) -> ResponseRunner:
    """Build a real response runner for one bot-shaped test double."""

    def _open_test_storage(storage: object | None) -> object:
        return storage if storage is not None else MagicMock()

    bot.matrix_id = MagicMock(full_id="@mindroom_general:localhost", domain="localhost")
    bot.orchestrator = orchestrator if orchestrator is not None else ready_runtime(config, runtime_paths)
    bot._conversation_resolver = MagicMock()
    bot._conversation_resolver.build_message_target = MagicMock(
        return_value=message_target or MessageTarget.resolve("!test:localhost", None, "$user_msg", room_mode=True),
    )
    bot._conversation_resolver.fetch_thread_history = AsyncMock(
        return_value=thread_history_result([], is_full_history=True),
    )
    bot._conversation_resolver.deps = SimpleNamespace(
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
    )
    bot._conversation_state_writer = MagicMock()
    bot._conversation_state_writer.create_storage = MagicMock(
        side_effect=lambda *_args, **kwargs: _open_test_storage(
            team_history_storage
            if isinstance(kwargs.get("scope"), HistoryScope) and kwargs["scope"].kind == "team"
            else history_storage,
        ),
    )
    bot._conversation_state_writer.apersist_response_event_id_in_session_run = AsyncMock()
    bot._conversation_state_writer.history_scope = MagicMock(
        return_value=HistoryScope(
            kind="team" if bot.agent_name in config.teams else "agent",
            scope_id=bot.agent_name,
        ),
    )

    def _team_history_scope_for_test(
        member_names: Sequence[str],
        *,
        requester_user_id: str | None = None,
    ) -> HistoryScope:
        return resolve_bound_team_scope(
            member_names=member_names,
            config=config,
            team_name=bot.agent_name,
            requester_user_id=requester_user_id,
        )

    bot._conversation_state_writer.team_history_scope = MagicMock(side_effect=_team_history_scope_for_test)
    agent_reply_memberships = AgentReplyMembershipIndex()
    runtime = SimpleNamespace(
        client=bot.client,
        config=config,
        agent_reply_memberships=agent_reply_memberships,
        orchestrator=bot.orchestrator,
        response_admission_gate=bot.orchestrator.response_admission_gate,
        runtime_started_at=0.0,
        phase=RunPhase.ACCEPTING,
    )
    hook_context = HookContextSupport(
        runtime=runtime,
        runtime_paths=runtime_paths,
        agent_name=bot.agent_name,
        hook_registry_state=HookRegistryState(hook_registry or HookRegistry.empty()),
        conversation_reader=bot.conversation_reader,
        logger=get_logger("tests.hooks"),
    )
    response_hook_service = ResponseHookService(hook_context=hook_context)
    response_hook_service._emit_cancelled_response = AsyncMock(wraps=response_hook_service._emit_cancelled_response)
    # One principal's records, as a bot's gateway and reply runtime share them.
    principal = EventJournalStore.open_sqlite(storage_path / "reply_records.db").principal(
        journal_principal_id(bot.agent_name, bot.matrix_id.full_id),
    )
    delivery_gateway = DeliveryGateway(
        DeliveryGatewayDeps(
            runtime=runtime,
            runtime_paths=runtime_paths,
            agent_name=bot.agent_name,
            logger=bot.logger,
            resolver=bot._conversation_resolver,
            response_hooks=response_hook_service,
            outbox=principal,
            turn_handoff=ignore_final_delivery_handoff,
        ),
    )
    _set_gateway_method(
        delivery_gateway,
        "deliver_stream",
        AsyncMock(
            return_value=StreamCompletion(
                span=Segment(kind="answer", text="Hello!"),
                event_id="$msg_id",
                acknowledged_body="Hello!",
                acknowledged_visible_state="visible_body",
            ),
        ),
    )
    # A durable edit reports its bound parent, not the Matrix replacement event.
    _set_gateway_method(
        delivery_gateway,
        "_edit_content",
        AsyncMock(side_effect=lambda request, _room_id, _content: DeliveredMatrixEvent(request.event_id, {})),
    )
    # A reply's placeholder is its record's first row; the homeserver names it ``$thinking``.
    bot.client.room_send = AsyncMock(return_value=nio.RoomSendResponse(event_id="$thinking", room_id="!test:localhost"))
    if not isinstance(bot.client.rooms, dict):
        bot.client.rooms = {}
    bot.client.rooms.setdefault("!test:localhost", nio.MatrixRoom("!test:localhost", "@mindroom_general:localhost"))
    record_send_text = delivery_gateway.send_text

    async def send_text(request: SendTextRequest) -> str | None:
        if request.reply_write is not None:
            return await record_send_text(request)
        return "$thinking"

    _set_gateway_method(delivery_gateway, "send_text", AsyncMock(side_effect=send_text))
    membership = make_membership_stub()
    tool_runtime = ToolRuntimeSupport(
        runtime=runtime,
        runtime_paths=runtime_paths,
        storage_path=storage_path,
        agent_name=bot.agent_name,
        matrix_id=bot.matrix_id,
        resolver=bot._conversation_resolver,
        hook_context=hook_context,
        membership=membership,
    )

    post_response_effects = PostResponseEffectsSupport(
        runtime=runtime,
        logger=bot.logger,
        runtime_paths=runtime_paths,
        conversation_reader=make_conversation_reader_mock(),
        membership=membership,
        agent_name=bot.agent_name,
    )
    bot._knowledge_access_support = _knowledge_access_support()
    approval_store = MagicMock(spec=ApprovalStore)
    approval_store.approval_continuation_for_source = AsyncMock(return_value=None)

    return runner_for(
        ReplyTurnDeps(
            runtime=runtime,
            logger=bot.logger,
            runtime_paths=runtime_paths,
            agent_name=bot.agent_name,
            matrix_full_id=bot.matrix_id.full_id,
            resolver=bot._conversation_resolver,
            tool_runtime=tool_runtime,
            knowledge_access=bot._knowledge_access_support,
            delivery_gateway=delivery_gateway,
            post_response_effects=post_response_effects,
            state_writer=bot._conversation_state_writer,
            request_preparer=ResponsePayloadPreparer(
                normalizer=MagicMock(),
                ingress_hook_runner=IngressHookRunner(hook_context=hook_context),
                ingress=bot.ingress_validator,
                agent_name=bot.agent_name,
                logger=bot.logger,
            ),
            approval_store=approval_store,
            retry_approval_sources=lambda _room_id, _source_event_ids: None,
            settle_ignored_sources=AsyncMock(),
            approval_runtime_generation="test-runtime",
            redacted_history_events=AsyncMock(return_value={}),
            replies=_StartedReplyRuntime(
                store=principal,
                entity_name=bot.agent_name,
                generation="test-runtime",
                retry_sources=lambda _room_id, _event_ids: None,
                approval_ended=lambda _ended: None,
                reply_stopped=no_reply_jobs,
            ),
        ),
    )


def _response_request(
    *,
    room_id: str = "!test:localhost",
    reply_to_event_id: str = "$user_msg",
    thread_id: str | None = None,
    prompt: str = "Hello",
    model_prompt: str | None = None,
    media: MediaInputs | None = None,
    user_id: str | None = None,
    correlation_id: str | None = None,
) -> ResponseRequest:
    """Build one response request for direct bot seam tests."""
    return ResponseRequest(
        sources=ResponseSources(
            pending_event_ids=(reply_to_event_id,),
            logical_source_event_ids=(reply_to_event_id,),
        ),
        thread_history=(),
        prompt=prompt,
        response_envelope=request_envelope(
            room_id=room_id,
            reply_to_event_id=reply_to_event_id,
            thread_id=thread_id,
            prompt=prompt,
            user_id=user_id,
        ),
        model_prompt=model_prompt,
        media=media,
        user_id=user_id,
        correlation_id=correlation_id,
    )


class _InertPostResponseEffects(PostResponseEffectsSupport):
    """Post-response support whose per-response deps carry no side effects.

    The real ``apply_post_response_effects`` still runs; every effect it guards
    on (interactive registration, memory persistence, skill review, automations, run-metadata
    linkage, thread summaries) is absent from the built deps, so tests exercise the
    lifecycle without patching the module function.
    """

    def build_deps(
        self,
        *,
        room_id: str,
        membership_turn_id: str,
        queue_memory_persistence: Callable[[], None] | None = None,
        queue_skill_review: Callable[[str], Awaitable[None]] | None = None,
        notify_response_finished: Callable[[float | None, bool], None] | None = None,
        persist_response_event_id: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> PostResponseEffectsDeps:
        del room_id, membership_turn_id, queue_memory_persistence, queue_skill_review, notify_response_finished
        del persist_response_event_id
        return PostResponseEffectsDeps(logger=self.logger)


def _install_inert_post_response_effects(coordinator: ResponseRunner) -> None:
    """Swap the post-response collaborator for the inert variant at the deps seam."""
    support = coordinator.deps.post_response_effects
    coordinator.locked.deps = replace(
        coordinator.deps,
        post_response_effects=_InertPostResponseEffects(
            runtime=support.runtime,
            logger=support.logger,
            runtime_paths=support.runtime_paths,
            conversation_reader=support.conversation_reader,
            membership=support.membership,
            agent_name=support.agent_name,
        ),
    )
