"""Turn input and ingress test helpers."""

import asyncio
from collections.abc import (
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import nio

import mindroom.tool_system.sandbox_proxy as sandbox_proxy_module
from mindroom.agent_cli.turn import LiveTurnTools
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.coalescing.batch import PendingEvent
from mindroom.config.main import Config
from mindroom.constants import RuntimePaths
from mindroom.dispatch_handoff import (
    MediaDispatchEvent,
    PreparedIngress,
    prepare_media_ingress,
)
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.event_journal.models import (
    AdmissionResult,
    EventClass,
    EventKind,
    InboundEvent,
)
from mindroom.event_journal.projection import ProjectedEvent
from mindroom.event_journal.store import PrincipalStore
from mindroom.hooks.context import MessageEnvelope
from mindroom.interactive_models import InteractivePrompt, interactive_prompt_content
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.media import is_matrix_media_dispatch_event
from mindroom.message_target import MessageTarget
from mindroom.response_lifecycle import QueuedHumanNoticeReservation
from mindroom.thread_summary import schedule as thread_summary_schedule
from mindroom.thread_summary.schedule import _ThreadSummaryBaselines
from mindroom.thread_utils import decide_agent_response
from mindroom.tool_system import registry as tool_registry_module
from mindroom.turn_origin import TurnOrigin, classify_turn_origin
from mindroom.turn_store import TurnClaim, _ClaimRegistry
from mindroom.turns.facts import IngressFacts
from mindroom.workers import runtime as workers_runtime_module
from tests.support.turn_deps import RuntimeBot, unwrap_extracted_collaborator

if TYPE_CHECKING:
    import pytest

    from mindroom.agent_cli.session import CliTurnOwner
    from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog
    from mindroom.tool_system.tool_access import ToolKey


async def activate_interactive_prompt(
    store: PrincipalStore,
    *,
    question_event_id: str,
    room_id: str,
    sender: str,
    creator_agent: str,
    thread_id: str | None = None,
    revision_event_id: str | None = None,
    question_text: str = "Choose",
    options: Mapping[str, str] | None = None,
    option_labels: Mapping[str, str] | None = None,
    source_event_id: str | None = None,
) -> AdmissionResult:
    """Admit and settle one self-authored Matrix revision carrying a prompt."""
    prompt_source_event_id = source_event_id or f"{question_event_id}-source"
    await store.admit(
        InboundEvent(
            event_id=prompt_source_event_id,
            room_id=room_id,
            thread_id=thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.CONTEXT_ONLY,
            sender="@user:localhost",
            origin_server_ts=500,
            source={},
        ),
    )
    prompt = InteractivePrompt(
        creator_agent=creator_agent,
        question_text=question_text,
        options=dict(options or {"1": "one"}),
        option_labels=dict(option_labels or {"1": "One"}),
        source_event_id=prompt_source_event_id,
    )
    installed_content: dict[str, object] = {
        "msgtype": "m.text",
        "body": question_text,
        **interactive_prompt_content(prompt),
    }
    event_id = revision_event_id or question_event_id
    content = installed_content
    if revision_event_id is not None:
        content = {
            "msgtype": "m.text",
            "body": f"* {question_text}",
            "m.new_content": installed_content,
            "m.relates_to": {"rel_type": "m.replace", "event_id": question_event_id},
            **interactive_prompt_content(prompt),
        }
    inbound = InboundEvent(
        event_id=event_id,
        room_id=room_id,
        thread_id=thread_id,
        kind=EventKind.MESSAGE,
        event_class=EventClass.ACTIONABLE,
        sender=sender,
        origin_server_ts=1_000,
        source={"event_id": event_id, "content": content},
    )
    result = await store.admit(
        inbound,
        ProjectedEvent(
            event_id=event_id,
            room_id=room_id,
            thread_id=thread_id,
            sender=sender,
            origin_server_ts=1_000,
            content=content,
            replaces_event_id=question_event_id if revision_event_id is not None else None,
            redacts_event_id=None,
        ),
    )
    await store.settle(event_id)
    return result


def call_proxy_sync_for_test(
    *,
    function_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    **stand_ins: Any,  # noqa: ANN401
) -> object:
    """Send one tool call through ``sandbox_proxy._call_proxy_sync`` with the stand-in options a test names.

    The others take a plain call's values: no overrides, execution env, extra passthrough, or resolved worker target,
    and the built-in tools.
    """
    return sandbox_proxy_module._call_proxy_sync(
        stand_ins=sandbox_proxy_module.WorkerStandIns(
            **({"tools": tool_registry_module.builtin_tool_registry()} | stand_ins),
        ),
        function_name=function_name,
        args=args,
        kwargs=kwargs,
    )


@contextmanager
def bound_worker_launch_config(config: Config) -> Iterator[None]:
    """Bind ``config`` as the applied config dedicated workers launch from, as `mindroom run` does."""
    with workers_runtime_module.bind_worker_launch_config_source(lambda: config):
        yield


def live_turn_tools_for_test(
    owner: "CliTurnOwner",
    *,
    catalog: "PreparedAgentToolCatalog",
    authorize: "Callable[[ToolKey | str, dict[str, object]], Awaitable[None]]",
    **options: Any,  # noqa: ANN401
) -> LiveTurnTools:
    """Build one CLI turn's live tools with the options a test names, which include its output-file policy.

    The others take a top-level turn's values: no context documents or knowledge refresh.
    """
    turn_options: dict[str, Any] = {
        "context": {},
        "delegation_depth": 0,
        "refresh_scheduler": None,
    }

    async def authorize_call(_owner: LiveTurnTools, key: "ToolKey | str", arguments: dict[str, object]) -> None:
        await authorize(key, arguments)

    return LiveTurnTools(owner, catalog=catalog, authorize=authorize_call, **(turn_options | options))


def agent_response_should_respond(
    agent_name: str,
    am_i_mentioned: bool,
    is_thread: bool,
    room: nio.MatrixRoom,
    thread_history: Sequence[ResolvedVisibleMessage],
    config: Config,
    runtime_paths: RuntimePaths,
    mentioned_agents: list[MatrixID] | None = None,
    has_non_agent_mentions: bool = False,
    *,
    sender_id: str,
    available_responders_in_room: list[MatrixID] | None = None,
    agents_in_thread: Sequence[MatrixID] | None = None,
) -> bool:
    """Return the boolean projection of the agent response decision for tests."""
    return decide_agent_response(
        agent_name,
        am_i_mentioned,
        is_thread,
        room,
        thread_history,
        config,
        runtime_paths,
        AgentReplyMembershipIndex(),
        mentioned_agents,
        has_non_agent_mentions,
        sender_id=sender_id,
        available_responders_in_room=available_responders_in_room,
        agents_in_thread=agents_in_thread,
    ).should_respond


def message_origin(
    *,
    sender_id: str = "@user:localhost",
    requester_id: str | None = None,
    sender_entity_name: str | None = None,
    requester_entity_name: str | None = None,
    source_kind: str = "message",
    original_sender: str | None = None,
    trusted_user_relay: bool = False,
) -> TurnOrigin:
    """Build canonical origin metadata for manually constructed test envelopes."""
    return classify_turn_origin(
        transport_sender_id=sender_id,
        requester_id=requester_id or sender_id,
        sender_entity_name=sender_entity_name,
        requester_entity_name=requester_entity_name,
        source_kind=source_kind,
        original_sender=original_sender,
        trusted_user_relay=trusted_user_relay,
    )


def request_envelope(
    *,
    room_id: str = "!test:localhost",
    reply_to_event_id: str = "$event",
    thread_id: str | None = None,
    prompt: str = "Hello",
    user_id: str | None = "@user:localhost",
    target: MessageTarget | None = None,
    agent_name: str = "test_agent",
    source_kind: str = "message",
    attachment_ids: tuple[str, ...] = (),
) -> MessageEnvelope:
    """Build a canonical response envelope for direct ResponseRequest tests."""
    resolved_user_id = user_id or "@user:localhost"
    resolved_target = target or MessageTarget.resolve(room_id, thread_id, reply_to_event_id)
    return MessageEnvelope(
        source_event_id=reply_to_event_id,
        target=resolved_target,
        body=prompt,
        attachment_ids=attachment_ids,
        mentioned_agents=(),
        agent_name=agent_name,
        origin=message_origin(sender_id=resolved_user_id, requester_id=resolved_user_id, source_kind=source_kind),
    )


def live_turn_claim(*source_event_ids: str) -> TurnClaim:
    """Return a live claim on these sources, alone in its own registry, for gate and lane cleanup tests."""
    return _ClaimRegistry().register(frozenset(source_event_ids), frozenset())


def turn_claim_is_live(claim: TurnClaim) -> bool:
    """Return whether a claim from ``live_turn_claim`` is still held."""
    return any(claim._registry.owns(event_id) for event_id in claim.source_event_ids)


def make_ingress_facts(
    sender: str,
    *,
    source_kind: str = MESSAGE_SOURCE_KIND,
    requester_user_id: str | None = None,
    acting_requester_id: str | None = None,
    original_sender: str | None = None,
    original_sender_is_human: bool = False,
    hook_source: str | None = None,
    message_received_depth: int = 0,
    discovery_event_id: str | None = None,
    sender_entity_name: str | None = None,
    requester_entity_name: str | None = None,
) -> IngressFacts:
    """Build the provenance ingress classifies for one event; the lane requester defaults to its sender."""
    return IngressFacts(
        physical_sender=sender,
        source_kind=source_kind,
        lane_requester_id=requester_user_id or sender,
        original_sender=original_sender,
        original_sender_is_human=original_sender_is_human,
        acting_requester_id=acting_requester_id,
        hook_source=hook_source,
        message_received_depth=message_received_depth,
        discovery_event_id=discovery_event_id,
        sender_entity_name=sender_entity_name,
        requester_entity_name=requester_entity_name,
    )


def make_pending_event(
    event: PreparedIngress | nio.RoomMessageFormatted | MediaDispatchEvent,
    room: nio.MatrixRoom,
    *,
    source_kind: str,
    active_follow_up: bool = False,
    hook_source: str | None = None,
    message_received_depth: int = 0,
    payload_trusted: bool = False,
    requester_user_id: str | None = None,
    discovery_event_id: str | None = None,
    turn_dispatch_recovery: bool = False,
    enqueue_time: float | None = None,
    notice: QueuedHumanNoticeReservation | None = None,
    facts: IngressFacts | None = None,
) -> PendingEvent:
    """Build one PendingEvent with its admission facts beside its PreparedIngress.

    Raw nio text events are normalized into PreparedIngress form and raw nio
    media events are wrapped with their caption and retained protocol reference.
    """
    if isinstance(event, PreparedIngress):
        prepared = event
    elif is_matrix_media_dispatch_event(event):
        prepared = prepare_media_ingress(event)
    elif isinstance(event, nio.RoomMessageFormatted):
        prepared = PreparedIngress(
            sender=event.sender,
            event_id=event.event_id,
            body=event.body,
            source=event.source,
            server_timestamp=event.server_timestamp,
        )
    else:
        msg = f"Unsupported pending event type: {type(event).__name__}"
        raise TypeError(msg)
    prepared = replace(
        prepared,
        active_follow_up=active_follow_up or prepared.active_follow_up,
        payload_trusted=payload_trusted or prepared.payload_trusted,
        turn_dispatch_recovery=turn_dispatch_recovery or prepared.turn_dispatch_recovery,
    )
    facts = facts or make_ingress_facts(
        prepared.sender,
        source_kind=source_kind,
        requester_user_id=requester_user_id,
        hook_source=hook_source,
        message_received_depth=message_received_depth,
        discovery_event_id=discovery_event_id,
    )
    if enqueue_time is None:
        return PendingEvent(event=prepared, room=room, facts=facts, notice=notice)
    return PendingEvent(event=prepared, room=room, facts=facts, enqueue_time=enqueue_time, notice=notice)


async def drain_coalescing(*bots: RuntimeBot) -> None:
    """Drain gate batches and detached responses until both are quiescent.

    A detached response settling during the runner drain can release its
    lifecycle lock and flush a busy-conversation backlog into the gate, so a
    single gate-then-runner pass is not a reliable barrier.
    """
    for bot in bots:
        runner = unwrap_extracted_collaborator(bot._response_runner)
        while True:
            # Concurrently: the gate drain may hold a busy conversation's
            # backlog until its detached response goes idle, which only the
            # runner drain settles.
            await asyncio.gather(
                bot._coalescing_gate.drain_all(),
                runner.inbox.drain_inbox_responses(),
            )
            if not runner.inbox._inbox_response_tasks and not bot._coalescing_gate._gates:
                break


def fresh_thread_summary_baselines(monkeypatch: "pytest.MonkeyPatch") -> _ThreadSummaryBaselines:
    """Install fresh process-wide thread-summary baselines and locks, as a restart starts with."""
    fresh = _ThreadSummaryBaselines()
    monkeypatch.setattr(thread_summary_schedule, "THREAD_SUMMARY_BASELINES", fresh)
    return fresh
