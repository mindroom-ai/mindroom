"""A reaction reruns an authorized completed reply as a new turn, not an edit."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import nio
import pytest

from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.models import ModelConfig
from mindroom.event_journal import ApprovalDecisionMetadata, EventClass, EventKind
from mindroom.hooks import EVENT_REACTION_RECEIVED, EVENT_TURN_RESOLVE_PLAN, TurnPlan, hook
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.users import AgentMatrixUser
from mindroom.reply_lifecycle import ReplyState, SpanOutcome
from mindroom.room_model_policy import (
    RoomModelPolicy,
    active_lock_policy,
    enforce_active_model_allowed,
    strict_outbound_ai_scope,
)
from mindroom.turn_record import SourceEventMetadata, TurnRecord
from tests.approval_card_helpers import wait_for_pending_card
from tests.bot_helpers import dispatch_reaction_durably, make_test_agent_bot
from tests.conftest import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD, drain_coalescing, make_matrix_client_mock
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.response_runner_helpers import _plain_request, _target
from tests.room_settings_helpers import RoomStateHomeserver, seed_unlocked_room
from tests.test_reply_endings_characterization import _ECHO_TOOL, _require_echo_approval, _turn, echo_tool  # noqa: F401
from tests.test_turn_lifecycle_events import _publish_hooks

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.event_journal import JournalEvent
    from mindroom.hooks import ReactionReceivedContext, TurnPlanContext, TurnRerunResult
    from mindroom.reply_turn.request import ResponseRequest
    from tests.runtime_fakes import ReadyRuntime
    from tests.test_reply_endings_characterization import _Turn

pytestmark = pytest.mark.asyncio


async def _original(
    turn: _Turn,
    *,
    mixed: bool = False,
    echo: bool = False,
    routed: bool = False,
    legacy: bool = False,
) -> str:
    request = _plain_request(_target(thread_id="$root"))
    store = turn.bot._turn_store
    record = await store.get_turn_record("$event")
    assert record is not None
    assert (
        await store.record_pending_turn(
            TurnRecord.create(
                ["$event"],
                has_media=None if legacy else False,
                discovery_event_ids=["$visible"] if routed else [],
                source_event_prompts={"$event": request.prompt},
                source_event_metadata={"$event": SourceEventMetadata("@other:localhost" if mixed else request.user_id)},
                visible_echoes={"$event": "$echo"} if echo else None,
                requester_id=request.user_id,
                response_owner=turn.bot.agent_name,
                conversation_target=request.response_envelope.target,
                history_scope=record.history_scope,
            ),
        )
        is not None
    )
    client = turn.bot.client
    assert client is not None
    cast("AsyncMock", client.room_get_state_event).return_value = nio.RoomGetStateEventError(
        "Absent",
        "M_NOT_FOUND",
        room_id=request.room_id,
    )
    await turn.runner.generate_response(request)
    reply = await turn.reply()
    assert reply.event_id is not None
    return reply.event_id


async def _emit(
    bot: AgentBot,
    target: str,
    *,
    event_id: str = "$reaction",
    sender: str = "@user:localhost",
    journal: bool = False,
) -> None:
    event = nio.Event.parse_event(
        {
            "type": "m.reaction",
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": 1000,
            "content": {"m.relates_to": {"rel_type": "m.annotation", "event_id": target, "key": "🔁"}},
        },
    )
    assert isinstance(event, nio.ReactionEvent)
    room = nio.MatrixRoom("!room:localhost", bot.matrix_id.full_id)
    dispatcher = bot._reaction_dispatcher
    facts = dispatcher.deps.ingress.classify(event, room_id=room.room_id)
    with patch.object(
        dispatcher.deps.resolver,
        "resolve_related_event_thread_id_dispatch_snapshot_best_effort",
        return_value="$root",
    ):
        if journal:
            await dispatch_reaction_durably(bot, room, event)
        else:
            await dispatcher._emit_reaction_hooks(room, event, facts)


@pytest.mark.parametrize("explicit", [False, True], ids=["planned", "explicit"])
async def test_rerun_creates_a_new_reply_and_durable_deduplication_survives_task_completion(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    """The original reply remains unchanged; replaying the reaction does not create another reply."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Original.")], "other": [answer("Rerun.")]},
    )
    original = await _original(turn)
    before = await turn.reply()
    turn.bot.config.models["other"] = ModelConfig(provider="openai", id="alternative")
    requests: list[TurnRerunResult] = []
    plans: list[TurnPlanContext] = []
    reaction_contexts: list[tuple[str | None, str | None]] = []
    rerun_ready = asyncio.Event()
    release_rerun = asyncio.Event()

    @hook(EVENT_REACTION_RECEIVED, agents=("general",))
    async def rerun(ctx: ReactionReceivedContext) -> None:
        reaction_contexts.append((ctx.agent_name, ctx.target_entity_name))
        # Context fields are mutable observer data, not values a rerun may use as authority.
        ctx.room_id, ctx.target_event_id, ctx.sender_id = "!other:localhost", "$other", "@other:localhost"
        requests.append(await ctx.request_rerun(model_name="other" if explicit else None))
        requests.append(await ctx.request_rerun(model_name="other" if explicit else None))

    @hook(EVENT_REACTION_RECEIVED, agents=("different",))
    async def ignored(_ctx: ReactionReceivedContext) -> None:
        pytest.fail("reaction routed to a hook filtered for another agent")

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(model_name="other")

    actual_generate = turn.runner.generate_response

    async def blocked_generate(*args: object) -> None:
        rerun_ready.set()
        await release_rerun.wait()
        await actual_generate(*args)

    _publish_hooks(turn.bot, [rerun, ignored, plan])
    with patch.object(turn.runner, "generate_response", side_effect=blocked_generate):
        await _emit(turn.bot, original, journal=True)
        await rerun_ready.wait()
        assert [result.status for result in requests] == ["scheduled", "duplicate"]
        assert requests[0].accepted
        assert requests[0].rerun_id == "rerun:$reaction"
        release_rerun.set()
        await turn.runner.inbox.wait_for_source_owned_inbox_responses()

    rerun_reply = await turn.bot.journal_principal().replies.for_sources(("rerun:$reaction",))
    assert rerun_reply is not None
    assert rerun_reply.event_id not in (None, original)
    assert rerun_reply.thread_id == before.thread_id == "$root"
    assert await turn.reply() == before
    assert reaction_contexts == [("general", "general")]
    assert "Original." in turn.homeserver.bodies
    assert "Rerun." in turn.homeserver.bodies
    if explicit:
        assert plans == []
    else:
        [planned] = plans
        assert planned.is_rerun
        assert not planned.is_regeneration
        assert planned.rerun_of_event_id == original
        assert planned.prompt == "hello"

    await _emit(turn.bot, original)
    assert [result.status for result in requests[-2:]] == ["duplicate", "duplicate"]
    await _emit(turn.bot, rerun_reply.event_id, event_id="$another-reaction")
    assert [result.status for result in requests[-2:]] == ["unsupported_target", "unsupported_target"]
    assert len(turn.models["other"].requests) == 1


@pytest.mark.parametrize("read_fails", [False, True], ids=["locked", "unverified"])
async def test_detached_rerun_refreshes_and_scopes_the_original_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_fails: bool,
) -> None:
    """Reruns enter the room lock before restoring the prompt and keep it when running the selected model."""
    room_id = _target().room_id
    selected_policies: list[RoomModelPolicy | None] = []

    async def check_outbound() -> None:
        enforce_active_model_allowed("local", subsystem="rerun reply")
        selected_policies.append(active_lock_policy())

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Original.")], "local": [[Await(check_outbound), *answer("Locked rerun.")]]},
    )
    original = await _original(turn)
    turn.bot.config.models["local"] = ModelConfig(provider="openai", id="local-model")
    client = turn.bot.client
    assert client is not None
    read = cast("AsyncMock", client.room_get_state_event)
    if read_fails:
        read.side_effect = OSError("Could not read state")
    else:
        read.return_value = nio.RoomGetStateEventResponse(
            {"value": ["local"]},
            ROOM_SETTINGS_EVENT_TYPE,
            "allowed_models",
            room_id,
        )
    statuses: list[str] = []
    replay_policies: list[RoomModelPolicy | None] = []
    prepare = turn.runner.prepare_rerun_replay
    assert prepare is not None

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        ctx.room_id = "!wrong:localhost"
        statuses.append((await ctx.request_rerun()).status)

    async def observe_replay(event: JournalEvent) -> ResponseRequest | None:
        replay_policies.append(active_lock_policy())
        return await prepare(event)

    _publish_hooks(turn.bot, [attempt])
    monkeypatch.setattr(turn.runner, "prepare_rerun_replay", observe_replay)
    with strict_outbound_ai_scope():
        await _emit(turn.bot, original)
        await turn.runner.inbox.wait_for_source_owned_inbox_responses()

    read.assert_any_await(room_id, ROOM_SETTINGS_EVENT_TYPE, "allowed_models")
    assert statuses == ["scheduled"]
    [policy] = replay_policies
    assert policy is not None
    assert policy.room_id == room_id
    assert len(turn.models["default"].requests) == 1  # The original turn only.
    if read_fails:
        assert policy.is_fail_closed
        assert not turn.models["local"].requests
        assert any("Could not verify room model lock state" in text for text in turn.homeserver.bodies)
    else:
        assert selected_policies == [RoomModelPolicy(room_id, ("local",))]
        assert "Locked rerun." in turn.homeserver.bodies


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("voice-echo", "not_found"),
        ("not-owner", "unauthorized"),
        ("admin", "unauthorized"),
        ("legacy-provenance", "not_regenerable"),
        ("managed", "unauthorized"),
        ("invalid-model", "invalid_model"),
        ("invalid-level", "invalid_model"),
        ("locked-model", "invalid_model"),
        ("mixed-speaker", "not_regenerable"),
        ("deleted-source", "not_regenerable"),
        ("newer-message", "not_latest"),
    ],
)
async def test_rerun_refuses_targets_or_requests_that_cannot_be_replayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    expected: str,
) -> None:
    """Refusals are reported to the hook and do not enqueue a response."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Original.")]})
    original = await _original(
        turn,
        mixed=kind == "mixed-speaker",
        echo=kind == "voice-echo",
        legacy=kind == "legacy-provenance",
    )
    model = {"invalid-model": "missing", "invalid-level": "default@missing", "locked-model": "default"}.get(kind)
    if kind == "locked-model":
        turn.bot.config.models["local"] = ModelConfig(provider="openai", id="local-model")
        turn.bot.config.room_allowed_models[_target().room_id] = ["local"]
    seen: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def rerun(ctx: ReactionReceivedContext) -> None:
        seen.append(await ctx.request_rerun(model_name=model))

    _publish_hooks(turn.bot, [rerun])
    if kind == "admin":
        turn.bot.config.administrators = ["@other:localhost"]
    sender = {
        "admin": "@other:localhost",
        "not-owner": "@other:localhost",
        "managed": turn.bot.matrix_id.full_id,
    }.get(kind, "@user:localhost")
    with (
        patch.object(
            turn.bot._turn_store,
            "deleted_sources",
            return_value={"$event"} if kind == "deleted-source" else set(),
        ),
        patch.object(turn.bot._edit_regenerator, "later_human_message", return_value=kind == "newer-message"),
    ):
        await _emit(turn.bot, "$echo" if kind == "voice-echo" else original, sender=sender)
    [result] = seen
    assert result.status == expected
    if kind == "locked-model":
        assert result.reason is not None
        assert "room model lock" in result.reason
    assert not result.accepted
    assert turn.runner.inbox.pending_inbox_response_count == 0


@pytest.mark.parametrize("emitter_unavailable", [False, True])
async def test_reaction_on_a_peer_reply_uses_the_owner_and_the_resolved_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    emitter_unavailable: bool,
) -> None:
    """The emitter is the filter scope, but the target's owner reruns under the canonical human identity."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Original."), answer("Retry.")]},
    )
    original = await _original(turn)
    turn.bot.config.agents["watcher"] = AgentConfig(display_name="Watcher")
    turn.bot.config.authorization.aliases = {"@user:localhost": ["@bridge:localhost"]}
    persist_entity_accounts(turn.bot.config, turn.bot.runtime_paths, usernames={"watcher": "watcher"})
    peer = make_test_agent_bot(
        AgentMatrixUser(
            agent_name="watcher",
            password=TEST_PASSWORD,
            display_name="Watcher",
            user_id="@watcher:localhost",
        ),
        orchestrator=cast("ReadyRuntime", turn.bot.orchestrator),
    )
    peer.client = make_matrix_client_mock(user_id=peer.matrix_id.full_id)
    seen: list[TurnRerunResult] = []
    plan_requesters: list[str] = []

    @hook(EVENT_REACTION_RECEIVED, agents=("watcher",))
    async def rerun(ctx: ReactionReceivedContext) -> None:
        assert (ctx.agent_name, ctx.target_entity_name) == ("watcher", "general")
        seen.append(await ctx.request_rerun())

    @hook(EVENT_TURN_RESOLVE_PLAN, agents=("general",))
    async def check_requester(ctx: TurnPlanContext) -> None:
        plan_requesters.append(ctx.envelope.requester_id)

    _publish_hooks(turn.bot, [rerun, check_requester])
    if emitter_unavailable:
        monkeypatch.setattr(
            peer._turn_store,
            "turn_record_for_response_event_id",
            AsyncMock(side_effect=OSError("unavailable")),
        )
    await _emit(peer, original, sender="@bridge:localhost")
    await turn.runner.inbox.wait_for_source_owned_inbox_responses()
    [result] = seen
    assert result.status == "scheduled"
    assert result.agent_name == "general"
    assert plan_requesters == ["@user:localhost"]
    assert "Retry." in turn.homeserver.bodies
    assert await peer.journal_principal().replies.for_sources(("rerun:$reaction",)) is None


def _room_message(event_id: str, ts: int, *, image: bool = False) -> nio.RoomMessage:
    content = {"msgtype": "m.text", "body": "A question"}
    if image:
        content.update({"msgtype": "m.image", "body": "photo.jpg", "url": "mxc://localhost/photo"})
    event = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": ts,
            "content": {
                **content,
                "m.relates_to": {"rel_type": "m.thread", "event_id": "$root"},
                "m.mentions": {"user_ids": ["@mindroom_general:localhost"]},
            },
        },
    )
    assert isinstance(event, nio.RoomMessage)
    return event


async def test_an_image_turn_cannot_be_rerun_as_placeholder_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Matrix image handled by real ingress keeps its media marker after its journal source settles."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Original image reply.")]})
    bot = turn.bot
    await bot.journal_principal().settle("$event")
    room = nio.MatrixRoom("!room:localhost", bot.matrix_id.full_id)
    seed_unlocked_room(bot.runtime_paths, room.room_id)
    dispatcher = bot._journal_dispatcher
    dispatcher.release_turn_replay()
    image = _room_message("$image", 10, image=True)
    await admit_dispatch_event(dispatcher, room, image, EventKind.MEDIA, EventClass.ACTIONABLE)
    await dispatcher.drain_once()
    await drain_coalescing(bot)
    row = await bot._turn_store.get_turn_record(image.event_id)
    reply = await bot.journal_principal().replies.for_sources((image.event_id,))
    assert row is not None
    assert row.has_media is True
    assert reply is not None
    assert reply.event_id is not None
    assert not await bot.journal_principal().is_pending(image.event_id)
    seen: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        seen.append(await ctx.request_rerun())

    _publish_hooks(bot, [attempt])
    await _emit(bot, reply.event_id)
    assert [result.status for result in seen] == ["not_regenerable"]
    assert await bot.journal_principal().load_event("rerun:$reaction") is None


async def test_a_routed_reply_uses_its_visible_source_for_freshness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hidden route never appears in visible history, but the human message it names does."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Original.")]})
    original = await _original(turn, routed=True)
    principal = turn.bot.journal_principal()
    for event in (_room_message("$visible", 10), _room_message("$later", 20)):
        await principal.admit(
            _inbound_event("!room:localhost", event, EventKind.MESSAGE, EventClass.CONTEXT_ONLY),
            _projected_event("!room:localhost", event, EventKind.MESSAGE, self_sender=turn.bot.matrix_id.full_id),
        )
    seen: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        seen.append(await ctx.request_rerun())

    _publish_hooks(turn.bot, [attempt])
    await _emit(turn.bot, original)
    assert [result.status for result in seen] == ["not_latest"]
    assert await principal.load_event("rerun:$reaction") is None


@pytest.mark.usefixtures("echo_tool")
async def test_an_approval_gated_rerun_pauses_and_resumes_on_its_own_journal_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rerun owns its approval continuation and can finish without touching the original reply."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={
            "default": [answer("Original."), calls(tool_call("echo", "approve-me", text="hi")), answer("Approved.")],
        },
    )
    original = await _original(turn)
    before = await turn.reply()
    seen: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        seen.append(await ctx.request_rerun())

    _publish_hooks(turn.bot, [attempt])
    _require_echo_approval(turn)
    principal = turn.bot.journal_principal()
    try:
        with patch("mindroom.approval.response.evaluate_tool_approval", AsyncMock(return_value=(False, 60.0))):
            await _emit(turn.bot, original, journal=True)
            await turn.runner.inbox.wait_for_source_owned_inbox_responses()
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=turn.bot._runtime_view)
    finally:
        await shutdown_approval_runtime()
    [result] = seen
    assert result.status == "scheduled"
    assert result.rerun_id is not None
    reply = await principal.replies.for_sources((result.rerun_id,))
    assert reply is not None
    assert reply.state is ReplyState.COMPLETED
    assert [span.outcome for span in await principal.replies.spans(reply.reply_id)] == [
        SpanOutcome.PAUSED,
        SpanOutcome.COMPLETED,
    ]
    assert not await principal.is_pending(result.rerun_id)
    assert await turn.reply() == before


@pytest.mark.usefixtures("echo_tool", "agent_cli_api")
@pytest.mark.parametrize("lock_change", ["unchanged", "narrowed", "unreadable"])
async def test_live_cli_rerun_approval_rechecks_the_room_model_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lock_change: str,
) -> None:
    """Approving a live Bash tool cannot continue the same provider stream under stale permissions."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=["shell", _ECHO_TOOL],
        scripts={
            "default": [
                answer("Original."),
                calls(tool_call("bash", "outer", command="test-echo")),
                answer("Approved."),
            ],
        },
    )
    bot = turn.bot
    original = await _original(turn)
    room_id, source = _target().room_id, "rerun:$reaction"
    bot.config.models["local"] = ModelConfig(provider="openai", id="local-model")
    room_state = RoomStateHomeserver()
    lock_key = (ROOM_SETTINGS_EVENT_TYPE, "allowed_models")
    room_state.events[lock_key] = {"value": ["default", "local"]}
    client = bot.client
    assert client is not None
    state_read = cast("AsyncMock", client.room_get_state_event)
    state_read.side_effect = room_state.client().room_get_state_event.side_effect

    async def run_shell_command(_args: str, **_kwargs: object) -> str:
        owner = shell_cli_owner(bot.orchestrator.agent_cli_registry)
        call_id = uuid4()
        await owner.operation(
            window=cli_window(),
            operation=ToolCallOperation(
                operation="tools.call",
                toolkit=_ECHO_TOOL,
                function="echo",
                arguments={"text": "hi"},
                call_id=call_id,
            ),
        )
        return str((await settled_receipt(owner, str(call_id)))["outcome"])

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun()).accepted

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        assert ctx.is_rerun
        return TurnPlan(agent_mode="minimal")

    install_scripted_shell(monkeypatch, run_shell_command)
    _publish_hooks(bot, [attempt, plan])
    _require_echo_approval(turn)
    cards = bot._journal_store.principal("router@shared").approvals
    try:
        with strict_outbound_ai_scope():
            await _emit(bot, original, journal=True)
            card = await wait_for_pending_card(cards, room_id=room_id, card_event_id="$approval-card")
            assert turn.runner.inbox.has_live_inbox_response(source)
            assert len(turn.models["default"].requests) == 2

            state_read.reset_mock()
            if lock_change == "narrowed":
                room_state.events[lock_key] = {"value": ["local"]}
            elif lock_change == "unreadable":
                state_read.side_effect = OSError("Could not read state")
            decision = await cards.resolve_approval_call(
                card.call,
                requested_status="approved",
                reason=None,
                metadata=ApprovalDecisionMetadata(resolved_by="@user:localhost"),
            )
            assert decision.continuation_ready
            bot.retry_approval_sources(room_id, (source,))
            await asyncio.wait_for(turn.runner.inbox.wait_for_source_owned_inbox_responses(), SETTLE_TIMEOUT_SECONDS)
    finally:
        await shutdown_approval_runtime()
    state_read.assert_any_await(room_id, *lock_key)
    if lock_change == "unchanged":
        assert len(turn.models["default"].requests) == 3
        assert turn.homeserver.bodies[-1].endswith("Approved.")
    else:
        assert len(turn.models["default"].requests) == 2
        assert any("Room model lock:" in body for body in turn.homeserver.bodies)


@pytest.mark.usefixtures("echo_tool")
@pytest.mark.parametrize("routed", [False, True], ids=["direct", "steward-routed"])
async def test_deleting_the_original_question_fences_a_published_rerun_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    routed: bool,
) -> None:
    """A late click cannot approve a rerun tool after the original question was redacted."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        tools=[_ECHO_TOOL],
        scripts={"default": [answer("Original."), calls(tool_call("echo", "approve-me", text="hi"))]},
    )
    original = await _original(turn, routed=routed)
    before = await turn.reply()
    bot = turn.bot
    question = "$visible" if routed else "$event"
    source = "rerun:$reaction"

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun()).accepted

    _publish_hooks(bot, [attempt])
    _require_echo_approval(turn)
    principal = bot.journal_principal()
    cards = bot._journal_store.principal("router@shared").approvals
    target = _target(thread_id="$root")
    try:
        await _emit(bot, original, journal=True)
        await turn.runner.inbox.wait_for_source_owned_inbox_responses()
        waiting = await principal.approvals.approval_continuation_for_source(source)
        assert waiting is not None
        assert waiting.state == "waiting"
        assert waiting.sources.pending_event_ids == waiting.sources.logical_source_event_ids == (source,)
        assert question in waiting.sources.discovery_event_ids
        card = await cards.approval_card(room_id=target.room_id, card_event_id="$approval-card")
        assert card is not None
        assert not card.decided

        redaction = nio.RedactionEvent.from_dict(
            {
                "type": "m.room.redaction",
                "event_id": "$redaction",
                "sender": "@user:localhost",
                "origin_server_ts": 2000,
                "redacts": question,
                "content": {},
            },
        )
        await principal.admit(
            _inbound_event(target.room_id, redaction, EventKind.REDACTION, EventClass.CONTEXT_ONLY),
            _projected_event(target.room_id, redaction, EventKind.REDACTION, self_sender=bot.matrix_id.full_id),
        )
        fenced = await principal.approvals.approval_continuation(waiting.approval_id)
        assert fenced is not None
        assert fenced.state == "failing"
        click = await cards.resolve_approval_call(
            card.call,
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by="@user:localhost"),
        )
        assert not click.continuation_ready
        assert click.resolution is not None
        assert click.resolution["status"] == "denied"
        reply = await principal.replies.for_sources((source,))
        assert reply is not None
        assert reply.state is ReplyState.GONE
        assert await turn.reply() == before
        original_record = await bot._turn_store.get_turn_record(question)
        assert original_record is not None
        assert original_record.source_event_ids == ("$event",)
    finally:
        await shutdown_approval_runtime()


@pytest.mark.parametrize("handoff", ["interrupted", "draining", "lock-changed"])
async def test_a_journaled_rerun_replays_if_it_cannot_start_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handoff: str,
) -> None:
    """Replay keeps the bound model but refuses it if the room now forbids it."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Original.")], "other": [answer("Recovered.")]},
    )
    original = await _original(turn)
    turn.bot.config.models["other"] = ModelConfig(provider="openai", id="alternative")
    statuses: list[str] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def attempt(ctx: ReactionReceivedContext) -> None:
        statuses.append((await ctx.request_rerun(model_name="other")).status)

    def lose_task(response: Coroutine[Any, Any, None], **_kwargs: object) -> None:
        response.close()

    _publish_hooks(turn.bot, [attempt])
    parked = handoff == "draining"
    if parked:
        turn.bot._runtime_view.begin_draining()
        await _emit(turn.bot, original)
    else:
        with patch.object(turn.runner.inbox, "track_inbox_response", side_effect=lose_task):
            await _emit(turn.bot, original)
    principal = turn.bot.journal_principal()
    rerun_id = "rerun:$reaction"
    assert statuses == ["scheduled"]
    assert await principal.is_pending(rerun_id)
    assert await principal.replies.for_sources((rerun_id,)) is None
    if handoff == "lock-changed":
        turn.bot.config.room_allowed_models[_target().room_id] = ["default"]

    dispatcher = turn.bot._journal_dispatcher
    dispatcher.release_turn_replay()
    if parked:
        await dispatcher.drain_once()
        assert not turn.runner.inbox.has_live_inbox_response(rerun_id)
        assert await principal.is_pending(rerun_id)
        assert turn.bot._runtime_view.resume()
        event = await principal.load_event(rerun_id)
        assert event is not None
        await turn.runner.handoff_runtime_source(event)
    else:
        await dispatcher.drain_once()
    await turn.runner.inbox.wait_for_source_owned_inbox_responses()
    assert not await principal.is_pending(rerun_id)
    if handoff == "lock-changed":
        assert any("Room model lock:" in text for text in turn.homeserver.bodies)
        assert not turn.models["other"].requests
        return
    assert "Recovered." in turn.homeserver.bodies
    await _emit(turn.bot, original)
    assert statuses == ["scheduled", "duplicate"]
    assert len(turn.models["other"].requests) == 1
