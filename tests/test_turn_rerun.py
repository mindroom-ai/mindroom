"""A reaction reruns an authorized completed reply as a new turn, not an edit."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock, patch

import nio
import pytest

from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.models import ModelConfig
from mindroom.constants import TURN_RESTRICTIONS_KEY
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.history.conversation_text import is_draft_run
from mindroom.history.run_checkpoint import save_run_checkpoint
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import EVENT_REACTION_RECEIVED, EVENT_TURN_RESOLVE_PLAN, TurnPlan
from mindroom.llm.provider import TextDelta
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.users import AgentMatrixUser
from mindroom.reply_lifecycle import ReplyState, SpanOutcome
from mindroom.run_metadata_keys import (
    CONTINUED_RUNS_METADATA_KEY,
    MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY,
    RECALL_SOURCES_RUN_METADATA_KEY,
)
from mindroom.skill_learning.transcript import build_session_digest
from mindroom.tool_system.runtime_context import require_tool_runtime_context
from mindroom.turn_record import SourceDisposition, SourceEventMetadata, TurnRecord
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY, UNRESTRICTED, GitHubPRScope, TurnRestrictions
from tests.bot_helpers import dispatch_reaction_durably, make_test_agent_bot
from tests.fakes.scripted_model import Await, answer, calls, tool_call
from tests.goal_helpers import assert_completed
from tests.identity_helpers import persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _plain_request, _target
from tests.runtime_fixture_helpers import make_matrix_client_mock
from tests.scripted_agent_helpers import stored_runs
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.composable_graph_memory import GRAPH_TEXT, episode_text
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_inputs import drain_coalescing
from tests.test_reply_endings_characterization import (  # noqa: F401
    _ECHO_TOOL,
    _blocks,
    _require_echo_approval,
    _turn,
    echo_tool,
)
from tests.test_turn_lifecycle_events import _publish_hooks

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.hooks.context import ReactionReceivedContext, TurnPlanContext
    from mindroom.hooks.types import TurnRerunResult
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
    goal: str | None = None,
    mention_names: tuple[str, ...] = (),
    restrictions: TurnRestrictions = UNRESTRICTED,
) -> str:
    request = _plain_request(_target(thread_id="$root"))
    if goal is not None:
        request = replace(
            request,
            prompt=goal,
            mention_names=mention_names,
            response_envelope=replace(request.response_envelope, body=goal),
            disposition=SourceDisposition.GOAL,
        )
    if restrictions.is_restricted:
        envelope = request.response_envelope
        request = replace(
            request,
            response_envelope=replace(envelope, origin=replace(envelope.origin, restrictions=restrictions)),
        )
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
                source_dispositions={"$event": request.disposition} if request.disposition is not None else None,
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

    async def blocked_generate(request: ResponseRequest) -> None:
        rerun_ready.set()
        await release_rerun.wait()
        await actual_generate(request)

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


async def test_draft_reply_rerun_stays_out_of_skill_reviews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A person may rerun a draft, but its new turn still offers no tools and supplies no learning evidence."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={"default": [answer("Draft."), answer("Revised.")]},
    )
    turn.bot.config.agents["general"].skill_learning.enabled = True
    reviews = Mock(maybe_review=AsyncMock())
    monkeypatch.setattr(turn.bot.orchestrator, "_skill_reviews", reviews)
    # A normal turn on this route could use minimal mode.
    monkeypatch.setattr("mindroom.turn_plan.minimal_mode_problems", lambda *_args: ())
    original = await _original(turn, restrictions=TurnRestrictions(no_tools=True))
    plans: list[TurnPlanContext] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def rerun(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun()).accepted

    @hook(EVENT_TURN_RESOLVE_PLAN)
    async def plan(ctx: TurnPlanContext) -> TurnPlan:
        plans.append(ctx)
        return TurnPlan(agent_mode="minimal")

    _publish_hooks(turn.bot, [rerun, plan])
    await _emit(turn.bot, original)
    await turn.runner.inbox.wait_for_source_owned_inbox_responses()
    assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=turn.runner.deps.runtime)

    [planned] = plans
    assert planned.is_rerun
    assert not planned.minimal_mode_available
    assert planned.available_tools == ()
    assert [request.tool_choice for request in turn.models["default"].requests] == ["none", "none"]
    assert "Revised." in turn.homeserver.bodies
    reviews.maybe_review.assert_not_awaited()
    runs = stored_runs(turn.bot.config, turn.bot.runtime_paths, _target(thread_id="$root").session_id)
    assert len(runs) == 2
    assert all(is_draft_run(run) for run in runs)
    assert build_session_digest(runs) == build_session_digest([])


@pytest.mark.parametrize(
    ("restart", "mention"),
    [(False, ""), (True, ""), (False, "General"), (True, "Ops /goal Helper")],
)
async def test_reaction_rerun_has_its_own_goal_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    restart: bool,
    mention: str,
) -> None:
    """A rerun keeps the authored task and denials, not the original goal receipt or current display names."""
    task = (f"@{mention} " if mention else "") + "/goal Summarize the report"
    writing_final = asyncio.Event()
    target = _target(thread_id="$root")
    scope = GitHubPRScope("gh", "@user:localhost", "general", target.room_id, "$root", "1" * 64)
    restrictions = TurnRestrictions(frozenset({AUTOMATION_WRITE_CAPABILITY, "plugin:charge"}), scope)
    checked: list[TurnRestrictions] = []

    async def check_policy() -> None:
        checked.append(require_tool_runtime_context().turn_restrictions)

    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        scripts={
            "default": [
                calls(tool_call("complete_goal", "finish-original", status="achieved")),
                answer("Original."),
                [Await(check_policy), *answer("Checking.")],
                [Await(check_policy), *calls(tool_call("complete_goal", "finish-rerun", status="achieved"))],
                *([[_blocks(writing_final)]] if restart else []),
                [Await(check_policy), *answer("Rerun.")],
            ],
        },
    )
    original = await _original(turn, goal=task, mention_names=(mention,) if mention else (), restrictions=restrictions)
    results: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def rerun(ctx: ReactionReceivedContext) -> None:
        results.append(await ctx.request_rerun())

    _publish_hooks(turn.bot, [rerun])
    await _emit(turn.bot, original)
    inbox = turn.runner.inbox
    principal = turn.bot.journal_principal()
    rerun_id = "rerun:$reaction"
    session_id = _target(thread_id="$root").session_id
    if restart:
        await asyncio.wait_for(writing_final.wait(), SETTLE_TIMEOUT_SECONDS)
        inbox.begin_process_shutdown()
        assert await inbox.finish_process_shutdown_recovery(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
        assert await principal.is_pending(rerun_id)
        _, interrupted = stored_runs(turn.bot.config, turn.bot.runtime_paths, session_id)
        assert_completed(interrupted, rerun_id, "Summarize the report")

        turn.bot._reply_runtime.generation += "-replacement"
        await turn.bot._reply_runtime.start()
        event = await principal.load_event(rerun_id)
        assert event is not None
        await turn.runner.handoff_runtime_source(event)

    await inbox.wait_for_source_owned_inbox_responses()
    assert [result.status for result in results] == ["scheduled"]
    assert not await principal.is_pending(rerun_id)
    original_run, *rerun_runs = stored_runs(turn.bot.config, turn.bot.runtime_paths, session_id)
    original_id = assert_completed(original_run, "$event", "Summarize the report")
    assert len(rerun_runs) == (2 if restart else 1)
    [rerun_goal_id] = {assert_completed(run, rerun_id, "Summarize the report") for run in rerun_runs}
    assert rerun_goal_id != original_id
    requests = turn.models["default"].requests
    assert "complete_goal" in {tool.name for tool in requests[2].tools}
    assert task in requests[2].messages[-1].get_content_string()
    if restart:
        assert (rerun_runs[-1].metadata or {})[CONTINUED_RUNS_METADATA_KEY] == [rerun_runs[0].run_id]
        assert "complete_goal" not in {tool.name for tool in requests[-1].tools}
    assert checked == [restrictions.derived()] * 3
    assert any("Rerun." in body for body in turn.homeserver.bodies)
    final = turn.homeserver.writes[-1]
    assert (
        final[TURN_RESTRICTIONS_KEY]
        == final["m.new_content"][TURN_RESTRICTIONS_KEY]
        == restrictions.derived().to_dict()
    )


async def test_interrupted_reaction_rerun_recovers_only_its_graph_exposed_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Replay the real journaled reaction, not the original reply or a later sibling reaction."""
    writing = asyncio.Event()
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=("knowledge_graph",),
        scripts={
            "default": [
                answer("Original."),
                [TextDelta(GRAPH_TEXT), _blocks(writing)],
                answer(GRAPH_TEXT),
                answer("Sibling."),
            ],
        },
    )
    original = await _original(turn)
    config = turn.bot.config
    config.memory.recall = ["knowledge_graph"]
    config.knowledge_graph.model = "default"
    config.agents["general"].knowledge_graph = True
    graph_search.side_effect = [graph_search.return_value, [], []]

    @hook(EVENT_REACTION_RECEIVED)
    async def rerun(ctx: ReactionReceivedContext) -> None:
        assert (await ctx.request_rerun()).accepted

    _publish_hooks(turn.bot, [rerun])
    await _emit(turn.bot, original)
    await asyncio.wait_for(writing.wait(), SETTLE_TIMEOUT_SECONDS)
    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        while not any(GRAPH_TEXT in body for body in turn.homeserver.bodies):  # noqa: ASYNC110 - observe transport
            await asyncio.sleep(0.01)
    inbox = turn.runner.inbox
    inbox.begin_process_shutdown()
    assert await inbox.finish_process_shutdown_recovery(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
    principal = turn.bot.journal_principal()
    rerun_id = "rerun:$reaction"
    assert await principal.is_pending(rerun_id)
    session_id = _target(thread_id="$root").session_id
    storage = turn.runner.deps.state_writer.create_storage(None)
    [interrupted] = [
        r for r in storage.list_runs(session_id) if (r.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY)
    ]
    session = storage.load_session(session_id)
    assert session is not None
    # An older interrupted sibling has the same original redaction sources and reply target, but not this delivery.
    await save_run_checkpoint(
        storage,
        session,
        replace(
            interrupted,
            run_id="other-rerun-checkpoint",
            metadata={
                **(interrupted.metadata or {}),
                MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY: ["rerun:$other"],
            },
        ),
    )

    turn.bot._reply_runtime.generation += "-replacement"
    await turn.bot._reply_runtime.start()
    event = await principal.load_event(rerun_id)
    assert event is not None
    await turn.runner.handoff_runtime_source(event)
    await inbox.wait_for_source_owned_inbox_responses()
    assert not await principal.is_pending(rerun_id)
    resumed = storage.logged_runs(session_id)[-1]
    assert (resumed.run.metadata or {}).get(CONTINUED_RUNS_METADATA_KEY) == [interrupted.run_id]
    assert (resumed.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]
    [_, _, request] = turn.models["default"].requests
    assert any(message.role == "user" and GRAPH_TEXT in message.get_content_string() for message in request.messages)
    assert all(not message.meta.recall_scopes for message in request.messages)
    evidence = episode_text(config, [resumed], "conversation", agent_name="general")
    assert GRAPH_TEXT not in evidence
    assert "hello" not in evidence  # The reaction proves approval to rerun, not authorship of the copied prompt.

    await _emit(turn.bot, original, event_id="$sibling")
    await inbox.wait_for_source_owned_inbox_responses()
    sibling = storage.logged_runs(session_id)[-1].run
    assert sibling.run_id != resumed.run.run_id
    assert not (sibling.metadata or {}).keys() & {CONTINUED_RUNS_METADATA_KEY, RECALL_SOURCES_RUN_METADATA_KEY}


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
    model = {"invalid-model": "missing", "invalid-level": "default@missing"}.get(kind)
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


@pytest.mark.parametrize("parked", [False, True], ids=["interrupted", "draining"])
async def test_a_journaled_rerun_replays_if_it_cannot_start_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parked: bool,
) -> None:
    """A lost or parked handoff keeps its rerun and bound model pending for the journal."""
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
    with (
        patch.object(turn.runner.inbox, "track_inbox_response", side_effect=lose_task),
        patch.object(turn.bot.client, "_send", new_callable=AsyncMock) as matrix_request,
    ):
        await _emit(turn.bot, original)
    matrix_request.assert_not_awaited()
    principal = turn.bot.journal_principal()
    rerun_id = "rerun:$reaction"
    assert statuses == ["scheduled"]
    assert await principal.is_pending(rerun_id)
    assert await principal.replies.for_sources((rerun_id,)) is None

    dispatcher = turn.bot._journal_dispatcher
    dispatcher.release_turn_replay()
    if parked:
        turn.bot._runtime_view.begin_draining()
        await _emit(turn.bot, original, event_id="$late-reaction")
        assert statuses.pop() == "unavailable"
        assert not await principal.is_pending("rerun:$late-reaction")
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
    assert "Recovered." in turn.homeserver.bodies
    await _emit(turn.bot, original)
    assert statuses == ["scheduled", "duplicate"]
    assert len(turn.models["other"].requests) == 1
