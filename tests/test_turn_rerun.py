"""A reaction reruns an authorized completed reply as a new turn, not an edit."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import nio
import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.models import ModelConfig
from mindroom.hooks import EVENT_REACTION_RECEIVED, EVENT_TURN_RESOLVE_PLAN, TurnPlan, hook
from mindroom.matrix.users import AgentMatrixUser
from mindroom.turn_record import SourceEventMetadata, TurnRecord
from tests.bot_helpers import dispatch_reaction_durably, make_test_agent_bot
from tests.conftest import TEST_PASSWORD, make_matrix_client_mock
from tests.fakes.scripted_model import answer
from tests.identity_helpers import persist_entity_accounts
from tests.response_runner_helpers import _plain_request, _target
from tests.test_reply_endings_characterization import _turn
from tests.test_turn_lifecycle_events import _publish_hooks

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.hooks import ReactionReceivedContext, TurnPlanContext, TurnRerunResult
    from tests.runtime_fakes import ReadyRuntime
    from tests.test_reply_endings_characterization import _Turn

pytestmark = pytest.mark.asyncio


async def _original(turn: _Turn, *, mixed: bool = False, echo: bool = False) -> str:
    request = _plain_request(_target(thread_id="$root"))
    store = turn.bot._turn_store
    record = await store.get_turn_record("$event")
    assert record is not None
    assert (
        await store.record_pending_turn(
            TurnRecord.create(
                ["$event"],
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


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("voice-echo", "not_found"),
        ("not-owner", "unauthorized"),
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
    original = await _original(turn, mixed=kind == "mixed-speaker", echo=kind == "voice-echo")
    model = {"invalid-model": "missing", "invalid-level": "default@missing"}.get(kind)
    seen: list[TurnRerunResult] = []

    @hook(EVENT_REACTION_RECEIVED)
    async def rerun(ctx: ReactionReceivedContext) -> None:
        seen.append(await ctx.request_rerun(model_name=model))

    _publish_hooks(turn.bot, [rerun])
    sender = {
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


async def test_reaction_on_a_peer_reply_uses_the_owner_and_the_resolved_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    await _emit(peer, original, sender="@bridge:localhost")
    await turn.runner.inbox.wait_for_source_owned_inbox_responses()
    [result] = seen
    assert result.status == "scheduled"
    assert result.agent_name == "general"
    assert plan_requesters == ["@user:localhost"]
    assert "Retry." in turn.homeserver.bodies
    assert await peer.journal_principal().replies.for_sources(("rerun:$reaction",)) is None
