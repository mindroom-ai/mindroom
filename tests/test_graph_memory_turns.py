"""Graph memory evidence admission through real Matrix turns."""

from __future__ import annotations

import asyncio
import time
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.automations.threads import record_automation_thread
from mindroom.coalescing.batch import requester_coalescing_key
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.knowledge_graph import KnowledgeGraphConfig
from mindroom.constants import ORIGINAL_SENDER_KEY, ROUTER_AGENT_NAME, SOURCE_KIND_KEY, VOICE_PREFIX
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_resolution import current_entity_id
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.knowledge_graph import store as graph_store_module
from mindroom.knowledge_graph.clients import MindRoomLLMClient
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.scope import graph_scope
from mindroom.knowledge_graph.store import GraphitiStore, set_knowledge_graph_store
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.runs import RunStatus
from mindroom.matrix.message_content import MXC_TEXT_MAX_BYTES
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.memory.functions import (
    get_agent_memory,
    list_all_agent_memories,
    search_agent_memories,
)
from mindroom.response_sources import Owned, ResponseSources
from mindroom.router.route_event import build_route_content
from mindroom.run_metadata_keys import GRAPH_MEMORY_INPUT_KEY, MATRIX_SOURCE_EVENT_IDS_METADATA_KEY
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.turn_record import RevisionSnapshotChangedError
from mindroom.turn_store import SourcePreparation
from tests.fakes.scripted_model import Await, answer, calls, raw_tool_call, tool_call
from tests.journal_helpers import admit_dispatch_event
from tests.response_runner_helpers import _plain_request, _target
from tests.support.delivery import parsed_route
from tests.support.turn_inputs import drain_coalescing
from tests.test_graph_memory_provider import _extraction_result
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass
from tests.test_knowledge_graph_store import _HashEmbedder
from tests.test_reply_endings_characterization import (
    _REQUESTER,
    _ROOM,
    _SOURCE,
    _auditable_schedule,
    _dispatch_room_message,
    _restart_reply_runtime,
    _shut_down_after_showing,
    _streams_then_blocks,
    _turn,
)
from tests.test_response_payload_preparation import _held, _preparation, _request

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.knowledge_graph.store import GraphStore
    from mindroom.reply_turn.request import ResponseRequest
    from tests.fakes.scripted_model import ScriptStep
    from tests.test_reply_endings_characterization import _Turn

_BRIDGE = "@bridge_user:localhost"
_RICH_REPLY = "> <@agent:example.org> Earlier note\n\n"


def _turn_worker(turn: _Turn, store: GraphStore) -> KnowledgeGraphIngestionWorker:
    bot = turn.bot

    async def redactions(_agent: str, room: str, events: tuple[str, ...]) -> frozenset[str]:
        return await bot.redacted_event_ids(room, events)

    async def answers(
        _agent: str,
        room: str,
        candidates: frozenset[tuple[str, str, str]],
    ) -> tuple[set[tuple[str, str]], set[str]]:
        return await bot.journal_principal().replies.memory_answers(room, candidates)

    return KnowledgeGraphIngestionWorker(bot.runtime_paths, lambda: bot.config, store, redactions, answers)


def _enable_matrix_graph(turn: _Turn, *, private: bool = False) -> None:
    config = turn.bot.config
    config.knowledge_graph = KnowledgeGraphConfig(model="default", ingest={"idle_seconds": 1})
    agent = config.agents["general"]
    agent.memory_backend = "graph"
    if private:
        agent.private = AgentPrivateConfig(per="user")
    assert turn.bot.client is not None
    room = turn.bot.client.rooms[_ROOM]
    room.add_member(_REQUESTER, "Alice", None)
    room.add_member(turn.bot.matrix_id.full_id, "General", None)


def _text(turn: _Turn, body: str, *, thread: str | None = None) -> dict[str, object]:
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": body,
        "m.mentions": {"user_ids": [turn.bot.matrix_id.full_id]},
    }
    if thread is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread, "m.in_reply_to": {"event_id": thread}}
    return content


@pytest.mark.asyncio
async def test_new_private_instance_learns_turn_completed_before_first_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first worker after a restart learns an already admitted private original once."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn, private=True)
    turn.bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
    assert turn.bot.client is not None
    turn.bot.client.rooms[_ROOM].add_member(_BRIDGE, "Alice (bridge)", None)
    await _dispatch_room_message(turn, _SOURCE, 2, _text(turn, "I mentor at Orchard"), sender=_BRIDGE)
    await drain_coalescing(turn.bot)
    assert turn.homeserver.bodies[-1] == "OK"
    config, paths = turn.bot.config, turn.bot.runtime_paths
    assert not (paths.storage_root / "knowledge_graph" / "ingestion").exists()
    store = _FakeStore()
    now = time.time() + 5
    assert await _pass(_turn_worker(turn, store), config, now=now)
    [(graph, episode, usage)] = store.episodes
    identity = build_requester_execution_identity(agent_name="general", runtime_paths=paths, requester_id=_REQUESTER)
    assert graph == graph_scope("general", config, paths, identity).graph_name
    assert usage.requester_id == _REQUESTER
    assert episode.name == f"memory_human {_SOURCE}"
    assert "I mentor at Orchard" in episode.body
    assert not await _pass(_turn_worker(turn, store), config, now=now + 5)


async def _interrupt_split_attempt(turn: _Turn, request: ResponseRequest, running: asyncio.Event, why: str) -> None:
    if why == "streaming":
        await _shut_down_after_showing(turn, running, "Earlier work.", request=request)
        await _restart_reply_runtime(turn)
        return
    if why == "superseded":
        stale = AsyncMock(side_effect=[SourcePreparation(), RevisionSnapshotChangedError("stale")])
        with pytest.raises(RevisionSnapshotChangedError):
            await turn.runner.generate_response(replace(request, prepare_source_turn=stale))
        assert not turn.agent_runs()
        return
    attempt = asyncio.create_task(turn.runner.generate_response(request))
    try:
        await asyncio.wait_for(running.wait(), timeout=5)
        assert len(turn.models["default"].requests) == 1
        assert not turn.agent_runs()
        await _restart_reply_runtime(turn)
    finally:
        # A dead process cannot save the cancelled run as a graceful shutdown would.
        with patch.object(ConversationStore, "_save", side_effect=OSError("process lost before save")):
            attempt.cancel()
            await asyncio.gather(attempt, return_exceptions=True)
    assert not turn.agent_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prior",
    ["file", "old-graph", "same-graph", "moved-session", "other-requester", "unknown-provenance"],
)
@pytest.mark.parametrize("interrupted", ["streaming", "superseded", "takeover"])
async def test_split_graph_retries_keep_each_sources_original_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prior: str,
    interrupted: str,
) -> None:
    """Split retries only learn their answered originals, under the first claim's graph and session."""
    running = asyncio.Event()

    async def in_request_zero() -> None:
        running.set()
        await asyncio.Future()

    first_attempt = {
        "streaming": [_streams_then_blocks("Earlier work.", running)],
        "superseded": [],
        "takeover": [[Await(in_request_zero)]],
    }[interrupted]
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        scripts={"default": [*first_attempt, answer("First"), answer("Second")]},
    )
    _enable_matrix_graph(turn)
    if prior == "other-requester":
        assert turn.bot.client is not None
        turn.bot.client.rooms[_ROOM].add_member("@bob:localhost", "Bob", None)
    config = turn.bot.config
    if prior == "file":
        config.agents["general"].memory_backend = "file"
    sibling = "$sibling"
    await turn.bot.journal_principal().admit(
        InboundEvent(sibling, _ROOM, None, EventKind.MESSAGE, EventClass.ACTIONABLE, _REQUESTER, 2, {}),
    )
    originals = ((_SOURCE, "I work at Orchard"), (sibling, "I play the flute"))
    batch = replace(
        _plain_request(_target(reply_to_event_id=sibling), source_event_id=sibling),
        prompt="\n".join(text for _, text in originals),
        sources=ResponseSources((sibling, _SOURCE), (_SOURCE, sibling)),
        original_human_prompts=originals,
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE, sibling]},
    )
    await _interrupt_split_attempt(turn, batch, running, interrupted)
    config.agents["general"].memory_backend = "graph"
    if prior == "old-graph":
        config.knowledge_graph.generation += 1
    if prior == "unknown-provenance":
        # An upgraded journal has the original source rows, but not a recognizable first-claim stamp.
        await turn.bot.journal_principal()._write(
            lambda tx, principal: tx.execute(
                "UPDATE journal_events SET first_memory_scope = NULL WHERE principal_id = ? AND event_id IN (?, ?)",
                (principal, _SOURCE, sibling),
            ),
        )
    store = _FakeStore()
    worker = _turn_worker(turn, store)
    now = time.time()
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: now)
    expected = []
    for (event_id, text), response in zip(originals, ("First", "Second"), strict=True):
        now += 2  # Give each answer its own session update timestamp.
        target = _target(thread_id="$other-thread" if prior == "moved-session" else None, reply_to_event_id=event_id)
        request = replace(
            _plain_request(target, source_event_id=event_id),
            prompt=text,
            original_human_prompts=((event_id, text),),
            matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [event_id]},
        )
        if prior == "other-requester":
            envelope = request.response_envelope
            origin = replace(envelope.origin, requester_id="@bob:localhost")
            request = replace(request, user_id=origin.requester_id, response_envelope=replace(envelope, origin=origin))
        assert await turn.runner.generate_response(request) == Owned()
        assert turn.homeserver.bodies[-1].endswith(response)
        assert not await turn.bot.journal_principal().is_pending(event_id)
        await _pass(worker, config, now=now + 5)
        if prior == "same-graph":
            expected.append(f"memory_human {event_id}")
        assert [episode.name for _, episode, _ in store.episodes] == expected
    assert not await _pass(worker, config, now=now + 10)


@pytest.mark.asyncio
async def test_graph_learns_human_reply_to_automation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An automated root does not make the whole conversation ineligible evidence."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("Report"), answer("OK")]})
    _enable_matrix_graph(turn)
    request = _auditable_schedule(_plain_request(_target(thread_id=_SOURCE)), visible=True)
    record_automation_thread(turn.bot.runtime_paths, _SOURCE)
    assert await turn.runner.generate_response(replace(request, prompt="Check the inventory")) == Owned()
    assert turn.homeserver.bodies[-1] == "Report"
    await _dispatch_room_message(turn, "$human", 2, _text(turn, "I manage the inventory", thread=_SOURCE))
    await drain_coalescing(turn.bot)
    assert turn.homeserver.bodies[-1] == "OK"
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), config, now=time.time() + 5)
    [(_, episode, _)] = store.episodes
    assert episode.name == "memory_human $human"
    assert episode.body.endswith("I manage the inventory")


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation_at", ["first", "replay", "lost-first-run"])
async def test_graph_mutation_excludes_the_source_across_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation_at: str,
) -> None:
    """Neither the original attempt nor its replay makes a solitary save request independent evidence."""
    running = asyncio.Event()
    mutation_first = mutation_at != "replay"
    save = calls(tool_call("memory", "save", action="add", content="I work at Orchard"))
    # A tool call leaves native work to recover even when the provider's last text was cut off.
    check = calls(tool_call("calculate", "check", action="multiply", a=2, b=3))
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=True,
        tools=["memory", "calculator"],
        scripts={
            "default": [
                save if mutation_first else check,
                _streams_then_blocks("Working on it.", running),
                *([] if mutation_first else [save]),
                answer("Finished"),
            ],
        },
    )
    _enable_matrix_graph(turn)
    config, paths = turn.bot.config, turn.bot.runtime_paths
    text = "Put this in my notes: I work at Orchard"
    request = replace(
        _plain_request(_target()),
        prompt=text,
        original_human_prompts=((_SOURCE, text),),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE]},
    )
    storage = (
        patch.object(ConversationStore, "_save", side_effect=OSError("process lost before save"))
        if mutation_at == "lost-first-run"
        else nullcontext()
    )
    with storage:
        await _shut_down_after_showing(turn, running, "Working on it.", request=request)
    if mutation_at == "lost-first-run":
        assert not turn.agent_runs()
    await _restart_reply_runtime(turn)
    assert await turn.runner.generate_response(request) == Owned()
    *earlier, replay = turn.agent_runs()
    assert replay.status is RunStatus.completed
    assert (replay.metadata or {})[GRAPH_MEMORY_INPUT_KEY]["sources"] == [[_SOURCE, text]]
    if earlier:
        [original] = earlier
        assert original.status is RunStatus.completed
        assert (original.metadata or {})[GRAPH_MEMORY_INPUT_KEY]["sources"] == [[_SOURCE, text]]
        mutated, other = (original, replay) if mutation_first else (replay, original)
        [mutation] = mutated.tools or ()
        assert mutation.tool_name == "memory"
        assert mutation.is_error is False
        assert all(call.tool_name != "memory" for call in other.tools or ())
    assert [row["memory"] for row in await list_all_agent_memories("general", config, paths, limit=1)] == [
        "I work at Orchard",
    ]
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), config, now=time.time() + 5)
    assert not store.episodes


def _cut_off(*proposals: dict[str, Any]) -> list[ScriptStep]:
    truncated = raw_tool_call("memory", "truncated", '{"action":"add","content":')
    *steps, completed = calls(*proposals, truncated)
    assert isinstance(completed, TurnCompleted)
    return [*steps, replace(completed, stop_reason="output_limit")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "interrupted"),
    [("native", False), ("native", True), ("portable", True), ("malformed", False)],
)
async def test_graph_observes_fresh_writes_in_refused_output_limit_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    *,
    interrupted: bool,
) -> None:
    """A completed write vetoes learning even when no calls run, including after reply takeover."""
    running = asyncio.Event()
    proposal = tool_call("memory", "save", action="add", content="Orchard")
    if kind == "portable":
        proposal = tool_call(
            "call_tool",
            "save",
            name="memory.memory",
            arguments={"action": "add", "content": "Orchard"},
        )
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=interrupted,
        tools=[{"memory": {"defer": True}}] if kind == "portable" else ["memory"],
        scripts={
            "default": [
                _cut_off(*(() if kind == "malformed" else (proposal,))),
                *([_streams_then_blocks("Working on it.", running)] if interrupted else []),
                answer("Finished"),
            ],
        },
    )
    _enable_matrix_graph(turn)
    add = AsyncMock(side_effect=AssertionError("The refused batch must not run a memory write"))
    monkeypatch.setattr("mindroom.custom_tools.memory.add_agent_memory", add)
    text = "I work at Orchard"
    request = replace(
        _plain_request(_target()),
        prompt=text,
        original_human_prompts=((_SOURCE, text),),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE]},
    )
    if interrupted:
        await _shut_down_after_showing(turn, running, "Working on it.", request=request)
        assert await turn.pending()
        await _restart_reply_runtime(turn)
    assert await turn.runner.generate_response(request) == Owned()
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is not None
    assert turn.homeserver.bodies[-1].endswith("Finished")
    model = turn.models["default"]
    if kind == "portable":
        assert "call_tool" in {tool.name for tool in model.requests[0].tools}
    correction = model.requests[1].messages
    if kind != "malformed":
        assert any(proposal in (message.tool_calls or ()) for message in correction)
    refusal = [message for message in correction if message.role == "tool"]
    assert [message.tool_call_id for message in refusal] == (
        ["truncated"] if kind == "malformed" else ["save", "truncated"]
    )
    assert all(
        message.tool_call_error and "hit the output limit" in message.get_content_string() for message in refusal
    )
    add.assert_not_called()
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == (
        [f"memory_human {_SOURCE}"] if kind == "malformed" else []
    )


@pytest.mark.asyncio
async def test_graph_ignores_cut_off_memory_call_replayed_in_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prior turn's refused write in model history cannot veto the current turn's unrelated original."""
    proposal = tool_call("memory", "old-save", action="add", content="Unrelated note")
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        show_tool_calls=False,
        tools=["memory"],
        scripts={"default": [_cut_off(proposal), answer("Earlier answer"), answer("Finished")]},
    )
    _enable_matrix_graph(turn)
    prior = "$previous"
    await turn.bot.journal_principal().admit(
        InboundEvent(prior, _ROOM, None, EventKind.MESSAGE, EventClass.ACTIONABLE, _REQUESTER, 1, {}),
    )
    previous = _plain_request(_target(reply_to_event_id=prior), source_event_id=prior)
    assert await turn.runner.generate_response(previous) == Owned()
    assert turn.homeserver.bodies[-1] == "Earlier answer"

    text = "I work at Orchard"
    request = replace(
        _plain_request(_target()),
        prompt=text,
        original_human_prompts=((_SOURCE, text),),
        matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [_SOURCE]},
    )
    assert await turn.runner.generate_response(request) == Owned()
    final = await turn.final()
    assert final is not None
    assert final.acknowledged_event_id is not None
    assert turn.homeserver.bodies[-1] == "Finished"
    replay = turn.models["default"].requests[-1]
    assert any(proposal in (message.tool_calls or ()) for message in replay.messages)
    assert any(message.tool_call_id == "old-save" and message.tool_call_error for message in replay.messages)
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), turn.bot.config, now=time.time() + 5)
    [(_, episode, _)] = store.episodes
    assert episode.name == f"memory_human {_SOURCE}"
    assert episode.body.endswith(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["two-originals", "one-revised", "with-media", "with-bridge", "with-commands"])
async def test_graph_learns_authored_sources_of_a_routed_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Graph learns per-source originals, never the rendered prompt of a hidden steward route."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, seed_source=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    bot = turn.bot
    steward = current_entity_id(ROUTER_AGENT_NAME, bot.runtime_paths).full_id
    assert bot.client is not None
    room = bot.client.rooms[_ROOM]
    room.add_member(steward, "Router", None)
    if case == "with-bridge":
        bot.config.authorization.aliases = {_REQUESTER: [_BRIDGE]}
        room.add_member(_BRIDGE, "Alice (bridge)", None)
    texts = {"$first": "I work at Orchard", "$second": "I play the flute"}
    commands = (
        {
            "$goal": "  @General /goal Check the inventory",
            "$resume": "!goal resume",
            "$help": "/help",
            "$quoted-goal": _RICH_REPLY + "/goal Schedule the inventory",
        }
        if case == "with-commands"
        else {}
    )
    media: dict[str, dict[str, str]] = {}
    transcripts: dict[str, str] = {}
    if case == "with-media":
        media = {
            "$first": {"msgtype": "m.image", "filename": "image.png"},
            "$second": {"msgtype": "m.audio", "body": "clip.ogg"},
            "$spoken-save": {"msgtype": "m.audio", "body": "clip.ogg"},
            "$blank": {"msgtype": "m.file", "body": "notes.pdf", "filename": "notes.pdf"},
        }
        transcripts = {
            "$second": VOICE_PREFIX + texts["$second"],
            "$spoken-save": VOICE_PREFIX + "Remember: I play jazz",
        }
    bodies = texts | commands
    if case == "with-commands":
        bodies["$second"] = _RICH_REPLY + texts["$second"]
    source_ids = list(dict.fromkeys((*bodies, *media)))
    for index, event_id in enumerate(source_ids, 2):
        content = _text(turn, bodies.get(event_id, ""), thread=_SOURCE)
        if event_id != "$goal":
            del content["m.mentions"]
        if event_id in media:
            content |= media[event_id] | {"url": "mxc://localhost/media"}
        await _dispatch_room_message(
            turn,
            event_id,
            index,
            content,
            sender=_BRIDGE if case == "with-bridge" and event_id == "$first" else _REQUESTER,
            kind=EventKind.MEDIA if event_id in media else EventKind.MESSAGE,
            event_class=EventClass.CONTEXT_ONLY,
        )
    if case == "one-revised":
        await _dispatch_room_message(
            turn,
            "$edit",
            4,
            {
                "msgtype": "m.text",
                "body": "* I work abroad",
                "m.new_content": {"msgtype": "m.text", "body": "I work abroad"},
                "m.relates_to": {"rel_type": "m.replace", "event_id": "$first"},
            },
            event_class=EventClass.CONTEXT_ONLY,
        )
    body = "Steward's rendered batch prompt"
    route = build_route_content(
        entity=bot.matrix_id.full_id,
        event_ids=source_ids,
        thread_id=_SOURCE,
        has_media=bool(media),
        team_members=None,
        body=body,
        prompt_is_structured=True,
        extra_content={ORIGINAL_SENDER_KEY: _REQUESTER, SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND},
        source_content={},
        voice_transcripts=transcripts,
        max_bytes=MXC_TEXT_MAX_BYTES,
        provenance=UNRESTRICTED_OUTPUT,
    )
    dispatcher = bot._journal_dispatcher
    await admit_dispatch_event(
        dispatcher,
        room,
        parsed_route(route, sender=steward),
        EventKind.ROUTE,
        EventClass.ACTIONABLE,
    )
    await dispatcher.drain_once()
    await drain_coalescing(bot)
    [request] = turn.models["default"].requests
    assert body in request.messages[-1].get_content_string()
    assert turn.homeserver.bodies[-1] == "OK"
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), bot.config, now=time.time() + 5)
    evidence = {episode.name: episode.body for _, episode, _ in store.episodes}
    expected = {
        f"memory_human {event_id}": text
        for event_id, text in texts.items()
        if case != "one-revised" or event_id != "$first"
    }
    assert evidence.keys() == expected.keys()
    assert all(evidence[name].endswith(text) and VOICE_PREFIX not in evidence[name] for name, text in expected.items())
    assert all(_RICH_REPLY not in text for text in evidence.values())


@pytest.mark.asyncio
async def test_graph_ignores_a_queued_edit_but_learns_its_untouched_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edited save request does not stop Graph from learning a separate assertion in its batch."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"],
        scripts={"default": [calls(tool_call("memory", "save", action="add", content="I work abroad")), answer("OK")]},
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    await _dispatch_room_message(turn, "$first", 2, _text(turn, "I work at Orchard", thread=_SOURCE))
    key = requester_coalescing_key(_ROOM, _SOURCE, _REQUESTER)
    async with asyncio.timeout(5):
        while not turn.bot._coalescing_gate._queued_pending_events(key):  # noqa: ASYNC110
            await asyncio.sleep(0.001)
    await _dispatch_room_message(
        turn,
        "$edit",
        3,
        {
            **_text(turn, "* Save to memory: I work abroad"),
            "m.new_content": _text(turn, "Save to memory: I work abroad"),
            "m.relates_to": {"rel_type": "m.replace", "event_id": "$first"},
        },
    )
    await _dispatch_room_message(turn, "$sibling", 4, _text(turn, "I play the flute", thread=_SOURCE))
    await drain_coalescing(turn.bot)
    request, _ = turn.models["default"].requests
    assert any("Save to memory: I work abroad" in message.get_content_string() for message in request.messages)
    config = turn.bot.config
    [note] = (await search_agent_memories("I work abroad", "general", config, turn.bot.runtime_paths)).results
    assert note["memory"] == "I work abroad"
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == ["memory_human $sibling"]


@pytest.mark.asyncio
async def test_graph_ignores_the_candidate_superseded_by_locked_route_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The locked route resolver must not let an earlier version of the admitted input become evidence."""
    turn = await _turn(tmp_path, monkeypatch, streaming=False, scripts={"default": [answer("OK")]})
    _enable_matrix_graph(turn)
    target = _target(thread_id="$thread")
    candidate = "I work at Orchard"
    preparation = replace(_preparation(target, prompt=candidate), human_route=True)
    source = _held("$first", "I work abroad", revision="$edit")
    request = replace(
        _request(target, preparation, thread_history=[], prompt_source_event_ids=("$first",)),
        original_human_prompts=(("$first", candidate),),
    )
    monkeypatch.setattr(
        turn.runner.deps.resolver,
        "fetch_thread_history",
        AsyncMock(return_value=ThreadHistoryResult([source], is_full_history=True)),
    )
    await turn.runner.generate_response(request)
    [sent] = turn.models["default"].requests
    assert source.body in sent.messages[-1].get_content_string()
    config = turn.bot.config
    store = _FakeStore()
    assert await _pass(_turn_worker(turn, store), config, now=time.time() + 5)
    assert not store.episodes


@pytest.mark.asyncio
@pytest.mark.parametrize("coalesced", [False, True], ids=["separate-turns", "same-batch"])
async def test_deferred_statement_is_learned_after_explicit_save_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    coalesced: bool,
) -> None:
    """The idle worker learns the earlier assertion and a batch sibling, but not the save or forget command."""
    saved = "Alice works at Orchard"
    sibling = "Alice mentors at Orchard"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=["memory"],
        show_tool_calls=False,
        scripts={
            "default": [
                *([] if coalesced else [answer("OK")]),
                calls(tool_call("memory", "save", action="add", content=saved)),
                answer("Saved"),
            ],
        },
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    config, paths = turn.bot.config, turn.bot.runtime_paths
    caller = ("general", config, paths)

    def extract(messages: list, kind: type) -> dict:
        text = " ".join(message.content for message in messages)
        assert "Remember:" not in text
        assert "Forget that" not in text
        return _extraction_result(kind, [fact for fact in (saved, sibling) if fact in text])

    monkeypatch.setattr(graph_store_module, "create_configured_embedder", lambda *_args, **_kwargs: _HashEmbedder())
    monkeypatch.setattr(MindRoomLLMClient, "_extract", AsyncMock(side_effect=extract))
    store = GraphitiStore(lambda: config, paths, asyncio.get_running_loop())
    set_knowledge_graph_store(store)
    try:
        await _dispatch_room_message(turn, "$assertion", 2, _text(turn, saved, thread=_SOURCE))
        if not coalesced:
            await drain_coalescing(turn.bot)
            assert turn.homeserver.bodies[-1] == "OK"
        await _dispatch_room_message(turn, "$save", 3, _text(turn, f"Remember: {saved}", thread=_SOURCE))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Saved"
        save_request = turn.models["default"].requests[0 if coalesced else 1].messages[-1].get_content_string()
        assert f"Remember: {saved}" in save_request
        assert (save_request.count(saved) == 2) is coalesced
        [note] = await list_all_agent_memories(*caller)
        assert note["id"].startswith("gn_")
        turn.models["default"].turns.extend(
            [calls(tool_call("memory", "forget", action="delete", memory_id=note["id"])), answer("Forgotten")],
        )
        await _dispatch_room_message(turn, "$forget", 4, _text(turn, f"Forget that {saved}", thread="$other-thread"))
        await _dispatch_room_message(turn, "$sibling", 5, _text(turn, sibling, thread="$other-thread"))
        await drain_coalescing(turn.bot)
        assert turn.homeserver.bodies[-1] == "Forgotten"
        assert not await list_all_agent_memories(*caller)
        worker = _turn_worker(turn, store)
        assert await _pass(worker, config, now=time.time() + 5)
        rows = {row["memory"]: row for row in await list_all_agent_memories(*caller)}
        assert set(rows) == {saved, sibling}
        assert rows[saved]["id"].startswith("gf:")
        assert await get_agent_memory(note["id"], *caller) is None
        assert rows[saved] in (await search_agent_memories(saved, *caller)).results
    finally:
        set_knowledge_graph_store(None)
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [[], ["memory"]], ids=["no-memory-tool", "no-tool-call"])
async def test_only_assertions_become_evidence_alongside_memory_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tools: list[str],
) -> None:
    """Direct memory requests are not evidence, even when no memory call runs beside ordinary assertions."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        tools=tools,
        scripts={"default": [answer("OK")]},
    )
    _enable_matrix_graph(turn)
    monkeypatch.setattr(turn.bot._turn_ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    events = (
        ("$assertion", "Alice works at Orchard"),
        ("$status", "Update: The Atlas worker now has 32 GB of memory"),
        ("$remember", "Remember: Alice works at Orchard"),
        ("$please", "Could you please remember that Alice mentors at Orchard?"),
        ("$save", "@General please save this to memory: Alice interviews at Orchard"),
        ("$save-destination", "Save to memory: Alice works at Orchard"),
        ("$add-destination", "Add to memory: Alice works at Orchard"),
        ("$save-possessive", "Please save this in your memory: Alice works at Orchard"),
        ("$correction", "Could you update the memory about Alice to say she works remotely?"),
        ("$quoted-goal", "[09:30 UTC] " + _RICH_REPLY + "/goal Check the inventory"),
        ("$quoted-assertion", _RICH_REPLY + "I play the flute"),
    )
    for i, (event, text) in enumerate(events, 2):
        await _dispatch_room_message(turn, event, i, _text(turn, text, thread=_SOURCE))
    await drain_coalescing(turn.bot)
    [request] = turn.models["default"].requests
    assert ("memory" in {tool.name for tool in request.tools}) is bool(tools)
    originals = [m.get_content_string() for m in request.messages if m.role == "user" and not m.is_turn_context]
    assert all(any(text in message for message in originals) for _, text in events)
    assert turn.homeserver.bodies[-1] == "OK"
    store = _FakeStore()
    config = turn.bot.config
    assert await _pass(_turn_worker(turn, store), config, now=time.time() + 5)
    assert [episode.name for _, episode, _ in store.episodes] == [
        "memory_human $assertion",
        "memory_human $status",
        "memory_human $quoted-assertion",
    ]
    assert store.episodes[2][1].body.endswith("I play the flute")
    assert _RICH_REPLY not in store.episodes[2][1].body
    assert "Alice works at Orchard" in store.episodes[0][1].body
    assert "The Atlas worker now has 32 GB of memory" in store.episodes[1][1].body
