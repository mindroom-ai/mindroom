"""Graph recall keeps its ingestion and outbound-reranking boundaries in live turn flows."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, Mock

import nio
import pytest

from mindroom.ai import ai_response
from mindroom.ai_policy_audit import audit_ai_policy
from mindroom.attachments.storage import _attachment_id_for_event, mentions_attachments, register_local_attachment
from mindroom.config.main import Config
from mindroom.constants import ATTACHMENT_IDS_KEY, VOICE_PREFIX
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.history.run_checkpoint import link_response_event
from mindroom.memory.functions import add_agent_memory
from mindroom.participation_hook import _project_external_decision_messages
from mindroom.prompt_message_tags import parse_msg_tags
from mindroom.run_metadata_keys import RECALL_SOURCES_RUN_METADATA_KEY
from mindroom.session_ids import create_session_id
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.user_turn_time import strip_user_turn_time_prefix
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.journal_membership_helpers import admit_room_membership
from tests.response_runner_helpers import _target
from tests.runtime_fixture_helpers import serve_media_from_download
from tests.runtime_fixture_helpers import test_runtime_paths as make_runtime_paths
from tests.support.composable_graph_memory import GRAPH_TEXT, composed_graph_config, episode_text, graph_prompt_parts
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_model_providers, make_turn_context, make_visible_message
from tests.test_knowledge_graph_ingestion import _FakeStore, _pass, _worker
from tests.test_memory_file_backend import _semantic_index
from tests.test_reply_endings_characterization import _dispatch_room_message, _turn

if TYPE_CHECKING:
    from pathlib import Path

_WRITER = "The Atlas observatory needs a checklist."
_PROMPT = "What happened at the Atlas observatory?"


@pytest.mark.asyncio
async def test_thread_fallback_cannot_reingest_a_graph_informed_reply_behind_the_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
) -> None:
    """Both events of a split reply remain context even after the agent opts out of automatic recall."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"mind": {"display_name": "Mind", "knowledge_graph": True, "tools": ["calculator"]}},
            "defaults": {"tools": [], "num_history_runs": 1, "compaction": {"enabled": False}},
            "memory": {"backend": "none", "recall": ["knowledge_graph"]},
            "knowledge_graph": {"model": "default", "ingest": {"idle_seconds": 1}},
        },
    )
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths, usernames={"mind": "bot"})
    now = int(time.time())
    monkeypatch.setattr("mindroom.session_storage.store.time", lambda: now)
    room, requester = "!room:localhost", "@alice:localhost"
    session_id = create_session_id(room, "$root")
    ctx = make_turn_context(
        "mind",
        session_id=session_id,
        requester_id=requester,
        room_id=room,
        thread_id="$root",
        reply_to_event_id="$root",
    )
    calculation = calls(tool_call("calculate", "sum", action="add", a=2, b=3))
    continuation = "The crew is already taking measurements."
    model = ScriptedModel([answer(f"{GRAPH_TEXT}\n\n{continuation}"), calculation, answer("Five.")])
    install_model_providers(monkeypatch, {"default": model})
    first = await ai_response(replace(ctx, prompt=_PROMPT + " notes" * 10_000), paths, config)
    assert first.completed is not None, first.text
    assert first.completed.run_id is not None
    storage = create_session_storage("mind", config, paths, None)
    # Delivery links only the first Matrix event for a split reply.
    link_response_event(storage, session_id, first.completed.run_id, "$reply")
    graph = _FakeStore()
    worker = _worker(config, paths, graph)
    assert await _pass(worker, config, now=now + 5)
    first_episodes = len(graph.episodes)
    assert all(GRAPH_TEXT not in episode.body and continuation not in episode.body for _, episode, _ in graph.episodes)

    # The second turn uses Matrix fallback (not the stored run) and doesn't recall the graph itself.
    now += 10
    prompt = "A new dome arrived today. What is 2 plus 3?"
    seen = [
        make_visible_message(sender="@bot:localhost", body=GRAPH_TEXT, event_id="$reply"),
        make_visible_message(sender="@bot:localhost", body=continuation, event_id="$continuation"),
    ]
    later = replace(ctx, prompt=prompt, reply_to_event_id="$next", thread_history=seen)
    updated = config.authored_model_dump()
    updated["models"]["default"]["context_window"] = 8_000
    updated["memory"].pop("recall", None)  # Keep the legacy graph tools and ingestion, not automatic recall.
    legacy = Config.model_validate(updated)
    second = await ai_response(later, paths, legacy)
    assert second.completed is not None, second.text
    graph_search.assert_awaited_once()
    fallback = "\n".join(m.get_content_string() for m in model.requests[1].messages if m.meta.own_thread_message)
    assert GRAPH_TEXT in fallback
    assert continuation in fallback
    assert await _pass(_worker(legacy, paths, graph), legacy, now=now + 5)
    later_bodies = "\n".join(episode.body for _, episode, _ in graph.episodes[first_episodes:])
    assert GRAPH_TEXT not in later_bodies
    assert continuation not in later_bodies
    assert "A new dome arrived today" in later_bodies
    assert '"result": 5.0' in later_bodies
    assert "Mind: Five." in later_bodies


@pytest.mark.parametrize("recalled", [True, False], ids=["strict", "ordinary"])
@pytest.mark.asyncio
async def test_delayed_ingestion_does_not_mistake_a_retired_peer_for_a_human(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    recalled: bool,
) -> None:
    """A peer account still belongs to a bot when graph ingestion first sees its stored text after reload."""
    config = composed_graph_config(
        "none",
        graph=recalled,
        agents={
            "mind": {"display_name": "Mind", "knowledge_graph": True},
            "peer": {"display_name": "Atlas Peer", "memory_backend": "none"},
        },
        knowledge_graph={"model": "default", "ingest": {"idle_seconds": 1}},
        mindroom_user={"username": "local_human"},
    )
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths, usernames={"peer": "actual_atlas_peer"})
    now = int(time.time())
    room = "!room:localhost"
    session_id = create_session_id(room, "$root")
    peer_text, human_text = "The spare lens is stored in cupboard three.", "I moved the telescope to the west dome."
    seen = [
        make_visible_message(sender="@actual_atlas_peer:localhost", body=peer_text, event_id="$peer"),
        make_visible_message(sender="@local_human:localhost", body=human_text, event_id="$human"),
    ]
    ctx = make_turn_context(
        "mind",
        session_id=session_id,
        requester_id="@alice:localhost",
        room_id=room,
        thread_id="$root",
        reply_to_event_id="$root",
    )
    model = ScriptedModel([answer("One observation recorded.")])
    install_model_providers(monkeypatch, {"default": model})
    result = await ai_response(replace(ctx, prompt=_PROMPT, thread_history=seen), paths, config)
    assert result.completed is not None, result.text
    assert graph_search.await_count == int(recalled)
    [saved] = create_session_storage("mind", config, paths, None).logged_runs(session_id)
    assert ((saved.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]) is recalled
    assert any(peer_text in msg.get_content_string() for msg in saved.run.messages)

    authored = config.authored_model_dump()
    del authored["agents"]["peer"]
    reloaded = Config.model_validate(authored)
    graph = _FakeStore()
    assert await _pass(_worker(reloaded, paths, graph), reloaded, now=now + 5)
    [episode] = [episode for _, episode, _ in graph.episodes if episode.kind == "conversation"]
    assert f"local_human: {human_text}" in episode.body
    assert (peer_text in episode.body) is not recalled, episode.body


@pytest.mark.parametrize("source", ["file", "voice"])
@pytest.mark.asyncio
async def test_attachments_keep_the_authored_text_but_not_generated_guidance_as_recalled_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    source: str,
) -> None:
    """Current attachments reach the model without making the tool guidance someone's words."""
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer(GRAPH_TEXT)]},
    )
    bot = turn.bot
    bot.config.memory.recall = ["knowledge_graph"]
    bot.config.knowledge_graph.model = "default"
    bot.config.agents["general"].knowledge_graph = True
    bot.config.agents["general"].thread_mode = "room"
    event_id = "$voice-note" if source == "voice" else "$captioned-file"
    target = _target(reply_to_event_id=event_id)
    client = bot.client
    assert isinstance(client, AsyncMock)
    client.download.return_value = MagicMock(spec=nio.DownloadResponse, body=b"Calibration readings")
    serve_media_from_download(client)
    await admit_room_membership(bot.journal_principal(), target.room_id, "join")
    caption = "The Atlas crew recorded new calibration readings."
    filename = "calibration.ogg" if source == "voice" else "calibration.txt"
    if source == "voice":
        bot.config.voice.enabled = True
        monkeypatch.setattr("mindroom.voice.handler._transcribe_audio", AsyncMock(return_value=caption))
        monkeypatch.setattr("mindroom.voice.handler._process_transcription", AsyncMock(return_value=caption))
    await _dispatch_room_message(
        turn,
        event_id,
        int(time.time() * 1000),
        {
            "msgtype": "m.audio" if source == "voice" else "m.file",
            "body": filename if source == "voice" else caption,
            "filename": filename,
            "url": "mxc://localhost/calibration",
            "info": {"mimetype": "audio/ogg" if source == "voice" else "text/plain"},
            "m.mentions": {"user_ids": [bot.matrix_id.full_id]},
        },
        kind=EventKind.MEDIA,
    )
    await drain_coalescing(bot)
    graph_search.assert_awaited_once()

    [request] = turn.models["default"].requests
    model_text = "\n".join(msg.get_content_string() for msg in request.messages)
    generated = {
        "file": "use tool calls to inspect or process them by ID",
        "voice": "Only inspect or re-transcribe",
    }[source]
    attachment_id = _attachment_id_for_event(event_id)
    assert mentions_attachments(model_text)
    for expected in (caption, GRAPH_TEXT, generated, filename, attachment_id):
        assert expected in model_text
    [saved] = turn.runner.deps.state_writer.create_storage(None).logged_runs(target.session_id)
    assert (saved.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]
    [attributed] = [msg for msg in saved.run.messages if caption in msg.get_content_string()]
    [(sender, _, body)] = parse_msg_tags(attributed.get_content_string(), default_sender="unknown")
    assert sender == "@user:localhost"
    assert caption in body
    assert generated in body

    evidence = episode_text(bot.config, [saved], "conversation", agent_name="general")
    authored = f"{VOICE_PREFIX}{caption}" if source == "voice" else caption
    assert evidence == f"user: {authored}"
    projection = _project_external_decision_messages([attributed])
    assert not isinstance(projection, str), projection
    [judgment] = projection
    assert caption in judgment.text
    assert ("[sent audio]" if source == "voice" else "[sent a file]") in judgment.text
    assert filename not in judgment.text
    if source != "voice":
        assert attachment_id not in judgment.text


@pytest.mark.parametrize("include_filename_line", [False, True], ids=["caption", "filename-line"])
@pytest.mark.asyncio
async def test_unseen_file_keeps_the_caption_but_not_the_annotation_as_recalled_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    include_filename_line: bool,
) -> None:
    """A stored Matrix-context caption is evidence; the annotation that resolves its file is not."""
    config = composed_graph_config("none")
    paths = make_runtime_paths(tmp_path)
    persist_entity_accounts(config, paths)
    room, thread, sender = "!room:localhost", "$root", "@alice:localhost"
    session = create_session_id(room, thread)
    file_path = tmp_path / "private-&-calibration.txt"
    file_path.write_text("Calibration data", encoding="utf-8")
    attachment_id = "att_unseen_calibration"
    assert (
        register_local_attachment(
            paths.storage_root,
            file_path,
            kind="file",
            attachment_id=attachment_id,
            room_id=room,
            thread_id=thread,
        )
        is not None
    )
    caption = "The Atlas crew measured a temperature change today."
    authored = f"{caption}\n{file_path.name}" if include_filename_line else caption
    seen = make_visible_message(
        sender=sender,
        body=authored,
        event_id="$earlier-file",
        room_id=room,
        thread_id=thread,
        content={"msgtype": "m.text", ATTACHMENT_IDS_KEY: [attachment_id]},
    )
    ctx = make_turn_context(
        "mind",
        session_id=session,
        requester_id=sender,
        room_id=room,
        thread_id=thread,
        reply_to_event_id="$question",
    )
    model = ScriptedModel([answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    result = await ai_response(replace(ctx, prompt=_PROMPT, thread_history=[seen]), paths, config)
    assert result.completed is not None, result.text
    graph_search.assert_awaited_once()
    [carried] = [
        msg for msg in model.requests[0].messages if caption in msg.get_content_string() and msg.role == "user"
    ]
    assert mentions_attachments(carried.get_content_string())
    assert attachment_id in carried.get_content_string()
    assert not carried.files
    [saved] = create_session_storage("mind", config, paths, None).logged_runs(session)
    assert (saved.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]
    [attributed] = [msg for msg in saved.run.messages if caption in msg.get_content_string()]
    [(said_by, _, body)] = parse_msg_tags(attributed.get_content_string(), default_sender="unknown")
    assert said_by == sender
    assert f'[attachments: {attachment_id} (file, "private-&amp;-calibration.txt")]' in body
    assert attributed.meta.media_msgtype is None
    projection = _project_external_decision_messages([attributed])
    assert not isinstance(projection, str), projection
    [judgment] = projection
    [(_, _, spoken)] = parse_msg_tags(judgment.text, default_sender="unknown")
    assert spoken == f"{caption}\n[sent a file]"
    evidence = episode_text(config, [saved], "conversation")
    assert evidence.splitlines() == [f"alice: {' '.join(authored.splitlines())}", f"alice: {_PROMPT}"]


@pytest.mark.parametrize("case", ["current", "carried", "ordinary", "markdown"])
@pytest.mark.asyncio
async def test_matrix_reply_fallback_is_not_human_evidence_after_graph_recall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    case: str,
) -> None:
    """Keep the client's quote in the model's actual Matrix input, but not as a new human assertion."""
    recalled = case != "ordinary"
    turn = await _turn(
        tmp_path,
        monkeypatch,
        streaming=False,
        seed_source=False,
        scripts={"default": [answer("Noted.")]},
    )
    bot = turn.bot
    bot.config.memory.recall = ["knowledge_graph"] if recalled else None
    bot.config.knowledge_graph.model = "default"
    bot.config.agents["general"].knowledge_graph = True
    thread_id = "$agent-answer" if case == "carried" else None
    bot.config.agents["general"].thread_mode = "thread" if thread_id else "room"
    target = _target(thread_id=thread_id, reply_to_event_id="$next" if thread_id else "$reply")
    await admit_room_membership(bot.journal_principal(), target.room_id, "join")
    # The carried reply quotes an emote, whose fallback adds "* " before the sender.
    quote = f"> {'* ' if thread_id else ''}<{bot.matrix_id.full_id}> Atlas belongs to Alice."
    if case == "markdown":
        quote = "> I moved the Atlas telescope."
    reply = f"{quote}\n\nAre you sure?"
    content: dict[str, object] = {
        "msgtype": "m.text",
        "body": reply,
        "m.mentions": {"user_ids": [bot.matrix_id.full_id]},
    }
    now = int(time.time() * 1000)
    if case != "markdown":
        relation: dict[str, object] = {"m.in_reply_to": {"event_id": "$agent-answer"}}
        if thread_id:
            relation.update(rel_type="m.thread", event_id=thread_id)
            await _dispatch_room_message(
                turn,
                thread_id,
                now - 1,
                {"msgtype": "m.emote", "body": "Atlas belongs to Alice."},
                sender=bot.matrix_id.full_id,
                event_class=EventClass.CONTEXT_ONLY,
            )
        content["m.relates_to"] = relation
    await _dispatch_room_message(
        turn,
        "$reply",
        now,
        content,
        event_class=EventClass.CONTEXT_ONLY if case == "carried" else EventClass.ACTIONABLE,
    )
    if case == "carried":
        await _dispatch_room_message(
            turn,
            "$next",
            now + 1,
            {
                "msgtype": "m.text",
                "body": _PROMPT,
                "m.mentions": {"user_ids": [bot.matrix_id.full_id]},
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": thread_id,
                    "m.in_reply_to": {"event_id": "$reply"},
                },
            },
        )
    await drain_coalescing(bot)
    assert graph_search.await_count == int(recalled)
    [request] = turn.models["default"].requests
    assert any(reply in msg.get_content_string() for msg in request.messages if msg.role == "user")
    [saved] = turn.runner.deps.state_writer.create_storage(None).logged_runs(target.session_id)
    assert ((saved.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]) is recalled
    [body] = [
        body
        for msg in saved.run.messages
        if msg.role == "user"
        for sender, _, body in parse_msg_tags(msg.get_content_string(), default_sender="unknown")
        if sender == "@user:localhost" and reply in body
    ]
    assert strip_user_turn_time_prefix(body) == reply
    if case == "carried":
        assert body != reply  # Fallback history has a real runtime-injected time prefix.
    evidence = episode_text(bot.config, [saved], "conversation", agent_name="general")
    if case in {"current", "carried"}:
        time_prefix = body.removesuffix(reply)
        expected = [f"user: {time_prefix}Are you sure?"]
        if case == "carried":
            expected.append(f"user: {_PROMPT}")
        assert evidence.splitlines() == expected
    else:
        assert " ".join(body.split()) in evidence


@pytest.mark.parametrize(
    ("backend", "mode", "provider", "global_rerank", "agent_rerank", "active"),
    [
        ("file", "keyword", "typesafe", None, None, False),
        ("file", "semantic", "cohere", None, None, False),
        ("file", "semantic", "typesafe", None, None, True),
        ("file", "semantic", "cohere", False, True, True),
        ("file", "semantic", "cohere", True, False, False),
        ("none", "keyword", "cohere", None, None, False),
        ("none", "semantic", "cohere", False, None, False),
    ],
)
@pytest.mark.asyncio
async def test_pooled_reranker_and_audit_respect_the_effective_search_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    backend: str,
    mode: str,
    provider: str,
    global_rerank: bool | None,
    agent_rerank: bool | None,
    active: bool,
) -> None:
    """A configured reranker alone doesn't authorize sending private memory and graph evidence to it."""
    reranker = {"provider": provider} | ({"model": "test-rerank"} if provider == "cohere" else {})
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {
                "mind": {
                    "display_name": "Mind",
                    "knowledge_graph": True,
                    "memory_search": {"rerank": agent_rerank},
                    "allow_ai_tags": ["approved"],
                },
            },
            "memory": {
                "backend": backend,
                "recall": ["file", "knowledge_graph"] if backend == "file" else ["knowledge_graph"],
                "search": {"mode": mode, "rerank": global_rerank},
            },
            "knowledge_graph": {"model": "default"},
            "reranker": reranker | {"tags": ["approved"]},
        },
    )
    paths = make_runtime_paths(tmp_path)
    if backend.startswith("file"):
        await add_agent_memory(_WRITER, "mind", config, paths)
        _semantic_index(monkeypatch, [(_WRITER, 0.9)])
    judge = Mock(ascore=AsyncMock(return_value=[0.9, 0.9]))
    monkeypatch.setattr("mindroom.knowledge.utils.build_reranker", AsyncMock(return_value=judge))

    parts = await graph_prompt_parts("Atlas observatory", "mind", config, paths)

    graph_search.assert_awaited_once()
    assert GRAPH_TEXT in parts.recall_context
    if backend.startswith("file"):
        assert _WRITER in parts.recall_context
    assert judge.ascore.await_count == int(active)
    if active:
        _, candidates = judge.ascore.await_args.args
        assert len(candidates) == 2
    sites = {row["site"] for row in audit_ai_policy(config)["entries"] if row["purpose"] == "rerank"}
    expected_sites = {"reranker"} if active or (backend == "file" and mode == "semantic") else set()
    if active:
        expected_sites.add("agents.mind.reranker")
    assert sites == expected_sites
