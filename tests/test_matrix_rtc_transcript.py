"""Tests for voice-call transcripts and their memory reference."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock

import pytest
from structlog.testing import capture_logs

from mindroom.ai_policy import AIPolicyScope, _reset_reported_blocks, current_ai_policy_scope
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.matrix_rtc import transcript as transcript_module
from mindroom.matrix_rtc.call_writeback import format_call_writeback
from mindroom.matrix_rtc.transcript import CallTranscript
from mindroom.memory import config as memory_config
from mindroom.memory.functions import list_all_agent_memories
from mindroom.path_confinement import read_regular_file_within_root
from mindroom.providers import registry as provider_registry
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_tool_execution_identity
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.memory_plugin_support import memory_provider, memory_turn
from tests.memory_test_support import TestMemoryEmbedder
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.embeddings.base import EmbeddingPurpose

AGENT = "helper"
ROOM_ID = "!room:example.org"


def _config(
    *,
    memory_backend: Literal["file", "mem0", "none"] = "mem0",
    private_scope: Literal["user", "user_agent"] | None = None,
) -> Config:
    private = AgentPrivateConfig(per=private_scope) if private_scope is not None else None
    agent = AgentConfig(display_name="Helper", memory_backend=memory_backend, private=private)
    return Config(agents={AGENT: agent}, models={})


def _execution_identity(
    runtime_paths: RuntimePaths,
    *,
    requester_id: str = "@alice:example.org",
) -> ToolExecutionIdentity:
    return build_tool_execution_identity(
        channel="matrix",
        agent_name=AGENT,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
        room_id=ROOM_ID,
        thread_id=None,
        resolved_thread_id=None,
        session_id=ROOM_ID,
    )


def _transcript(
    tmp_path: Path,
    config: Config | None = None,
    *,
    execution_identity: ToolExecutionIdentity | None = None,
) -> CallTranscript:
    config = config or _config()
    return CallTranscript.start(
        agent_name=AGENT,
        config=config,
        runtime_paths=test_runtime_paths(tmp_path),
        execution_identity=execution_identity,
        room_id=ROOM_ID,
        room_display_name="Lobby",
    )


@pytest.mark.asyncio
async def test_transcript_writes_turns_incrementally(tmp_path: Path) -> None:
    """Turns are flushed to the markdown file as they happen."""
    transcript = _transcript(tmp_path)
    transcript.record("user", "Hello agent", time.time())
    flush_task = transcript._flush_task
    transcript.record("assistant", "Hi! How can I help?", time.time())
    assert transcript._flush_task is flush_task
    assert flush_task is not None
    await flush_task

    content = transcript.path.read_text()
    assert "# Voice call in Lobby" in content
    assert "**user**: Hello agent" in content
    assert "**assistant**: Hi! How can I help?" in content
    assert len(transcript.spoken_turns) == 2


@pytest.mark.asyncio
async def test_same_speaker_fragments_continue_one_transcript_line(tmp_path: Path) -> None:
    """Speech the provider splits mid-sentence reads as one line per speaker turn, written as it arrives."""
    transcript = _transcript(tmp_path, _config(memory_backend="none"))
    transcript.record("user", " Wait", time.time())
    await transcript._flush()
    assert transcript.path.read_text().endswith("**user**: Wait")

    transcript.record("user", ", can you check", time.time())
    transcript.record("user", ". Can you check whether  the bakery\nopens early tomorrow?", time.time())
    transcript.record("assistant", "Let me look that up.", time.time())
    transcript.record("assistant", " one moment", time.time())
    transcript.record_tool_use(["web"])
    transcript.record("assistant", "It opens at seven.", time.time())
    transcript.record("user", "Great", time.time())
    transcript.record("user", "!", time.time())
    await transcript.finalize(config=_config(memory_backend="none"), runtime_paths=test_runtime_paths(tmp_path))

    content = transcript.path.read_text()
    assert content.endswith("**user**: Great!\n")
    entries = [line.split("` ", 1)[1] for line in content.splitlines() if line.startswith("- `")]
    assert entries == [
        "**user**: Wait, can you check. Can you check whether the bakery opens early tomorrow?",
        "**assistant**: Let me look that up. one moment",
        "_tools used: web_",
        "**assistant**: It opens at seven.",
        "**user**: Great!",
    ]
    assert transcript.spoken_turns == (
        ("user", "Wait, can you check. Can you check whether the bakery opens early tomorrow?", 0),
        ("assistant", "Let me look that up. one moment", 0),
        ("assistant", "It opens at seven.", 0),
        ("user", "Great!", 0),
    )


def test_posted_turns_carry_their_speech_start_in_spoken_order(tmp_path: Path) -> None:
    """Posted turns read in the order they were spoken, each at whole seconds from the call start, inside the call."""
    transcript = _transcript(tmp_path)
    # Joining took 30 seconds; the call's clock starts once the agent can hear the caller.
    transcript.started_at -= timedelta(seconds=30)
    transcript._started_monotonic -= 30
    transcript.mark_call_active()
    started = transcript.started_at.timestamp()
    # Turns arrive after they were spoken: here all of them once the call has run 80 seconds.
    transcript._started_monotonic -= 80
    for speaker, text, spoken_after in (
        # A greeting can start just before the clock does.
        ("assistant", "Hello", -2.5),
        ("user", "Book the train", 5.9),
        ("user", "for tomorrow", 9.5),
        ("assistant", "Which time?", 11.5),
        ("user", "Nine", 14.5),
        ("assistant", "Booked", 17.5),
        # The caller spoke over the reply; a provider can withhold that transcript until the reply is done.
        ("user", "in first class", 16.5),
        # The caller's next words started after the reply, so they follow it as their own turn.
        ("user", "with a window seat", 18.5),
        ("user", "and a quiet car", 20.5),
        # A start after now (a clock step) still lands inside the call.
        ("assistant", "Anything else?", 300.5),
    ):
        transcript.record(speaker, text, started + spoken_after)

    writeback = format_call_writeback(
        turns=transcript.spoken_turns,
        duration_seconds=transcript.elapsed_seconds(),
        caller_id="@alice:example.org",
        caller_label="Alice",
        agent_id="@mindroom_helper:example.org",
        agent_label="Helper",
    )

    assert writeback is not None
    offsets = [turn["offset_seconds"] for turn in writeback.transcript["turns"]]
    assert offsets == [0, 5, 11, 14, 16, 17, 18, 80]
    assert offsets[-1] <= writeback.transcript["duration_seconds"] == 80
    assert writeback.body.split("\n\n")[2:] == [
        "[0:00] Helper: Hello",
        "[0:05] Alice: Book the train for tomorrow",
        "[0:11] Helper: Which time?",
        "[0:14] Alice: Nine",
        "[0:16] Alice: in first class",
        "[0:17] Helper: Booked",
        "[0:18] Alice: with a window seat and a quiet car",
        "[1:20] Helper: Anything else?",
    ]


def test_turns_recorded_before_the_clock_starts_post_at_zero(tmp_path: Path) -> None:
    """Turns recorded while joining started before the call's clock, so they stay at 0 and inside the call."""
    transcript = _transcript(tmp_path)
    transcript.started_at -= timedelta(seconds=30)
    transcript._started_monotonic -= 30
    transcript.record("user", "Hello?", transcript.started_at.timestamp() + 27.5)
    transcript.record("assistant", "Hi there", transcript.started_at.timestamp() + 28.5)
    transcript.mark_call_active()
    transcript._started_monotonic -= 15
    transcript.record("user", "Can you hear me?", transcript.started_at.timestamp() + 3.5)

    assert transcript.spoken_turns == (
        ("user", "Hello?", 0),
        ("assistant", "Hi there", 0),
        ("user", "Can you hear me?", 3),
    )


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        pytest.param(
            # The agent speaks over the caller, whose turn is recorded only once they pause.
            [("assistant", "What would you like?", 2.0), ("assistant", "Mm-hmm.", 7.0), ("user", "A train", 5.0)],
            [("assistant", "What would you like?", 2), ("user", "A train", 5), ("assistant", "Mm-hmm.", 7)],
            id="speech-over-the-caller",
        ),
        pytest.param(
            # The caller's transcript is withheld until after the reply it prompted.
            [("assistant", "Which time?", 8.0), ("assistant", "Booked for nine.", 12.0), ("user", "Nine", 11.2)],
            [("assistant", "Which time?", 8), ("user", "Nine", 11), ("assistant", "Booked for nine.", 12)],
            id="withheld-caller-turn",
        ),
        pytest.param(
            # Within one second, the earlier start still comes first.
            [("user", "Nine", 9.0), ("assistant", "Booked", 12.9), ("user", "in first class", 12.2)],
            [("user", "Nine", 9), ("user", "in first class", 12), ("assistant", "Booked", 12)],
            id="same-second",
        ),
        pytest.param(
            [("user", "Book a train", 1.0), ("user", "for tomorrow", 2.5), ("assistant", "Which time?", 4.0)],
            [("user", "Book a train for tomorrow", 1), ("assistant", "Which time?", 4)],
            id="in-order",
        ),
    ],
)
def test_turns_list_in_spoken_order(
    tmp_path: Path,
    items: list[tuple[str, str, float]],
    expected: list[tuple[str, str, int]],
) -> None:
    """Items recorded out of spoken order list by their starts, and a speaker's items join only when adjacent."""
    transcript = _transcript(tmp_path)
    transcript.mark_call_active()
    started = transcript.started_at.timestamp()
    transcript._started_monotonic -= 20
    for speaker, text, spoken_after in items:
        transcript.record(speaker, text, started + spoken_after)

    assert transcript.spoken_turns == tuple(expected)


def test_spoken_turns_keep_finalized_speech_in_order(tmp_path: Path) -> None:
    """Spoken turns exclude tool-use rounds and blank text, and are stripped."""
    transcript = _transcript(tmp_path)
    transcript.record("user", " hi ", time.time())
    transcript.record("assistant", "hello", time.time())
    transcript.record_tool_use(["web"])
    transcript.record("user", "  ", time.time())

    assert transcript.spoken_turns == (("user", "hi", 0), ("assistant", "hello", 0))


@pytest.mark.asyncio
async def test_plugin_rtc_receives_reference_and_live_reader_not_full_transcript(tmp_path: Path) -> None:
    """Call references use add even without conversation storage, outside the turn's ambient scope."""
    async with memory_turn(tmp_path) as turn:
        identity = _execution_identity(turn.runtime_paths)
        transcript = _transcript(tmp_path, turn.config, execution_identity=identity)
        transcript.record("user", "private spoken phrase", time.time())
        reader = AsyncMock(return_value={})
        snapshot = AsyncMock(return_value={"notes": {}})
        with tool_runtime_context(None):
            await transcript.finalize(
                config=turn.config,
                runtime_paths=turn.runtime_paths,
                plugins=turn.plugins,
                room_state_events_querier=reader,
                room_state_snapshot_querier=snapshot,
            )
        [(action, ctx, content, metadata)] = memory_provider(turn.plugins).calls
        assert action == "add"
        assert ctx.operation == "add"
        assert ctx.identity is identity
        assert ctx.room_id == ROOM_ID
        assert ctx.requester_id == identity.requester_id
        assert await ctx.query_room_state_events(ctx.room_id, "notes") == {}
        reader.assert_awaited_once_with(ROOM_ID, "notes")
        assert ctx.turn_id is ctx.exposures is ctx._exposures is None
        assert await ctx.query_room_state_snapshot(ctx.room_id, ["notes"]) == {"notes": {}}
        snapshot.assert_awaited_once_with(ROOM_ID, ("notes",))
        relative = f"calls/{AGENT}/{transcript.path.name}"
        assert metadata == {"source": "matrix_rtc_call", "transcript_path": relative}
        assert relative in content
        assert "private spoken phrase" not in content


@pytest.mark.asyncio
async def test_finalize_logs_reference_failure_without_exception_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure diagnostics name the backend and exception type, never its private details."""
    monkeypatch.setattr(transcript_module, "add_agent_memory", AsyncMock(side_effect=OSError("private-value")))
    transcript = _transcript(tmp_path)
    transcript.record("user", "Ping", time.time())
    with capture_logs() as logs:
        await transcript.finalize(config=_config(), runtime_paths=test_runtime_paths(tmp_path))
    [failure] = [log for log in logs if log["event"] == "call_memory_reference_failed"]
    assert (failure["selector"], failure["operation"], failure["error_type"]) == ("vector", "add", "OSError")
    assert "private-value" not in str(failure)


@pytest.mark.asyncio
async def test_finalize_stores_relative_transcript_memory_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ending a call stores a portable reference through the configured backend."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config()
    runtime_paths = test_runtime_paths(tmp_path)
    transcript = _transcript(tmp_path)
    transcript.record("user", "Ping", time.time())
    transcript.record("user", "again", time.time())
    transcript.record("assistant", "Pong", time.time())

    await transcript.finalize(config=config, runtime_paths=runtime_paths)

    add_memory.assert_awaited_once()
    memory_content = add_memory.await_args.args[0]
    assert "voice call in Lobby" in memory_content
    assert "2 spoken turns" in memory_content
    assert f"Transcript: calls/{AGENT}/{transcript.path.name}" in memory_content
    assert "**user**: Ping" in memory_content
    assert str(tmp_path) not in memory_content


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_during_embedding", [False, True])
async def test_finalize_extracts_redacted_voice_facts_with_live_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reload_during_embedding: bool,
) -> None:
    """The real finalize path saves extracted facts but cannot send a transcript after policy changes."""
    config = _config()
    live = config
    paths = test_runtime_paths(tmp_path)
    transcript = _transcript(tmp_path, config)
    transcript.record("user", "the password=hunter2 and the launch is Friday", time.time())
    model = ScriptedModel([answer('{"facts":["The caller said the launch is Friday."]}')])

    class Embedder(TestMemoryEmbedder):
        async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
            nonlocal live
            if reload_during_embedding:
                live = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"memory": []})})
            return await super().aembed(texts, purpose=purpose)

    monkeypatch.setattr(memory_config, "create_configured_embedder", lambda *_args, **_kwargs: Embedder())
    monkeypatch.setattr(provider_registry, "_build_adapter", lambda *_args, **_kwargs: model)
    await transcript.finalize(config=config, runtime_paths=paths, policy_config_provider=lambda: live)
    if reload_during_embedding:
        assert model.requests == []
        assert await list_all_agent_memories(AGENT, config, paths) == []
    else:
        [request] = model.requests
        payload = json.loads(request.messages[-1].get_content_string())
        [message] = payload["new_messages"]
        assert "hunter2" not in message["content"]
        assert "**user**: the password=" in message["content"]
        [fact] = await list_all_agent_memories(AGENT, config, paths)
        assert fact["memory"] == "The caller said the launch is Friday."
        assert fact["metadata"]["source"] == "matrix_rtc_call"
    assert "hunter2" in transcript.path.read_text()


@pytest.mark.asyncio
async def test_finalize_checks_mem0_policy_after_reading_the_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A policy update during local I/O suppresses extraction without losing the transcript."""
    config = _config()
    live_config = config
    denied = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    transcript = _transcript(tmp_path, config)
    transcript.record("user", "Ping", time.time())
    read = read_regular_file_within_root

    def read_then_deny(root: Path | int, relative_path: str | Path, *, truncate: bool) -> bytes:
        nonlocal live_config
        data = read(root, relative_path, truncate=truncate)
        live_config = denied
        return data

    monkeypatch.setattr(transcript_module, "read_regular_file_within_root", read_then_deny)
    add_memory = AsyncMock()
    monkeypatch.setattr(transcript_module, "add_agent_memory", add_memory)

    await transcript.finalize(
        config=config,
        runtime_paths=test_runtime_paths(tmp_path),
        policy_config_provider=lambda: live_config,
    )

    assert live_config is denied
    assert transcript.path.read_text(encoding="utf-8").endswith("**user**: Ping\n")
    add_memory.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_reload", [False, True], ids=["hang-up", "reload-teardown"])
async def test_finalize_reports_mem0_policy_denials_without_extracting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during_reload: bool,
) -> None:
    """Normal and reload hang-ups flush locally and report the refused destination once per policy."""
    config = _config()
    if during_reload:
        # Only the replacement embedder has live trust; it cannot authorize the call's retained host.
        config.memory.embedder.tags = ["trusted"]
        incoming = config.model_copy(deep=True)
        incoming.memory.embedder.config.host = "https://new-embedder.example.test"
        incoming.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": ["trusted"]})

        def incoming_policy() -> Config:
            return incoming

        policy_config_provider = incoming_policy
        expected_denial = ("memory.embedder", "embedding")
    else:
        config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
        policy_config_provider = None
        expected_denial = ("memory.llm", "memory")

    add_memory = AsyncMock()
    monkeypatch.setattr(transcript_module, "add_agent_memory", add_memory)
    with capture_logs() as logs:
        for _ in range(2):
            transcript = _transcript(tmp_path, config)
            transcript.record("user", "Ping", time.time())
            await transcript.finalize(
                config=config,
                runtime_paths=test_runtime_paths(tmp_path),
                policy_config_provider=policy_config_provider,
            )
            assert transcript.path.read_text(encoding="utf-8").endswith("**user**: Ping\n")

    add_memory.assert_not_awaited()
    assert [(log["destination"], log["purpose"]) for log in logs if log["event"] == "ai_policy_blocked"] == [
        expected_denial,
    ]


@pytest.mark.asyncio
async def test_finalize_binds_incoming_agent_zone_for_mem0_eligibility_and_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reload tightening an agent's zone to [] blocks Mem0 without a global policy; allowed zones bind extraction."""
    config = _config()
    config.memory = MemoryConfig.model_validate({"embedder": {"tags": ["local"]}, "llm": {"tags": ["local"]}})
    assert config.ai_policy is None

    denied_incoming = config.model_copy(deep=True)
    denied_incoming.agents[AGENT].allow_ai_tags = []
    assert denied_incoming.ai_policy is None

    add_memory = AsyncMock()
    monkeypatch.setattr(transcript_module, "add_agent_memory", add_memory)
    _reset_reported_blocks()
    try:
        with capture_logs() as logs:
            transcript = _transcript(tmp_path, config)
            transcript.record("user", "Ping", time.time())
            await transcript.finalize(
                config=config,
                runtime_paths=test_runtime_paths(tmp_path),
                policy_config_provider=lambda: denied_incoming,
            )
            assert transcript.path.read_text(encoding="utf-8").endswith("**user**: Ping\n")
    finally:
        _reset_reported_blocks()

    add_memory.assert_not_awaited()
    blocked = [log for log in logs if log["event"] == "ai_policy_blocked"]
    assert [(log["destination"], log["purpose"], log["scope"], log["allowed_tags"]) for log in blocked] == [
        ("memory.embedder", "embedding", f"agents.{AGENT}", ()),
    ]

    allowed_incoming = config.model_copy(deep=True)
    allowed_incoming.agents[AGENT].allow_ai_tags = ["local"]
    assert allowed_incoming.ai_policy is None

    seen_scopes: list[AIPolicyScope | None] = []

    async def capture_scope(*_args: object, **_kwargs: object) -> None:
        seen_scopes.append(current_ai_policy_scope())

    monkeypatch.setattr(transcript_module, "add_agent_memory", capture_scope)
    allowed_transcript = _transcript(tmp_path, config)
    allowed_transcript.record("user", "Pong", time.time())
    await allowed_transcript.finalize(
        config=config,
        runtime_paths=test_runtime_paths(tmp_path),
        policy_config_provider=lambda: allowed_incoming,
    )

    assert seen_scopes == [AIPolicyScope(frozenset({"local"}), f"agents.{AGENT}", (AGENT,))]


@pytest.mark.asyncio
async def test_file_memory_stores_workspace_relative_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File memory points at the transcript without duplicating its contents, even under a deny-all policy."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config(memory_backend="file")
    transcript = _transcript(tmp_path, config)
    transcript.record("user", "Ping", time.time())

    denied = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    await transcript.finalize(
        config=config,
        runtime_paths=test_runtime_paths(tmp_path),
        policy_config_provider=lambda: denied,
    )

    memory_content = add_memory.await_args.args[0]
    assert f"Transcript: calls/{transcript.path.name}" in memory_content
    assert "**user**: Ping" not in memory_content


@pytest.mark.asyncio
@pytest.mark.parametrize("live_tags", [["local"], []], ids=["retained", "revoked"])
async def test_finalize_file_memory_uses_incoming_embedder_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_tags: list[str],
) -> None:
    """Teardown writes the reference to the pinned workspace but honors live embedder tags before scheduling."""
    config = _config(memory_backend="file")
    config.agents[AGENT].allow_ai_tags = ["local"]
    config.memory = MemoryConfig.model_validate({"search": {"mode": "semantic"}, "embedder": {"tags": ["local"]}})
    incoming = config.model_copy(deep=True)
    incoming.memory.embedder.tags = live_tags
    schedule = Mock()
    monkeypatch.setattr("mindroom.memory.file_backend.schedule_semantic_file_memory_refresh", schedule)

    transcript = _transcript(tmp_path, config)
    transcript.record("user", "Ping", time.time())
    await transcript.finalize(
        config=config,
        runtime_paths=test_runtime_paths(tmp_path),
        policy_config_provider=lambda: incoming,
    )

    memory = (transcript.reference_root / "MEMORY.md").read_text(encoding="utf-8")
    assert f"Transcript: calls/{transcript.path.name}" in memory
    assert schedule.call_count == int(bool(live_tags))


@pytest.mark.asyncio
async def test_finalize_without_turns_skips_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call where nothing was said leaves no memory entry or file."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config()
    transcript = _transcript(tmp_path, config)

    await transcript.finalize(config=config, runtime_paths=test_runtime_paths(tmp_path))

    add_memory.assert_not_awaited()
    assert not transcript.path.exists()


@pytest.mark.asyncio
async def test_disabled_memory_keeps_transcript_without_memory_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory-disabled agents retain the audit file without creating recall state."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config(memory_backend="none")
    transcript = _transcript(tmp_path, config)
    transcript.record("user", "Ping", time.time())

    await transcript.finalize(config=config, runtime_paths=test_runtime_paths(tmp_path))

    add_memory.assert_not_awaited()
    assert transcript.path.exists()


@pytest.mark.asyncio
async def test_failed_flush_preserves_pending_lines_for_retry(tmp_path: Path) -> None:
    """A filesystem failure cannot discard transcript turns before a later retry."""
    transcript = _transcript(tmp_path)
    blocker = transcript.reference_root / "not-a-directory"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("block")
    transcript.path = blocker / "transcript.md"
    transcript._pending.append("- preserved\n")

    with pytest.raises(OSError, match="Not a directory"):
        await transcript._flush()

    assert transcript._pending == ["- preserved\n"]
    transcript.path = transcript.reference_root / "calls" / "retry.md"
    await transcript._flush()
    assert "preserved" in transcript.path.read_text(encoding="utf-8")
    assert transcript._pending == []


def test_sync_record_contains_flush_failure(tmp_path: Path) -> None:
    """A synchronous media callback survives local transcript storage failure."""
    transcript = _transcript(tmp_path)
    blocker = transcript.reference_root / "not-a-directory"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("block")
    transcript.path = blocker / "transcript.md"

    transcript.record("user", "keep me", time.time())

    assert transcript._pending


@pytest.mark.asyncio
async def test_background_flush_observes_and_logs_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduled flush errors are retrieved and reported instead of leaking task warnings."""
    transcript = _transcript(tmp_path)

    async def fail_flush() -> None:
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(transcript, "_flush", fail_flush)

    with capture_logs() as logs:
        transcript.record("user", "keep me", time.time())
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    assert [log["event"] for log in logs if log["log_level"] == "warning"] == ["call_transcript_flush_failed"]
    assert transcript._pending
    assert transcript._flush_task is None


@pytest.mark.asyncio
async def test_finalize_contains_transcript_io_failure(tmp_path: Path) -> None:
    """Transcript storage errors remain local to call teardown."""
    transcript = _transcript(tmp_path)
    blocker = transcript.reference_root / "not-a-directory"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("block")
    transcript.path = blocker / "transcript.md"
    transcript._spoken.append(("user", "preserved"))
    transcript._pending.append("- preserved\n")

    await transcript.finalize(
        config=_config(),
        runtime_paths=test_runtime_paths(tmp_path),
    )

    assert transcript._pending == ["- preserved\n"]


def test_transcript_path_routes_by_memory_backend(tmp_path: Path) -> None:
    """File agents use their workspace; other agents use the call archive."""
    runtime_paths = test_runtime_paths(tmp_path)
    workspace_path = CallTranscript.start(
        agent_name=AGENT,
        config=_config(memory_backend="file"),
        runtime_paths=runtime_paths,
        execution_identity=None,
        room_id=ROOM_ID,
        room_display_name="Lobby",
    ).path
    workspace_runtime = resolve_agent_runtime(
        AGENT,
        _config(memory_backend="file"),
        runtime_paths,
        execution_identity=None,
    )
    assert workspace_runtime.workspace is not None
    assert workspace_path.is_relative_to(workspace_runtime.workspace.root)
    archive_path = CallTranscript.start(
        agent_name=AGENT,
        config=_config(),
        runtime_paths=runtime_paths,
        execution_identity=None,
        room_id=ROOM_ID,
        room_display_name="Lobby",
    ).path
    assert archive_path.is_relative_to(runtime_paths.storage_root / "calls" / AGENT)
    second_archive_path = CallTranscript.start(
        agent_name=AGENT,
        config=_config(),
        runtime_paths=runtime_paths,
        execution_identity=None,
        room_id=ROOM_ID,
        room_display_name="Lobby",
    ).path
    assert second_archive_path != archive_path


def test_private_transcript_requires_requester_identity(tmp_path: Path) -> None:
    """A private call cannot fall back to shared transcript storage."""
    with pytest.raises(ValueError, match="requires an active execution identity"):
        _transcript(tmp_path, _config(private_scope="user_agent"))


@pytest.mark.parametrize("private_scope", ["user", "user_agent"])
@pytest.mark.parametrize("memory_backend", ["file", "mem0"])
@pytest.mark.asyncio
async def test_private_transcripts_and_memory_are_requester_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    private_scope: Literal["user", "user_agent"],
    memory_backend: Literal["file", "mem0"],
) -> None:
    """Transcript storage and memory finalization use the verified caller scope."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config(memory_backend=memory_backend, private_scope=private_scope)
    runtime_paths = test_runtime_paths(tmp_path)
    alice_identity = _execution_identity(runtime_paths)
    bob_identity = _execution_identity(runtime_paths, requester_id="@bob:example.org")

    alice = _transcript(tmp_path, config, execution_identity=alice_identity)
    bob = _transcript(tmp_path, config, execution_identity=bob_identity)
    alice_runtime = resolve_agent_runtime(AGENT, config, runtime_paths, execution_identity=alice_identity)
    bob_runtime = resolve_agent_runtime(AGENT, config, runtime_paths, execution_identity=bob_identity)

    assert alice.path.parent != bob.path.parent
    alice_root = alice_runtime.workspace.root if memory_backend == "file" else alice_runtime.state_root
    bob_root = bob_runtime.workspace.root if memory_backend == "file" else bob_runtime.state_root
    assert alice.path.is_relative_to(alice_root)
    assert bob.path.is_relative_to(bob_root)
    alice.record("user", "private ping", time.time())
    await alice.finalize(config=config, runtime_paths=runtime_paths)

    assert add_memory.await_args.kwargs["execution_identity"] is alice_identity
    assert add_memory.await_args.args[1:] == (AGENT, config, runtime_paths)
    assert "Transcript: calls/" in add_memory.await_args.args[0]


@pytest.mark.asyncio
async def test_finalize_keeps_the_memory_of_a_transcript_above_the_read_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transcript longer than the read cap is stored truncated instead of losing the memory entry."""
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    read = read_regular_file_within_root
    monkeypatch.setattr(
        transcript_module,
        "read_regular_file_within_root",
        lambda *args, **kwargs: read(*args, **{**kwargs, "max_bytes": 32}),
    )
    transcript = _transcript(tmp_path)
    transcript.record("user", "Ping " * 100, time.time())

    await transcript.finalize(config=_config(), runtime_paths=test_runtime_paths(tmp_path))

    add_memory.assert_awaited_once()
    assert "# Voice call in Lobby" in add_memory.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "planted",
    ["linked_transcript", "linked_calls_dir", "fifo_transcript", "hard_linked_transcript"],
)
async def test_file_memory_transcript_never_follows_planted_workspace_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planted: str,
) -> None:
    """Appends and memory reads refuse links or FIFOs agent code plants in the workspace transcript path."""
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", AsyncMock())
    config = _config(memory_backend="file")
    transcript = _transcript(tmp_path, config)
    victim = tmp_path / "victim-workspace"
    victim.mkdir()
    victim_memory = victim / "MEMORY.md"
    victim_memory.write_text("victim-only note\n", encoding="utf-8")
    calls_dir = transcript.path.parent
    if planted == "linked_calls_dir":
        calls_dir.parent.mkdir(parents=True, exist_ok=True)
        calls_dir.symlink_to(victim, target_is_directory=True)
    else:
        calls_dir.mkdir(parents=True)
        if planted == "linked_transcript":
            transcript.path.symlink_to(victim_memory)
        elif planted == "hard_linked_transcript":
            os.link(victim_memory, transcript.path)
        else:
            os.mkfifo(transcript.path)
    transcript._pending.append("- attacker-controlled line\n")

    with pytest.raises((OSError, ValueError)) as refused:
        await transcript._flush()
    if isinstance(refused.value, OSError):
        assert refused.value.errno in {errno.ELOOP, errno.ENOTDIR, errno.ENXIO}
    else:
        assert "hard link" in str(refused.value)

    assert victim_memory.read_text(encoding="utf-8") == "victim-only note\n"
    assert sorted(path.name for path in victim.iterdir()) == ["MEMORY.md"]
