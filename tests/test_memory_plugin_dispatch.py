"""Memory facade dispatch, live rebinding, deferred handoffs and reply exposure isolation."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call, patch

import nio
import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.delegation.lifecycle import ChildRunObservation, bind_child_run, child_tool_runtime_context
from mindroom.hooks.state import chain_hook_room_state_events_queriers
from mindroom.memory import functions as memory
from mindroom.memory.contracts import MemoryAddResult, MemoryBackendUnavailableError, MemoryExposure, MemoryPolicyError
from mindroom.memory.entrypoint_snapshots import ConversationRef
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.memory.shared import MemoryEntrypointContext
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.plugins import ConfigPlugins, prepare_plugins, publish_plugins
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_tool_scope, tool_runtime_context
from tests.authorization_helpers import isolated_membership_index
from tests.memory_plugin_support import SYNTHETIC_PLUGIN, bound_memory_plugins, memory_provider, memory_turn, note_state
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_inputs import message_origin
from tests.tool_job_helpers import job_child

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@pytest.mark.asyncio
async def test_provider_receives_identity_and_method_name_on_every_dispatch(tmp_path: Path) -> None:
    """Policy helpers can use the same context fields across tools, prompts, and completed turns."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True, stores_conversations=True) as turn:
        args = ("general", turn.config, turn.runtime_paths)
        await memory.add_agent_memory("note", *args)
        await memory.search_agent_memories("note", *args)
        [note] = await memory.list_all_agent_memories(*args)
        await memory.get_agent_memory(note["id"], *args)
        await memory.update_agent_memory(note["id"], "edited", *args)
        await memory.delete_agent_memory(note["id"], *args)
        await memory.build_memory_prompt_parts("note", *args)
        ref = ConversationRef((None, None), tmp_path / "snapshot.json")
        await memory.conversation_entrypoint_preamble(*args, None, conversation=ref)
        await memory.store_conversation_memory("hello", "general", "session", turn.config, turn.runtime_paths)
        contexts = [ctx for _, ctx, *_ in memory_provider(turn.plugins).calls]
        assert [ctx.operation for ctx in contexts] == [
            "add",
            "search",
            "list_all",
            "get",
            "update",
            "delete",
            "search",
            "load_entrypoint_context",
            "load_entrypoint_context",
            "store_conversation",
        ]
        assert all(ctx.identity == turn.execution_identity and ctx.caller == "general" for ctx in contexts)


@pytest.mark.asyncio
async def test_plugin_recall_reads_live_state_and_never_warms_a_dynamic_prefix(tmp_path: Path) -> None:
    """A repeated conversation cannot retain a note or a degradation notice in its static prefix."""
    async with memory_turn(tmp_path) as turn:
        backend = memory_provider(turn.plugins)
        backend.read_state = True
        backend.degraded = "partial results"
        ref = ConversationRef((None, None), tmp_path / "snapshot.json")
        args = ("general", turn.config, turn.runtime_paths)
        with patch.object(
            turn.client,
            "room_get_state",
            side_effect=[note_state("first-note"), note_state("second")],
        ) as read:
            first = await memory.build_memory_prompt_parts("q", *args, conversation=ref)
            second = await memory.build_memory_prompt_parts("q", *args, conversation=ref)
            assert await memory.conversation_entrypoint_preamble(*args, None, conversation=ref) == ""
        assert first.session_preamble == second.session_preamble == ""
        assert "first-note" in first.transient_turn_context
        assert "partial results" in first.transient_turn_context
        assert "first-note" not in second.transient_turn_context
        assert "second" in second.transient_turn_context
        assert not ref.snapshot.exists()
        assert read.await_args_list == [call(turn.room_id), call(turn.room_id)]
        assert [op for op, *_ in backend.calls] == ["recall", "recall"]
        assert backend.calls[0][1].identity == turn.execution_identity
        assert backend.calls[0][1].backend == "plugin:notes"
        assert backend.calls[0][1] is not backend.calls[1][1]


@pytest.mark.asyncio
async def test_plugin_prompt_operations_share_a_reply_ledger_not_a_call_context(tmp_path: Path) -> None:
    """Recall and entrypoint loading use one pinned provider but receive fresh operation contexts."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        backend = memory_provider(turn.plugins)
        exposures: list[MemoryExposure] = []
        with tool_runtime_context(replace(turn, turn_id="reply", _memory_exposures=exposures)):
            await memory.build_memory_prompt_parts("q", "general", turn.config, turn.runtime_paths)

        (first, recall_ctx, *_), (second, entrypoint_ctx) = backend.calls
        assert (first, second) == ("recall", "entrypoint")
        assert recall_ctx is not entrypoint_ctx
        assert recall_ctx._exposures is entrypoint_ctx._exposures is exposures
        assert recall_ctx.turn_id == entrypoint_ctx.turn_id == "reply"
        assert recall_ctx.exposures == entrypoint_ctx.exposures == tuple(exposures)
        assert recall_ctx.room_state_snapshot_querier is turn.hooks.room_state_snapshot_querier
        assert exposures == [MemoryExposure("plugin:notes", "recall"), MemoryExposure("plugin:notes", "entrypoint")]


@pytest.mark.asyncio
async def test_delegated_memory_keeps_the_root_reply_ledger_and_turn_id(tmp_path: Path) -> None:
    """Each delegated tool turn has its own ID, but its contributions belong to the same reply."""
    async with memory_turn(tmp_path) as turn:
        ledger = [MemoryExposure("plugin:notes", "recall")]
        parent = replace(turn, turn_id="reply", _memory_exposures=ledger)
        for depth, (agent, plugin) in enumerate((("helper", "notes"), ("other", "other")), start=1):
            child = replace(job_child(), caller_agent_name=parent.agent_name, child_agent_name=agent, depth=depth)
            observation = ChildRunObservation(child, MagicMock())
            with bind_child_run(observation):
                delegated = child_tool_runtime_context(parent, child, config=turn.config)
                assert delegated.turn_id == observation.turn_id
                assert delegated.parent_turn_id == parent.turn_id
                expected = (*ledger, MemoryExposure(f"plugin:{plugin}", "get"))
                with tool_runtime_context(delegated):
                    await memory.get_agent_memory("note", agent, turn.config, turn.runtime_paths)
                [(_, ctx, _)] = memory_provider(turn.plugins, plugin).calls
                assert ctx.turn_id == "reply"
                assert ctx.identity == delegated.execution_identity
                assert ctx.exposures == tuple(ledger) == expected
            parent = delegated


@pytest.mark.asyncio
async def test_delegated_memory_without_a_reply_ledger_uses_the_child_turn_id(tmp_path: Path) -> None:
    """A background child has no reply ledger whose ID it should inherit."""
    async with memory_turn(tmp_path) as turn:
        parent = replace(turn, turn_id="parent")
        child = replace(job_child(), caller_agent_name=parent.agent_name, child_agent_name="helper")
        observation = ChildRunObservation(child, MagicMock())
        with bind_child_run(observation):
            delegated = child_tool_runtime_context(parent, child, config=turn.config)
            with tool_runtime_context(delegated):
                await memory.get_agent_memory("note", "helper", turn.config, turn.runtime_paths)
        [(_, ctx, _)] = memory_provider(turn.plugins).calls
        assert ctx.turn_id == observation.turn_id
        assert ctx.exposures is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        None,
        {"status": "created"},
        MemoryAddResult("unknown"),  # type: ignore[arg-type]
        MemoryAddResult("similar", []),  # type: ignore[arg-type]
        MemoryAddResult("similar", ("private",)),  # type: ignore[arg-type]
    ],
)
async def test_malformed_plugin_add_result_is_unavailable(tmp_path: Path, result: object) -> None:
    """A provider contract violation stays inside the sanitized dispatch boundary."""
    async with memory_turn(tmp_path) as turn:
        memory_provider(turn.plugins).add = AsyncMock(return_value=result)
        with pytest.raises(MemoryBackendUnavailableError, match=r"^Memory backend unavailable\.$"):
            await memory.add_agent_memory("note", "general", turn.config, turn.runtime_paths)


@pytest.mark.asyncio
async def test_plugin_reader_preserves_empty_fallback_missing_and_transport_failure(tmp_path: Path) -> None:
    """Only Matrix error responses consult the steward. Transport failures are not healthy misses."""
    async with memory_turn(tmp_path) as turn:
        backend = memory_provider(turn.plugins)
        backend.read_state = True
        fallback = AsyncMock(return_value=None)
        reader = chain_hook_room_state_events_queriers(turn.client, fallback)
        hooks = replace(turn.hooks, room_state_events_querier=reader)
        responses = [
            nio.RoomGetStateResponse([], turn.room_id),
            nio.RoomGetStateError("forbidden"),
            OSError("private"),
            asyncio.CancelledError(),
        ]
        args = ("q", "general", turn.config, turn.runtime_paths)
        with (
            tool_runtime_context(replace(turn, hooks=hooks)),
            patch.object(turn.client, "room_get_state", side_effect=responses),
        ):
            await memory.search_agent_memories(*args)
            await memory.search_agent_memories(*args)
            assert backend.states == [{}, None]
            with (
                patch.object(memory.logger, "warning") as warning,
                pytest.raises(MemoryBackendUnavailableError) as error,
            ):
                await memory.search_agent_memories(*args)
            warning.assert_called_once_with(
                "Memory provider call failed unexpectedly",
                selector="plugin:notes",
                operation="search",
                error_type="OSError",
            )
            assert "private" not in str(warning.mock_calls)
            assert error.value.__suppress_context__
            assert "private" not in str(error.value)
            with pytest.raises(asyncio.CancelledError):
                await memory.search_agent_memories(*args)
            fallback.assert_awaited_once_with(turn.room_id, "notes")


@pytest.mark.asyncio
async def test_plugin_handoff_never_inherits_ambient_turn_facts(tmp_path: Path) -> None:
    """An explicit source is authoritative even when it has no identity or reader."""
    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        backend = memory_provider(turn.plugins)
        source = memory.MemorySource(turn.plugins, None)
        config, paths = turn.config, turn.runtime_paths
        await memory.add_agent_memory("note", "general", config, paths, source=source)
        ctx = backend.calls[-1][1]
        assert ctx.identity is ctx.requester_id is ctx.session_id is ctx.room_state_events_querier is None
        await memory.store_conversation_memory(
            "hello",
            ["helper", "general"],
            "original",
            config,
            paths,
            user_id="@original:test",
            team_name="team",
            execution_identity=turn.execution_identity,
            source=source,
        )
        op, ctx, messages = backend.calls[-1]
        assert op == "store"
        assert ctx.operation == "store_conversation"
        assert ctx.identity == turn.execution_identity
        assert messages == [{"role": "user", "content": "hello"}]
        assert ctx.caller == ("general", "helper")
        assert ctx.team_name == "team"
        assert (ctx.session_id, ctx.requester_id, ctx.thread_id) == ("original", "@original:test", "$resolved")
        assert ctx.room_state_events_querier is ctx.room_state_snapshot_querier is None
        assert ctx.turn_id is ctx.exposures is None
        detached = DetachedRequesterContext(
            "@detached:test",
            config,
            paths,
            isolated_membership_index(),
            lambda: config,
            None,
            plugins=turn.plugins,
            hooks=turn.hooks,
        )
        with detached_requester_context(detached), detached_tool_scope(None):
            await memory.get_agent_memory("m", "general", config.model_copy(), paths)
        ctx = backend.calls[-1][1]
        assert ctx.turn_id is ctx.exposures is ctx._exposures is None
        assert ctx.room_state_snapshot_querier is turn.hooks.room_state_snapshot_querier
        assert ctx.requester_id == "@detached:test"
        assert ctx.room_id is ctx.session_id is None
        assert ctx.room_state_events_querier is turn.hooks.room_state_events_querier


@pytest.mark.asyncio
async def test_plugin_static_snapshot_tracks_selector_and_compaction(tmp_path: Path) -> None:
    """Providers using one file cannot accidentally reuse each other's cached preambles."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        path = tmp_path / "shared.md"
        path.write_text("old")
        backend = memory_provider(turn.plugins)
        backend.entrypoint = MemoryEntrypointContext(path, path.read_text())
        ref = ConversationRef((None, None), tmp_path / "snapshots" / "copy.json")
        args = (turn.config, turn.runtime_paths)
        assert (await memory.add_agent_memory("safe note", "general", *args)).status == "created"
        first = await memory.build_memory_prompt_parts("safe note", "general", *args, conversation=ref)
        assert "old" in first.session_preamble
        assert "safe note" in first.transient_turn_context
        assert "safe note" not in first.session_preamble
        path.write_text("old\nnew")
        backend.entrypoint = MemoryEntrypointContext(path, path.read_text())
        assert (
            await memory.conversation_entrypoint_preamble("general", *args, None, conversation=ref)
            == first.session_preamble
        )
        other = memory_provider(turn.plugins, "other")
        other.entrypoint = backend.entrypoint
        assert "new" in await memory.conversation_entrypoint_preamble("other", *args, None, conversation=ref)
        other.entrypoint = MemoryEntrypointContext(path, "old\nnew\nlatest")
        compacted = replace(ref, compaction=("summary", None))
        assert "latest" in await memory.conversation_entrypoint_preamble("other", *args, None, conversation=compacted)
        other.entrypoint = MemoryEntrypointContext(text="unsafe")
        with pytest.raises(MemoryBackendUnavailableError):
            await memory.build_memory_prompt_parts("q", "other", *args, conversation=ref)


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_settings", [False, True])
async def test_retired_primary_rebinds_the_same_selector_only_between_operations(
    tmp_path: Path,
    *,
    changed_settings: bool,
) -> None:
    """A full reload can replace any module, never the implementation halfway through a recall."""
    async with memory_turn(tmp_path, supports_entrypoint_context=True) as turn:
        config, paths = turn.config, turn.runtime_paths
        old = memory_provider(turn.plugins)
        old.read_state = True
        publish_plugins(turn.plugins.generation)
        replacement = config.model_copy(deep=True)
        if changed_settings:
            replacement.plugins[0].settings["capabilities"] = {"stores_conversations": True}
        else:
            module = tmp_path / "other" / "memory.py"
            module.write_text(module.read_text() + "\nversion = 2\n")
        async with bound_memory_plugins(replacement, paths) as fresh:
            new = memory_provider(fresh)

            async def reload_during_search(room_id: str) -> nio.RoomGetStateResponse:
                assert room_id == turn.room_id
                publish_plugins(fresh.generation)
                await retire_memory(turn.plugins.generation)
                assert not old.closed
                return note_state("before")

            with patch.object(turn.client, "room_get_state", side_effect=reload_during_search):
                await memory.build_memory_prompt_parts("q", "general", config, paths)
            assert [op for op, *_ in old.calls] == ["recall", "entrypoint"]
            assert old.closed
            assert memory.memory_capabilities("general", config, paths) == new.capabilities
            await memory.get_agent_memory("m", "general", config, paths)
            source = memory.MemorySource(turn.plugins, turn.hooks.room_state_events_querier)
            with tool_runtime_context(None):
                await memory.store_conversation_memory("q", "general", "s", config, paths, source=source)
            assert [op for op, *_ in new.calls] == (["get", "store"] if changed_settings else ["get"])
            assert new.calls[0][1].config is config
            assert new.calls[0][1].room_state_events_querier is turn.hooks.room_state_events_querier


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["removed", "stopping", "wrong_paths", "nonprimary", "detached", "unbound", "active"])
async def test_no_rebind_on_removal_shutdown_other_paths_or_detached_views(tmp_path: Path, case: str) -> None:
    """An open replacement is not by itself authority to use it."""
    async with memory_turn(tmp_path) as turn:
        config, paths = turn.config, turn.runtime_paths
        replacement = config.model_copy(deep=True)
        if case == "removed":
            replacement.memory.backend = "plugin:other"
        generation = prepare_plugins(replacement, paths)
        fresh = await bind_memory(
            replacement,
            ConfigPlugins.of(replace(generation, primary_owned=case != "nonprimary"), replacement, paths),
        )
        assert fresh.generation.memory is not None
        fresh.generation.memory.stopping = case == "stopping"
        publish_plugins(fresh.generation)
        try:
            pinned = turn.plugins
            if case == "active":
                await memory.get_agent_memory("m", "general", config, paths)
                assert len(memory_provider(pinned).calls) == 1
            else:
                await retire_memory(pinned.generation)
                if case == "wrong_paths":
                    paths = test_runtime_paths(tmp_path / "other-runtime")
                if case == "detached":
                    pinned = replace(pinned, generation=replace(pinned.generation, primary_owned=False))
                if case == "unbound":
                    pinned = replace(pinned, generation=generation)
                with tool_runtime_context(replace(turn, plugins=pinned)):
                    with pytest.raises(MemoryBackendUnavailableError):
                        await memory.get_agent_memory("m", "general", config, paths)
                    with pytest.raises(MemoryBackendUnavailableError):
                        memory.memory_capabilities("general", config, paths)
            assert not memory_provider(fresh, "other" if case == "removed" else "notes").calls
        finally:
            await retire_memory(fresh.generation)


def _completed_handoff(locked: LockedTurns, turn: ToolRuntimeContext, *, team: bool) -> Callable[[], None] | None:
    return locked.memory_persistence(
        agent_name=["helper", "general"] if team else "general",
        team_name="research" if team else None,
        config=turn.config,
        plugins=turn.plugins,
        hooks=turn.hooks,
        turn_id="reply",
        memory_exposures=turn._memory_exposures,
        session_id="original-session",
        execution_identity=turn.execution_identity,
        prompt="private prompt",
        thread_history=(),
        user_id="@original:test",
        hook_source=None,
        origin=message_origin(),
    )


@pytest.mark.asyncio
async def test_deferred_save_freezes_at_completion_not_preparation_or_execution(tmp_path: Path) -> None:
    """A background save can read the completed ledger but cannot contribute to it."""
    async with memory_turn(tmp_path, stores_conversations=True) as turn:
        locked = LockedTurns(MagicMock(runtime_paths=turn.runtime_paths))
        locked.deps.runtime.config = turn.config
        locked.deps.runtime.orchestrator.effective_policy_config.side_effect = lambda: locked.deps.runtime.config
        ledger: list[MemoryExposure] = []
        queue = _completed_handoff(locked, replace(turn, _memory_exposures=ledger), team=False)
        assert queue is not None
        expected = (MemoryExposure("plugin:notes", "get"),) * 2
        ledger.extend(expected)
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        ledger.append(MemoryExposure("plugin:notes", "late"))
        await pending
        [(action, ctx, _)] = memory_provider(turn.plugins).calls
        assert action == "store"
        assert ctx.turn_id == "reply"
        assert ctx._exposures is None
        assert ctx.exposures == expected
        ctx.expose("ignored")
        assert ctx.exposures == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["file", "mem0"])
async def test_completed_turn_routes_builtin_writes_by_scope_and_live_policy(tmp_path: Path, backend: str) -> None:
    """File writes only shared team memory here and a queued Mem0 write still needs live extraction permission."""
    async with memory_turn(tmp_path) as turn:
        turn.config.memory.backend = backend
        locked = LockedTurns(MagicMock(runtime_paths=turn.runtime_paths))
        locked.deps.runtime.config = turn.config
        locked.deps.runtime.orchestrator.effective_policy_config.side_effect = lambda: locked.deps.runtime.config
        solo = _completed_handoff(locked, turn, team=False)
        if backend == "file":
            assert solo is None
            shared = _completed_handoff(locked, turn, team=True)
            assert shared is not None
            shared()
            assert await wait_for_background_tasks(timeout=5, owner=locked.deps.runtime)
            [note] = (turn.runtime_paths.storage_root / "team_memory" / "team_general+helper").rglob("*.md")
            assert "private prompt" in note.read_text(encoding="utf-8")
        else:
            assert solo is not None
            live = turn.config.model_copy(deep=True)
            live.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
            locked.deps.runtime.config = live
            with (
                patch("mindroom.memory._backend.create_memory_instance") as create,
                patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule,
            ):
                solo()
                await schedule.call_args.args[0]
            create.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("team", [False, True])
@pytest.mark.parametrize("reload_mode", ["kept", "removed", "withdrawn"])
async def test_completed_plugin_turn_keeps_origin_across_reload(
    tmp_path: Path,
    *,
    team: bool,
    reload_mode: str,
) -> None:
    """Both scheduling and the owned task resolve only the original selector across a full reload."""
    async with memory_turn(tmp_path, name=SYNTHETIC_PLUGIN, stores_conversations=True) as turn:
        paths = turn.runtime_paths
        publish_plugins(turn.plugins.generation)
        locked = LockedTurns(MagicMock(runtime_paths=paths))
        locked.deps.runtime.config = turn.config
        locked.deps.runtime.orchestrator.effective_policy_config.side_effect = lambda: locked.deps.runtime.config
        queue = _completed_handoff(locked, turn, team=team)
        assert queue is not None
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        live = turn.config.model_copy(deep=True)
        live.memory.backend = "plugin:other"
        live.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
        if reload_mode == "removed":
            live.plugins = live.plugins[1:]
        else:
            live.agents["other"].memory_backend = f"plugin:{SYNTHETIC_PLUGIN}"
            live.plugins[0].settings["capabilities"] = {"stores_conversations": reload_mode == "kept"}
        async with bound_memory_plugins(live, paths) as fresh:
            locked.deps.runtime.config = live
            publish_plugins(fresh.generation)
            await retire_memory(turn.plugins.generation)
            with (
                tool_runtime_context(None),
                patch.object(turn.client, "room_get_state", return_value=note_state("after delivery")),
            ):
                await pending
                assert not memory_provider(fresh, "other").calls
                warning = locked.deps.logger.warning
                if reload_mode == "removed":
                    failure = call(
                        "memory_persistence_failed",
                        selector=f"plugin:{SYNTHETIC_PLUGIN}",
                        operation="store_conversation",
                    )
                    assert warning.call_args_list == [failure]
                    assert _completed_handoff(locked, turn, team=team) is None
                    assert warning.call_args_list == [failure, failure]
                    return
                provider = memory_provider(fresh, SYNTHETIC_PLUGIN)
                handoff = _completed_handoff(locked, turn, team=team)
                warning.assert_not_called()
                if reload_mode == "withdrawn":
                    assert handoff is None
                    assert not provider.calls
                    return
                assert handoff is not None
                [(action, ctx, _)] = provider.calls
                assert action == "store"
                assert ctx.config is turn.config
                assert ctx.identity == turn.execution_identity
                assert ctx.team_name == ("research" if team else None)
                assert ctx.caller == (("general", "helper") if team else "general")
                assert (ctx.session_id, ctx.requester_id) == ("original-session", "@original:test")
                state = await ctx.query_room_state_events(ctx.room_id, "notes")
                assert state[""].content["note"] == "after delivery"
                assert await ctx.query_room_state_snapshot(ctx.room_id, ["notes"]) == {"notes": state}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["disabled", "refused", "cancelled"])
async def test_plugin_conversation_save_gates_and_failures(tmp_path: Path, case: str) -> None:
    """A refusal is recorded once without a retry; cancellation is not a refusal."""
    async with memory_turn(tmp_path, stores_conversations=case != "disabled") as turn:
        locked = LockedTurns(MagicMock(runtime_paths=turn.runtime_paths))
        locked.deps.runtime.config = turn.config
        locked.deps.runtime.orchestrator.effective_policy_config.side_effect = lambda: locked.deps.runtime.config
        queue = _completed_handoff(locked, turn, team=True)
        if case == "disabled":
            assert queue is None
            return
        assert queue is not None
        with patch("mindroom.reply_turn.locked_turn.create_background_task") as schedule:
            queue()
        pending = schedule.call_args.args[0]
        provider = memory_provider(turn.plugins)
        if case == "cancelled":
            provider.failure = asyncio.CancelledError()
            with pytest.raises(asyncio.CancelledError):
                await pending
            locked.deps.logger.warning.assert_not_called()
        else:
            provider.failure = MemoryPolicyError()
            await pending
            locked.deps.logger.warning.assert_called_once_with(
                "memory_persistence_failed",
                selector="plugin:notes",
                operation="store_conversation",
            )
        assert len(provider.calls) == 1


@pytest.mark.asyncio
async def test_interleaved_reply_exposures_exclude_detached_and_deferred_work(tmp_path: Path) -> None:
    """Overlapping calls in one conversation must never share a session-level ledger."""
    async with memory_turn(tmp_path) as turn:
        assert turn._memory_exposures is None
        args = ("general", turn.config, turn.runtime_paths)
        barrier = asyncio.Barrier(2)

        async def reply(requester: str) -> list[MemoryExposure]:
            exposures: list[MemoryExposure] = []
            with tool_runtime_context(replace(turn, requester_id=requester, _memory_exposures=exposures)):
                await memory.search_agent_memories("q", *args)
                await barrier.wait()
                if requester == "@first:test":
                    await memory.get_agent_memory("m", *args)
                await memory.add_agent_memory("deferred", *args, source=memory.MemorySource(turn.plugins, None))
                deferred = memory_provider(turn.plugins).calls[-1][1]
                assert deferred._exposures is deferred.exposures is deferred.turn_id is None
            return exposures

        first, second = await asyncio.gather(reply("@first:test"), reply("@second:test"))
        search = MemoryExposure("plugin:notes", "search")
        assert first == [search, MemoryExposure("plugin:notes", "get")]
        assert second == [search]
