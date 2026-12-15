"""Pruned tool outputs are versioned replay projections, never edits to the conversation log."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.agent_cli.json_io import canonical_json
from mindroom.agent_cli.protocol import ToolCallReceipt
from mindroom.config.models import CompactionConfig
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import prompt_visible_history, scope_visible_runs
from mindroom.history.request_size import RequestSizer
from mindroom.history.runtime import finalize_history_preparation, prepare_scope_history
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.storage import read_scope_state, set_force_compaction, update_pruned_tool_outputs
from mindroom.history.summary_fork import build_scope_fork, holds_fold_basis, prepare_fork_request
from mindroom.history.tool_pruning import (
    PRUNED_TOOL_OUTPUT_VERSION,
    _render_pruned_tool_output,
    apply_pruned_tool_outputs,
    is_inline_prunable_tool_output,
    is_prunable_tool_output,
    select_cold_turn_prune_ids,
    select_mid_turn_tier1_prune_ids,
    select_pre_reply_tier1_prune_ids,
    tool_output_recovery_receipt,
)
from mindroom.history.types import with_pruned_tool_outputs
from mindroom.history.unread_tool_results import UnreadToolResults
from mindroom.llm.media import Image
from mindroom.llm.messages import Message, stable_serialize
from mindroom.llm.prompt_cache import PromptCacheStatus
from mindroom.llm.provider import NativeCompactionReplay, complete
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.shell.output import (
    ShellOutputBuffer,
    format_auto_background_message,
    format_shell_completion,
    format_shell_success,
    format_shell_timeout,
)
from mindroom.tool_system.output_files import (
    ToolOutputFilePolicy,
    ToolOutputFileRequest,
    finalize_tool_output_file,
)
from tests.fakes.scripted_model import ScriptedModel, answer, scripted_body, tool_call
from tests.history_helpers import (
    TEST_AGENT_SCOPE,
    PruningBudgetModel,
    RecordingCompactionLifecycle,
    _completed_run,
    _make_config,
    _session,
    stamp_request_identity,
    summary_tool_work,
    unread_tool_results_data,
)
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.support.turn_preparation import request_frame
from tests.test_agent_cli_media import _run as run_cli_tool

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.request_size import RequestFrame
    from mindroom.history.runtime import PreparedScopeHistory
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.runs import RunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.types import ConversationSession

_VERSION = PRUNED_TOOL_OUTPUT_VERSION
_RESULT = "x" * 8_000


def _result(id_: str, content: str = _RESULT) -> Message:
    return Message(role="tool", id=id_, tool_call_id=f"call-{id_}", tool_name="read_file", content=content)


def _run(id_: str, *results: Message) -> RunRecord:
    return _completed_run(
        id_,
        messages=[
            Message(role="user", content=f"Question {id_}"),
            Message(
                role="assistant",
                tool_calls=[tool_call("read_file", f"call-{m.id}", path="out.txt") for m in results],
            ),
            *results,
            Message(role="assistant", content=f"Answer {id_}"),
        ],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"content": "é" * 1023},
        {"tool_name": "tool_search"},
        {"images": [Image(content=b"pixels")]},
        {"id": ""},
        {"tool_call_id": None},
        {"role": "assistant"},
        {"content": [{"type": "text", "text": _RESULT}]},
    ],
)
def test_marked_results_that_are_not_eligible_stay_verbatim(change: dict[str, object]) -> None:
    """Even an explicit mark must not prune small results, schemas, or media."""
    result = replace(_result("a"), **change)
    assert not is_prunable_tool_output(result)
    assert not is_inline_prunable_tool_output(result)
    assert apply_pruned_tool_outputs([result], {result.id: _VERSION})[0] is result


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        (1, "[Earlier tool output omitted from replay (2,048 bytes; error).]"),
        (
            2,
            "[Earlier tool output omitted from replay (2,048 bytes; error); "
            r'call read_tool_output(tool_call_id="call-\n\u00e9", message_id="a\"b") if needed.]',
        ),
    ],
)
def test_rendering_is_utf8_bounded_versioned_and_idempotent(version: int, expected: str) -> None:
    """A result of 2 KiB in UTF-8 can shrink while its identifiers, timestamp and error survive."""
    raw = replace(
        _result('a"b', "é" * 1024),
        tool_call_id="call-\né",
        tool_call_error=True,
        compressed_content="old compression",
        from_history=True,
    )
    assert is_inline_prunable_tool_output(raw)
    [pruned] = apply_pruned_tool_outputs([raw], {raw.id: version})
    assert pruned == replace(raw, compressed_content=None, content=expected)
    assert apply_pruned_tool_outputs([pruned], {raw.id: version})[0] is pruned
    assert raw.content == "é" * 1024


def test_unknown_projection_version_is_inert() -> None:
    """A future mark must not rewrite replay and cannot be rendered directly."""
    raw = _result("a")
    future_version = _VERSION + 1
    assert apply_pruned_tool_outputs([raw], {raw.id: future_version})[0] is raw
    with pytest.raises(ValueError, match="Unsupported tool output pruning version"):
        _render_pruned_tool_output(raw, version=future_version)


@pytest.mark.parametrize("encoding", ["json", "invocation-repr", "escaped-envelope-key"])
def test_saved_receipt_keeps_the_path_and_original_file_size_not_the_preview(
    tmp_path: Path,
    encoding: str,
) -> None:
    """The auto-save writer returns a dict; normal invocation exposes it as str(result.value)."""
    content = "Tool's full output\n" * 2000
    request = ToolOutputFileRequest(ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=100), "test_tool", None)
    receipt = finalize_tool_output_file(request, content)
    assert isinstance(receipt, dict)
    text = str(receipt) if encoding == "invocation-repr" else json.dumps(receipt)
    if encoding == "escaped-envelope-key":
        text = text.replace("mindroom_tool_output", r"mindroom_tool_\u006futput")
    _assert_replay_keeps_artifact(tmp_path, text, receipt["mindroom_tool_output"], content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker", "status", "notes"),
    [
        ("[worker: sampler]\n", "success", {}),
        ("[worker: sampler, started]\n", "success", {}),
        ("", "failure", {"shell_exit_code": 1}),
        ("[worker: sampler, started]\n", "timeout", {"shell_timed_out": True}),
    ],
    ids=["worker-only", "worker-started", "exit-code", "worker-timeout"],
)
async def test_cli_outcome_keeps_the_path_from_the_live_response_receipt(
    tmp_path: Path,
    worker: str,
    status: str,
    notes: dict[str, object],
) -> None:
    """The live CLI projects the outcome before wrapping it in the response receipt sent on the wire."""
    content = "Long CLI output\n" * 2000
    root = tmp_path / "workspace"
    root.mkdir()
    owner, _, receipt = await run_cli_tool(tmp_path, content)
    try:
        assert receipt["status"] == "completed"
        outcome = receipt["outcome"]["mindroom_tool_output"]
        text = canonical_json(receipt)
        _assert_replay_keeps_artifact(root, text, outcome, content)

        stderr, notice = "Sample warning", "Sample job finished."
        output = (
            format_shell_timeout(text, stderr, timeout=1.5, no_output_file=True)
            if status == "timeout"
            else format_shell_completion(text, stderr, return_code=int(status == "failure"))
        )
        wrapped = _result("shell", f"{worker}{output}\n\n{notice}")
        wrapped.appended_tool_notice = notice
        assert len(wrapped.get_content_string().encode()) > 2048
        assert not select_pre_reply_tier1_prune_ids([_run("old", wrapped), _run("new")], already_pruned={})
        assert apply_pruned_tool_outputs([wrapped], {wrapped.id: _VERSION}) == [wrapped]
        recovered = _overflow_handoff_record(wrapped)
        assert recovered["status"] == "saved_to_file"
        assert recovered["path"] == outcome["path"]
        assert recovered["bytes"] == outcome["bytes"]
        assert recovered["appended_notice"] == notice
        assert {key: recovered[key] for key in ("shell_exit_code", "shell_timed_out") if key in recovered} == notes
    finally:
        await owner.close()


def _overflow_handoff_record(result: Message, *, lookup: bool = True, budget: int | None = None) -> dict[str, object]:
    """Run the projection with room for recovery data but not the original tool payload."""
    unread = UnreadToolResults(((1, result),), (), lookup=lambda: lookup, keep_verbatim=frozenset())

    def size(messages: list[Message]) -> tuple[list[Message], int]:
        return messages, sum(len(message.get_content_string()) for message in messages)

    _, full_tokens = unread.fit(size, None)
    target = full_tokens - 1 if budget is None else budget
    compacted, compacted_tokens = unread.fit(size, target)
    assert compacted_tokens <= target < full_tokens
    [record] = unread_tool_results_data(compacted)["results"]
    assert "content" not in record
    return record


@pytest.mark.parametrize("separator", ["\n", "\n\n"], ids=["newline", "blank-line"])
@pytest.mark.parametrize("full", [False, True], ids=["minimal", "full"])
def test_unread_shell_handoff_keeps_both_cli_capture_receipts(separator: str, full: bool) -> None:
    """A single Bash result may carry several file paths and cannot be recovered through lookup."""
    saved = [
        {"status": "saved_to_file", "path": "outputs/first.txt", "bytes": 8192},
        {"status": "saved_to_file", "path": "outputs/second.txt", "bytes": 4096},
    ]
    if full:
        saved[0].update(subagent_receipt="child-1", handoff="sample-a.txt", notices="Note A")
        saved[1].update(subagent_receipt="child-2", handoff="sample-b.txt", notices="Note B")
    lines = []
    for index, artifact in enumerate(saved, start=1):
        capture = {**artifact, "preview": "sample preview \u2028" * 156 + "data"}
        receipt = {"status": "completed", "outcome": {"mindroom_tool_output": capture}}
        if full:
            receipt = ToolCallReceipt.model_validate(
                {
                    **receipt,
                    "call_id": f"00000000-0000-4000-8000-{index:012d}",
                    "toolkit": "sample",
                    "function": "produce",
                },
            ).model_dump(mode="json")
        lines.append(canonical_json(receipt))
    stdout = separator.join(lines)
    notice = "A sample job finished."
    output = format_shell_completion(stdout, "Sample warning.\n\nNot a job notice.", return_code=1)
    result = _result("shell", f"[worker: sampler]\n{output}\n\n{notice}")
    result.appended_tool_notice = notice
    recovered = _overflow_handoff_record(result, budget=750)
    assert recovered.get("receipts") == saved
    assert recovered["appended_notice"] == notice
    assert recovered["shell_exit_code"] == 1
    assert not {"reader", "preview", "notices", "handoff", "subagent_receipt"}.intersection(recovered)
    assert tool_output_recovery_receipt(f"{stdout}\nExtra stdout.") == "verbatim"


@pytest.mark.asyncio
async def test_live_cli_serialized_capture_rejection_is_not_recallable_in_handoff(tmp_path: Path) -> None:
    """A rejection raised during tool capture reaches the CLI as text, not a saved artifact."""
    policy = ToolOutputFilePolicy(tmp_path / "workspace", max_bytes=512, auto_save_threshold_bytes=256)
    owner, _, receipt = await run_cli_tool(tmp_path, "sample " * 100, capture_policy=policy)
    try:
        assert receipt["status"] == "completed"
        assert isinstance(receipt["outcome"], str)
        stdout = format_shell_completion(canonical_json(receipt), "Sample warning", return_code=0)
        notice = "Sample job finished."
        result = _result("shell", f"[worker: sampler]\n{stdout}\n\n{notice}")
        result.appended_tool_notice = notice
        recovered = _overflow_handoff_record(result)
        assert recovered["status"] == "original_not_captured"
        assert recovered["appended_notice"] == notice
        assert "shell_timed_out" not in recovered
        assert "reader" not in recovered
    finally:
        await owner.close()


def _assert_replay_keeps_artifact(root: Path, text: str, receipt: dict[str, object], content: str) -> None:
    path = receipt["path"]
    assert isinstance(path, str)
    assert (root / path).read_text(encoding="utf-8") == content
    raw = _result("saved", text)
    assert select_pre_reply_tier1_prune_ids([_run("old", raw), _run("new")], already_pruned={}) == (raw.id,)
    assert not is_inline_prunable_tool_output(raw)
    expected = (
        f"[Earlier tool output omitted from replay (saved to {path}, {len(content.encode()):,} bytes); "
        "inspect in parts with read_file if needed.]"
    )
    for version in (1, 2):
        [pruned] = apply_pruned_tool_outputs([raw], {raw.id: version})
        assert pruned.content == expected


@pytest.mark.parametrize(
    "bytes_field",
    ["broken(", "True", "[" * 1000 + "]" * 1000],
    ids=["syntax-error", "invalid-size", "deep-nesting"],
)
def test_unreadable_saved_receipts_stay_verbatim_even_with_a_sticky_mark(bytes_field: str) -> None:
    """An unparseable or invalid receipt must not lose its only link to the original output."""
    text = (
        "{'mindroom_tool_output': {'status': 'saved_to_file', 'path': 'output/run.json', "
        f"'preview': {_RESULT!r}, 'bytes': {bytes_field}}}}}"
    )
    raw = _result("saved", text)
    assert not is_inline_prunable_tool_output(raw)
    assert not select_pre_reply_tier1_prune_ids([_run("old", raw), _run("new")], already_pruned={})
    assert apply_pruned_tool_outputs([raw], {raw.id: _VERSION}) == [raw]


@pytest.mark.parametrize(
    ("header", "clipped", "saved"),
    [
        ("[worker: the worker]\nExit code -9\n", "Inline preview clipped. ", "First 5 MiB"),
        ("Stopped after 1.2s.\n", "", "Full output"),
    ],
)
def test_shell_parser_and_projection_preserve_status_and_the_spill_reference(
    header: str,
    clipped: str,
    saved: str,
) -> None:
    """Only a generated header receipt (not a receipt quoted in stdout) supplies a spill path."""
    path = f"/workspace/mindroom_tool_outputs/shell-spill-{'a' * 32}.txt"
    clause = f"{saved} saved to {path}"
    text = f"{header}[{clipped}{clause} (inspect in parts with read_file offset/limit or grep/sed).]\n{_RESULT}"
    assert tool_output_recovery_receipt(text) == {"status": "saved_to_file", "receipt": f"{header}{clause}"}
    assert is_inline_prunable_tool_output(_result("quoted", f"quoted, not a receipt\n{text}"))
    text += '\n{"mindroom_tool_output": {"status": "saved_to_file", "path": "printed-by-command.txt"}}'

    raw = _result("shell", text)
    assert not is_inline_prunable_tool_output(raw)
    expected = (
        f"{header}[Earlier tool output omitted from replay ({len(text.encode()):,} bytes). {clause}"
        " — inspect in parts with read_file if needed.]"
    )
    for version in (1, 2):
        [pruned] = apply_pruned_tool_outputs([raw], {raw.id: version})
        assert pruned.content == expected


def test_canonical_shell_receipts_preserve_partial_capture_and_legacy_projection() -> None:
    """Add status and truncation only for auto-saves; old explicit receipts keep a byte-identical projection."""
    path = "mindroom_tool_outputs/command.txt"
    explicit = {"status": "saved_to_file", "path": path, "bytes": 4000, "preview": _RESULT, "exit_code": 7}
    auto = {**explicit, "auto_saved": True, "truncated_at_bytes": 64 << 20, "timed_out": True, "exit_code": -15}
    for receipt, expected in (
        (explicit, f"[Earlier tool output omitted from replay (saved to {path}, 4,000 bytes)"),
        (
            auto,
            f"Timed out.\nExit code -15\n[Earlier tool output omitted from replay "
            f"(first 4,000 bytes saved to {path} (capture limit 67,108,864 bytes))",
        ),
    ):
        raw = _result("shell", repr({"mindroom_tool_output": receipt}))
        for version in (1, 2):
            [pruned] = apply_pruned_tool_outputs([raw], {raw.id: version})
            assert pruned.content == expected + "; inspect in parts with read_file if needed.]"
            assert not is_prunable_tool_output(pruned)


@pytest.mark.parametrize("header", ["", "[worker: sandbox]\n"], ids=["local", "worker"])
def test_auto_background_log_receipt_survives_without_the_preview(tmp_path: Path, header: str) -> None:
    """Ordinary replay keeps the whole receipt; a folded handoff keeps the status and quoted log path."""
    stdout = ShellOutputBuffer()
    stdout.append(_RESULT)
    text = header + format_auto_background_message(
        pid=123,
        timeout=2.5,
        log_path=tmp_path / "sample logs" / "123-abcdef01.log",
        display_root=str(tmp_path),
        max_runtime_seconds=None,
        no_output_path=None,
        stdout_buf=stdout,
        stderr_buf=ShellOutputBuffer(),
        tail=100,
    )
    assert len(text.encode()) > 2048
    raw = _result("shell", text)
    assert not is_inline_prunable_tool_output(raw)
    assert not select_pre_reply_tier1_prune_ids([_run("old", raw), _run("new")], already_pruned={})
    assert apply_pruned_tool_outputs([raw], {raw.id: _VERSION}) == [raw]
    recovered = _overflow_handoff_record(raw)
    assert recovered["status"] == "running_in_background"
    assert recovered["receipt"] == (
        header + "Still running after 2.5s; moved to the background (PID 123).\nLog: 'sample logs/123-abcdef01.log'"
    )
    assert "reader" not in recovered


def test_selection_protects_recent_results_even_if_they_would_not_be_pruned() -> None:
    """Cold preserves the last run; Tier 1 preserves its tail or the live turn and the last two results."""
    old = _run("old", _result("a"), _result("b"))
    latest = _run("latest", _result("c"), _result("d", "tiny"), _result("e"))
    assert select_cold_turn_prune_ids([old, latest], already_pruned={"a": 1}) == ("b",)
    assert select_pre_reply_tier1_prune_ids([old, latest], already_pruned={}) == ("a", "b", "c")
    replay = [replace(m, from_history=True) for m in [*old.messages, *latest.messages]]
    assert select_mid_turn_tier1_prune_ids(replay, already_pruned={}) == ("a", "b", "c")
    assert select_mid_turn_tier1_prune_ids([*replay, _result("live")], already_pruned={}) == ("a", "b", "c")


@dataclass
class _Scope:
    config: Config
    paths: RuntimePaths
    store: ConversationStore
    model: ScriptedModel
    inputs: HistoryPreparationInputs
    frame: RequestFrame
    clock: int

    def reload(self) -> ConversationSession:
        session = self.store.load_session("session-1")
        assert session is not None
        return session

    def request(self, session: ConversationSession, frame: RequestFrame | None = None) -> ModelRequest:
        return (frame or self.frame).request(
            summary=session.summary,
            history=prompt_visible_history(session, self.inputs.history_settings),
        )

    async def prepare(
        self,
        frame: RequestFrame | None = None,
        *,
        lifecycle: RecordingCompactionLifecycle | None = None,
    ) -> PreparedScopeHistory:
        return await prepare_scope_history(
            sizer=RequestSizer(self.model, None),
            frame=frame or self.frame,
            resolved_inputs=self.inputs,
            runtime_paths=self.paths,
            config=self.config,
            scope_context=ScopeSessionContext(
                TEST_AGENT_SCOPE,
                self.store,
                self.reload(),
                "session-1",
                lambda: self.store,
            ),
            compaction_lifecycle=lifecycle,
            pipeline_timing=None,
            allow_native_compaction=True,
        )


def _scope(
    tmp_path: Path,
    *,
    size: int = 8_000,
    age: int = 0,
    trigger: int = 30_000,
    guard: str = "",
    model: ScriptedModel | None = None,
    newest: RunRecord | None = None,
    older_report: int | None = None,
    compaction: CompactionConfig | None = None,
) -> _Scope:
    config, paths = _make_config(
        tmp_path,
        defaults_compaction=compaction or CompactionConfig(threshold_tokens=trigger, reserve_tokens=500),
        num_history_runs=2 if guard == "limited" else None,
    )
    store = create_session_storage("test_agent", config, paths, execution_identity=None)
    settings = config.resolve_scope("test_agent").history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="default")
    clock = int(time.time())
    scope = _Scope(
        config,
        paths,
        store,
        model if model is not None else ScriptedModel([]),
        inputs,
        request_frame("Question C", system="Same system"),
        clock,
    )
    older = _run("a", _result("a", "A" * size))
    newest = newest if newest is not None else _run("b", _result("b", "B" * 2100))
    for message in (*older.messages, *newest.messages):
        message.created_at = clock - age
    session = _session("session-1", runs=[older, newest])
    if older_report is not None:
        older.messages[-1].metrics = MessageMetrics(tokens=TokenCounts(input_tokens=older_report))
    for run in (older, newest):
        answer_message = run.messages[-1]
        request = scope.request(session)
        index = next(i for i, message in enumerate(request.messages) if message.id == answer_message.id)
        stamp_request_identity(answer_message, scope.model, replace(request, messages=request.messages[:index]))
        if guard == "legacy":
            answer_message.meta = replace(answer_message.meta, request_identity="a" * 64, cache_routing="b" * 64)
    if guard == "unverified":
        scope.frame = request_frame("Question C", system="Changed system")
    if guard == "paused":
        session.runs.append(replace(_completed_run("waiting"), status=RunStatus.paused))
    seed_session(store, session)
    return scope


@pytest.mark.asyncio
async def test_cold_pruning_is_sticky_across_a_sqlite_reload_and_warm_fork(tmp_path: Path) -> None:
    """The wire prefix stays identical and canonical runs still feed full results to XML summaries."""
    scope = _scope(tmp_path, age=400)
    assert RequestSizer(scope.model, None).size(scope.request(scope.reload()), now=scope.clock).cache.is_cold
    prepared = await scope.prepare()
    session = prepared.session
    assert session is not None
    assert read_scope_state(session).pruned_tool_output_map() == {"a": _VERSION}
    cold = scope.request(session)
    sent = {m.id: m.content for m in cold.messages}
    assert str(sent["a"]).startswith("[Earlier tool output omitted")
    assert sent["b"] == "B" * 2100
    scope.model.turns.append(answer("Answer C"))
    response = (await complete(scope.model, cold)).message
    response.created_at = scope.clock
    stamp_request_identity(response, scope.model, cold)
    scope.store.save_run(session, _completed_run("c", messages=[scope.frame.turn.prompt, response]), record_usage=False)

    scope.store = create_session_storage("test_agent", scope.config, scope.paths, execution_identity=None)
    next_frame = request_frame("Question D", system="Same system")
    warm = await scope.prepare(next_frame)
    assert warm.request_size is not None
    assert warm.request_size.cache.is_warm
    reloaded = scope.reload()
    extended = scope.request(reloaded, next_frame)
    prefix = replace(extended, messages=extended.messages[: len(cold.messages)])
    assert stable_serialize(scripted_body(scope.model.identity, prefix)) == stable_serialize(
        scripted_body(scope.model.identity, cold),
    )
    assert request_prefixes(scope.model, extended)[len(cold.messages)] == response.meta.request_identity
    assert read_scope_state(reloaded).pruned_tool_output_map() == {"a": _VERSION}
    _, full = summary_tool_work(reloaded.runs, scope.inputs.history_settings)
    assert ("call-a", "A" * 8_000) in full

    fork = build_scope_fork(
        sizer=RequestSizer(scope.model, None),
        template=scope.frame.template,
        system_messages=scope.frame.system_messages,
        context_window=48_000,
        reserve_tokens=500,
        scope=TEST_AGENT_SCOPE,
        summary=reloaded.summary,
        runs=scope_visible_runs(reloaded),
        pruned_tool_outputs={"a": _VERSION},
    )
    assert holds_fold_basis(
        fork.request.messages[1:],
        basis_summary=None,
        basis_runs=reloaded.runs,
        scope=TEST_AGENT_SCOPE,
        pruned_tool_outputs={"a": _VERSION},
    )
    assert (
        prepare_fork_request(
            fork,
            summary_prompt="Summarize",
            summary_model_identity=scope.model.identity,
            now=scope.clock,
        )[1]
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("age", "guard", "status"),
    [
        (0, "", PromptCacheStatus.WARM),
        (300, "", PromptCacheStatus.EXPIRING),
        (0, "unverified", PromptCacheStatus.UNKNOWN),
        (0, "legacy", PromptCacheStatus.UNKNOWN),
        (400, "disabled", PromptCacheStatus.DISABLED),
        (400, "paused", PromptCacheStatus.COLD),
        (400, "limited", PromptCacheStatus.COLD),
    ],
)
async def test_cold_turn_pruning_leaves_possible_cache_hits_and_protected_replays_alone(
    tmp_path: Path,
    age: int,
    guard: str,
    status: PromptCacheStatus,
) -> None:
    """Neither unsure cache state nor a paused or limited replay may advance the sticky map."""
    scope = _scope(tmp_path, age=age, guard=guard)
    if guard == "disabled":
        scope.model.capabilities = replace(scope.model.capabilities, prompt_cache=None)
    result = await scope.prepare()
    assert result.request_size is not None
    assert result.request_size.cache.status is status
    assert not read_scope_state(scope.reload()).pruned_tool_outputs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["enough", "tiny warm relief", "manual"])
async def test_pre_reply_tier1_commits_only_if_automatic_compaction_is_avoided(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Rejected trials leave the warm fork intact; successful ones emit no compaction notice or row."""
    small = mode == "tiny warm relief"
    scope = _scope(tmp_path, size=2200 if small else 20_000, trigger=850 if small else 3000)
    if mode == "manual":
        set_force_compaction(scope.store, session=scope.reload(), forced=True)
    if mode == "enough":
        update_pruned_tool_outputs(scope.store, session=scope.reload(), add_ids=["already folded"])
    scope.model.turns.append(answer("Short summary"))
    install_model_providers(monkeypatch, {"default": scope.model})
    xml_summary = AsyncMock(return_value="Unexpected XML summary")
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_summary)
    lifecycle = RecordingCompactionLifecycle()
    prepared = await scope.prepare(lifecycle=lifecycle)
    saved = scope.reload()
    xml_summary.assert_not_called()
    if mode == "enough":
        assert prepared.compaction_decision.reason == "pruned_tool_outputs"
        assert prepared.compaction_reply_outcome == "none"
        assert not lifecycle.events
        assert not scope.model.requests
        assert saved.summary is None
        assert read_scope_state(saved).pruned_tool_output_map() == {"a": _VERSION}
    else:
        assert prepared.compaction_reply_outcome == "success"
        assert saved.summary is not None
        [fork_request] = scope.model.requests
        assert any(m.id == "a" and m.content == "A" * (2200 if small else 20_000) for m in fork_request.messages)
        assert not read_scope_state(saved).pruned_tool_outputs


@pytest.mark.asyncio
async def test_pre_reply_tier1_pruning_storage_failure_is_non_fatal_and_falls_back_to_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A storage failure persisting pre-reply tier-1 marks declines pruning non-fatally and falls back to compaction."""
    scope = _scope(tmp_path, size=20_000, trigger=3000)
    scope.model.turns.append(answer("Fallback summary"))
    install_model_providers(monkeypatch, {"default": scope.model})

    def fail(*_args: object, **_kwargs: object) -> Never:
        msg = "Cannot write pruning marks"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr("mindroom.history.runtime.update_pruned_tool_outputs", fail)
    with capture_logs() as logs:
        prepared = await scope.prepare()

    saved = scope.reload()
    assert prepared.compaction_reply_outcome == "success"
    assert saved.summary is not None
    assert saved.summary.text == "Fallback summary"
    assert not read_scope_state(saved).pruned_tool_outputs
    assert any(log["event"] == "Could not persist pre-reply tool output pruning" for log in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["warm", "cold", "cold then Tier-1", "older anchor"])
async def test_pre_reply_pruning_credits_only_local_savings_when_it_loses_reported_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A 487-token cut still leaves 9,716 tokens, not the 3,043-token local estimate."""
    cold = mode in {"cold", "cold then Tier-1"}
    older_anchor = mode == "older anchor"
    results = (
        (_result("tier1-only"), _result("b"), _result("recent", "Keep this"))
        if mode in {"cold then Tier-1", "older anchor"}
        else (_result("b"),)
    )
    newest = _run("b", *results)
    newest.messages[-1].metrics = MessageMetrics(tokens=TokenCounts(input_tokens=10_000))
    scope = _scope(
        tmp_path,
        size=2047 if older_anchor else 2048,
        age=400 if cold else 0,
        trigger=9000,
        model=PruningBudgetModel([answer("Summary")], result_id="tier1-only" if older_anchor else "a"),
        newest=newest,
        older_report=3000 if older_anchor else None,
    )
    scope.inputs = replace(scope.inputs, execution_plan=replace(scope.inputs.execution_plan, limit_tokens=9000))
    session = scope.reload()
    probe = scope.request(session)
    sizer = RequestSizer(scope.model, None)
    before = sizer.size(probe, now=scope.clock)
    assert before.tokens == 10_203
    if older_anchor:
        ids = select_pre_reply_tier1_prune_ids(scope_visible_runs(session), already_pruned={})
        assert ids == ("tier1-only",)
        rewritten = replace(probe, messages=apply_pruned_tool_outputs(probe.messages, dict.fromkeys(ids, _VERSION)))
        after = sizer.size(rewritten, now=scope.clock)
        assert before.anchor_index is not None
        assert probe.messages[before.anchor_index].content == "Answer b"
        assert after.anchor_index is not None
        assert rewritten.messages[after.anchor_index].content == "Answer a"
        assert after.tokens == 3203
    install_model_providers(monkeypatch, {"default": scope.model})
    xml_summary = AsyncMock(return_value="Cold summary")
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_summary)

    prepared = await scope.prepare()
    assert prepared.compaction_decision.reason == "request_exceeds_limit"
    assert prepared.compaction_decision.request_tokens == (9_716 if cold else 10_203)
    assert prepared.compaction_reply_outcome == "success"
    assert read_scope_state(scope.reload()).pruned_tool_output_map() == ({"a": _VERSION} if cold else {})
    if cold:
        xml_summary.assert_awaited_once()
    else:
        xml_summary.assert_not_called()
        [fork_request] = scope.model.requests
        assert any(
            m.id == ("tier1-only" if older_anchor else "a") and m.content == (_RESULT if older_anchor else "A" * 2048)
            for m in fork_request.messages
        )


@pytest.mark.asyncio
async def test_cold_pruning_preserves_reported_budget_for_replay_fitting_without_compaction(tmp_path: Path) -> None:
    """Losing a report anchor to pruning must not make oversized history look safe to replay."""
    newest = _run("b", _result("b"))
    newest.messages[-1].metrics = MessageMetrics(tokens=TokenCounts(input_tokens=10_000))
    scope = _scope(
        tmp_path,
        age=400,
        model=PruningBudgetModel([]),
        newest=newest,
        compaction=CompactionConfig(enabled=False, replay_window_tokens=9500, reserve_tokens=500),
    )
    prepared = await scope.prepare()
    assert prepared.compaction_decision.reason == "auto_disabled"
    assert prepared.compaction_decision.limit_tokens == 9000
    saved = scope.reload()
    assert read_scope_state(saved).pruned_tool_output_map() == {"a": _VERSION}
    local = RequestSizer(scope.model, None).size(scope.request(saved), now=scope.clock)
    assert (local.tokens, local.reported, local.anchor_index) == (3043, False, None)

    final = finalize_history_preparation(prepared_scope_history=prepared, frame=scope.frame, pipeline_timing=None)
    assert final.replays_persisted_history
    assert final.replay_plan is not None
    assert (final.replay_plan.mode, final.replay_plan.num_history_runs) == ("limited", 1)
    size = prepared.request_size
    assert size is not None
    assert (size.tokens, size.reported, size.anchor_index) == (9716, True, None)
    assert size.cache.status is PromptCacheStatus.COLD


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [0, 400], ids=["warm Tier-1", "cold turn"])
async def test_pre_reply_skips_pruning_on_strict_signed_thinking_prefixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    age: int,
) -> None:
    """An old result before a signed block cannot be rewritten even if a pruning trial would fit."""
    newest = _run("b", _result("b"))
    newest.messages[-1].provider_data = {"signed_thinking": True}
    scope = _scope(tmp_path, size=20_000, age=age, trigger=3000, newest=newest)

    def strict(request: ModelRequest) -> bool:
        return any((m.provider_data or {}).get("signed_thinking") is True for m in request.messages)

    scope.model.capabilities = replace(scope.model.capabilities, strict_thinking_prefix=strict)
    scope.model.turns.append(answer("Warm summary"))
    install_model_providers(monkeypatch, {"default": scope.model})
    xml_summary = AsyncMock(return_value="Cold summary")
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_summary)

    assert (await scope.prepare()).compaction_reply_outcome == "success"
    assert not read_scope_state(scope.reload()).pruned_tool_outputs
    if age == 0:
        [fork_request] = scope.model.requests
        assert any(m.id == "a" and m.content == "A" * 20_000 for m in fork_request.messages)
    else:
        xml_summary.assert_awaited_once()


class _NativeRoute:
    def native_compaction_settings(
        self,
        *,
        threshold: int | None,
        history_generation: str,
        allow_authored: bool,
    ) -> NativeCompactionReplay | None:
        if threshold is None or not allow_authored:
            return None
        return NativeCompactionReplay(route=f"test:{history_generation}", threshold=threshold)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "projected"),
    [(1, True), (2, True), (_VERSION + 1, False)],
    ids=["v1 mark", "v2 mark", "future mark"],
)
async def test_native_owner_and_sticky_projection_never_overlap(tmp_path: Path, version: int, projected: bool) -> None:
    """An active native checkpoint skips cold pruning, and only active marks disable native compaction."""
    scope = _scope(tmp_path, age=400)
    scope.model.native_history_route = _NativeRoute()
    first = await scope.prepare()
    assert first.native_history is not None
    assert first.native_history.native_compaction is not None
    assert not read_scope_state(scope.reload()).pruned_tool_outputs

    session = scope.reload()
    scope.store.update_metadata(session, lambda metadata: with_pruned_tool_outputs(metadata, {"a": version}))
    second = await scope.prepare()
    assert second.native_history is not None
    assert (second.native_history.native_compaction is None) is projected
    assert second.native_history.portable_replay


def test_metadata_updates_merge_without_reversion_and_garbage_collect_only_known_dead_ids(tmp_path: Path) -> None:
    """A separate writer's marks and manual flag survive merging from a stale in-memory session."""
    scope = _scope(tmp_path)
    stale = scope.reload()
    fresh = scope.reload()
    set_force_compaction(scope.store, session=fresh, forced=True)
    scope.store.update_metadata(fresh, lambda metadata: with_pruned_tool_outputs(metadata, {"a": 1, "gone": 1}))
    merged = update_pruned_tool_outputs(scope.store, session=stale, add_ids=["a", "b"], live_ids={"a", "b"})
    assert merged == {"a": 1, "b": _VERSION}
    assert read_scope_state(scope.reload()).force_compact_before_next_run
    update_pruned_tool_outputs(scope.store, session=stale, add_ids=[], live_ids=set())
    assert scope.reload().metadata == {"mindroom_history": {"force_compact_before_next_run": True}}


@pytest.mark.parametrize("serializer", [json.dumps, repr])
@pytest.mark.parametrize("shape", ["bare", "nested", "serialized-outcome"])
def test_capture_rejection_is_not_a_recovery_reference(serializer: Callable[[object], str], shape: str) -> None:
    """A saved rejection receipt is not the rejected payload, even with an appended notice."""
    receipt = {"mindroom_tool_output": {"status": "error", "error": "Capture rejected"}}
    outcome = serializer(receipt) if shape == "serialized-outcome" else receipt
    notice = "A sample job finished."
    content = serializer(receipt if shape == "bare" else {"outcome": outcome}) + f"\n\n{notice}"
    assert tool_output_recovery_receipt(content, appended_notice=notice) == {
        "status": "original_not_captured",
        "appended_notice": notice,
    }


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "rejected"])
@pytest.mark.parametrize("marked", [False, True], ids=["stdout-only", "marked-notice"])
def test_shell_handoff_discards_stdout_after_a_capture_receipt(saved: bool, marked: bool) -> None:
    """A long stdout tail is not a notice and cannot crowd the capture receipt out of the handoff."""
    artifact = {"status": "saved_to_file", "path": "outputs/measurements.txt", "bytes": 4321}
    envelope = {**artifact, "preview": "Sample."} if saved else {"status": "error", "error": "Capture rejected"}
    stdout = ShellOutputBuffer()
    stdout.append(json.dumps({"mindroom_tool_output": envelope}) + "\n\n" + "Sample measurement: 14 mL.\n" * 1050)
    result = _result("shell", format_shell_success(stdout, ShellOutputBuffer()))
    expected = artifact if saved else {"status": "original_not_captured"}
    if marked:
        notice = "A sample job finished."
        result.content = f"{result.content}\n\n{notice}"
        result.appended_tool_notice = notice
        expected = {**expected, "appended_notice": notice}
    assert _overflow_handoff_record(result, budget=640) == {
        "ordinal": 1,
        "tool_name": result.tool_name,
        "tool_call_id": result.tool_call_id,
        "message_id": result.id,
        "is_error": False,
        **expected,
    }


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "rejected"])
@pytest.mark.parametrize("tail_stdout", [False, True], ids=["stderr-only", "both-streams"])
def test_tailed_shell_receipt_remains_recoverable(saved: bool, tail_stdout: bool) -> None:
    """A complete stdout receipt follows the shell's notices for whichever streams were tailed."""
    envelope = (
        {"status": "saved_to_file", "path": "outputs/sample.txt", "bytes": 8192, "preview": "sample " * 700}
        if saved
        else {"status": "error", "error": "capture rejected: " + "sample " * 700}
    )
    stdout, stderr = ShellOutputBuffer(), ShellOutputBuffer()
    if tail_stdout:
        stdout.append("older output\n")
    stdout.append(json.dumps({"outcome": {"mindroom_tool_output": envelope}}) + "\n")
    stderr.append("first\nsecond\nthird\n")
    text = "[worker: sampler, started]\n" + format_shell_success(stdout, stderr, tail=1)
    recovered = _overflow_handoff_record(_result("shell", text))
    assert recovered["status"] == ("saved_to_file" if saved else "original_not_captured")
    assert recovered.get("path") == ("outputs/sample.txt" if saved else None)
    assert "reader" not in recovered
    assert "shell_timed_out" not in recovered


def test_oversized_inline_result_keeps_the_jobs_notice_without_lookup() -> None:
    """The runtime already delivered this notice; the compact packet must not silently drop it."""
    notice = "Subagent needs the missing sample report."
    result = _result("plain", "sample output " * 1_000 + f"\n\n{notice}")
    result.appended_tool_notice = notice
    recovered = _overflow_handoff_record(result, lookup=False)
    assert recovered["status"] == "unavailable"
    assert recovered["appended_notice"] == notice
    assert "reader" not in recovered


def test_multiline_shell_stderr_is_not_an_appended_job_notice() -> None:
    """Stderr is payload, even when a blank line separates its paragraphs."""
    saved = {"status": "saved_to_file", "path": "outputs/sample.txt", "bytes": 32768}
    text = format_shell_completion(
        json.dumps({"mindroom_tool_output": saved}),
        "A warning.\n\n" + "Another line of stderr.\n" * 2000,
        return_code=1,
    )
    assert tool_output_recovery_receipt(text) == {**saved, "shell_exit_code": 1}


@pytest.mark.parametrize("serializer", [json.dumps, repr])
def test_nested_saved_receipt_preserves_appended_job_notice(serializer: Callable[[object], str]) -> None:
    """The compact handoff retains references and notes, without changing v1/v2 replay."""
    saved = {
        "status": "saved_to_file",
        "path": "outputs/sample report.txt",
        "bytes": 4096,
        "truncated_at_bytes": 4096,
        "exit_code": 1,
        "notices": "Earlier sample job finished.",
    }
    notice = "A sample job finished.\n\nAnother sample job finished."
    content = serializer({"outcome": {"mindroom_tool_output": {**saved, "preview": "sample " * 500}}})
    raw = _result("shell", f"{content}\n\n{notice}")
    recovered = tool_output_recovery_receipt(raw.get_content_string(), appended_notice=notice)
    assert recovered == {**saved, "appended_notice": notice}
    for version in (1, 2):
        assert apply_pruned_tool_outputs([raw], {raw.id: version}) == [raw]
