"""Scoped lookup retrieves canonical pruned text without widening the tool or history surface."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from threading import current_thread
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_cli.minimal_agent import minimal_turn, prepare_minimal_catalog, presented_build
from mindroom.agent_loop.model_loop import EMPTY_REQUEST, ContinueText, LoopHooks, PassText
from mindroom.agent_loop.run import resume_agent, run_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.agents import create_agent
from mindroom.ai import ai_response
from mindroom.approval.resume import resume_inputs
from mindroom.config.agent import AgentConfig
from mindroom.config.models import CompactionConfig
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal.approval_calls import ApprovalCall, approval_arguments_digest
from mindroom.history.compaction_status import report_compaction_status
from mindroom.history.storage import remove_history_of_redacted_events, update_pruned_tool_outputs
from mindroom.history.tool_output_lookup import PrunedToolOutputLookupResult, ToolOutputReader, bind_tool_output_reader
from mindroom.history.tool_pruning import apply_pruned_tool_outputs
from mindroom.history.types import HistoryScope, with_pruned_tool_outputs
from mindroom.hooks.decorators import hook
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message, system_text
from mindroom.llm.provider import Capabilities, NativeCompactionReplay, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.tool_search import portable_tool_search_request, resolve_call_tool_calls
from mindroom.loop_hooks import offered_tool_output_version
from mindroom.plugin_api import RequestMessage
from mindroom.run_metadata_keys import MATRIX_EVENT_ID_METADATA_KEY
from mindroom.run_storage import RunStorage
from mindroom.session_storage import store as store_module
from mindroom.session_storage.agent_storage import create_session_storage, create_state_storage
from mindroom.session_storage.store import ConversationStore
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.invocation import run_tool_call
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workers.models import WorkerSandboxConfig
from tests.agent_loop.helpers import collect, context, gated, spec, toolkit
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.history_helpers import TEST_AGENT_SCOPE, _make_config, _session, seed_folded_tool_output
from tests.session_storage.test_store import _summary
from tests.support.plugins import publish_hook_plugin
from tests.support.sessions import record_store_threads, seed_session
from tests.support.turn_mocks import install_model_providers, make_turn_context
from tests.team_turn_helpers import SESSION_ID, TEAM_SCOPE, squad_turn
from tests.test_agent_cli_authority import _runtime_context as _cli_runtime
from tests.test_dynamic_toolkits import _base_config_data, _build_prompt, _code_agent, _validated_config
from tests.test_history_team_scope import _build_pair, _pair_config
from tests.test_k8s_sandbox_subagents_and_workflows import _K8S_ENV
from tests.test_k8s_sandbox_subagents_and_workflows import _config as _sandbox_config
from tests.test_k8s_sandbox_subagents_and_workflows import _identity as _sandbox_identity
from tests.test_k8s_sandbox_subagents_and_workflows import _paths as _sandbox_paths
from tests.test_matrix_rtc_call_tools import _cached_call_build
from tests.test_tool_pruning import _result
from tests.test_tool_pruning import _run as pruning_run
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.model_loop import LoopState
    from mindroom.hooks.context import BeforeRequestContext
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_SCOPE = HistoryScope(kind="agent", scope_id="code")
_NAME = "read_tool_output"
_MISS = ("not_found", None)


@pytest.fixture
def store(tmp_path: Path) -> ConversationStore:
    """Create a real database with an independent owner and session namespace."""
    return create_state_storage("code", tmp_path, _SCOPE)


def _run(run_id: str, *messages: Message) -> RunRecord:
    run = pruning_run(run_id, *messages)
    run.agent_id = _SCOPE.scope_id
    run.messages[1].tool_calls = [tool_call("read_file", m.tool_call_id or m.id, path="out.txt") for m in messages]
    return run


def _seed(
    store: ConversationStore,
    *runs: RunRecord,
    marks: dict[str, int],
    session_id: str = "s1",
) -> ConversationSession:
    return seed_session(
        store,
        _session(session_id, agent_id=_SCOPE.scope_id, metadata=with_pruned_tool_outputs(None, marks), runs=list(runs)),
    )


def _lookup(
    store: ConversationStore,
    call_id: str,
    *,
    message_id: str | None = None,
    scope: HistoryScope = _SCOPE,
    include_folded: bool = False,
) -> tuple[str, Message | None]:
    found = store.recall_tool_outputs(
        "s1",
        scope,
        call_id,
        supported_versions=(1, 2),
        message_id=message_id,
        include_folded=include_folded,
        accepts=lambda _m, _f: True,
        limit=2,
    )
    if not found:
        return _MISS
    return ("ok", found[0]) if len(found) == 1 else ("ambiguous", None)


def test_lookup_never_creates_storage_and_refuses_non_regular_files(tmp_path: Path, store: ConversationStore) -> None:
    """Lookup neither creates missing storage nor opens a directory as a database."""
    missing = tmp_path / "absent" / "sessions" / "code.db"
    assert _lookup(ConversationStore(missing), "call-a") == _MISS
    assert not missing.parent.parent.exists()
    assert _lookup(store, "call-a") == _MISS
    assert not store.has_session("s1")

    directory = store.path.with_name("directory.db")
    directory.mkdir()
    with pytest.raises(ValueError, match="non-regular conversation database"):
        _lookup(ConversationStore(directory), "call-a")


def test_lookup_respects_scope_and_summary_boundary(tmp_path: Path, store: ConversationStore) -> None:
    """Duplicate IDs are ambiguous only among eligible results; a NULL summary still hides the covered run."""
    first = _result("first")
    second = replace(_result("second"), tool_call_id=first.tool_call_id)
    foreign = _result("foreign")
    marks = {"first": 1, "second": 2, "future": 3, "foreign": 2}
    _seed(store, _run("old", first), _run("new", second, _result("future"), _result("unmarked")), marks=marks)
    _seed(store, _run("outside", foreign), marks=marks, session_id="s2")
    assert _lookup(store, "call-first") == ("ambiguous", None)
    status, found = _lookup(store, "call-first", message_id="second")
    assert status == "ok"
    assert found is not None
    assert found.id == "second"
    assert _lookup(store, "call-first", message_id="unknown") == _MISS
    for call_id in ("call-future", "call-unmarked", "call-foreign"):
        assert _lookup(store, call_id) == _MISS
    for scope in (HistoryScope(kind="agent", scope_id="other"), HistoryScope(kind="team", scope_id="code")):
        assert _lookup(store, "call-first", scope=scope, include_folded=True) == _MISS
    tenant = create_state_storage("code", tmp_path / "other-tenant", _SCOPE)
    _seed(tenant, _run("old", first), marks={})
    assert _lookup(tenant, "call-first") == _MISS

    _summary(store, 0)
    _summary(store, 1, summary=None)
    _summary(store, 2, scope_key="agent:other")
    status, found = _lookup(store, "call-first")
    assert status == "ok"
    assert found is not None
    assert (found.id, found.content) == (second.id, second.content)
    assert _lookup(store, "call-first", message_id="first") == _MISS


def test_lookup_excludes_hidden_rows(store: ConversationStore) -> None:
    """A mark cannot restore a result omitted by run visibility or by a mid-turn fold."""
    exclusions = {
        "paused": {"status": RunStatus.paused},
        "error": {"status": RunStatus.error},
        "cancelled": {"status": RunStatus.cancelled},
        "nested": {"parent_run_id": "parent"},
        "other-scope": {"agent_id": "other"},
        "folded-run": {},
        "folded-message": {},
    }
    runs = [replace(_run(name, _result(name)), **changes) for name, changes in exclusions.items()]
    _seed(store, *runs, marks=dict.fromkeys(exclusions, 2))
    fold_id = _summary(store, 0)
    with store.transaction(write=True) as connection:
        connection.execute("UPDATE code_sessions_log_runs SET folded_by = ? WHERE run_id = 'folded-run'", (fold_id,))
        connection.execute(
            "UPDATE code_sessions_log_messages SET folded_by = ? WHERE message_id = 'folded-message'",
            (fold_id,),
        )
    for name in exclusions:
        assert _lookup(store, f"call-{name}") == _MISS, name
        expected = "ok" if name.startswith("folded-") else "not_found"
        assert _lookup(store, f"call-{name}", include_folded=True)[0] == expected, name


@pytest.mark.asyncio
async def test_search_prioritizes_live_outputs_then_newer_folds_within_one_run(store: ConversationStore) -> None:
    """Message ordinals restart after a fold, so they only break ties within a fold."""
    newer, live, older = (_result(name, "common marker " * 200) for name in ("newer", "live", "older"))
    excerpt = replace(_result("excerpt", "common marker"), tool_name="read_tool_output")
    session = _seed(store, _run("run", newer, live, older, excerpt), marks={live.id: 2})
    old_fold, new_fold = _summary(store, 0), _summary(store, 0)
    with store.transaction(write=True) as connection:
        connection.executemany(
            "UPDATE code_sessions_log_messages SET folded_by = ? WHERE message_id = ?",
            [(old_fold, older.id), (new_fold, newer.id), (new_fold, excerpt.id)],
        )
    reader = bind_tool_output_reader(RunStorage(store, session, _SCOPE), include_folded=True)
    matches = await reader.search(re.compile("common marker"), 2, None, 4)
    assert [(m.id, span) for m, span in matches] == [(name, (14, 27)) for name in ("live", "newer", "older")]


@pytest.mark.asyncio
@pytest.mark.usefixtures("squad_probe")
@pytest.mark.parametrize("entity", ["agent", "team"])
@pytest.mark.parametrize("history_limit", [None, 0], ids=["unlimited", "prompt-only"])
async def test_a_scheduled_reply_with_no_history_cannot_search_disk_folds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entity: str,
    history_limit: int | None,
) -> None:
    """The agent and team leader both honor the scheduled replay boundary in their lookup tool."""
    marker = "retained copper marker"
    turns = [calls(tool_call("read_tool_output", "search", query=marker)), answer("Done.")]
    budget = (
        None if history_limit is None else ScheduledHistoryBudget(limit=history_limit, source_event_id="$scheduled")
    )
    if entity == "team":
        team = squad_turn(tmp_path, monkeypatch, leader=turns)
        seed_folded_tool_output(team.storage, SESSION_ID, TEAM_SCOPE, _result("old", marker))
        assert (await team.respond(scheduled_history_budget=budget)).endswith("Done.")
        model = team.models["default"]
    else:
        config, paths = _make_config(tmp_path)
        config.agents["test_agent"].tools = ["calculator"]
        config.memory.backend = "none"
        model = ScriptedModel(turns)
        install_model_providers(monkeypatch, {"default": model})
        store = create_session_storage("test_agent", config, paths, execution_identity=None)
        seed_folded_tool_output(store, SESSION_ID, TEST_AGENT_SCOPE, _result("old", marker))
        turn = make_turn_context("test_agent", session_id=SESSION_ID, scheduled_history_budget=budget)
        assert (await ai_response(replace(turn, prompt="Recall work"), paths, config)).text.endswith("Done.")
    [output] = [
        message.get_content_string() for message in model.requests[-1].messages if message.tool_call_id == "search"
    ]
    if history_limit == 0:
        assert output == "No matches in retained tool output."
    else:
        assert marker in output


def test_lookup_uses_one_sqlite_snapshot(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """A barrier committed after the marks are read affects the next lookup, not the in-flight lookup."""
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    _seed(store, _run("a", _result("a")), marks={"a": 2})
    real_connect = store_module.connect_read_only_conversation_database
    commits: list[int] = []

    def connect(path: Path, *, timeout: float = store_module.BUSY_TIMEOUT_SECONDS) -> sqlite3.Connection | None:
        connection = real_connect(path, timeout=timeout)
        assert connection is not None

        def before_query(action: int, table: str | None, *_details: str | None) -> int:
            if not commits and action == sqlite3.SQLITE_READ and table == store.names.log_messages:
                commits.append(_summary(store, 1, summary=None))
            return sqlite3.SQLITE_OK

        connection.set_authorizer(before_query)
        return connection

    monkeypatch.setattr(store_module, "connect_read_only_conversation_database", connect)
    assert _lookup(store, "call-a")[0] == "ok"
    assert commits
    assert _lookup(store, "call-a") == _MISS


@pytest.mark.asyncio
async def test_bound_lookup_checks_payload_off_thread(
    store: ConversationStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even marked artifact receipts and text with attached media are not readable inline."""
    text = _result("text")
    text.tool_call_error = True
    receipt = _result(
        "receipt",
        json.dumps(
            {
                "mindroom_tool_output": {
                    "status": "saved_to_file",
                    "path": "big.txt",
                    "bytes": 30_000,
                    "preview": text.content,
                },
            },
        ),
    )
    media = replace(_result("media"), images=[Image(content=b"pixels")])
    session = _seed(store, _run("a", text, receipt, media), marks={"text": 1, "receipt": 2, "media": 2})
    threads = record_store_threads(monkeypatch, "recall_tool_outputs")
    reader = bind_tool_output_reader(RunStorage(store, session, _SCOPE))
    assert reader is not None
    result = await reader("call-text", None)
    assert result == PrunedToolOutputLookupResult("ok", text.get_content_string(), "read_file", tool_call_error=True)
    with pytest.raises(FrozenInstanceError):
        result.content = "changed"
    for call_id in ("call-receipt", "call-media", "unknown"):
        assert await reader(call_id, None) == PrunedToolOutputLookupResult("not_found")
    assert len(threads["recall_tool_outputs"]) == 4
    assert current_thread().name not in threads["recall_tool_outputs"]


@pytest.mark.asyncio
async def test_lookup_pages_and_searches_single_line_json(store: ConversationStore) -> None:
    """The byte budget includes metadata and the exact continuation; offsets count characters, not bytes."""
    # Two adjacent hits merge; the later Unicode excerpts exhaust bytes before characters.
    line = "ERR4 " + "é" * 500 + "ERR[42] ERR[42] " + ("é" * 500 + "Err[42]") * 29
    value = json.dumps({"log": line}, ensure_ascii=False)
    original = _result("json", value)
    duplicate = replace(_result("dup"), tool_call_id="call-json")
    marks = {"json": 2, "dup": 1}
    session = _seed(store, _run("a", original), _run("b", duplicate), marks=marks)
    [function] = tool_output_offer().project().functions
    reader = bind_tool_output_reader(RunStorage(store, session, _SCOPE))
    ctx = RunContext(run_id="run", session=session, tool_output_reader=reader).call_context("read")

    async def read(**arguments: object) -> str:
        response = await run_tool_call(function, {"tool_call_id": "call-json", **arguments}, ctx, middleware=())
        assert response.succeeded
        assert isinstance(response.value, str)
        return response.value

    assert "pass message_id" in await read()
    assert await read(tool_call_id="unknown") == await read(message_id="unknown")
    original_after_prune = apply_pruned_tool_outputs([original], marks)[0]
    assert 'tool_call_id="call-json", message_id="json"' in original_after_prune.get_content_string()
    page = await read(message_id="json", limit=16_000)
    header, body, hint = page.splitlines()
    end = len(body)
    assert len(page.encode()) <= 14_000
    assert 0 < end < len(value)
    assert header.endswith(f"chars=0-{end}/{len(value)}]")
    assert body == value[:end]
    assert (
        hint
        == f"[Truncated; call read_tool_output(tool_call_id='call-json', offset={end}, message_id='json') to continue.]"
    )
    assert (await read(message_id="json", offset=end, limit=5)).splitlines()[1] == value[end : end + 5]

    query = "err[42]"
    first = value.index("ERR[42]")
    next_match = value.index("ERR[42]", first + 1)
    tiny = await read(message_id="json", query=query, limit=1)
    assert tiny.splitlines() == [
        f"[offset {first}-{first + 1}]",
        value[first : first + 1],
        f"[Truncated; call read_tool_output(tool_call_id='call-json', offset={next_match}, "
        "query='err[42]', message_id='json') to continue.]",
    ]

    capped = await read(message_id="json", query=query, limit=16_000)
    assert len(capped.encode()) <= 14_000
    assert capped.splitlines()[-1].startswith("[Truncated;")
    merged_start, merged_end = first - 200, next_match + len(query) + 200
    assert capped.splitlines()[:2] == [f"[offset {merged_start}-{merged_end}]", value[merged_start:merged_end]]

    last = value.rindex("Err[42]")
    matches = await read(message_id="json", offset=last, query=query)
    assert matches.splitlines() == [f"[offset {last - 200}-{len(value)}]", value[last - 200 :]]
    assert "No matches" in await read(message_id="json", query="ERR[4]")
    for offset in (len(value), len(value) + 1):
        assert (await read(message_id="json", offset=offset, query=query)).startswith("No matches")


@pytest.mark.asyncio
async def test_recall_searches_retained_text_but_never_crosses_a_cut(tmp_path: Path, store: ConversationStore) -> None:
    """Recall includes tiny summary-covered results, but cuts and retirement fence both lookup modes."""
    term = "Résumé[42]"
    retired = _run("retired", _result("retired", term))
    folded = _run("folded", _result("folded", term))
    folded.metadata = {MATRIX_EVENT_ID_METADATA_KEY: "$redacted"}
    visible = [_result(f"result-{i}", f"{'🙂' * 200}{term}{'🙂' * 2_000}") for i in range(15)]
    _seed(store, retired, folded, _run("visible", *visible), marks={m.id: 2 for m in visible})
    _summary(store, 1)
    _summary(store, 1, summary=None)
    _summary(store, 2, event_ids=("$redacted",))
    session = store.load_session("s1")
    assert session is not None
    storage = RunStorage(store, session, _SCOPE)
    [function] = tool_output_offer().project().functions
    ctx = RunContext(
        run_id="run",
        session=session,
        tool_output_reader=bind_tool_output_reader(storage, include_folded=True),
    )

    async def read(context: RunContext = ctx, **args: object) -> str:
        result = await run_tool_call(function, args, context.call_context("recall"), middleware=())
        assert result.succeeded
        assert isinstance(result.value, str)
        return result.value

    missing = await read(tool_call_id="does-not-exist")
    assert await read(tool_call_id="call-retired") == missing
    assert term in await read(tool_call_id="call-folded")
    assert "message_id=folded" in await read(query="résumé[42]", message_id="folded")
    matches = await read(query="résumé[42]", limit=16_000)
    assert 13_000 < len(matches.encode()) <= 14_000
    assert "[Truncated" in matches
    assert "tool_call_id=call-result-14 message_id=result-14 tool=read_file chars=0-410" in matches
    assert "call-retired" not in matches
    assert "No matches" in await read(query="résumé[4]")

    config, _paths = _make_config(tmp_path)
    _, resumed = resume_inputs(
        _run("paused"),
        storage,
        config.resolve_scope("test_agent").history_settings,
        None,
        user_id=None,
        model_name="default",
        history_scope=_SCOPE,
    )
    assert await read(resumed("resume"), tool_call_id="call-folded") == missing
    assert term in await read(resumed("resume"), query=term)
    assert "No matches" in await read(resumed("resume"), query=term, message_id="folded")

    async def redactions(ids: tuple[str, ...]) -> dict[str, str | None]:
        return {"$redacted": None} if "$redacted" in ids else {}

    assert await remove_history_of_redacted_events(store, session, redactions) == ["$redacted"]
    for call_id in ("call-retired", "call-folded", "call-result-14"):
        assert await read(tool_call_id=call_id) == missing
    assert "No matches" in await read(query=term)


@pytest.mark.asyncio
async def test_lookup_pages_stored_lone_surrogates(store: ConversationStore) -> None:
    """Lone surrogates read as one character each, without breaking UTF-8 paging."""
    repeats = 2_000
    content = "é\ud800🙂\udfff" * repeats
    session = _seed(store, _run("a", _result("surrogates", content)), marks={"surrogates": 2})
    [function] = tool_output_offer().project().functions
    reader = bind_tool_output_reader(RunStorage(store, session, _SCOPE))
    ctx = RunContext(run_id="run", session=session, tool_output_reader=reader).call_context("read")
    args = {"tool_call_id": "call-surrogates", "limit": 16_000}

    first = await run_tool_call(function, args, ctx, middleware=())
    assert first.succeeded
    assert isinstance(first.value, str)
    header, body, hint = first.value.splitlines()
    offset = len(body)
    assert 0 < offset < len(content)
    assert header.endswith(f"chars=0-{offset}/{len(content)}]")
    assert f"offset={offset})" in hint

    second = await run_tool_call(function, {**args, "offset": offset}, ctx, middleware=())
    assert second.succeeded
    assert isinstance(second.value, str)
    header, remainder = second.value.splitlines()
    assert header.endswith(f"chars={offset}-{len(content)}/{len(content)}]")
    assert body + remainder == "é\ufffd🙂\ufffd" * repeats
    assert max(len(first.value.encode()), len(second.value.encode())) <= 14_000


@pytest.mark.asyncio
async def test_lookup_validates_before_access(store: ConversationStore) -> None:
    """Model arguments do not coerce invalid values or provide an alternative lookup context."""

    class ForbiddenReader(ToolOutputReader):
        async def __call__(self, tool_call_id: str, message_id: str | None) -> PrunedToolOutputLookupResult:
            del tool_call_id, message_id
            pytest.fail("invalid arguments must not reach the reader")

    [function] = tool_output_offer().project().functions
    ctx_session = _session("s1")
    ctx = RunContext(
        run_id="run",
        session=ctx_session,
        tool_output_reader=ForbiddenReader(None, include_folded=False),
    ).call_context("read")
    invalid = {"tool_call_id": "", "offset": True, "limit": 0, "query": "", "message_id": 3}
    for name, value in invalid.items():
        response = await run_tool_call(function, {"tool_call_id": "call-a", name: value}, ctx, middleware=())
        assert isinstance(response.error, ValueError)
        assert name in str(response.error)
    missing = await run_tool_call(function, {}, ctx, middleware=())
    assert isinstance(missing.error, ValueError)
    assert "tool_call_id or query" in str(missing.error)
    reader = bind_tool_output_reader(RunStorage(store, ctx_session, _SCOPE))
    unknown = await run_tool_call(
        function,
        {"tool_call_id": "call-a"},
        replace(ctx, tool_output_reader=reader),
        middleware=(),
    )
    assert unknown.succeeded
    assert unknown.value == await function.entrypoint(tool_call_id="call-a")


def test_lookup_reserves_its_runtime_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An authored name collision cannot take the generated function named by the replay hint."""

    def read_tool_output() -> str:
        return "authored collision"

    monkeypatch.setattr(
        "mindroom.tool_system.toolkit_builder.build_agent_toolkit",
        lambda *_a, **_kw: Toolkit(name="sleep", tools=[read_tool_output]),
    )
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = ["sleep"]
    raw["tool_approval"] = {"rules": [{"match": "*", "action": "require_approval"}]}
    build = _code_agent(_validated_config(tmp_path, raw), tmp_path, supports_native_tool_approval=True)
    function = build.spec.functions[_NAME]
    assert (function.toolkit, function.registered_toolkit, function.name) == (_NAME, _NAME, _NAME)
    assert function.gate is None
    assert not function.offer_output_path
    assert not function.offer_background_after
    assert _NAME not in builtin_tool_registry().entries
    assert _NAME not in _build_prompt(build)


@pytest.mark.parametrize("surface", ["empty", "filtered", "narrowed", "deferred-removed"])
def test_lookup_and_mark_version_follow_the_surface(tmp_path: Path, store: ConversationStore, surface: str) -> None:
    """A reduced build advertises v1 if it cannot offer lookup, without rewriting existing marks."""
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [] if surface == "empty" else ["sleep", "calculator"]
    if surface == "deferred-removed":
        raw["agents"]["code"]["tools"] = ["calculator", {"sleep": {"defer": True}}]
    blocked = {"filtered": _NAME, "deferred-removed": "sleep"}.get(surface)
    build = _code_agent(
        _validated_config(tmp_path, raw),
        tmp_path,
        tool_function_filter=lambda function: function.name != blocked,
        tool_names=("sleep",) if surface == "narrowed" else None,
        delegation_depth=int(surface == "narrowed"),
    )
    offered = surface in {"narrowed", "deferred-removed"}
    assert (_NAME in build.spec.functions) is offered
    assert not build.request_template.deferred_tools.names
    version = offered_tool_output_version(build.spec)
    assert version == (2 if offered else 1)
    if surface == "empty":
        session = _seed(store, marks={"a": 1, "b": 2})
        marks = update_pruned_tool_outputs(
            store,
            session=session,
            add_ids=["a", "b", "c"],
            pruned_tool_output_version=version,
        )
        assert marks == {"a": 1, "b": 2, "c": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True], ids=["portable", "native"])
async def test_lookup_is_discoverable_without_prompt_hint(
    tmp_path: Path,
    store: ConversationStore,
    native: bool,
) -> None:
    """Find the projected schema and invoke it via the selected search mode in a real model loop."""
    source = _result("a", "stored evidence " * 200)
    session = _seed(store, _run("a", source), marks={"a": 2})
    raw = _base_config_data()
    raw["agents"]["code"]["tools"] = [{"sleep": {"defer": True}}]
    args = {"tool_call_id": "call-a", "limit": 20}
    lookup = tool_call(_NAME, "read", **args) if native else tool_call("call_tool", "read", name=_NAME, arguments=args)
    turns = [] if native else [calls(tool_call("tool_search", "find", query="pruned tool output"))]
    model = ScriptedModel([*turns, calls(lookup), answer("done")], capabilities=Capabilities(native_tool_search=native))
    config = _validated_config(tmp_path, raw)
    build = _code_agent(config, tmp_path, provider=model)
    deferred = build.request_template.deferred_tools
    assert deferred.names == {"sleep", _NAME}
    assert deferred.portable is not native
    assert _NAME not in _build_prompt(build)
    eager = _code_agent(config, tmp_path, provider=model, eager_deferred_tools=True)
    assert _NAME in eager.spec.functions
    assert _NAME not in eager.request_template.deferred_tools.names

    context = RunContext(
        run_id="r",
        session=session,
        tool_output_reader=bind_tool_output_reader(RunStorage(store, session, _SCOPE)),
    )
    async for _ in run_agent(
        build.spec,
        [Message(role="user", content="Find the original output")],
        ctx=context,
        persist=None,
        request_template=build.request_template,
        hooks=LoopHooks(rewrite_tool_calls=None if native else resolve_call_tool_calls),
    ):
        pass
    wire_names = {tool.name for tool in portable_tool_search_request(model.requests[0]).tools}
    assert (_NAME in wire_names) is native
    if not native:
        search_result = next(m for m in model.requests[1].messages if m.tool_name == "tool_search")
        assert _NAME in search_result.get_content_string()
    assert any(
        m.tool_name == _NAME and source.get_content_string()[:20] in m.get_content_string()
        for m in model.requests[-1].messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [False, True], ids=["checkpoint", "reset"])
async def test_live_lookup_follows_the_answering_replay(reset: bool) -> None:
    """An encrypted retry delivers the source that the original checkpoint request omits."""
    route = "synthetic-openrouter"

    def read_sample() -> str:
        return "ordinary sample"

    checkpoint = answer("Checkpoint created")
    anchor = checkpoint[-1]
    assert isinstance(anchor, TurnCompleted)
    anchor.message.meta = MessageMeta(
        native_compaction={"route": route, "items": [{"type": "compaction", "encrypted_content": "opaque"}]},
    )
    lookup = calls(tool_call(_NAME, "lookup", tool_call_id="source"))
    answered = lookup[-1]
    assert isinstance(answered, TurnCompleted)
    if reset:
        answered.message.meta = MessageMeta(encrypted_replay_reset=route)
    model = ScriptedModel(
        [calls(tool_call("read_sample", "source")), checkpoint, lookup, answer("done")],
        capabilities=Capabilities(replay_reset_scope=route),
    )

    async def continue_at_checkpoint(_state: LoopState, turn: TurnCompleted) -> ContinueText | PassText:
        return ContinueText() if turn is anchor else PassText()

    agent = spec(model, toolkit(read_sample), tool_output_offer().project())
    native = NativeCompactionReplay(route=route, threshold=None)
    _, record = await collect(
        run_agent(
            agent,
            [Message(role="user", content="Read the sample")],
            ctx=replace(context(), tool_output_reader=bind_tool_output_reader(None)),
            persist=None,
            request_template=replace(EMPTY_REQUEST, native_compaction=native),
            hooks=LoopHooks(continue_after_text=(continue_at_checkpoint,)),
        ),
    )
    assert not model.requests[2].strip_encrypted_replay
    result = next(message.get_content_string() for message in record.messages if message.tool_call_id == "lookup")
    assert result.startswith("[tool_output " if reset else "No retained tool output")
    assert ("ordinary sample" in result) is reset


@pytest.mark.asyncio
async def test_live_lookup_does_not_adopt_paused_input(tmp_path: Path, store: ConversationStore) -> None:
    """An approved call's newly dispatched result qualifies; pre-pause inline text does not."""

    def before_pause() -> str:
        return "paused sample"

    def after_approval() -> str:
        return "approved sample"

    model = ScriptedModel(
        [
            calls(tool_call("before_pause", "old"), tool_call("after_approval", "new")),
            calls(tool_call(_NAME, "find", query="sample")),
            answer("done"),
        ],
    )
    reader = bind_tool_output_reader(None)
    ctx = replace(context(), tool_output_reader=reader)
    agent = spec(model, toolkit(before_pause), gated(after_approval), tool_output_offer().project())
    _, paused = await collect(
        run_agent(
            agent,
            [Message(role="user", content="Collect samples")],
            ctx=ctx,
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert paused.status is RunStatus.paused
    (requirement,) = paused.requirements
    execution = requirement.tool_execution
    approval = ApprovalCall(
        tool_call_id=execution.tool_call_id,
        tool_name=execution.tool_name,
        invoking_agent=agent.id,
        toolkit_name="gated",
        arguments_digest=approval_arguments_digest(execution.tool_args),
        expires_at_ns=0,
    )
    config, _paths = _make_config(tmp_path)
    request, recovery_context = resume_inputs(
        deepcopy(paused),
        RunStorage(store, _seed(store, paused, marks={}), _SCOPE),
        config.resolve_scope("test_agent").history_settings,
        None,
        user_id=None,
        model_name="default",
        history_scope=_SCOPE,
    )
    _, finished = await collect(
        resume_agent(
            agent,
            paused,
            request,
            approved=[approval],
            denied={},
            context=recovery_context,
            hooks=LoopHooks(),
            persist=None,
            request_template=EMPTY_REQUEST,
        ),
    )
    assert finished.status is RunStatus.completed
    assert any(message.tool_call_id == "old" and not message.from_history for message in model.requests[1].messages)
    lookup = next(message.get_content_string() for message in finished.messages if message.tool_call_id == "find")
    assert "approved sample" in lookup
    assert "paused sample" not in lookup


@pytest.mark.asyncio
async def test_live_lookup_uses_only_text_under_a_current_strict_notice() -> None:
    """Stacked notices preserve exact source; edits and serialized copies cannot recover it."""
    source = _result("source", "approved sample")
    reader = bind_tool_output_reader(None)
    reader.remember_direct_output(source)
    shown = deepcopy(source)
    record = _run("run")
    for note in ("first notice", "second notice"):
        report_compaction_status([shown], record, set(), note, strict=True)
    assert shown.content == "approved sample\n\nfirst notice\n\nsecond notice"
    with reader.expose_live([shown]):
        assert (await reader("call-source", source.id)).content == source.content
    for edited in (replace(shown, content="replacement"), Message.from_dict(shown.to_dict())):
        with reader.expose_live([edited]):
            assert (await reader("call-source", source.id)).status == "not_found"
        report_compaction_status([edited], record, set(), "new notice", strict=True)
        with reader.expose_live([edited]):
            assert (await reader("call-source", source.id)).status == "not_found"


@pytest.mark.asyncio
async def test_live_lookup_prefers_live_then_folds_and_refuses_ambiguous_call_ids(store: ConversationStore) -> None:
    """Copies of one message count once, but a reused call ID stays ambiguous across sources."""
    stored = _result("stored", "copper marker " * 300)
    session = _seed(store, _run("stored", stored), marks={stored.id: 2})
    reader = bind_tool_output_reader(RunStorage(store, session, _SCOPE))
    live = replace(stored, id="live", content="live copper marker")
    folded = _result("folded", "folded copper marker")
    reader.remember_folded([live, folded])

    reader.remember_direct_output(live)
    with reader.expose_live([deepcopy(live)]):
        matches = await reader.search(re.compile("copper marker"), 0, None, 4)
        assert [message.id for message, _span in matches] == [live.id, folded.id, stored.id]
        assert (await reader("call-stored", None)).status == "ambiguous"
        assert (await reader("call-stored", live.id)).content == live.content
        reader.clear_run_local()
        assert (await reader("call-stored", None)).content == stored.content


@pytest.mark.asyncio
async def test_team_and_not_voice_get_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Team members can recall their own folds; calls do not offer the tool."""
    config, paths = _pair_config(tmp_path)
    config.agents["alpha"].tools = ["calculator"]
    team = await _build_pair(config, paths, monkeypatch, configured_team_name=None)
    assert _NAME in team.spec.leader.functions
    member = next(member for member in team.spec.members if member.id == "alpha").build()
    assert "calculate" in member.spec.functions
    assert _NAME in member.spec.functions
    runtime = _cli_runtime(tmp_path / "rtc")
    runtime.config.agents["helper"].tools = ["calculator"]
    call = _cached_call_build(runtime.config, runtime.runtime_paths, runtime)
    assert "calculate" in call.spec.functions
    assert _NAME not in call.spec.functions


def _lookup_build(tmp_path: Path, surface: str, runtime: ToolRuntimeContext | None = None) -> AgentBuild:
    sandboxed = surface.endswith("-sandbox")
    if sandboxed:
        paths = _sandbox_paths(tmp_path, _K8S_ENV)
        config, name = _sandbox_config(paths), _SCOPE.scope_id
        config.agents[name] = config.agents["leader"]
        identity = _sandbox_identity(name, session_id="s1")
    else:
        assert runtime is not None
        config, paths, name, identity = runtime.config, runtime.runtime_paths, "helper", runtime.execution_identity
        config.agents[name] = AgentConfig(display_name="Helper", tools=["shell"])
    return create_agent(
        name,
        config,
        paths,
        identity,
        knowledge=None,
        agent_mode="standard" if surface == "standard-sandbox" else "minimal",
        delegation_depth=int(sandboxed),
        worker_sandbox=WorkerSandboxConfig() if sandboxed else None,
        model=turn_model(config, paths, name),
        provider=ScriptedModel([]),
        plugins=config_plugins(config, paths),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["minimal", "minimal-sandbox", "standard-sandbox"])
async def test_lookup_in_minimal_or_sandbox_builds(tmp_path: Path, surface: str) -> None:
    """Only ordinary minimal hides lookup behind Bash; sandboxes have no CLI."""
    runtime = _cli_runtime(tmp_path)
    build = _lookup_build(tmp_path, surface, runtime)
    if surface.endswith("-sandbox"):
        assert not build.surface.cli_shell
        if surface == "minimal-sandbox":
            assert set(presented_build(build).spec.functions) == {"bash", _NAME}
        else:
            assert {"run_shell_command", _NAME} <= build.spec.functions.keys()
            assert build.tool_jobs is not None
            assert _NAME not in build.tool_jobs.tools
        return

    assert set(presented_build(build).spec.functions) == {"bash"}
    turn = minimal_turn(
        build,
        meter_instructions="",
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    assert _NAME in system_text(turn.system_messages)
    session = _session("s1", agent_id=build.spec.id)
    ctx = RunContext(run_id="r", user_id=runtime.requester_id, session=session)
    with tool_runtime_context(runtime):
        catalog = await prepare_minimal_catalog(
            build,
            run=ctx,
            storage=RunStorage(None, session, None),
            delegation_depth=0,
        )
        try:
            assert any(item["toolkit"] == item["function"] == _NAME for item in catalog.metadata())
        finally:
            await catalog.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["minimal-sandbox", "standard-sandbox"])
async def test_sandbox_lookup_is_scoped_to_its_session(
    tmp_path: Path,
    store: ConversationStore,
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """The sandbox reads its own pruned output, not other sessions or file paths."""
    build = _lookup_build(tmp_path, surface)
    function = (presented_build(build) if surface == "minimal-sandbox" else build).spec.functions[_NAME]
    own = _result("own")
    foreign = _result("foreign", "Foreign stored output. " * 100)
    own_session = _seed(store, _run("own-run", own), marks={"own": 2})
    _seed(store, _run("foreign-run", foreign), marks={"foreign": 2}, session_id="s2")
    reader = bind_tool_output_reader(RunStorage(store, own_session, _SCOPE))
    ctx = RunContext(run_id="sandbox-run", session=own_session, tool_output_reader=reader).call_context("read")

    async def read(call_id: str) -> str:
        response = await run_tool_call(function, {"tool_call_id": call_id}, ctx, middleware=())
        assert response.succeeded
        assert isinstance(response.value, str)
        return response.value

    assert own.get_content_string() in await read("call-own")
    not_found = (
        "No retained tool output is available for this tool_call_id in the visible history of this conversation."
    )
    assert await read("call-foreign") == not_found

    def forbid_file_open(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A path-like tool_call_id must not open files outside the conversation store")

    with monkeypatch.context() as guard:
        for open_function in ("builtins.open", "io.open", "os.open"):
            guard.setattr(open_function, forbid_file_open)
        for call_id in ("../sessions/code.db", "/etc/passwd", "../../secret"):
            assert await read(call_id) == not_found


@pytest.mark.asyncio
@pytest.mark.parametrize("oversized", [False, True])
async def test_scheduled_replay_cap_is_not_widened_for_plugins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    oversized: bool,
) -> None:
    """A plugin appends to the scheduled slice, even when the window guard had to drop it entirely."""
    config, paths = _make_config(tmp_path)
    config.memory.backend = "none"
    config.defaults.compaction = CompactionConfig(enabled=False, reserve_tokens=512)
    config.models["default"].context_window = 4096
    model = ScriptedModel([answer("Done.")])
    install_model_providers(monkeypatch, {"default": model})
    runs = [
        RunRecord(
            run_id=f"prior-{i}",
            agent_id="test_agent",
            session_id=SESSION_ID,
            status=RunStatus.completed,
            messages=[
                Message(role="user", content=f"Question {i}"),
                Message(role="assistant", content=f"Answer {i}" + (" large" * 6000 if oversized and i == 9 else "")),
            ],
        )
        for i in range(10)
    ]
    store = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(store, _session(SESSION_ID, agent_id="test_agent", runs=runs))

    @hook("turn:before_request")
    async def append(ctx: BeforeRequestContext) -> tuple[RequestMessage, ...]:
        return (*ctx.messages, RequestMessage(role="user", text="Plugin tail"))

    publish_hook_plugin(config, paths, "scheduled-input", [append])
    ctx = make_turn_context(
        "test_agent",
        session_id=SESSION_ID,
        scheduled_history_budget=ScheduledHistoryBudget(limit=2, source_event_id="$scheduled"),
    )
    result = await ai_response(replace(ctx, prompt="Scheduled check"), paths, config)
    assert result.text.endswith("Done.")
    assert [m.authored_text() for m in model.requests[0].messages if m.from_history] == (
        [] if oversized else ["Question 9", "Answer 9"]
    )
    assert [m.authored_text() for m in model.requests[0].messages[-2:]] == ["Scheduled check", "Plugin tail"]
