"""Tests for script_check validation, SQLite migrations, store revision/interval races, and polling."""

from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3
import sys
import traceback
from contextlib import closing
from threading import Event
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.main import Config
from mindroom.config.triggers import TriggersConfig
from mindroom.constants import RuntimePaths, resolve_primary_runtime_paths
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.matrix.room_reconciliation import RoomStateSnapshot
from mindroom.reactive_triggers.models import (
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.script_check import (
    _MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS,
    agent_supports_script_check,
    build_script_check_dry_run_event,
    check_script_check_access,
    clamp_script_check_poll_interval,
    is_owner_joined_in_state,
    normalize_script_check_event,
    validate_script_check_source,
    validate_script_check_state,
)
from mindroom.reactive_triggers.script_check_health import (
    SCRIPT_CHECK_AGENT_ERROR,
    SCRIPT_CHECK_TOOL_SIGNATURE_ERROR,
    is_deterministic_script_check_failure,
    script_check_exception_type,
    script_check_health_summary,
)
from mindroom.reactive_triggers.script_check_poller import ScriptCheckPoller, ScriptCheckTickOutcome
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import (
    ReactiveTriggerLimitError,
    ReactiveTriggerStore,
    ReactiveTriggerStoreError,
)
from mindroom.script_runs import manager as script_manager_module
from mindroom.script_runs.models import ScriptRunRecord
from mindroom.script_runs.store import ScriptRunStore, mint_script_capability
from tests.runtime_fixture_helpers import bind_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

_OWNER = "@alice:example.org"
_ROOM = "!room:example.org"
_SRC = "def check():\n    return None\n"
_DIGEST = hashlib.sha256(_SRC.encode()).hexdigest()


def _paths(tmp_path: Path, *, allow_local: bool = False) -> RuntimePaths:
    env = {"MATRIX_HOMESERVER": "https://example.org", "MATRIX_SERVER_NAME": "example.org"}
    if allow_local:
        env["MINDROOM_ALLOW_UNSAFE_LOCAL_SCRIPTS"] = "1"
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env=env,
    )


def _cfg(paths: RuntimePaths, *, policy: dict[str, Any] | None = None, allow_local: bool = False) -> Config:
    return bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {
                    "coder": {"display_name": "Coder", "tools": ["triggers", "script"]},
                    "planner": {"display_name": "Planner", "tools": ["triggers", "workflow"]},
                    "watcher": {"display_name": "Watcher", "tools": ["triggers"]},
                },
                "defaults": {"allow_shell_without_worker": allow_local},
                "triggers": policy or {},
            },
        ),
        paths,
    )


def _sc_rule(tid: str = "sc_1", *, owner: str = _OWNER, poll_s: int = 300) -> ReactiveTriggerRecord:
    return ReactiveTriggerRecord(
        trigger_id=tid,
        owner_user_id=owner,
        source=ScriptCheckSourceSpec(agent="coder", room_id=_ROOM, source_digest=_DIGEST, poll_interval_seconds=poll_s),
        target=TriggerTargetSpec(agent="coder", room_id=_ROOM, prompt="Handle check"),
        created_at=1000.0,
        updated_at=1000.0,
    )


def _sc_cp(
    *,
    source: str = _SRC,
    next_poll_at: float | None = 100.0,
    last_run_at: float | None = None,
    errors: int = 0,
    code: str | None = None,
    state: dict[str, Any] | None = None,
) -> ScriptCheckCheckpoint:
    return ScriptCheckCheckpoint(
        source_utf8=source,
        state=state or {},
        last_run_at=last_run_at,
        next_poll_at=next_poll_at,
        consecutive_errors=errors,
        last_error_code=code,
        updated_at=1000.0,
    )


def _req_cp(store: ReactiveTriggerStore, tid: str) -> ScriptCheckCheckpoint:
    cp = store.get_script_check_checkpoint(tid)
    assert cp is not None
    return cp


def test_script_check_policy_models_and_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Policy defaults/validators, spec/checkpoint models, and unified check_script_check_access enforce bounds."""
    monkeypatch.setattr(script_manager_module, "background_script_supervision_supported", lambda: True)
    pol = TriggersConfig()
    assert (pol.script_check_enabled, pol.min_script_check_poll_interval_seconds, pol.max_script_checks_per_owner) == (
        True,
        60,
        10,
    )
    assert (pol.script_check_timeout_seconds, pol.script_check_allowed_tools) == (30, None)
    assert TriggersConfig(enabled=True, reactive_enabled=False).is_reactive_active is False
    for kwargs in (
        {"min_script_check_poll_interval_seconds": 9},
        {"min_script_check_poll_interval_seconds": 86401},
        {"script_check_timeout_seconds": 4},
    ):
        with pytest.raises(ValidationError):
            TriggersConfig(**kwargs)
    with pytest.raises(ValidationError):
        ScriptCheckSourceSpec(agent="coder", room_id=_ROOM, source_digest="not-hex")

    assert (
        clamp_script_check_poll_interval(None, min_seconds=60),
        clamp_script_check_poll_interval(15, min_seconds=60),
    ) == (300, 60)
    assert clamp_script_check_poll_interval(999999, min_seconds=60) == 86400
    with pytest.raises(TypeError, match="must be an integer"):
        clamp_script_check_poll_interval(True, min_seconds=60)

    p_no, p_yes = _paths(tmp_path / "no"), _paths(tmp_path / "yes", allow_local=True)
    cfg, cfg_local = _cfg(p_no), _cfg(p_yes, allow_local=True)
    assert (
        agent_supports_script_check(cfg, "coder"),
        agent_supports_script_check(cfg, "planner"),
        agent_supports_script_check(cfg, "watcher"),
    ) == (
        True,
        True,
        False,
    )
    for pol_over, expected_code in (
        ({"enabled": False}, "external_triggers_disabled"),
        ({"reactive_enabled": False}, "reactive_triggers_disabled"),
        ({"script_check_enabled": False}, "script_check_disabled"),
    ):
        fail = check_script_check_access(_cfg(p_yes, policy=pol_over, allow_local=True), p_yes, "coder")
        assert fail is not None
        assert fail.code == expected_code
    f_bot = check_script_check_access(cfg, p_yes, "coder", owner_user_id="@mindroom_coder:example.org")
    assert f_bot is not None
    assert f_bot.code == "owner_not_human"
    f_agent = check_script_check_access(cfg, p_yes, "watcher", owner_user_id=_OWNER)
    assert f_agent is not None
    assert f_agent.category == "agent"
    f_place = check_script_check_access(cfg, p_no, "coder", owner_user_id=_OWNER, require_placement=True)
    assert f_place is not None
    assert f_place.category == "placement"
    assert check_script_check_access(cfg, p_no, "coder", owner_user_id=_OWNER, require_placement=False) is None
    assert check_script_check_access(cfg_local, p_yes, "coder", owner_user_id=_OWNER, require_placement=True) is None

    joined = RoomStateSnapshot(
        room_id=_ROOM,
        creators=frozenset(),
        events={("m.room.member", _OWNER): {"membership": "join"}},
    )
    left = RoomStateSnapshot(
        room_id=_ROOM,
        creators=frozenset(),
        events={("m.room.member", _OWNER): {"membership": "leave"}},
    )
    assert is_owner_joined_in_state(joined, owner_user_id=_OWNER, config=cfg, runtime_paths=p_yes) is True
    assert is_owner_joined_in_state(left, owner_user_id=_OWNER, config=cfg, runtime_paths=p_yes) is False


def test_validate_source_state_and_normalize_event() -> None:
    """Validate source, finite JSON state, and size-limited event payloads."""
    text, digest = validate_script_check_source(b"def check():\n    return {'ok': True}\n")
    assert digest == hashlib.sha256(text.encode()).hexdigest()
    validate_script_check_source(b"def check(*, y=2, **kw):\n    return None\n")
    for bad in (
        b"",
        b"x = 1\n",
        b"async def check():\n    return None\n",
        b"def check(a):\n    return None\n",
        b"def check(:\n",
        b"def check():\n    return await tool('feed', 'fetch_items')\n",
        b"\xff",
        b"#" * (65 * 1024),
    ):
        with pytest.raises(ValueError, match=r"script_check|check|UTF-8|syntax"):
            validate_script_check_source(bad)

    assert validate_script_check_state({"cursor": "abc", "n": 3}) == {"cursor": "abc", "n": 3}
    for bad_state in ([1, 2], {"x": float("nan")}, {1: "a"}, {"x": ({1: "a"},)}, {"big": "x" * (33 * 1024)}):
        with pytest.raises(ValueError, match=r"state|JSON|NaN|string|bytes"):
            validate_script_check_state(bad_state)

    ev_raw = normalize_script_check_event("sc_1", "run-1", {"count": 5}, now=1234.0)
    assert (ev_raw.source_type, ev_raw.kind, ev_raw.event_id, ev_raw.data) == (
        "script_check",
        "script_check.match",
        "sc:tick:run-1",
        {"count": 5},
    )
    ev_env = normalize_script_check_event(
        "sc_1",
        "run-2",
        {
            "title": "Deploy",
            "summary": "Done",
            "text": "Details",
            "actor": "ci",
            "dedupe_key": "d-1",
            "data": {"ok": True},
        },
        now=1235.0,
    )
    assert ev_env.event_id.startswith("sc:key:")
    assert (
        normalize_script_check_event("sc_1", "run-3", {"dedupe_key": "d-1", "data": {}}, now=1236.0).event_id
        == ev_env.event_id
    )
    assert (ev_env.title, ev_env.summary, ev_env.text, ev_env.actor, ev_env.data) == (
        "Deploy",
        "Done",
        "Details",
        "ci",
        {"ok": True},
    )
    for bad_res in (
        [1, 2],
        {"x": float("inf")},
        {"big": "z" * (65 * 1024)},
        {"title": 123, "data": {}},
    ):
        with pytest.raises(ValueError, match=r"result|JSON|object|string|bytes|NaN|Infinity"):
            normalize_script_check_event("sc_1", "run-x", bad_res, now=1.0)

    dry = build_script_check_dry_run_event(
        "sc_1",
        actor="alice",
        text="hi",
        sample_data={"title": "T", "k": 1},
        now=99.0,
    )
    assert (dry.event_id, dry.title, dry.actor, dry.data) == ("dry_run", "T", "alice", {"title": "T", "k": 1})
    assert script_check_health_summary(None) is None
    assert script_check_health_summary(_sc_cp(errors=2, code="timeout", last_run_at=50.0)) == {
        "consecutive_errors": 2,
        "auto_wake_count": 0,
        "last_error_code": "timeout",
        "last_error_message": None,
        "last_run_at": 50.0,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"event": "terminal", "data": {"code": 0}},
        {"status": "done", "data": [1, 2]},
        {"status": "done", "data": None},
    ],
    ids=["dict-data", "list-data", "null-data"],
)
def test_normalize_event_preserves_plain_dict_with_data(payload: dict[str, Any]) -> None:
    """Keep data as an ordinary field when another non-envelope key is present."""
    event = normalize_script_check_event("sc_1", "run-1", payload, now=1234.0)
    assert event is not None
    assert event.data == payload


def test_normalize_event_extracts_envelope_strings_with_extra_data() -> None:
    """Extract envelope strings without dropping fields from the mixed payload."""
    payload = {"title": "Job finished", "dedupe_key": "job-1", "event": "terminal", "data": {"code": 0}}
    event = normalize_script_check_event("sc_1", "run-1", payload, now=1234.0)
    assert event is not None
    assert event.title == "Job finished"
    assert event.event_id.startswith("sc:key:")
    assert event.data == {"event": "terminal", "data": {"code": 0}}


@pytest.mark.parametrize("payload", [{"title": "ok", "data": [1]}, {"data": [1]}])
def test_normalize_event_rejects_pure_envelope_with_non_dict_data(payload: dict[str, Any]) -> None:
    """Require a dict or None when data is the explicit envelope payload."""
    with pytest.raises(ValueError, match=r"^script_check result field 'data' must be a dict$"):
        normalize_script_check_event("sc_1", "run-1", payload, now=1234.0)


def test_triggers_write_documents_watch_script_envelope() -> None:
    """Describe the optional return fields in the watch_script tool instructions."""
    doc = TriggersTools.triggers_write.__doc__
    assert doc is not None
    watch_script = doc.partition("- `watch_script`")[2].partition("- `subscribe_event`")[0]
    for field in ("title", "summary", "text", "actor", "dedupe_key", "data"):
        assert f"`{field}`" in watch_script
    assert "string/`None`" in watch_script
    assert "non-blank" in watch_script


@pytest.mark.parametrize(
    "call",
    [
        "tool()",
        "tool(x, y, z)",
        "tool('thread_tags')",
        "tool(1)",
        "tool(' .x')",
        "tool('x. ')",
        "tool(x, None)",
        "tool(' ', y)",
        "tool('feed.fetch_items', {'ids': [1]})",
        "tool(['feed'], 'fetch')",
        "tool(('feed', 'fetch'))",
        "tool({'feed'})",
    ],
)
def test_validate_tool_call_rejects_invalid_literals_and_arity(call: str) -> None:
    """Bad calls to the injected tool give actionable, line-numbered authoring errors."""
    with pytest.raises(ValueError, match=rf"Line 2: {re.escape(SCRIPT_CHECK_TOOL_SIGNATURE_ERROR)}"):
        validate_script_check_source(f"def check():\n    return {call}\n".encode())


@pytest.mark.parametrize(
    "source",
    [
        "def check(): return tool(target), tool(*args), tool('pkg.feed.read'), tool('triggers', 'triggers_read')",
        "def tool(): pass\ndef check(): return tool()",
        "class tool: pass\ndef check(): return tool()",
        "import substitute as tool\ndef check(): return tool()",
        "from helpers import *\ndef check(): return tool()",
        "def install():\n    global tool\n    tool = helper\ndef check(): return tool()",
        "async def helper(tool): return lambda: tool()\ndef check(): pass",
        "def check():\n    tool: object\n    tool = helper\n    tool += other\n    return tool()",
        "def check():\n    with manager() as tool:\n        return tool()",
        "def check():\n    try: pass\n    except Error as tool: tool()",
        "def check():\n    for tool in helpers: tool()",
        "def check(): return (lambda tool: tool())(helper), [tool() for tool in helpers]",
        "def check():\n    [(tool := helper) for helper in helpers]\n    return tool()",
        "class Owner:\n    tool = helper\n    value = tool()\ndef check(): pass",
        "def check():\n    [tool() for tool in helpers]\n    return tool()",
    ],
)
def test_validate_tool_call_defers_for_dynamic_targets_or_possible_rebinding(source: str) -> None:
    """Defer to runtime for dynamic targets or if any binding could replace the helper."""
    bindings = "target = 'feed.read'\nargs = ()\nhelper = other = manager = lambda: None\nhelpers = [helper]\nError = ValueError\n"
    validate_script_check_source((bindings + source).encode())


def test_validate_source_reports_missing_import_at_runtime_reference() -> None:
    """An annotation does not steal the line number of the missing runtime name."""
    source = b"from __future__ import annotations\nx: math.Number\ndef check():\n    return math.ceil(1.5)\n"
    with pytest.raises(ValueError, match=r"Line 4:.*math.*import math"):
        validate_script_check_source(source)


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("def check() -> Optional[dict]: return None", 1),
        ("def helper(value: Optional[int]): pass\ndef check(): pass", 1),
        ("value: Optional[int] = None\ndef check(): pass", 1),
        ("def check():\n    class C:\n        value: Optional[int] = None", 3),
    ],
    ids=["return", "parameter", "module", "class-nested-in-function"],
)
def test_validate_source_checks_eager_annotations(source: str, line: int) -> None:
    """Under Python 3.13 these annotations are evaluated when the definition executes."""
    if sys.version_info >= (3, 14):
        assert validate_script_check_source(source.encode())[0] == source
    else:
        with pytest.raises(ValueError, match=rf"Line {line}: undefined name 'Optional'.*import Optional"):
            validate_script_check_source(source.encode())


@pytest.mark.parametrize(
    "source",
    [
        "def check():\n    ys = [(last := x) for x in range(3)]\n    return ys, last",
        "def check():\n    match state:\n        case {'value': x}: return x",
        "def check():\n    y = 1\n    def inner():\n        nonlocal y\n        global x\n        x = y\n    inner()\n    return x",
        "class C:\n    x = 1\n    y = x\n    def method(self): return self.y\ndef check(): return C().method()",
        "from __future__ import annotations\ntype X = Unknown\nx: X\ndef check() -> Later: return agent('coder')",
        "type X = Unknown\ndef check():\n    x: X",
        "def helper():\n    from datetime import datetime\n    return datetime.now()\n"
        "def check():\n    résumé = None; last_seen: (\n        datetime\n    )\n    return helper()",
        "from helpers import *\ndef check(): return from_helpers()",
        "def check():\n    globals()['dynamic'] = 1\n    return dynamic",
    ],
)
def test_validate_defined_names_accepts_python_bindings_and_dynamic_lookup(source: str) -> None:
    """Respect CPython scoping and defer dynamic names and annotations to runtime."""
    assert validate_script_check_source(source.encode())[0] == source


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    [
        ("def check(): return [jsno.dumps(x) for x in range(3)]", "Line 1:.*jsno.*Did you mean 'json'"),
        ("class C:\n    value = 1\n    def get(self): return value\ndef check(): pass", "Line 3:.*value"),
    ],
)
def test_validate_defined_names_reports_undefined_globals_in_nested_scopes(source: str, diagnostic: str) -> None:
    """A local or class binding does not hide a genuinely missing global."""
    with pytest.raises(ValueError, match=diagnostic):
        validate_script_check_source(source.encode())


@pytest.mark.parametrize(
    ("code", "message", "expected"),
    [
        ("script_error", "NameError: missing", True),
        ("script_error", f"RuntimeError: {SCRIPT_CHECK_AGENT_ERROR}", True),
        ("script_error", f"RuntimeError: {SCRIPT_CHECK_AGENT_ERROR} extra", False),
        ("script_error", "MindRoomToolCallError: bad response (TypeError: bad input)", False),
        ("script_error", "HTTPError: temporarily unavailable", False),
        ("script_error", "NameErrorSomething: unexpected", False),
        ("script_error", None, False),
        ("tool_call_invalid", None, True),
        ("tool_denied", None, True),
        ("approval_required", None, True),
        ("invalid_state", None, True),
        ("invalid_result", None, True),
        ("timeout", "TypeError: invalid", False),
        ("runtime_unavailable", None, False),
        ("github_pr_error", "TypeError: invalid", False),
    ],
)
def test_script_check_failure_classifier_is_allowlisted(code: str, message: str | None, expected: bool) -> None:
    """Do not wake on errors that merely contain deterministic exception names."""
    assert is_deterministic_script_check_failure(code, message) is expected


@pytest.mark.parametrize(
    ("source", "error_type"),
    [("def check(:\n    pass", SyntaxError), ("def check():\npass", IndentationError)],
)
def test_multiline_syntax_diagnostics_are_deterministic(source: str, error_type: type[SyntaxError]) -> None:
    """Recognize CPython's exception-only layout, not an exception name in a user message."""
    with pytest.raises(error_type) as raised:
        compile(source, "<script_check>", "exec")
    diagnostic = "".join(traceback.format_exception_only(raised.value))
    assert script_check_exception_type(diagnostic) == error_type.__name__
    assert script_check_exception_type("RuntimeError: upstream failed\nTypeError: fake") is None


def test_validate_source_with_deep_expression() -> None:
    """A valid, deeply nested expression does not exhaust the validator's call stack."""
    expression = " + ".join(["1"] * 1500)
    source = f"def check():\n    return {expression}\n"
    assert validate_script_check_source(source.encode())[0] == source


@pytest.mark.parametrize("legacy_version", [1, 2, 3, 4, 5])
def test_sqlite_migration_to_v6_preserves_existing_data(tmp_path: Path, legacy_version: int) -> None:
    """Auto-migration adds health tracking without rewriting existing checkpoint data."""
    paths = _paths(tmp_path)
    store = ReactiveTriggerStore(paths)
    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="legacy_room",
            owner_user_id=_OWNER,
            source=RoomMessageSourceSpec(room_id=_ROOM),
            target=TriggerTargetSpec(agent="watcher", room_id=_ROOM, prompt="Ping"),
            created_at=1000.0,
            updated_at=1000.0,
        ),
    )
    if legacy_version >= 2:
        store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id="legacy_pr",
                owner_user_id=_OWNER,
                source=GitHubPRSourceSpec(repo="org/repo", number=7),
                target=TriggerTargetSpec(agent="watcher", room_id=_ROOM, prompt="PR"),
                created_at=1000.0,
                updated_at=1000.0,
            ),
            initial_github_pr_checkpoint=GitHubPRCheckpoint(seeded=True, updated_at=1000.0),
        )
    if legacy_version >= 3:
        store.import_triggers_once("slack_watches_v1", [], now=1000.0)
    checkpoint = _sc_cp(state={"cursor": 3}, errors=2, code="timeout")
    checkpoint.last_error_message = "Time limit exceeded." if legacy_version == 5 else None
    if legacy_version >= 4:
        store.create_trigger(_sc_rule(), initial_script_check_checkpoint=checkpoint)

    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("DROP TABLE trigger_health_notices")
        conn.execute(
            "UPDATE github_pr_checkpoints SET checkpoint_json=json_remove(checkpoint_json, '$.active_error_streak_id')",
        )
        if legacy_version >= 4:
            conn.execute("ALTER TABLE script_check_checkpoints DROP COLUMN active_error_streak_id")
            if legacy_version == 4:
                conn.execute("ALTER TABLE script_check_checkpoints DROP COLUMN last_error_message")
        else:
            conn.execute("DROP TABLE script_check_checkpoints")
        if legacy_version < 3:
            conn.execute("DROP TABLE applied_migrations")
        if legacy_version < 2:
            conn.execute("DROP TABLE github_pr_checkpoints")
        conn.execute("UPDATE schema_version SET version = ?", (legacy_version,))
        conn.commit()

    upgraded = ReactiveTriggerStore(paths)
    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 9
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {
            "github_pr_checkpoints",
            "applied_migrations",
            "script_check_checkpoints",
            "trigger_health_notices",
        } <= tables
    assert upgraded.get_trigger("legacy_room") is not None
    if legacy_version >= 2:
        assert upgraded._get_github_pr_checkpoint("legacy_pr") is not None
    assert upgraded.has_migration("slack_watches_v1") == (legacy_version >= 3)
    if legacy_version >= 4:
        _assert_legacy_script_health(upgraded, checkpoint)

    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        conn.execute("UPDATE schema_version SET version = 99")
        conn.commit()
    with pytest.raises(ReactiveTriggerStoreError, match="Unsupported reactive triggers schema version: 99"):
        ReactiveTriggerStore(paths)


def test_schema_v7_migration_creates_notice_ledger_without_rewriting_checkpoints(tmp_path: Path) -> None:
    """A v7 primary database only needs additive DDL to support notices."""
    paths = _paths(tmp_path)
    store = ReactiveTriggerStore(paths)
    checkpoint = _sc_cp(state={"cursor": 3}, errors=2, code="timeout")
    rule = store.create_trigger(_sc_rule(), initial_script_check_checkpoint=checkpoint)
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("DROP TABLE event_source_notices")
        conn.execute("UPDATE schema_version SET version = 7")
        old_checkpoint = conn.execute("SELECT * FROM script_check_checkpoints").fetchall()
    upgraded = ReactiveTriggerStore(paths)
    assert upgraded.get_trigger(rule.trigger_id) == rule
    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (9,)
        assert conn.execute("SELECT * FROM script_check_checkpoints").fetchall() == old_checkpoint
        assert conn.execute("SELECT * FROM event_source_notices").fetchall() == []
        assert "idx_event_source_notices_prune" in {
            row[1] for row in conn.execute("PRAGMA index_list(event_source_notices)")
        }


def test_schema_v8_migration_preserves_passive_notices(tmp_path: Path) -> None:
    """Existing streaks and checkpoint data survive migration without gaining a wake reservation."""
    paths = _paths(tmp_path)
    store = ReactiveTriggerStore(paths)
    checkpoint = _sc_cp(state={"cursor": 3}, errors=2, code="timeout")
    rule = store.create_trigger(_sc_rule(), initial_script_check_checkpoint=checkpoint)
    assert store.record_script_check_error(
        rule.trigger_id,
        checkpoint,
        error_code="timeout",
        error_message="Timed out",
        expected_rule_uid=rule.rule_uid,
        expected_revision=checkpoint.revision,
    )
    old = _req_cp(store, rule.trigger_id)
    (notice,) = store.list_due_health_notices()
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("ALTER TABLE script_check_checkpoints DROP COLUMN auto_wake_count")
        conn.execute("ALTER TABLE trigger_health_notices DROP COLUMN delivery_mode")
        conn.execute("UPDATE schema_version SET version = 8")
    upgraded = ReactiveTriggerStore(paths)
    assert _req_cp(upgraded, rule.trigger_id) == old
    assert upgraded.list_due_health_notices() == [notice]
    assert notice.delivery_mode == "passive"
    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (9,)


def _assert_legacy_script_health(store: ReactiveTriggerStore, original: ScriptCheckCheckpoint) -> None:
    ((rule, migrated),) = store.list_due_script_check_triggers(now=1000.0)
    assert migrated == original
    store.update_script_check_checkpoint_and_enqueue(
        rule.trigger_id,
        migrated,
        expected_rule_uid=rule.rule_uid,
        expected_revision=migrated.revision,
    )
    assert store.list_due_health_notices() == []
    store.upsert_script_check_checkpoint(rule.trigger_id, migrated)  # Exercise a failed first post-upgrade tick too.
    assert store.record_script_check_error(
        rule.trigger_id,
        migrated,
        error_code="timeout",
        error_message=migrated.last_error_message,
        expected_rule_uid=rule.rule_uid,
        expected_revision=migrated.revision,
    )


def test_store_script_check_quotas_atomic_revision_and_interval_race(tmp_path: Path) -> None:
    """Store enforces quotas, atomic revision checks, and bumps checkpoint.revision on interval edits (Astra #6)."""
    store = ReactiveTriggerStore(_paths(tmp_path))
    r1 = store.create_trigger(
        _sc_rule("sc_1", poll_s=300),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0, last_run_at=1000.0, state={"cursor": 7}),
        max_script_check_per_owner=1,
    )
    with pytest.raises(ReactiveTriggerLimitError, match="script_check trigger limit"):
        store.create_trigger(_sc_rule("sc_2"), initial_script_check_checkpoint=_sc_cp(), max_script_check_per_owner=1)
    assert [r.trigger_id for r, _ in store.list_due_script_check_triggers(now=200.0)] == ["sc_1"]

    # Astra #6: editing poll_interval_seconds bumps checkpoint.revision atomically inside store.update_trigger
    edited = r1.model_copy(
        update={"source": r1.source.model_copy(update={"poll_interval_seconds": 60}), "updated_at": 1020.0},
    )
    updated = store.update_trigger(edited, expected_rule_uid=r1.rule_uid)
    assert updated is not None
    cp_edit = _req_cp(store, "sc_1")
    assert (cp_edit.revision, cp_edit.state, cp_edit.next_poll_at) == (2, {"cursor": 7}, 1060.0)

    # Stale in-flight tick (expected_revision=1) cannot overwrite next_poll_at with the old 300s interval
    stale_cp = cp_edit.model_copy(update={"revision": 1, "next_poll_at": 1320.0, "state": {"cursor": 9}})
    ev = TriggerEvent(
        source_type="script_check",
        source_id="sc_1",
        kind="script_check.match",
        event_id="sc:stale",
        timestamp=1025.0,
    )
    assert (
        store.update_script_check_checkpoint_and_enqueue(
            "sc_1",
            stale_cp,
            event=ev,
            expected_rule_uid=r1.rule_uid,
            expected_revision=1,
        )
        is False
    )
    assert (_req_cp(store, "sc_1").next_poll_at, store.list_firings(trigger_id="sc_1")) == (1060.0, [])

    # Fresh tick (expected_revision=2) commits state + firing atomically
    fresh_cp = cp_edit.model_copy(update={"last_run_at": 1060.0, "next_poll_at": 1120.0, "state": {"cursor": 10}})
    assert (
        store.update_script_check_checkpoint_and_enqueue(
            "sc_1",
            fresh_cp,
            event=ev,
            expected_rule_uid=r1.rule_uid,
            expected_revision=2,
        )
        is True
    )
    assert (_req_cp(store, "sc_1").state, len(store.list_firings(trigger_id="sc_1"))) == ({"cursor": 10}, 1)

    # Re-enable via update_trigger and set_enabled both bump revision and clear errors inside the write transaction
    store.set_enabled("sc_1", False)
    store.upsert_script_check_checkpoint(
        "sc_1",
        _req_cp(store, "sc_1").model_copy(
            update={
                "consecutive_errors": 4,
                "last_error_code": "timeout",
                "last_error_message": "Time limit exceeded.",
            },
        ),
    )
    reenabled = store.update_trigger(
        updated.model_copy(update={"enabled": True, "disabled_reason": None, "updated_at": 1200.0}),
        expected_rule_uid=r1.rule_uid,
        update_enabled=True,
    )
    assert reenabled is not None
    assert reenabled.enabled is True
    cp_re = _req_cp(store, "sc_1")
    assert (cp_re.revision, cp_re.consecutive_errors, cp_re.last_error_code, cp_re.next_poll_at) == (4, 0, None, 1200.0)
    assert cp_re.last_error_message is None

    store.set_enabled("sc_1", False)
    store.upsert_script_check_checkpoint(
        "sc_1",
        cp_re.model_copy(update={"consecutive_errors": 2, "last_error_code": "script_error", "next_poll_at": 9999.0}),
    )
    with pytest.raises(ReactiveTriggerLimitError):
        store.set_enabled("sc_1", True, max_script_check_per_owner=0)
    cp_rejected = _req_cp(store, "sc_1")
    assert (
        cp_rejected.revision,
        cp_rejected.consecutive_errors,
        cp_rejected.last_error_code,
        cp_rejected.next_poll_at,
    ) == (
        4,
        2,
        "script_error",
        9999.0,
    )
    reenabled_2 = store.set_enabled("sc_1", True, max_script_check_per_owner=5)
    assert reenabled_2 is not None
    cp_ref = _req_cp(store, "sc_1")
    assert (cp_ref.revision, cp_ref.consecutive_errors, cp_ref.last_error_code, cp_ref.next_poll_at) == (
        5,
        0,
        None,
        reenabled_2.updated_at,
    )
    assert (store.delete_trigger("sc_1"), store.get_script_check_checkpoint("sc_1")) == (True, None)


@pytest.mark.asyncio
async def test_script_check_poller_outcomes_and_health_streaks(tmp_path: Path) -> None:  # noqa: PLR0915
    """Deferrals and access denials don't change streaks; errors and healthy polls do."""
    paths = _paths(tmp_path, allow_local=True)
    store = ReactiveTriggerStore(paths)
    cfg = _cfg(paths, allow_local=True)
    enqueued_cb = MagicMock()

    store.create_trigger(_sc_rule("sc_ok", poll_s=120), initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0))
    outcomes = iter(
        [
            ScriptCheckTickOutcome(status="ok", run_id="r1", result=None, state={"seen": 1}),
            ScriptCheckTickOutcome(status="ok", run_id="r2", result={"hits": 2}, state={"seen": 2}),
            ScriptCheckTickOutcome(
                status="deferred",
                run_id="r3",
                error_code="runtime_unavailable",
                error_message="Worker unavailable.",
            ),
            ScriptCheckTickOutcome(status="unauthorized", error_code="owner_not_authorized"),
            ScriptCheckTickOutcome(
                status="error",
                run_id="r4",
                error_code="timeout",
                error_message="  Timed out: api_key=placeholder-secret " + "x" * 700,
            ),
            ScriptCheckTickOutcome(status="unauthorized", run_id="r5", error_code="owner_not_authorized"),
            ScriptCheckTickOutcome(status="deferred"),
            ScriptCheckTickOutcome(status="error", error_code="launch_timeout", error_message="Launch timed out."),
            ScriptCheckTickOutcome(
                status="unauthorized",
                error_code="owner_not_authorized",
                error_message="Access denied.",
            ),
            ScriptCheckTickOutcome(status="ok"),
            ScriptCheckTickOutcome(status="error", error_code="timeout"),
            ScriptCheckTickOutcome(status="error", error_code="timeout"),
        ],
    )

    async def runner(
        _rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        _now: float,
    ) -> ScriptCheckTickOutcome:
        return next(outcomes)

    poller = ScriptCheckPoller(
        store=store,
        config_provider=lambda: cfg,
        runtime_paths=paths,
        tick_runner=runner,
        on_enqueued=enqueued_cb,
    )
    poller_off = ScriptCheckPoller(
        store=store,
        config_provider=lambda: _cfg(paths, policy={"reactive_enabled": False}, allow_local=True),
        runtime_paths=paths,
        tick_runner=runner,
    )
    assert await poller_off.poll_due_once(now=200.0) == 0

    assert await poller.poll_due_once(now=1000.0) == 0
    cp1 = _req_cp(store, "sc_ok")
    assert cp1.state == {"seen": 1}
    assert cp1.next_poll_at is not None
    assert 1108.0 <= cp1.next_poll_at <= 1132.0

    assert await poller.poll_due_once(now=1200.0) == 1
    assert (enqueued_cb.call_count, _req_cp(store, "sc_ok").state) == (1, {"seen": 2})

    assert await poller.poll_due_once(now=1400.0) == 0
    cp_def = _req_cp(store, "sc_ok")
    assert (cp_def.consecutive_errors, cp_def.last_error_code, cp_def.next_poll_at) == (
        0,
        "runtime_unavailable",
        1430.0,
    )
    assert cp_def.last_error_message == "Worker unavailable."
    assert cp_def.active_error_streak_id is None
    assert await poller.poll_due_once(now=1450.0) == 0
    assert store.list_due_health_notices() == []

    with capture_logs() as logs:
        assert await poller.poll_due_once(now=1600.0) == 0
    cp_err = _req_cp(store, "sc_ok")
    assert (cp_err.consecutive_errors, cp_err.last_error_code) == (1, "timeout")
    assert cp_err.next_poll_at is not None
    assert cp_err.next_poll_at >= 1600.0 + 120.0 * 1.5
    message = cp_err.last_error_message
    assert message is not None
    assert message.startswith("Timed out: api_key=")
    assert "placeholder-secret" not in message
    assert len(message) <= _MAX_SCRIPT_CHECK_ERROR_MESSAGE_CHARS
    assert cp_err.active_error_streak_id is None
    assert store.list_due_health_notices() == []
    assert enqueued_cb.call_count == 1
    assert {
        "event": "script_check tick failed",
        "log_level": "warning",
        "trigger_id": "sc_ok",
        "run_id": "r4",
        "error_code": "timeout",
        "consecutive_errors": 1,
        "error_message": message,
    } in logs

    assert await poller.poll_due_once(now=5000.0) == 0
    cp_unauth = _req_cp(store, "sc_ok")
    assert (cp_unauth.consecutive_errors, cp_unauth.last_error_code) == (1, "owner_not_authorized")
    assert cp_unauth.last_error_message is None  # A new code must not inherit the previous message.
    assert await poller.poll_due_once(now=5300.0) == 0
    cp_def = _req_cp(store, "sc_ok")
    assert (cp_def.consecutive_errors, cp_def.active_error_streak_id) == (1, None)
    assert store.list_due_health_notices() == []

    assert await poller.poll_due_once(now=5400.0) == 0
    cp_err = _req_cp(store, "sc_ok")
    (failure,) = store.list_due_health_notices()
    assert (cp_err.consecutive_errors, cp_err.active_error_streak_id) == (2, failure.streak_id)
    assert enqueued_cb.call_count == 2
    assert (failure.error_code, failure.error_message) == ("launch_timeout", "Launch timed out.")

    assert await poller.poll_due_once(now=5900.0) == 0
    cp_unauth = _req_cp(store, "sc_ok")
    assert (cp_unauth.active_error_streak_id, cp_unauth.last_error_message) == (failure.streak_id, "Access denied.")
    assert store.list_due_health_notices() == [failure]
    assert await poller.poll_due_once(now=6100.0) == 0
    recovered = _req_cp(store, "sc_ok")
    assert recovered.consecutive_errors == 0
    assert recovered.last_error_code is recovered.last_error_message is recovered.active_error_streak_id is None
    (recovery,) = store.list_due_health_notices()
    assert (recovery.id, recovery.recovered_at, enqueued_cb.call_count) == (failure.id, 6100.0, 3)

    assert await poller.poll_due_once(now=6400.0) == 0
    assert enqueued_cb.call_count == 3
    assert await poller.poll_due_once(now=6700.0) == 0
    assert store.list_due_health_notices() == [recovery]
    assert store.delete_health_notice(recovery.id)
    (second,) = store.list_due_health_notices()
    assert second.streak_id != recovery.streak_id
    assert second.recovered_at is None
    assert enqueued_cb.call_count == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True], ids=["transient", "persistent"])
async def test_script_check_failure_notice_threshold_survives_restart(tmp_path: Path, *, persistent: bool) -> None:
    """An isolated failure is silent; the second failure opens a notice even after restart."""
    paths = _paths(tmp_path, allow_local=True)
    cfg = _cfg(paths, allow_local=True)
    store = ReactiveTriggerStore(paths)
    store.create_trigger(_sc_rule(), initial_script_check_checkpoint=_sc_cp())
    error = ScriptCheckTickOutcome(status="error", error_code="launch_timeout")
    outcomes = iter((error, error if persistent else ScriptCheckTickOutcome(status="ok")))

    async def runner(*_args: object) -> ScriptCheckTickOutcome:
        return next(outcomes)

    def new_poller(store: ReactiveTriggerStore) -> ScriptCheckPoller:
        return ScriptCheckPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, tick_runner=runner)

    assert await new_poller(store).poll_due_once(now=1000.0) == 0
    first = _req_cp(store, "sc_1")
    first_notices = store.list_due_health_notices()

    store = ReactiveTriggerStore(paths)
    assert await new_poller(store).poll_due_once(now=1600.0) == 0
    second = _req_cp(store, "sc_1")
    notices = store.list_due_health_notices()
    if persistent:
        (failure,) = notices
        assert (failure.created_at, failure.streak_id) == (1600.0, second.active_error_streak_id)
        assert failure.recovered_at is None
        assert second.consecutive_errors == 2
    else:
        assert notices == []
        assert (second.consecutive_errors, second.active_error_streak_id) == (0, None)
    assert (first.consecutive_errors, first.active_error_streak_id, first_notices) == (1, None, [])


@pytest.mark.parametrize("renew", [False, True], ids=["disable-and-reenable", "expiry-renewal"])
def test_script_health_streak_resets_when_a_watch_reactivates(tmp_path: Path, renew: bool) -> None:
    """Reactivation clears health state but preserves the check's private state."""
    store = ReactiveTriggerStore(_paths(tmp_path))
    rule = _sc_rule().model_copy(update={"expires_at": 1010.0 if renew else None})
    original = _sc_cp(state={"cursor": 5}, errors=1, code="timeout")
    tid = rule.trigger_id
    store.create_trigger(rule, initial_script_check_checkpoint=original)

    def record_error() -> bool:
        return store.record_script_check_error(
            tid,
            original,
            error_code="timeout",
            error_message=None,
            expected_rule_uid=rule.rule_uid,
            expected_revision=original.revision,
        )

    assert record_error()
    (notice,) = store.list_due_health_notices()
    failed = _req_cp(store, tid)
    assert not record_error()
    assert store.list_due_health_notices() == [notice]
    assert _req_cp(store, tid) == failed

    if renew:
        renewed = rule.model_copy(update={"updated_at": 1020.0, "expires_at": 2000.0})
        assert store.update_trigger(renewed) is not None
    else:
        assert store.set_enabled(tid, False) is not None
        assert store.list_due_health_notices() == []
        assert store.set_enabled(tid, True) is not None
    assert store.list_due_health_notices() == []
    reset = _req_cp(store, tid)
    assert reset.state == original.state
    assert reset.revision == original.revision + 1
    assert reset.consecutive_errors == 0
    assert reset.active_error_streak_id is reset.last_error_code is reset.last_error_message is None


@pytest.mark.parametrize("renew", [False, True], ids=["replace-active", "replace-and-reactivate"])
def test_replacing_script_code_only_clears_recovered_notices_on_reactivation(tmp_path: Path, renew: bool) -> None:
    """Replacing runnable code retires its current error, while reactivation also clears older notices."""
    store = ReactiveTriggerStore(_paths(tmp_path))
    rule = _sc_rule().model_copy(update={"expires_at": 1010.0 if renew else None})
    tid = rule.trigger_id
    cp = _sc_cp(errors=2, code="timeout", state={"cursor": 5})
    store.create_trigger(rule, initial_script_check_checkpoint=cp)

    def record_failure(checkpoint: ScriptCheckCheckpoint) -> None:
        assert store.record_script_check_error(
            tid,
            checkpoint,
            error_code="timeout",
            error_message=None,
            expected_rule_uid=rule.rule_uid,
            expected_revision=checkpoint.revision,
        )

    record_failure(cp)
    store.update_script_check_checkpoint_and_enqueue(
        tid,
        cp.model_copy(update={"consecutive_errors": 0, "last_error_code": None}),
        expected_rule_uid=rule.rule_uid,
        expected_revision=cp.revision,
    )
    record_failure(_req_cp(store, tid).model_copy(update={"consecutive_errors": 2, "updated_at": 1001.0}))
    (recovered,) = store.list_due_health_notices()
    assert recovered.recovered_at is not None

    replacement = "def check(): return None\n"
    updated_source = rule.source.model_copy(update={"source_digest": hashlib.sha256(replacement.encode()).hexdigest()})
    updated = rule.model_copy(update={"updated_at": 1020.0, "expires_at": 2000.0, "source": updated_source})
    assert store.update_trigger(updated, script_check_source_utf8=replacement) is not None
    assert store.list_due_health_notices() == ([] if renew else [recovered])
    reset = _req_cp(store, tid)
    assert (reset.source_utf8, reset.state, reset.consecutive_errors) == (replacement, cp.state, 0)


@pytest.mark.asyncio
async def test_auto_wake_cap_survives_restart_and_edits_until_success(tmp_path: Path) -> None:
    """Reserve one wake per streak, preserve the budget across resets, and replenish only on a healthy tick."""
    paths = _paths(tmp_path, allow_local=True)
    store = ReactiveTriggerStore(paths)
    rule = _sc_rule(poll_s=60)
    rule = rule.model_copy(update={"source": rule.source.model_copy(update={"runtime": "monty"})})
    tid = rule.trigger_id
    store.create_trigger(rule, initial_script_check_checkpoint=_sc_cp())
    error = ScriptCheckTickOutcome(status="error", error_code="script_error", error_message="NameError: missing")
    runner = AsyncMock(return_value=error)

    for mode, count in [("auto_wake", 1), ("auto_wake", 2), ("passive_capped", 2)]:
        store = ReactiveTriggerStore(paths)
        poller = ScriptCheckPoller(
            store=store,
            config_provider=lambda: _cfg(paths),
            runtime_paths=paths,
            tick_runner=runner,
        )
        for _ in range(3):
            assert await poller.poll_due_once(now=_req_cp(store, tid).next_poll_at) == 0
        (notice,) = store.list_due_health_notices()
        assert (notice.delivery_mode, _req_cp(store, tid).auto_wake_count) == (mode, count)
        if count == 1:
            assert store.update_trigger(rule.model_copy(update={"updated_at": 1000.0}), script_check_source_utf8=_SRC)
        elif mode == "auto_wake":
            assert store.set_enabled(tid, False)
            assert store.set_enabled(tid, True)
    runner.return_value = ScriptCheckTickOutcome(status="ok")
    assert await poller.poll_due_once(now=_req_cp(store, tid).next_poll_at) == 0
    assert _req_cp(store, tid).auto_wake_count == 0
    (recovered,) = store.list_due_health_notices()
    assert recovered.recovered_at is not None


@pytest.mark.asyncio
async def test_poller_error_backoff_cannot_shorten_long_poll_interval(tmp_path: Path) -> None:
    """A daily check is not retried earlier than its configured poll interval."""
    daily_paths = _paths(tmp_path, allow_local=True)
    daily_store = ReactiveTriggerStore(daily_paths)
    daily_cfg = _cfg(daily_paths, allow_local=True)
    daily_store.create_trigger(
        _sc_rule("sc_daily", poll_s=86400),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0),
    )

    async def daily_err_runner(
        _rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        _now: float,
    ) -> ScriptCheckTickOutcome:
        return ScriptCheckTickOutcome(status="error", run_id="r_daily", error_code="timeout")

    daily_poller = ScriptCheckPoller(
        store=daily_store,
        config_provider=lambda: daily_cfg,
        runtime_paths=daily_paths,
        tick_runner=daily_err_runner,
    )
    assert await daily_poller.poll_due_once(now=2000.0) == 0
    cp_daily = _req_cp(daily_store, "sc_daily")
    assert (cp_daily.consecutive_errors, cp_daily.last_error_code, cp_daily.next_poll_at) == (
        1,
        "timeout",
        2000.0 + 86400.0,
    )


@pytest.mark.parametrize(
    ("outcome", "code", "message"),
    [
        (ValueError("Runner stopped."), "tick_runner_error", "Runner stopped."),
        (ScriptCheckTickOutcome(status="ok", state={"n": float("inf")}), "invalid_state", "strict finite JSON"),
        (ScriptCheckTickOutcome(status="ok", result=42), "invalid_result", "must be a dict"),
    ],
)
@pytest.mark.asyncio
async def test_poller_records_runner_and_validation_errors(
    tmp_path: Path,
    outcome: ScriptCheckTickOutcome | ValueError,
    code: str,
    message: str,
) -> None:
    """Raised exceptions and invalid payloads also leave actionable checkpoint diagnostics."""
    paths = _paths(tmp_path, allow_local=True)
    store = ReactiveTriggerStore(paths)
    store.create_trigger(_sc_rule(), initial_script_check_checkpoint=_sc_cp())

    async def runner(*_args: object) -> ScriptCheckTickOutcome:
        if isinstance(outcome, ValueError):
            raise outcome
        return outcome

    poller = ScriptCheckPoller(
        store=store,
        config_provider=lambda: _cfg(paths, allow_local=True),
        runtime_paths=paths,
        tick_runner=runner,
    )
    assert await poller.poll_due_once(now=100.0) == 0
    checkpoint = _req_cp(store, "sc_1")
    assert checkpoint.last_error_code == code
    assert message in (checkpoint.last_error_message or "")


@pytest.mark.asyncio
async def test_script_check_poller_owner_serialization_and_live_recheck(tmp_path: Path) -> None:
    """Different owners run concurrently while same-owner ticks serialize and recheck live rule after slot wait."""
    paths = _paths(tmp_path, allow_local=True)
    store = ReactiveTriggerStore(paths)
    cfg = _cfg(paths, allow_local=True)
    store.create_trigger(_sc_rule("a1", owner=_OWNER), initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0))
    r_a2 = store.create_trigger(
        _sc_rule("a2", owner=_OWNER),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=101.0),
    )
    store.create_trigger(
        _sc_rule("b1", owner="@bob:example.org"),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=102.0),
    )

    a1_started, b1_started, release_a1 = asyncio.Event(), asyncio.Event(), asyncio.Event()
    ran: list[str] = []

    async def serial_runner(
        rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        _now: float,
    ) -> ScriptCheckTickOutcome:
        ran.append(rule.trigger_id)
        if rule.trigger_id == "a1":
            a1_started.set()
            await release_a1.wait()
        elif rule.trigger_id == "b1":
            b1_started.set()
        return ScriptCheckTickOutcome(status="ok", run_id=f"run-{rule.trigger_id}")

    poller = ScriptCheckPoller(
        store=store,
        config_provider=lambda: cfg,
        runtime_paths=paths,
        tick_runner=serial_runner,
        max_concurrency=4,
    )
    poll_task = asyncio.create_task(poller.poll_due_once(now=200.0))
    await asyncio.wait_for(asyncio.gather(a1_started.wait(), b1_started.wait()), timeout=2.0)
    assert "a2" not in ran
    store.set_enabled(r_a2.trigger_id, False)
    release_a1.set()
    await poll_task
    assert set(ran) == {"a1", "b1"}


def test_script_runs_store_migrates_script_check_rule_uid(tmp_path: Path) -> None:
    """ScriptRunStore adds script_check_rule_uid to legacy DBs and enforces plain/workflow/script_check discriminators."""
    paths = _paths(tmp_path)
    store = ScriptRunStore(paths)
    _, tok_hash = mint_script_capability()
    base = {
        "agent_name": "coder",
        "owner_user_id": _OWNER,
        "room_id": _ROOM,
        "thread_root_event_id": None,
        "execution_identity": {"channel": "matrix", "agent_name": "coder", "requester_id": _OWNER, "room_id": _ROOM},
        "source_digest": _DIGEST,
        "grants": (),
        "token_hash": tok_hash,
        "local_unsafe": True,
    }
    plain = store.create_run(ScriptRunRecord(run_id=f"script-{'1' * 32}", **base))  # type: ignore[arg-type]
    assert plain.run_kind == "script"

    with closing(sqlite3.connect(store.database_path)) as conn:
        assert "script_check_rule_uid" in {row[1] for row in conn.execute("PRAGMA table_info(script_runs)").fetchall()}
        conn.execute("ALTER TABLE script_runs DROP COLUMN script_check_rule_uid")
        conn.commit()
    reopened = ScriptRunStore(paths)
    assert reopened.get_run(plain.run_id).run_kind == "script"

    sc = reopened.create_run(ScriptRunRecord(run_id=f"script-{'2' * 32}", script_check_rule_uid="uid-2", **base))  # type: ignore[arg-type]
    assert reopened.get_run(sc.run_id).run_kind == "script_check"
    wf = reopened.create_run(ScriptRunRecord(run_id=f"script-{'4' * 32}", workflow_run_id="wf-1", **base))  # type: ignore[arg-type]
    assert reopened.get_run(wf.run_id).run_kind == "workflow"
    with pytest.raises(ValueError, match="workflow_run_id and script_check_rule_uid"):
        ScriptRunRecord(run_id=f"script-{'3' * 32}", workflow_run_id="wf-1", script_check_rule_uid="uid-3", **base)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_script_check_poller_two_owners_non_blocking_admission(tmp_path: Path) -> None:
    """Astra fresh #2: Owner A's slow queued checks never block Owner B's check from running repeatedly."""
    paths = _paths(tmp_path / "poller", allow_local=True)
    store = ReactiveTriggerStore(paths)
    cfg = _cfg(paths, allow_local=True)
    store.create_trigger(_sc_rule("a1", owner=_OWNER), initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0))
    store.create_trigger(_sc_rule("a2", owner=_OWNER), initial_script_check_checkpoint=_sc_cp(next_poll_at=101.0))
    store.create_trigger(
        _sc_rule("b1", owner="@bob:example.org", poll_s=60),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=102.0),
    )

    a1_started, a2_started = asyncio.Event(), asyncio.Event()
    release_a1, release_a2 = asyncio.Event(), asyncio.Event()
    b_runs: list[float] = []
    freed_count = 0

    async def runner(
        rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        now: float,
    ) -> ScriptCheckTickOutcome:
        if rule.trigger_id == "a1":
            a1_started.set()
            await release_a1.wait()
        elif rule.trigger_id == "a2":
            a2_started.set()
            await release_a2.wait()
        elif rule.trigger_id == "b1":
            b_runs.append(now)
        return ScriptCheckTickOutcome(status="ok", run_id=f"run-{rule.trigger_id}-{len(b_runs)}")

    def on_slot_freed() -> None:
        nonlocal freed_count
        freed_count += 1

    poller = ScriptCheckPoller(
        store=store,
        config_provider=lambda: cfg,
        runtime_paths=paths,
        tick_runner=runner,
        on_slot_freed=on_slot_freed,
        max_concurrency=2,
    )
    tasks_1 = await poller.admit_due(now=200.0)
    assert len(tasks_1) == 2
    await asyncio.wait_for(a1_started.wait(), timeout=2.0)
    # Wait for b1's first run while a1 is still blocked and a2 is still queued.
    await asyncio.wait_for(tasks_1[1], timeout=2.0)
    assert len(b_runs) == 1
    assert not a2_started.is_set()
    assert await poller.admit_due(now=200.0) == []

    # Advance time so b1 is due again; Owner B runs a second time while Owner A's a1 is STILL running!
    tasks_2 = await poller.admit_due(now=400.0)
    assert len(tasks_2) == 1
    await asyncio.wait_for(tasks_2[0], timeout=2.0)
    assert len(b_runs) == 2
    assert not a2_started.is_set()

    # Releasing a1 frees Owner A's slot so a2 is admitted next.
    release_a1.set()
    await asyncio.wait_for(tasks_1[0], timeout=2.0)
    assert freed_count >= 3
    tasks_3 = await poller.admit_due(now=400.0)
    assert len(tasks_3) == 1
    await asyncio.wait_for(a2_started.wait(), timeout=2.0)
    release_a2.set()
    await asyncio.wait_for(tasks_3[0], timeout=2.0)


@pytest.mark.asyncio
async def test_script_check_shutdown_fences_pending_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A due-rule scan that finishes during shutdown cannot admit another task."""
    paths = _paths(tmp_path, allow_local=True)
    store = ReactiveTriggerStore(paths)
    store.create_trigger(_sc_rule("pending"), initial_script_check_checkpoint=_sc_cp(next_poll_at=0.0))
    config = _cfg(paths, allow_local=True)
    runner = AsyncMock(return_value=ScriptCheckTickOutcome(status="ok"))
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=store,
        script_check_runner=runner,
    )
    scan_started, parked = asyncio.Event(), asyncio.Event()
    release_scan = Event()
    loop = asyncio.get_running_loop()
    scan = store.list_due_script_check_triggers
    wait_for_wake = service._script_check_wake_event.wait
    poller = service._script_check_poller
    assert poller is not None
    admit_due = poller.admit_due
    admissions: list[asyncio.Task[bool]] = []

    def paused_scan(**kwargs: Any) -> list[tuple[ReactiveTriggerRecord, ScriptCheckCheckpoint]]:  # noqa: ANN401
        due = scan(**kwargs)
        loop.call_soon_threadsafe(scan_started.set)
        assert release_scan.wait(timeout=5.0)
        return due

    async def watch_for_park() -> bool:
        if not service._script_check_wake_event.is_set():
            parked.set()
        return await wait_for_wake()

    async def record_admissions() -> list[asyncio.Task[bool]]:
        admitted = await admit_due()
        admissions.extend(admitted)
        return admitted

    monkeypatch.setattr(store, "list_due_script_check_triggers", paused_scan)
    monkeypatch.setattr(service._script_check_wake_event, "wait", watch_for_park)
    monkeypatch.setattr(poller, "admit_due", record_admissions)
    try:
        service.start_script_checks()
        await asyncio.wait_for(scan_started.wait(), timeout=3.0)
        service.begin_shutdown()
        release_scan.set()
        await asyncio.wait_for(parked.wait(), timeout=3.0)
        assert service._script_check_loop.running
        assert not admissions
        await service.stop_script_checks()
        assert not service._script_check_loop.running
        assert service._script_check_running_loop is None
    finally:
        release_scan.set()
        await service.stop()


@pytest.mark.asyncio
async def test_sync_disabling_script_checks_does_not_restart_delivery_during_shutdown(tmp_path: Path) -> None:
    """Shutdown can begin while the policy update is draining script-check cleanup."""
    paths = _paths(tmp_path, allow_local=True)
    config = _cfg(paths, allow_local=True, policy={"script_check_enabled": False})
    cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event()

    async def stop_runner(*, drain_cleanup: bool) -> None:
        assert drain_cleanup
        cleanup_started.set()
        await release_cleanup.wait()

    runner = AsyncMock(stop=stop_runner)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=ReactiveTriggerStore(paths),
        script_check_runner=runner,
    )

    async def begin_shutdown_during_cleanup() -> None:
        await cleanup_started.wait()
        service.begin_shutdown()
        release_cleanup.set()

    try:
        async with asyncio.timeout(3.0), asyncio.TaskGroup() as tasks:
            tasks.create_task(begin_shutdown_during_cleanup())
            await service.sync(config)
            assert service._reconcile_task is None
            assert not service._wake_event.is_set()
            assert not service._loop.running
    finally:
        release_cleanup.set()
        await service.stop()


@pytest.mark.asyncio
async def test_script_check_service_slot_freed_wakeup_and_stop_cancels_active_tasks(tmp_path: Path) -> None:
    """A freed slot wakes polling without delivery, and a config revocation cancels the next tick."""
    svc_paths = _paths(tmp_path / "svc", allow_local=True)
    svc_store = ReactiveTriggerStore(svc_paths)
    svc_cfg = _cfg(svc_paths, allow_local=True)
    svc_store.create_trigger(_sc_rule("sa1", owner=_OWNER), initial_script_check_checkpoint=_sc_cp(next_poll_at=0.0))
    svc_store.create_trigger(_sc_rule("sa2", owner=_OWNER), initial_script_check_checkpoint=_sc_cp(next_poll_at=0.0))
    sa1_started, sa2_started, sa2_cancelled, release_sa1 = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def svc_runner(
        rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        _now: float,
    ) -> ScriptCheckTickOutcome:
        if rule.trigger_id == "sa1":
            sa1_started.set()
            await release_sa1.wait()
            return ScriptCheckTickOutcome(status="ok", run_id="r-sa1")
        sa2_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            sa2_cancelled.set()
            raise
        return ScriptCheckTickOutcome(status="ok", run_id="r-sa2")

    service = ReactiveTriggerService(
        runtime_paths=svc_paths,
        config_provider=lambda: svc_cfg,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=svc_store,
        script_check_runner=svc_runner,
    )
    await service.sync_script_checks(svc_cfg)
    try:
        await asyncio.wait_for(sa1_started.wait(), timeout=2.0)
        assert not sa2_started.is_set()
        release_sa1.set()
        await asyncio.wait_for(sa2_started.wait(), timeout=2.0)
        assert not service._loop.running
        svc_cfg = _cfg(svc_paths, allow_local=True, policy={"script_check_enabled": False})
        await service.sync(svc_cfg)
        assert sa2_cancelled.is_set()
        assert service._loop.running
        assert not service._script_check_loop.running
        assert await service._poll_script_checks_once() == 0
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_script_check_sql_per_owner_selection_with_30_earlier_owner_a_checks(tmp_path: Path) -> None:
    """Astra follow-up #2: Owner B is returned and admitted immediately even behind 30 earlier due checks for Owner A."""
    paths = _paths(tmp_path / "fair30", allow_local=True)
    store = ReactiveTriggerStore(paths)
    cfg = _cfg(paths, allow_local=True)
    for idx in range(30):
        store.create_trigger(
            _sc_rule(f"a_{idx:02d}", owner=_OWNER),
            initial_script_check_checkpoint=_sc_cp(next_poll_at=10.0 + idx),
        )
    store.create_trigger(
        _sc_rule("b_00", owner="@bob:example.org", poll_s=60),
        initial_script_check_checkpoint=_sc_cp(next_poll_at=100.0),
    )

    due_all = store.list_due_script_check_triggers(now=200.0, limit=20)
    assert [rule.trigger_id for rule, _ in due_all] == ["a_00", "b_00"]
    due_excl = store.list_due_script_check_triggers(now=200.0, limit=20, exclude_owners={_OWNER})
    assert [rule.trigger_id for rule, _ in due_excl] == ["b_00"]

    a_started, release_a = asyncio.Event(), asyncio.Event()
    b_runs: list[float] = []

    async def runner(
        rule: ReactiveTriggerRecord,
        _cp: ScriptCheckCheckpoint,
        _cfg: Config,
        now: float,
    ) -> ScriptCheckTickOutcome:
        if rule.trigger_id == "a_00":
            a_started.set()
            await release_a.wait()
        elif rule.trigger_id == "b_00":
            b_runs.append(now)
        return ScriptCheckTickOutcome(status="ok", run_id=f"run-{rule.trigger_id}-{len(b_runs)}")

    poller = ScriptCheckPoller(
        store=store,
        config_provider=lambda: cfg,
        runtime_paths=paths,
        tick_runner=runner,
        max_concurrency=2,
    )
    tasks_1 = await poller.admit_due(now=200.0)
    assert len(tasks_1) == 2
    await asyncio.wait_for(a_started.wait(), timeout=2.0)
    await asyncio.wait_for(tasks_1[1], timeout=2.0)
    assert len(b_runs) == 1

    # While Owner A still occupies slot 1 (with 29 earlier due checks pending), Owner B is admitted again immediately.
    tasks_2 = await poller.admit_due(now=400.0)
    assert len(tasks_2) == 1
    await asyncio.wait_for(tasks_2[0], timeout=2.0)
    assert len(b_runs) == 2

    release_a.set()
    await asyncio.wait_for(tasks_1[0], timeout=2.0)
