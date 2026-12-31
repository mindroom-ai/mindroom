"""Tests for the EventSource emitter seam and Task 1 reactive trigger extensions."""

from __future__ import annotations

import asyncio
import functools
import json
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.requests import Request

from mindroom import integrations, plugin_http
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.api.config_lifecycle import ApiSnapshot, ApiState
from mindroom.api.plugin_routes import mount_plugin_routes
from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.triggers import (
    Ed25519EventSourceConfig,
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
    TriggersConfig,
)
from mindroom.constants import (
    EXACT_MENTIONS_KEY,
    HOOK_MESSAGE_RECEIVED_DEPTH_KEY,
    HOOK_SOURCE_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    ROUTER_AGENT_NAME,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
)
from mindroom.custom_tools.triggers import _READ_ALLOWED_PARAMS, _WRITE_ALLOWED_PARAMS, TriggersTools
from mindroom.dispatch_source import REACTIVE_TRIGGER_SOURCE_KIND, hook_source_from_content
from mindroom.integrations import _SLACK_INTEGRATION
from mindroom.matrix import client_delivery
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.provenance import stamped
from mindroom.matrix.room_reconciliation import RoomStateSnapshot
from mindroom.matrix.state import MatrixState
from mindroom.message_target import MessageTarget
from mindroom.oauth.providers import OAuthConnectionRequired
from mindroom.plugin_http import event_source_delivery_receipts
from mindroom.plugin_lifecycle import PluginLifecycle, PluginLifespans
from mindroom.reactive_triggers import store as store_mod
from mindroom.reactive_triggers.dispatch import (
    DispatchResult,
    _build_dispatch_content,
    check_reactive_source_access,
    dispatch_reactive_trigger,
)
from mindroom.reactive_triggers.event_sources import (
    EventSource,
    EventSourceAccessDenial,
    EventSourceContext,
    EventSourceDeliveryReceipt,
    EventSourceDeliveryReceipts,
    EventSourceDescriptor,
    EventSourceEmitter,
    EventSourceInactiveError,
    EventSourceNoticeError,
    EventSourceNoticeReceipt,
    EventSourceReceiptReadError,
    EventSourceRegistry,
    ValidatedSubscription,
)
from mindroom.reactive_triggers.external_sources import check_external_event_source_access, fan_out_external_event
from mindroom.reactive_triggers.matching import EVENT_SOURCE_NOTICE_KEY, matches_external_event
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    FiringRecord,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriageSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.notices import EventSourceNoticeLock
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import FIRING_RETENTION_SECONDS, ReactiveTriggerStore
from mindroom.reactive_triggers.triage import TriageOutcome
from mindroom.response_admission import ResponseAdmissionGate, admitted_response_decision
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.plugins import PLUGIN_NAME_SCOPE_KEY, PluginInactiveError
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
    github_allowed_repos_digest,
    turn_restrictions_from_trusted_content,
)
from tests.access_schema_support import joined_member_state_response
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.event_source_fakes import FakeEventSource, room_active_members
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.delivery import legacy_default_store_client
from tests.support.plugins import _TEST_PROBE_PREFIX, publish_test_plugins

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_OWNER = "@alice:localhost"
_OWNER_ALIAS = "@bridge_alice:localhost"
_OTHER = "@bob:localhost"
_ADMIN = "@admin:localhost"
_ROOM_B = "!roomB:localhost"
_PRIVATE_ROOM = "!priv:localhost"
_SHARED_ROOM = "!shared:localhost"
_ADMIN_ROOM = "!admin:example.org"
_SAMPLE_PUBLIC_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


def _make_config(
    tmp_path: Path,
    *,
    reactive_enabled: bool = True,
    aliases: dict[str, list[str]] | None = None,
    event_sources: dict[str, Any] | None = None,
) -> tuple[Config, RuntimePaths]:
    config = bind_runtime_paths(
        Config(
            agents={"research": AgentConfig(display_name="Research", access={"users": [_OWNER, _OTHER]})},
            models={
                "default": ModelConfig(provider="openai", id="gpt-test"),
                "cheap": ModelConfig(provider="openai", id="gpt-mini"),
            },
            authorization=AuthorizationConfig(aliases=aliases or {}),
            triggers=TriggersConfig(
                enabled=True,
                reactive_enabled=reactive_enabled,
                event_sources=event_sources or {},
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    return config, runtime_paths_for(config)


def _make_rule(
    *,
    trigger_id: str = "ev_rule",
    owner_user_id: str = _OWNER,
    source_id: str = "acme_builds",
    kind: str = "build.failed",
    match: dict[str, str | bool | int | list[str]] | None = None,
    binding: dict[str, str | bool | int] | None = None,
    source_origin: Literal["yaml", "registered"] = "registered",
    target: TriggerTargetSpec | None = None,
    triage: TriageSpec | None = None,
    enabled: bool = True,
    expires_at: float | None = None,
) -> ReactiveTriggerRecord:
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        owner_user_id=owner_user_id,
        source=ExternalEventSourceSpec(
            source_id=source_id,
            kind=kind,
            match=match or {},
            binding=binding or {},
            source_origin=source_origin,
        ),
        triage=triage,
        target=target
        or TriggerTargetSpec(
            agent="research",
            room_id=_ROOM_B,
            new_thread=True,
            thread_key_from_event=True,
            prompt="Handle event.",
        ),
        enabled=enabled,
        expires_at=expires_at,
        created_at=1000.0,
        updated_at=1000.0,
    )


def _ext_event(
    source_id: str,
    event_id: str,
    *,
    kind: str = "message",
    timestamp: float = 1000.0,
    **kwargs: Any,  # noqa: ANN401
) -> TriggerEvent:
    return TriggerEvent(
        source_type="external_event",
        source_id=source_id,
        kind=kind,
        event_id=event_id,
        timestamp=timestamp,
        **kwargs,
    )


def _bot(
    *,
    latest_thread_event_id: str | None = "$latest",
    joined_rooms: Collection[str] = (_ROOM_B,),
) -> SimpleNamespace:
    client = AsyncMock()
    client.rooms = {room_id: SimpleNamespace(room_id=room_id) for room_id in joined_rooms}
    client.room_get_state_event.side_effect = functools.partial(joined_member_state_response, joined_users=(_OWNER,))
    return SimpleNamespace(
        running=True,
        client=client,
        conversation_reader=SimpleNamespace(latest_thread_event_id=AsyncMock(return_value=latest_thread_event_id)),
    )


def _room_state(room_id: str, *members: str) -> RoomStateSnapshot:
    return RoomStateSnapshot(
        room_id=room_id,
        events={("m.room.member", member): {"membership": "join"} for member in members},
        creators=frozenset(),
    )


def _make_firing(rule: ReactiveTriggerRecord, event: TriggerEvent, *, firing_id: int = 1) -> FiringRecord:
    return FiringRecord(
        id=firing_id,
        trigger_id=rule.trigger_id,
        rule_uid=rule.rule_uid,
        dedupe_key=event.event_id,
        status="claimed",
        event=event,
        triage_reason=None,
        matrix_event_id=None,
        attempt_count=0,
        next_retry_at=None,
        error_message=None,
        created_at=1000.0,
        updated_at=1000.0,
    )


def _assert_redacted(row: dict[str, Any], *forbidden: str) -> None:
    assert row["event"] is None
    assert row["triage_reason"] is None
    assert {"dedupe_key", "error_message"}.isdisjoint(row)
    if forbidden:
        serialized = json.dumps(row)
        for secret in forbidden:
            assert secret not in serialized


class _SimpleSource(EventSource):
    source_id = "acme_builds"
    description = "Acme CI build notifications"
    allowed_kinds = ("build.failed", "build.passed")


def test_external_event_models_and_list_matching() -> None:
    """ExternalEventSourceSpec.match/binding, TriggerTargetSpec.thread_key_from_event, and list matching work strictly."""
    spec = ExternalEventSourceSpec(
        source_id="slack",
        kind="message",
        match={"channel_id": [" C1 ", "C2"], "nested.env": ["prod", "staging"], "retry": 1, "urgent": True},
        binding={"team_id": "T1", "slack_user_id": "U1", "verified": True, "version": 2},
        source_origin="registered",
    )
    with pytest.raises(ValidationError, match="binding is only allowed"):
        ExternalEventSourceSpec(source_id="slack", kind="message", binding={"team_id": "T1"})
    assert spec.match["channel_id"] == ["C1", "C2"]
    assert ExternalEventSourceSpec.model_validate_json(spec.model_dump_json()) == spec

    for bad_match in ({"c": []}, {"c": ["  "]}, {"c": ["C1", ""]}, {"c": [1]}):
        with pytest.raises(ValidationError):
            ExternalEventSourceSpec(source_id="slack", kind="message", match=bad_match)  # type: ignore[arg-type]

    assert TriggerTargetSpec(
        agent="research",
        room_id=_ROOM_B,
        new_thread=True,
        thread_key_from_event=True,
        prompt="go",
    ).thread_key_from_event
    with pytest.raises(ValidationError, match="thread_key_from_event requires new_thread=True"):
        TriggerTargetSpec(agent="research", room_id=_ROOM_B, new_thread=False, thread_key_from_event=True, prompt="go")
    for extra in ({"thread_key": "static"}, {"thread_id": "$t1"}):
        with pytest.raises(ValidationError, match="mutually exclusive"):
            TriggerTargetSpec(
                agent="research",
                room_id=_ROOM_B,
                new_thread=True,
                thread_key_from_event=True,
                prompt="go",
                **extra,  # type: ignore[arg-type]
            )

    ev = _ext_event(
        "slack",
        "e1",
        thread_key="C1:1700.1",
        data={"channel_id": "C2", "nested": {"env": "prod"}, "retry": 1, "urgent": True},
    )
    assert ev.thread_key == "C1:1700.1"
    assert _ext_event("slack", "e2", timestamp=1.0, thread_key="   ").thread_key is None

    assert matches_external_event(spec, ev) is True
    assert matches_external_event(spec, ev.model_copy(update={"data": {**ev.data, "channel_id": "C3"}})) is False
    for bad_match, candidate in (
        ({"retry": ["1"]}, ev),
        ({"urgent": ["True"]}, ev),
        ({"channel_id": ["C2"]}, ev.model_copy(update={"data": {"channel_id": ["C2"]}})),
        ({"retry": True}, ev),
    ):
        assert (
            matches_external_event(
                ExternalEventSourceSpec(source_id="slack", kind="message", match=bad_match),
                candidate,
            )
            is False
        )


@pytest.mark.asyncio
async def test_event_source_base_defaults(tmp_path: Path) -> None:
    """Default EventSource methods work cleanly for simple connectors and preserve existing_binding."""
    config, runtime_paths = _make_config(tmp_path)
    ctx = EventSourceContext(owner_user_id=_OWNER, config=config, runtime_paths=runtime_paths)
    src = _SimpleSource()

    assert await src.describe_for_user(ctx) == EventSourceDescriptor(
        source_id="acme_builds",
        description="Acme CI build notifications",
        allowed_kinds=("build.failed", "build.passed"),
    )
    assert await src.validate_subscription(
        ctx,
        kind=" build.failed ",
        match={"repo": ["a/b"]},
        existing_binding={"w": "1"},
    ) == ValidatedSubscription(kind="build.failed", match={"repo": ["a/b"]}, binding={"w": "1"})
    for bad_kind in ("unknown.kind", "   "):
        with pytest.raises(ValueError, match="Event kind"):
            await src.validate_subscription(ctx, kind=bad_kind, match={})

    rule = _make_rule(source_id="acme_builds", kind="build.failed", match={"repo": "a/b"})
    ev = _ext_event("acme_builds", "e1", kind="build.failed", data={"repo": "a/b"})
    assert src.matches_rule(rule, ev) is True
    assert await src.check_delivery_access(ctx, rule=rule, event=ev) is None
    assert await src.check_history_access(ctx, rule=rule, event=ev) is True


def test_event_source_registry_validation_and_collisions(tmp_path: Path) -> None:
    """Registry enforces source_id regex, plugin namespacing, YAML/built-in/cross-plugin collisions, and ownership."""
    config, _ = _make_config(
        tmp_path,
        event_sources={
            "github": GitHubEventSourceConfig(
                kind="github",
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/repo"],
                subscribers=[_OWNER],
            ),
        },
    )
    registry = EventSourceRegistry(config_provider=lambda: config, emit_handler=AsyncMock(return_value=0))

    for bad_id in ("", "bad.id", "bad id", "a" * 65, "ok\n"):
        with pytest.raises(ValueError, match="source_id"):
            registry.register(FakeEventSource(bad_id))
    for bad_plugin_id in ("other", "acmefoo", "my_acme"):
        with pytest.raises(ValueError, match="Plugin 'acme'"):
            registry.register(FakeEventSource(bad_plugin_id), owner_plugin="acme")

    e_exact = registry.register(FakeEventSource("acme"), owner_plugin="acme")
    e_under = registry.register(FakeEventSource("acme_builds"), owner_plugin="acme")
    e_dash = registry.register(FakeEventSource("acme-alerts"), owner_plugin="acme")
    assert [s.source_id for s in registry.all()] == ["acme", "acme-alerts", "acme_builds"]
    assert registry.get("acme_builds") is not None

    with pytest.raises(ValueError, match="YAML"):
        registry.register(FakeEventSource("github"))
    with pytest.raises(ValueError, match="YAML"):
        registry.register(FakeEventSource("github"), owner_plugin="github")
    with pytest.raises(ValueError, match="built-in"):
        registry.register(FakeEventSource("slack"), owner_plugin="slack")

    builtin_slack = registry.register(FakeEventSource("slack"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeEventSource("slack"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeEventSource("acme_builds"), owner_plugin="acme_builds")

    assert registry.emitter_for_plugin("acme", "acme") is e_exact
    assert registry.emitter_for_plugin("acme", "acme_builds") is e_under
    assert registry.emitter_for_plugin("acme", "acme-alerts") is e_dash
    assert registry.emitter_for_plugin("other", "acme_builds") is None
    assert registry.emitter_for_plugin("slack", "slack") is None
    assert registry.unregister("slack", "wrong-token") is False
    assert registry.unregister("slack", builtin_slack.token) is True


@pytest.mark.asyncio
async def test_event_source_registry_reload_token_fencing(tmp_path: Path) -> None:
    """Review Focus #1: hot-reload replaces token atomically; old teardown is a no-op and old emitter fails closed."""
    config, _ = _make_config(tmp_path)
    emitted: list[tuple[str, TriggerEvent]] = []

    async def _handler(
        source_id: str,
        event: TriggerEvent,
        *,
        owner_user_ids: Collection[str] | None = None,
        audience: object = None,
        dedupe_key: str | None = None,
    ) -> int:
        del owner_user_ids, audience, dedupe_key
        emitted.append((source_id, event))
        return 1

    registry = EventSourceRegistry(config_provider=lambda: config, emit_handler=_handler)
    old_emitter = registry.register(FakeEventSource("acme_builds"), owner_plugin="acme")
    new_source = FakeEventSource("acme_builds")
    new_emitter = registry.register(new_source, owner_plugin="acme")

    assert isinstance(old_emitter, EventSourceEmitter)
    assert new_emitter.token != old_emitter.token
    with pytest.raises(EventSourceReceiptReadError, match="handler"):
        await new_emitter.delivery_receipts(owner_user_id=_OWNER, event_id="ev")

    # Old lifespan teardown must NOT remove replacement; old emitter fails closed.
    assert registry.unregister("acme_builds", old_emitter.token) is False
    assert registry.get("acme_builds") is new_source
    with pytest.raises(EventSourceInactiveError):
        await old_emitter.emit(kind="message", event_id="stale-1")
    assert emitted == []

    with pytest.raises(ValueError, match="non-empty"):
        await new_emitter.emit(kind=" ", event_id="e1")
    assert await new_emitter.emit(kind="message", event_id="fresh-1", text="hi", thread_key="T:1", data={"k": "v"}) == 1
    assert (emitted[0][0], emitted[0][1].source_type, emitted[0][1].source_id, emitted[0][1].thread_key) == (
        "acme_builds",
        "external_event",
        "acme_builds",
        "T:1",
    )

    assert registry.unregister("acme_builds", new_emitter.token) is True
    assert registry.get("acme_builds") is None
    with pytest.raises(EventSourceInactiveError):
        await new_emitter.emit(kind="message", event_id="after-stop")


@pytest.mark.asyncio
async def test_delivery_receipts_fence_before_and_after_read(tmp_path: Path) -> None:
    """A replacement during an in-flight lookup fences the old emitter's result."""
    config, _ = _make_config(tmp_path)
    source = _SimpleSource()

    async def replace_during_read(*_args: object, **_kwargs: object) -> EventSourceDeliveryReceipts:
        registry.register(_SimpleSource(), owner_plugin="acme")
        return EventSourceDeliveryReceipts(
            source_id=source.source_id,
            outcome="unknown",
            receipts=(),
            retention_seconds=FIRING_RETENTION_SECONDS,
        )

    read = AsyncMock(side_effect=replace_during_read)
    registry = EventSourceRegistry(lambda: config, AsyncMock(), receipt_handler=read)
    stale = registry.register(source, owner_plugin="acme")
    for _ in range(2):
        with pytest.raises(EventSourceInactiveError):
            await stale.delivery_receipts(owner_user_id=_OWNER, event_id="ev")
    read.assert_awaited_once()


def test_store_v3_migrations_import_once_and_bound_thread_keys(tmp_path: Path) -> None:
    """Schema v2->v3 auto-migrates, import_triggers_once is idempotent, and thread keys batch-query + prune."""
    _, runtime_paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(runtime_paths)
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 9
        conn.execute("DROP TABLE applied_migrations")
        conn.execute("UPDATE schema_version SET version = 2")
        conn.commit()

    upgraded = ReactiveTriggerStore(runtime_paths)
    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 9
        assert "applied_migrations" in {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

    preexisting = _make_rule(trigger_id="collide_rule", source_id="slack", kind="message")
    upgraded.create_trigger(preexisting)
    upgraded.save_thread_key_binding("collide_rule", "C1:1", "$original-root", now=1000.0)

    migrated_a = _make_rule(trigger_id="slack_watch_a", source_id="slack", kind="message", binding={"team_id": "T1"})
    migrated_b = _make_rule(trigger_id="slack_watch_b", source_id="slack", kind="mention")
    assert upgraded.has_migration("slack_watches_v1") is False
    with patch("mindroom.reactive_triggers.store.logger.warning") as mock_warn:
        imported = upgraded.import_triggers_once(
            "slack_watches_v1",
            [preexisting, migrated_a, migrated_b],
            thread_keys=[
                ("collide_rule", "C1:1", "$hijacked-root", 2000.0),
                ("slack_watch_a", "C1:1", "$root-a", 1000.0),
                ("slack_watch_b", "C1:1", "$root-b", 1200.0),
                ("orphan_rule", "C1:1", "$orphan-root", 1200.0),
            ],
            now=1500.0,
        )
    assert imported == 2
    mock_warn.assert_called_once()
    assert mock_warn.call_args.kwargs["skipped_trigger_ids"] == ["collide_rule"]
    assert upgraded.has_migration("slack_watches_v1") is True
    assert upgraded.has_migration("  slack_watches_v1  ") is True
    assert upgraded.get_thread_key_binding("collide_rule", "C1:1", now=1500.0) == "$original-root"
    loaded_a = upgraded.get_trigger("slack_watch_a")
    assert loaded_a is not None
    assert isinstance(loaded_a.source, ExternalEventSourceSpec)
    assert loaded_a.source.binding == {"team_id": "T1"}

    # Deleting an imported trigger and re-running import_triggers_once returns 0 and never resurrects it.
    assert upgraded.delete_trigger("slack_watch_b") is True
    assert upgraded.import_triggers_once("slack_watches_v1", [migrated_b], now=1600.0) == 0
    assert upgraded.get_trigger("slack_watch_b") is None
    assert upgraded.import_triggers_once("empty_migration", [], now=1600.0) == 0
    assert upgraded.has_migration("empty_migration") is True

    # Batch get_bound_thread_keys respects TTL boundary; prune_old_firings prunes expired thread keys.
    upgraded.save_thread_key_binding("slack_watch_a", "C1:2", "$root-a2", now=2000.0)
    assert upgraded.get_bound_thread_keys([], "C1:1", now=1500.0) == frozenset()
    assert upgraded.get_bound_thread_keys(
        ["collide_rule", "slack_watch_a"],
        "C1:1",
        ttl_seconds=600.0,
        now=1599.0,
    ) == frozenset({"collide_rule", "slack_watch_a"})
    assert (
        upgraded.get_bound_thread_keys(["collide_rule", "slack_watch_a"], "C1:1", ttl_seconds=600.0, now=1600.0)
        == frozenset()
    )

    ev = _ext_event("slack", "f1", timestamp=100.0)
    assert upgraded.enqueue_firing("slack_watch_a", "f1", ev) is True
    firing_id = upgraded.list_firings(trigger_id="slack_watch_a")[0].id
    assert upgraded.mark_skipped(firing_id, "old", now=100.0) is True
    assert upgraded.prune_old_firings(retention_seconds=500.0, thread_key_ttl_seconds=600.0, now=2200.0) == 1
    with closing(sqlite3.connect(upgraded.db_path)) as conn:
        keys = {
            (row[0], row[1])
            for row in conn.execute("SELECT trigger_id, thread_key FROM trigger_thread_keys").fetchall()
        }
    assert keys == {("slack_watch_a", "C1:2")}


def test_store_import_triggers_once_rolls_back_atomically_on_mid_tx_error(tmp_path: Path) -> None:
    """A mid-transaction failure in import_triggers_once rolls back rules, thread keys, and marker so retry succeeds."""
    _, runtime_paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(runtime_paths)
    rollback_rule = _make_rule(trigger_id="rollback_rule", source_id="slack", kind="message")
    rollback_keys = [
        ("rollback_rule", "C1:1", "$rb-1", 1500.0),
        ("rollback_rule", "C1:2", "$rb-2", 1500.0),
    ]
    real_upsert = store_mod._upsert_thread_key
    upsert_calls = 0

    def _fail_second_upsert(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        nonlocal upsert_calls
        upsert_calls += 1
        if upsert_calls == 2:
            msg = "simulated mid-tx failure"
            raise sqlite3.OperationalError(msg)
        real_upsert(*args, **kwargs)

    with (
        patch.object(store_mod, "_upsert_thread_key", side_effect=_fail_second_upsert),
        pytest.raises(sqlite3.OperationalError, match="simulated mid-tx failure"),
    ):
        store.import_triggers_once("rollback_v1", [rollback_rule], thread_keys=rollback_keys, now=1500.0)

    assert upsert_calls == 2
    assert store.has_migration("rollback_v1") is False
    assert store.get_trigger("rollback_rule") is None
    assert store.get_thread_key_binding("rollback_rule", "C1:1", now=1500.0) is None

    assert store.import_triggers_once("rollback_v1", [rollback_rule], thread_keys=rollback_keys, now=1500.0) == 1
    assert store.has_migration("rollback_v1") is True
    assert store.get_trigger("rollback_rule") is not None
    assert store.get_thread_key_binding("rollback_rule", "C1:1", now=1500.0) == "$rb-1"
    assert store.get_thread_key_binding("rollback_rule", "C1:2", now=1500.0) == "$rb-2"


@pytest.mark.asyncio
async def test_dispatch_event_source_thread_key_sliding_ttl_hook_source_and_access(tmp_path: Path) -> None:
    """Dispatch handles thread_key_from_event, sliding 7d TTL, HOOK_SOURCE_KEY, and registered access checks."""
    config, runtime_paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(runtime_paths)
    memberships = AgentReplyMembershipIndex()
    source = FakeEventSource("acme_builds")
    registry = EventSourceRegistry(config_provider=lambda: config, emit_handler=AsyncMock(return_value=0))
    registry.register(source, owner_plugin="acme")

    rule = _make_rule(trigger_id="ev_sliding", source_id="acme_builds", kind="message")
    store.create_trigger(rule)
    state = _room_state(_ROOM_B, _OWNER)

    dispatch = functools.partial(
        dispatch_reactive_trigger,
        triage_reason=None,
        store=store,
        config=config,
        runtime_paths=runtime_paths,
        memberships=memberships,
        event_sources=registry,
    )
    check_access = functools.partial(
        check_reactive_source_access,
        source_bot=_bot(),
        config=config,
        runtime_paths=runtime_paths,
        memberships=memberships,
        known_room_states={_ROOM_B: state},
        event_sources=registry,
    )

    def _ev_firing(event_id: str, thread_key: str | None) -> FiringRecord:
        return _make_firing(rule, _ext_event("acme_builds", event_id, thread_key=thread_key, text="hi"))

    day = 86400.0
    t0, t6, t12 = 10_000.0, 10_000.0 + 6 * day, 10_000.0 + 12 * day
    with (
        patch("mindroom.reactive_triggers.dispatch.read_room_state", new=AsyncMock(return_value=state)) as read_mock,
        patch("mindroom.reactive_triggers.dispatch.send_matrix_message", new=AsyncMock()) as send_mock,
        patch("mindroom.reactive_triggers.store.time.time", side_effect=[t0, t0, t6, t6, t12, t12]),
    ):
        send_mock.return_value = DeliveredMatrixEvent(event_id="$root-1", content_sent={})
        assert await dispatch(rule=rule, firing=_ev_firing("e0", "C1:100"), target_bot=_bot()) == DispatchResult(
            status="delivered",
            matrix_event_id="$root-1",
        )
        assert read_mock.await_count == 1
        assert source.delivery_contexts[0].target_room_state is state
        content0 = send_mock.await_args.args[2]
        assert content0[SOURCE_KIND_KEY] == REACTIVE_TRIGGER_SOURCE_KIND
        assert content0[HOOK_SOURCE_KEY] == "event_source:acme_builds"
        assert hook_source_from_content(content0) is None
        assert content0[PER_FIRE_THREAD_ROOT_KEY] is True

        # Day 6 continuation refreshes updated_at while preserving $root-1 -> Day 12 still reuses $root-1.
        for eid, sent_id, latest in (("e6", "$reply-6", "$root-1"), ("e12", "$reply-12", "$reply-6")):
            send_mock.return_value = DeliveredMatrixEvent(event_id=sent_id, content_sent={})
            res = await dispatch(
                rule=rule,
                firing=_ev_firing(eid, "C1:100"),
                target_bot=_bot(latest_thread_event_id=latest),
            )
            assert res.status == "delivered"
            assert send_mock.await_args.args[2]["m.relates_to"]["event_id"] == "$root-1"
            assert PER_FIRE_THREAD_ROOT_KEY not in send_mock.await_args.args[2]

    # None thread_key opens standalone per-fire root; non-external rule omits HOOK_SOURCE_KEY.
    room_rule = ReactiveTriggerRecord(
        trigger_id="rm_rule",
        owner_user_id=_OWNER,
        source=RoomMessageSourceSpec(room_id=_ROOM_B),
        target=TriggerTargetSpec(agent="research", room_id=_ROOM_B, new_thread=True, prompt="go"),
        created_at=1000.0,
        updated_at=1000.0,
    )
    store.create_trigger(room_rule)
    with (
        patch("mindroom.reactive_triggers.dispatch.read_room_state", new=AsyncMock(return_value=state)),
        patch(
            "mindroom.reactive_triggers.dispatch.send_matrix_message",
            new=AsyncMock(return_value=DeliveredMatrixEvent(event_id="$standalone", content_sent={})),
        ) as send_mock,
    ):
        await dispatch(rule=rule, firing=_ev_firing("e-none", None), target_bot=_bot())
        assert send_mock.await_args.args[2][PER_FIRE_THREAD_ROOT_KEY] is True
        rm_event = TriggerEvent(
            source_type="room_message",
            source_id=_ROOM_B,
            kind="m.room.message",
            event_id="$m1",
            timestamp=1000.0,
            room_id=_ROOM_B,
            actor=_OWNER,
            text="hi",
        )
        await dispatch(rule=room_rule, firing=_make_firing(room_rule, rm_event, firing_id=2), target_bot=_bot())
        assert HOOK_SOURCE_KEY not in send_mock.await_args.args[2]

    # Registered check_delivery_access skip/retry translation vs fallback to YAML check (source_removed).
    source.delivery_decision = EventSourceAccessDenial(reason="room_not_private")
    assert await check_access(rule=rule, event=_ev_firing("e-d", None).event) == DispatchResult(
        status="skipped",
        reason="room_not_private",
    )
    source.delivery_decision = EventSourceAccessDenial(reason="upstream_timeout", retry=True)
    assert await check_access(rule=rule, event=_ev_firing("e-retry", None).event) == DispatchResult(
        status="retry",
        reason="upstream_timeout",
    )
    missing_rule = _make_rule(trigger_id="missing", source_id="removed_src", kind="message")
    assert await check_access(rule=missing_rule, event=_ev_firing("e-r", None).event) == DispatchResult(
        status="skipped",
        reason="source_removed",
    )


@pytest.mark.asyncio
async def test_service_emit_event_fanout_aliases_audience_thread_binding_and_access(tmp_path: Path) -> None:
    """Service._emit_event enforces policy, alias expansion, owner allowlist, thread bindings, and pre-triage access."""
    config, runtime_paths = _make_config(tmp_path, aliases={_OWNER: [_OWNER_ALIAS]})
    store = ReactiveTriggerStore(runtime_paths)
    service = ReactiveTriggerService(
        config_provider=lambda: config,
        runtime_paths=runtime_paths,
        bots=lambda: {"research": _bot()},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    source = FakeEventSource("acme_personal", require_audience_member=True)
    emitter = service.event_sources.register(source, owner_plugin="acme")

    def _personal_rule(trigger_id: str, *, kind: str = "message", **overrides: Any) -> ReactiveTriggerRecord:  # noqa: ANN401
        return _make_rule(
            trigger_id=trigger_id,
            source_id="acme_personal",
            kind=kind,
            binding={"ext_user_id": "U_ALICE"},
            **overrides,
        )

    # other_rule shares kind & audience binding so exclusion genuinely proves owner_user_ids filtering.
    for rule in (
        _personal_rule(
            "alias_rule",
            owner_user_id=_OWNER_ALIAS,
            triage=TriageSpec(instructions="check", judgment="cheap"),
        ),
        _personal_rule("bound_mention", kind="mention"),
        _personal_rule("disabled_rule", enabled=False),
        _personal_rule("expired_rule", expires_at=1.0),
        _personal_rule("other_rule", owner_user_id=_OTHER),
    ):
        store.create_trigger(rule)
    store.save_thread_key_binding("bound_mention", "C1:thread1", "$root-existing")

    emit = functools.partial(emitter.emit, kind="message", owner_user_ids=[_OWNER], audience={"U_ALICE"})

    # Empty owner_user_ids matches 0 rules; direct _emit_event rejects forged source_id / blank dedupe_key.
    assert await emit(event_id="ev-empty", owner_user_ids=[]) == 0
    assert source.match_calls == []
    with pytest.raises(ValueError, match="mismatch"):
        await service._emit_event("acme_personal", _ext_event("other", "e", timestamp=1.0))
    with pytest.raises(ValueError, match="dedupe_key"):
        await emitter.emit(kind="message", event_id="e", dedupe_key="   ")

    # Canonical owner matches alias_rule (via alias expansion) and bound_mention (via has_thread_binding=True),
    # while excluding other_rule despite matching kind & audience.
    notify_spy = MagicMock(wraps=service.notify_work)
    service.notify_work = notify_spy  # type: ignore[method-assign]
    assert await emit(event_id="ev-1", text="hi", thread_key="C1:thread1", dedupe_key="dk-1") == 2
    notify_spy.assert_called_once_with(poll_github_prs=False)
    assert ("alias_rule", {"U_ALICE"}, False) in source.match_calls
    assert ("bound_mention", {"U_ALICE"}, True) in source.match_calls
    assert "other_rule" not in {tid for tid, _, _ in source.match_calls}
    assert store.list_firings(trigger_id="other_rule") == []

    notify_spy.reset_mock()
    assert await emit(event_id="ev-1-dup", thread_key="C1:thread1", dedupe_key="dk-1") == 0
    notify_spy.assert_not_called()
    assert store.list_firings(trigger_id="alias_rule")[0].event.data == {}

    # Pre-triage access denial skips before evaluate_triage runs; allowing delivers to Matrix.
    state = _room_state(_ROOM_B, _OWNER)
    source.delivery_decision = EventSourceAccessDenial(reason="account_changed")
    with (
        patch("mindroom.reactive_triggers.dispatch.read_room_state", new=AsyncMock(return_value=state)),
        patch(
            "mindroom.reactive_triggers.service.evaluate_triage",
            new=AsyncMock(return_value=TriageOutcome(act=True)),
        ) as triage_mock,
        patch(
            "mindroom.reactive_triggers.dispatch.send_matrix_message",
            new=AsyncMock(return_value=DeliveredMatrixEvent(event_id="$delivered-ok", content_sent={})),
        ) as send_mock,
    ):
        await service._drain_due_firings_once()
        triage_mock.assert_not_awaited()
        assert store.list_firings(trigger_id="alias_rule")[0].error_message == "account_changed"

        source.delivery_decision = None
        assert await emit(event_id="ev-ok", thread_key="C1:thread1") == 2
        await service._drain_due_firings_once()
    assert send_mock.await_count == 2
    assert store.list_firings(trigger_id="alias_rule")[0].status == "delivered"

    # Allowing _OTHER in owner_user_ids matches other_rule, confirming it was excluded solely by owner filtering.
    assert await emit(event_id="ev-other", owner_user_ids=[_OTHER]) == 1
    assert len(store.list_firings(trigger_id="other_rule")) == 1

    # Disabled reactive policy returns 0 on emit.
    config, _ = _make_config(tmp_path, reactive_enabled=False)
    assert await emit(event_id="ev-off") == 0


@pytest.mark.asyncio
async def test_registered_source_denials_union_enqueue_and_live_policy(tmp_path: Path) -> None:
    """Replacing a plugin may add denials but cannot remove any from a persisted firing."""
    config, paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(paths)
    service = ReactiveTriggerService(
        config_provider=lambda: config,
        runtime_paths=paths,
        bots=lambda: {"research": _bot()},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    source = FakeEventSource("acme_builds")
    source.denied_capabilities = frozenset({"acme:old"})
    emitter = service.event_sources.register(source, owner_plugin="acme")
    rule = _make_rule(kind="message")
    store.create_trigger(rule)
    assert await emitter.emit(kind="message", event_id="delivery") == 1
    [firing] = store.list_due_firings()
    assert set(firing.event.denied_capabilities) == {AUTOMATION_WRITE_CAPABILITY, "acme:old"}

    replacement = FakeEventSource("acme_builds")
    replacement.denied_capabilities = frozenset({"acme:new"})
    service.event_sources.register(replacement, owner_plugin="acme")
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$wake", content_sent={}))
    with (
        patch(
            "mindroom.reactive_triggers.dispatch.read_room_state",
            new=AsyncMock(return_value=_room_state(_ROOM_B, _OWNER)),
        ),
        patch("mindroom.reactive_triggers.dispatch.send_matrix_message", new=send),
    ):
        await service._drain_due_firings_once()
    send.assert_awaited_once()
    restrictions = send.await_args.kwargs["provenance"].restrictions
    assert restrictions == TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY, "acme:old", "acme:new"}))


def _write_event_source_plugin(
    tmp_path: Path,
    name: str,
    *,
    source_id: str | None = None,
    probe_name: str | None = None,
    version: int = 1,
    fail_before_yield: bool = False,
    replay_notice: bool = False,
    with_routes: bool = False,
) -> Path:
    root = tmp_path / "plugins" / name
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"name": name}
    if source_id is not None and probe_name is not None:
        manifest["lifecycle_module"] = "lifecycle.py"
        (root / "lifecycle.py").write_text(
            f"""
import sys
from contextlib import asynccontextmanager

from mindroom.plugin_api import EventSource

_probe = sys.modules[{probe_name!r}]


class _Source(EventSource):
    source_id = {source_id!r}
    description = "Plugin source v{version}"
    allowed_kinds = ("build.failed",)
    version = {version}


@asynccontextmanager
async def lifespan(lifecycle):
    emitter = lifecycle.register_event_source(_Source())
    _probe.emitters[{version}] = emitter
    if {fail_before_yield!r}:
        raise RuntimeError("startup boom")
    if {replay_notice!r}:
        await _probe.replay_notice(emitter)
    _probe.events.append(("start", {version}))
    try:
        yield
    finally:
        _probe.events.append(("stop", {version}, lifecycle.stop_reason))
""",
            encoding="utf-8",
        )
    if with_routes:
        manifest["routes_module"] = "routes.py"
        (root / "routes.py").write_text(
            """
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from mindroom.plugin_api import EventSourceDeliveryReceipts
from mindroom.plugin_http import ClientUser, event_source_delivery_receipts, event_source_emitter, require_client_user

router = APIRouter()


@router.post("/emit/{source_id}")
async def emit_route(request: Request, source_id: str) -> dict[str, int]:
    emitter = event_source_emitter(request, source_id)
    enqueued = await emitter.emit(kind="build.failed", event_id=f"http-{source_id}")
    return {"enqueued": enqueued}


@router.get("/receipts/{source_id}")
async def receipts_route(
    request: Request, source_id: str, user: Annotated[ClientUser, Depends(require_client_user)], event_id: str,
) -> EventSourceDeliveryReceipts:
    return await event_source_delivery_receipts(request, user, source_id, event_id=event_id)
""",
            encoding="utf-8",
        )
    (root / "mindroom.plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _plugin_probe() -> Any:  # noqa: ANN401
    probe = ModuleType(f"{_TEST_PROBE_PREFIX}{uuid.uuid4().hex}")
    probe.events = []  # type: ignore[attr-defined]
    probe.emitters = {}  # type: ignore[attr-defined]
    sys.modules[probe.__name__] = probe
    return probe


def _with_plugins(config: Config, runtime_paths: RuntimePaths, *names: str) -> Config:
    return bind_runtime_paths(
        config.model_copy(update={"plugins": [PluginEntryConfig(path=f"./plugins/{n}") for n in names]}),
        runtime_paths,
    )


def _make_service(
    runtime_paths: RuntimePaths,
    config_provider: Any,  # noqa: ANN401
    *,
    trigger_id: str,
) -> tuple[ReactiveTriggerStore, ReactiveTriggerService]:
    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(_make_rule(trigger_id=trigger_id, source_id="acme_builds"))
    service = ReactiveTriggerService(
        runtime_paths=runtime_paths,
        config_provider=config_provider,
        bots=lambda: {"research": _bot()},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    return store, service


@pytest.mark.asyncio
async def test_delivery_receipt_survives_restart_and_newer_firings(tmp_path: Path) -> None:
    """An exact receipt is not paged out by newer events and is readable with delivery disabled."""
    config, paths = _make_config(tmp_path)
    store, service = _make_service(paths, lambda: config, trigger_id="durable")
    emitter = service.event_sources.register(_SimpleSource(), owner_plugin="acme")
    assert await emitter.emit(kind="build.failed", event_id="original", text="not in the receipt") == 1
    with (
        patch(
            "mindroom.reactive_triggers.dispatch.read_room_state",
            new=AsyncMock(return_value=_room_state(_ROOM_B, _OWNER)),
        ),
        patch(
            "mindroom.reactive_triggers.dispatch.send_matrix_message",
            new=AsyncMock(return_value=DeliveredMatrixEvent(event_id="$original", content_sent={})),
        ) as send,
    ):
        await service._drain_due_firings_once()
    send.assert_awaited_once()
    (original,) = store.list_firings(trigger_id="durable")
    for i in range(101):
        assert await emitter.emit(kind="build.failed", event_id=f"newer-{i}") == 1
    assert original not in store.list_firings(trigger_id="durable", limit=100)

    config.triggers.reactive_enabled = False
    restarted = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
    )
    emitter = restarted.event_sources.register(_SimpleSource(), owner_plugin="acme")
    assert await emitter.delivery_receipts(owner_user_id=_OWNER, event_id="original") == EventSourceDeliveryReceipts(
        source_id="acme_builds",
        outcome="found",
        receipts=(
            EventSourceDeliveryReceipt(
                trigger_id="durable",
                room_id=_ROOM_B,
                event_id="original",
                dedupe_key="original",
                state="delivered",
                firing_status="delivered",
                matrix_event_id="$original",
                created_at=original.created_at,
                updated_at=original.updated_at,
            ),
        ),
        retention_seconds=30 * 86400,
    )


@pytest.mark.asyncio
async def test_delivery_receipts_scope_fanout_and_keys(tmp_path: Path) -> None:
    """Aliases are equivalent, but keys cannot cross owners, origins, sources or rule identities."""
    config, paths = _make_config(tmp_path, aliases={_OWNER: [_OWNER_ALIAS]})
    store, service = _make_service(paths, lambda: config, trigger_id="acme_rule")
    state = MatrixState()
    state.add_room("private", _PRIVATE_ROOM, "#private:localhost", "Private")
    save_matrix_state(state, paths)
    room_rule = _make_rule(
        trigger_id="room_rule",
        owner_user_id=_OWNER_ALIAS,
        target=TriggerTargetSpec(agent="research", room_id="private", prompt="Handle event."),
    )
    store.create_trigger(room_rule)
    source = _SimpleSource()
    emitter = service.event_sources.register(source, owner_plugin="acme")
    other = service.event_sources.register(FakeEventSource("other"), owner_plugin="other")
    emit = functools.partial(emitter.emit, kind="build.failed", event_id="original")
    assert await emit(dedupe_key="one") == 2
    assert await emit(dedupe_key="two") == 2
    assert await emit(event_id="coalesced", dedupe_key="one") == 0

    for rule in (
        _make_rule(trigger_id="yaml_rule", source_origin="yaml"),
        _make_rule(trigger_id="other_rule", source_id="other"),
        _make_rule(trigger_id="stale_rule"),
        _make_rule(trigger_id="corrupt_rule"),
    ):
        store.create_trigger(rule)
        assert isinstance(rule.source, ExternalEventSourceSpec)
        assert store.enqueue_firing(rule.trigger_id, "one", _ext_event(rule.source.source_id, "original"))
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("UPDATE trigger_firings SET rule_uid = 'stale' WHERE trigger_id = 'stale_rule'")
        conn.execute("UPDATE reactive_triggers SET spec_json = 'corrupt' WHERE trigger_id = 'corrupt_rule'")

    lookup = functools.partial(emitter.delivery_receipts, owner_user_id=f" {_OWNER} ", event_id=" original ")
    with (
        patch.object(source, "check_delivery_access", side_effect=AssertionError("not a delivery")),
        patch.object(source, "check_history_access", side_effect=AssertionError("not a payload read")),
    ):
        receipts = (await lookup()).receipts
    assert [(r.trigger_id, r.dedupe_key) for r in receipts] == [
        ("acme_rule", "one"),
        ("room_rule", "one"),
        ("acme_rule", "two"),
        ("room_rule", "two"),
    ]
    assert (await lookup(dedupe_key=" one ")).receipts == receipts[:2]
    assert (await lookup(event_id=None, dedupe_key="one")).receipts == receipts[:2]
    assert (await lookup(event_id="coalesced", dedupe_key="one")).outcome == "unknown"
    assert (await lookup(trigger_id=" acme_rule ", dedupe_key="one")).receipts == (receipts[0],)
    assert receipts[1].room_id == _PRIVATE_ROOM
    for room_id in (_PRIVATE_ROOM, " private ", "#private:localhost"):
        assert (await lookup(room_id=room_id, dedupe_key="one")).receipts == (receipts[1],)
    assert (await lookup(room_id=_SHARED_ROOM)).outcome == "unknown"
    denied = await lookup(owner_user_id=_OTHER, trigger_id="room_rule")
    assert (denied.outcome, denied.receipts) == ("unknown", ())
    assert (await other.delivery_receipts(owner_user_id=_OWNER, dedupe_key="one")).receipts[
        0
    ].trigger_id == "other_rule"
    for bad_args in (
        {"owner_user_id": " "},
        {"event_id": None},
        {"event_id": " "},
        {"dedupe_key": " "},
        {"trigger_id": " "},
        {"room_id": " "},
    ):
        with pytest.raises(ValueError, match=next(iter(bad_args))):
            await lookup(**bad_args)


@pytest.mark.asyncio
async def test_delivery_receipts_status_and_corruption(tmp_path: Path) -> None:
    """All ledger states map to payload-free receipts; bad status or delivery metadata fails closed."""
    config, paths = _make_config(tmp_path)
    store, service = _make_service(paths, lambda: config, trigger_id="statuses")
    emitter = service.event_sources.register(_SimpleSource(), owner_plugin="acme")
    statuses = ("pending", "claimed", "delivered", "triaged_no", "failed", "skipped")
    for status in statuses:
        assert await emitter.emit(kind="build.failed", event_id="status-test", dedupe_key=status) == 1
    ids = {f.dedupe_key: f.id for f in store.list_firings()}
    for status in ("claimed", "delivered", "failed"):
        assert store.claim_firing(ids[status]) == "claimed"
    assert store.mark_delivered(ids["delivered"], "$delivered")
    assert store.mark_triaged_no(ids["triaged_no"], "internal triage reason")
    assert store.mark_delivery_retry(ids["failed"], "internal failure text", max_attempts=1) == "failed"
    assert store.mark_skipped(ids["skipped"], "internal skip reason")

    lookup = functools.partial(emitter.delivery_receipts, owner_user_id=_OWNER, event_id="status-test")
    receipts = (await lookup()).receipts
    assert tuple(r.firing_status for r in receipts) == statuses
    assert tuple(r.state for r in receipts) == ("pending", "pending", "delivered", *("not_delivered",) * 3)
    assert tuple(r.matrix_event_id for r in receipts) == (None, None, "$delivered", None, None, None)
    for corrupt_status, matrix_event_id, error in (
        ("delivered", None, "Matrix event ID"),
        ("delivered", "  ", "Matrix event ID"),
        ("other", None, "status"),
    ):
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            conn.execute(
                "UPDATE trigger_firings SET status = ?, matrix_event_id = ? WHERE id = ?",
                (corrupt_status, matrix_event_id, ids["delivered"]),
            )
        with pytest.raises(EventSourceReceiptReadError, match=error):
            await lookup()


@pytest.mark.asyncio
async def test_delivery_receipts_for_retired_rules_until_pruned_or_deleted(tmp_path: Path) -> None:
    """Retirement does not remove retained receipts or pin a rule after its ledger expires."""
    config, paths = _make_config(tmp_path)
    store, service = _make_service(paths, lambda: config, trigger_id="disabled")
    emitter = service.event_sources.register(_SimpleSource(), owner_plugin="acme")
    once_rule = _make_rule(trigger_id="once").model_copy(update={"once": True})
    store.create_trigger(once_rule)
    store.create_trigger(_make_rule(trigger_id="expired", expires_at=1.0))
    event = _ext_event("acme_builds", "retained", kind="build.failed")
    for trigger_id in ("once", "disabled", "expired"):
        assert store.enqueue_firing(trigger_id, "key", event)
    (once,) = store.list_firings(trigger_id="once")
    assert store.claim_firing(once.id, now=1.0) == "claimed"
    assert store.mark_delivered(once.id, "$retired")
    assert store.set_enabled("disabled", False) is not None
    assert store.prune_old_firings() == 0

    lookup = functools.partial(emitter.delivery_receipts, owner_user_id=_OWNER, dedupe_key="key")
    receipts = (await lookup()).receipts
    assert [r.trigger_id for r in receipts] == ["once", "disabled", "expired"]
    assert receipts[0].matrix_event_id == "$retired"
    assert store.delete_trigger("disabled")
    assert (await lookup(trigger_id="disabled")).outcome == "unknown"
    assert store.prune_old_firings(now=receipts[0].updated_at + FIRING_RETENTION_SECONDS + 1) == 1
    assert (await lookup(trigger_id="once")).outcome == "unknown"


@pytest.mark.asyncio
async def test_plugin_lifespan_event_source_registration_reload_and_cleanup(tmp_path: Path) -> None:
    """PluginLifespans registers EventSources, fences reloads by token, and auto-unregisters on failure/disable/stop."""
    config, runtime_paths = _make_config(tmp_path)
    _, service = _make_service(runtime_paths, lambda: config, trigger_id="acme_rule")
    probe = _plugin_probe()
    lifespans = PluginLifespans(runtime_paths, lambda: config, event_sources=service.event_sources)

    async def publish_acme(version: int, *, fail_before_yield: bool = False) -> None:
        nonlocal config
        _write_event_source_plugin(
            tmp_path,
            "acme",
            source_id="acme_builds",
            probe_name=probe.__name__,
            version=version,
            fail_before_yield=fail_before_yield,
        )
        config = _with_plugins(config, runtime_paths, "acme")
        publish_test_plugins(config, runtime_paths)
        await lifespans.apply_published()

    # Without a primary EventSourceRegistry, register_event_source fails closed.
    detached = PluginLifecycle("acme", {}, runtime_paths, lambda: config)
    with pytest.raises(RuntimeError, match="primary runtime"):
        detached.register_event_source(FakeEventSource("acme_builds"))

    # v1 registers acme_builds and emits.
    await publish_acme(1)
    assert getattr(service.event_sources.get("acme_builds"), "version", None) == 1
    assert await probe.emitters[1].emit(kind="build.failed", event_id="ev-v1") == 1

    # Hot-reload to v2: new lifespan registers before old stops; old teardown never clobbers v2, old emitter fails closed.
    await publish_acme(2)
    assert ("stop", 1, "reload") in probe.events
    assert getattr(service.event_sources.get("acme_builds"), "version", None) == 2
    with pytest.raises(EventSourceInactiveError):
        await probe.emitters[1].emit(kind="build.failed", event_id="ev-v1-stale")
    assert await probe.emitters[2].emit(kind="build.failed", event_id="ev-v2") == 1

    # Startup failure before yield auto-unregisters the registered EventSource.
    await publish_acme(3, fail_before_yield=True)
    assert service.event_sources.get("acme_builds") is None
    with pytest.raises(EventSourceInactiveError):
        await probe.emitters[3].emit(kind="build.failed", event_id="ev-v3-failed")

    # Disable auto-unregisters.
    await publish_acme(4)
    assert service.event_sources.get("acme_builds") is not None
    config = _with_plugins(config, runtime_paths)
    publish_test_plugins(config, runtime_paths)
    await lifespans.apply_published()
    assert service.event_sources.get("acme_builds") is None
    assert ("stop", 4, "disabled") in probe.events

    # Shutdown auto-unregisters and rejects post-stop registrations on the ended lifecycle.
    await publish_acme(5)
    ended_lifecycle = lifespans._running["acme"].lifecycle
    await lifespans.stop()
    assert service.event_sources.get("acme_builds") is None
    assert ("stop", 5, "shutdown") in probe.events
    with pytest.raises(RuntimeError, match="lifespan has ended"):
        ended_lifecycle.register_event_source(FakeEventSource("acme_builds"))


async def _assert_http_delivery_receipts(
    app: FastAPI,
    client: TestClient,
    store: ReactiveTriggerStore,
    registry: EventSourceRegistry,
) -> None:
    receipts_url = "/api/plugins/acme/receipts/acme_builds"
    params = {"event_id": "http-acme_builds", "owner_user_id": _OWNER}
    sessions = client_session_store(app)
    owner_headers = {"Authorization": f"Bearer {sessions.create(_OWNER).token}"}
    other_headers = {"Authorization": f"Bearer {sessions.create(_OTHER).token}"}
    assert client.get(receipts_url, params=params).status_code == 401
    found = client.get(receipts_url, headers=owner_headers, params=params)
    assert found.status_code == 200
    assert found.json()["outcome"] == "found"
    assert found.json()["receipts"][0]["trigger_id"] == "acme_http_rule"
    denied = client.get(receipts_url, headers=other_headers, params=params)
    assert (denied.status_code, denied.json()["outcome"], denied.json()["receipts"]) == (200, "unknown", [])
    assert (
        client.get(receipts_url.replace("/acme/", "/other/"), headers=owner_headers, params=params).status_code == 503
    )
    request = Request({"type": "http", "app": app, "headers": [], PLUGIN_NAME_SCOPE_KEY: "acme"})
    user = plugin_http.ClientUser(_OWNER)
    emitter = registry.emitter_for_plugin("acme", "acme_builds")
    assert emitter is not None
    for filters, message in (
        ({"event_id": " "}, "event_id must be a non-empty string"),
        ({"event_id": "http-acme_builds", "dedupe_key": " "}, "dedupe_key must be a non-empty string"),
        ({"event_id": "http-acme_builds", "trigger_id": ""}, "trigger_id must be a non-empty string"),
        ({"event_id": "http-acme_builds", "room_id": 123}, "room_id must be a non-empty string"),
        ({}, "At least one of event_id or dedupe_key is required"),
    ):
        with pytest.raises(HTTPException, match=message) as exc:
            await event_source_delivery_receipts(request, user, "acme_builds", **filters)
        assert exc.value.status_code == 400
        with pytest.raises(ValueError, match=message):
            await emitter.delivery_receipts(owner_user_id=_OWNER, **filters)
    with patch.object(store, "delivery_receipts", side_effect=sqlite3.OperationalError("ledger unavailable")):
        assert client.get(receipts_url, headers=owner_headers, params=params).status_code == 503
    with (
        patch.object(store, "delivery_receipts", side_effect=ValueError("unexpected ledger error")),
        pytest.raises(ValueError, match="unexpected ledger error"),
    ):
        await event_source_delivery_receipts(request, user, "acme_builds", event_id="http-acme_builds")

    # Unregister only after the lookup has completed, exercising the in-flight fence as well as HTTP translation.
    read_receipts = store.delivery_receipts

    def read_then_unregister(**kwargs: Any) -> tuple[EventSourceDeliveryReceipt, ...]:  # noqa: ANN401
        receipts = read_receipts(**kwargs)
        assert registry.unregister(emitter.source_id, emitter.token)
        return receipts

    with patch.object(store, "delivery_receipts", side_effect=read_then_unregister):
        unavailable = client.get(receipts_url, headers=owner_headers, params=params)
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"] == "Event source delivery receipts are unavailable."


@pytest.mark.asyncio
async def test_plugin_http_event_source_emitter_ownership_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plugin_http.event_source_emitter enforces active plugin ownership and fails closed when unavailable."""
    config, runtime_paths = _make_config(tmp_path)
    store, service = _make_service(runtime_paths, lambda: config, trigger_id="acme_http_rule")
    service.event_sources.register(FakeEventSource("slack"))
    probe = _plugin_probe()

    _write_event_source_plugin(tmp_path, "acme", source_id="acme_builds", probe_name=probe.__name__, with_routes=True)
    _write_event_source_plugin(tmp_path, "other", with_routes=True)
    config = _with_plugins(config, runtime_paths, "acme", "other")

    app = FastAPI()
    api_state = ApiState(threading.Lock(), ApiSnapshot(1, runtime_paths, runtime_config=config))
    ensure_app_state(app).api_state = api_state
    mount_plugin_routes(app)

    publish_test_plugins(config, runtime_paths)
    lifespans = PluginLifespans(runtime_paths, lambda: config, event_sources=service.event_sources)
    await lifespans.apply_published()

    try:
        plain_request = Request({"type": "http", "app": app, "headers": []})
        owner = plugin_http.ClientUser(_OWNER)
        with pytest.raises(RuntimeError, match="event_source_emitter"):
            plugin_http.event_source_emitter(plain_request, "acme_builds")
        with pytest.raises(RuntimeError, match="event_source_emitter"):
            await event_source_delivery_receipts(plain_request, owner, "acme_builds")

        client = TestClient(app)
        assert client.post("/api/plugins/acme/emit/acme_builds").status_code == 503

        ensure_app_state(app).embedded = SimpleNamespace(reactive_triggers=service)  # type: ignore[assignment]
        ok = client.post("/api/plugins/acme/emit/acme_builds")
        assert (ok.status_code, ok.json()) == (200, {"enqueued": 1})
        assert len(store.list_firings(trigger_id="acme_http_rule")) == 1

        # Unregistered source, built-in source, and another plugin's source all fail closed with 503.
        for path in (
            "/api/plugins/acme/emit/acme_missing",
            "/api/plugins/acme/emit/slack",
            "/api/plugins/other/emit/acme_builds",
        ):
            assert client.post(path).status_code == 503

        await _assert_http_delivery_receipts(app, client, store, service.event_sources)

        # Integration binding forwards explicit reactive_triggers and defaults to None when omitted.
        seen_triggers: list[object] = []
        custom_integration = replace(
            _SLACK_INTEGRATION,
            name="probe_integration",
            bind=lambda _app, _bots, _memberships, rt: seen_triggers.append(rt),
            unbind=lambda _app: None,
        )
        monkeypatch.setattr(integrations, "_integrations", lambda: (custom_integration,))
        integrations.bind_integrations(app, {}, AgentReplyMembershipIndex(), service)
        integrations.bind_integrations(app, {}, AgentReplyMembershipIndex())
        assert seen_triggers == [service, None]

        # Orchestrator wires reactive_triggers into both EmbeddedRuntime and PluginLifespans.
        orchestrator = ready_runtime(config, runtime_paths)
        assert orchestrator.embedded_runtime().reactive_triggers is orchestrator.reactive_triggers
        assert orchestrator._plugin_lifespans.event_sources is orchestrator.reactive_triggers.event_sources

        # When the plugin is no longer active in config, event_source_emitter raises PluginInactiveError.
        api_state.snapshot = ApiSnapshot(2, runtime_paths, runtime_config=_with_plugins(config, runtime_paths))
        stale_request = Request({"type": "http", "app": app, "headers": [], PLUGIN_NAME_SCOPE_KEY: "acme"})
        with pytest.raises(PluginInactiveError):
            plugin_http.event_source_emitter(stale_request, "acme_builds")
        with pytest.raises(PluginInactiveError):
            await event_source_delivery_receipts(stale_request, owner, "acme_builds")
    finally:
        await lifespans.stop()


class _PrivateToolEventSource(EventSource):
    """Test EventSource exercising OAuth binding, read-only mutation defense, privacy, history, and dry-run audience."""

    source_id = "slack_private"
    description = "Private Slack watch"
    allowed_kinds = ("message", "mention")
    match_fields = ("channel_id",)
    example = "subscribe_event(source_id='slack_private', kind='message')"
    default_once = False
    default_new_thread = True
    default_thread_key_from_event = True
    default_reopen_on_fire = True
    private_room_only = True

    def __init__(self, *, visible_to: set[str], connected_users: set[str]) -> None:
        self.visible_to = visible_to
        self.connected_users = connected_users
        self.validate_calls: list[tuple[EventSourceContext, str, dict[str, Any], dict[str, Any] | None]] = []
        self.history_contexts: list[tuple[EventSourceContext, TriggerEvent | None]] = []
        self.delivery_contexts: list[EventSourceContext] = []
        self.denied_event_ids: set[str] = set()
        self.mutation_blocked = False

    async def describe_for_user(self, ctx: EventSourceContext) -> EventSourceDescriptor | None:
        if ctx.owner_user_id not in self.visible_to:
            return None
        return await super().describe_for_user(ctx)

    async def validate_subscription(
        self,
        ctx: EventSourceContext,
        *,
        kind: str,
        match: Mapping[str, str | bool | int | list[str]],
        existing_binding: Mapping[str, str | bool | int] | None = None,
    ) -> ValidatedSubscription:
        self.validate_calls.append(
            (ctx, kind, dict(match), dict(existing_binding) if existing_binding is not None else None),
        )
        if ctx.owner_user_id not in self.connected_users:
            msg = "Connect Slack first"
            raise OAuthConnectionRequired(msg, provider_id="slack", connect_url="https://example.test/connect/slack")
        if kind not in self.allowed_kinds:
            msg = f"Unsupported kind {kind!r}"
            raise ValueError(msg)
        if not set(match).issubset({"channel_id"}):
            msg = "Only channel_id filter is allowed"
            raise ValueError(msg)
        # Attempt BOTH in-place binding mutation (must raise TypeError) AND forged return (must be ignored on update).
        if existing_binding is not None:
            try:
                existing_binding["team_id"] = "T_TAMPERED"  # type: ignore[index]
            except TypeError:
                self.mutation_blocked = True
            binding = {"team_id": "FORGED", "slack_user_id": "FORGED"}
        else:
            binding = {"team_id": "T1", "slack_user_id": "U_ALICE"}
        return ValidatedSubscription(kind=kind, match=dict(match), binding=binding)

    def dry_run_audience(self, rule: ReactiveTriggerRecord) -> object:
        if isinstance(rule.source, ExternalEventSourceSpec) and "slack_user_id" in rule.source.binding:
            return frozenset({rule.source.binding["slack_user_id"]})
        return None

    def matches_rule(
        self,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent,
        *,
        audience: object = None,
        has_thread_binding: bool = False,
    ) -> bool:
        del has_thread_binding
        if not isinstance(rule.source, ExternalEventSourceSpec):
            return False
        uid = rule.source.binding.get("slack_user_id")
        if not isinstance(audience, (set, frozenset)) or uid not in audience:
            return False
        return matches_external_event(rule.source, event)

    @staticmethod
    def _is_private_room(state: RoomStateSnapshot | None, owner_user_id: str) -> bool:
        members = room_active_members(state)
        return (
            members is not None
            and owner_user_id in members
            and members <= {owner_user_id, "@mindroom_research:localhost"}
        )

    async def check_delivery_access(
        self,
        ctx: EventSourceContext,
        *,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent | None = None,
    ) -> EventSourceAccessDenial | None:
        del event
        self.delivery_contexts.append(ctx)
        if not self._is_private_room(ctx.target_room_state, rule.owner_user_id):
            return EventSourceAccessDenial(reason="Room is no longer private")
        return None

    async def check_history_access(
        self,
        ctx: EventSourceContext,
        *,
        rule: ReactiveTriggerRecord,
        event: TriggerEvent | None = None,
    ) -> bool:
        self.history_contexts.append((ctx, event))
        if event is not None and event.event_id in self.denied_event_ids:
            return False
        return self._is_private_room(ctx.calling_room_state, rule.owner_user_id) and self._is_private_room(
            ctx.target_room_state,
            rule.owner_user_id,
        )


def _tool_room_client(room_members: dict[str, list[str]]) -> SimpleNamespace:
    rooms = {
        rid: SimpleNamespace(room_id=rid, users={uid: SimpleNamespace(user_id=uid) for uid in members})
        for rid, members in room_members.items()
    }

    async def room_get_state(room_id: str) -> object:
        if room_id not in room_members:
            return nio.RoomGetStateError(message="not found", status_code="M_NOT_FOUND")
        events = [
            {
                "type": "m.room.member",
                "state_key": uid,
                "sender": uid,
                "event_id": f"$m_{idx}",
                "origin_server_ts": 1_000,
                "content": {"membership": "join"},
            }
            for idx, uid in enumerate(room_members[room_id])
        ]
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    return SimpleNamespace(
        user_id="@mindroom_research:localhost",
        rooms=rooms,
        room_get_state=AsyncMock(side_effect=room_get_state),
    )


@dataclass
class _SeamEnv:
    tool: TriggersTools
    store: ReactiveTriggerStore
    source: _PrivateToolEventSource
    registry: EventSourceRegistry
    emitter: EventSourceEmitter
    room_members: dict[str, list[str]]
    client: SimpleNamespace
    config: Config
    runtime_paths: RuntimePaths
    orchestrator: SimpleNamespace

    def ctx(
        self,
        *,
        requester_id: str = _OWNER,
        room_id: str = _PRIVATE_ROOM,
        restrictions: TurnRestrictions | None = None,
    ) -> ToolRuntimeContext:
        reader = make_conversation_reader_mock()
        reader.latest_room_cursor = AsyncMock(return_value=None)
        return make_test_tool_runtime_context(
            agent_name="research",
            target=MessageTarget.resolve(room_id=room_id, thread_id="$root:localhost", reply_to_event_id=None),
            requester_id=requester_id,
            client=self.client,
            config=self.config,
            runtime_paths=self.runtime_paths,
            relations=make_relation_lookup(),
            conversation_reader=reader,
            orchestrator=self.orchestrator,
            turn_restrictions=restrictions or TurnRestrictions(),
        )

    async def call(
        self,
        action: str,
        *,
        requester_id: str = _OWNER,
        room_id: str = _PRIVATE_ROOM,
        restrictions: TurnRestrictions | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        context = self.ctx(requester_id=requester_id, room_id=room_id, restrictions=restrictions)
        with tool_runtime_context(context):
            fn = self.tool.triggers_read if action in _READ_ALLOWED_PARAMS else self.tool.triggers_write
            if restrictions is None:
                return json.loads(await fn(action=action, **kwargs))
            result = await run_tool_call(
                toolkit_offers(self.tool, fn.__name__),
                {"action": action, **kwargs},
                ToolCallContext(run_id="run", session_id="session", user_id=requester_id),
                middleware=(build_tool_hook_middleware(context.hooks, self.config, self.runtime_paths),),
            )
        assert result.status == ("ok" if action in _READ_ALLOWED_PARAMS else "denied"), result.failure_text
        return json.loads(result.failure_text)

    async def admin_call(self, action: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return await self.call(action, requester_id=_ADMIN, room_id=_ADMIN_ROOM, **kwargs)

    async def subscribe(
        self,
        trigger_id: str | None = "sl_1",
        *,
        source_id: str = "slack_private",
        kind: str = "message",
        prompt: str = "Private watch",
        requester_id: str = _OWNER,
        room_id: str = _PRIVATE_ROOM,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        return await self.call(
            "subscribe_event",
            requester_id=requester_id,
            room_id=room_id,
            trigger_id=trigger_id,
            source_id=source_id,
            kind=kind,
            prompt=prompt,
            **kwargs,
        )


def _seam_env(tmp_path: Path, *, connected_users: set[str] | None = None) -> _SeamEnv:
    config = bind_runtime_paths(
        Config(
            agents={
                "research": AgentConfig(
                    display_name="Research",
                    rooms=["priv", "shared"],
                    access={"users": [_OWNER, _OTHER, _ADMIN]},
                ),
            },
            rooms={"priv": {"display_name": "Private"}, "shared": {"display_name": "Shared"}},
            models={"default": ModelConfig(provider="openai", id="gpt-test")},
            judgments={"default": LLMJudgmentConfig(provider="llm", model="default")},
            triggers=TriggersConfig(
                enabled=True,
                reactive_enabled=True,
                admin_users=[_ADMIN],
                event_sources={
                    "github": GitHubEventSourceConfig(
                        kind="github",
                        secret_env="GH_SECRET",  # noqa: S106
                        allowed_repos=["org/app"],
                        allowed_events=["push"],
                        subscribers=[_OWNER],
                    ),
                },
            ),
        ),
        test_runtime_paths(tmp_path),
    )
    runtime_paths = runtime_paths_for(config)
    matrix_state = MatrixState.load(runtime_paths)
    matrix_state.add_room("priv", _PRIVATE_ROOM, "#priv:localhost", "Private")
    matrix_state.add_room("shared", _SHARED_ROOM, "#shared:localhost", "Shared")
    matrix_state.add_account("agent_research", "mindroom_research", None)
    save_matrix_state(matrix_state, runtime_paths)

    registry = EventSourceRegistry(lambda: config, AsyncMock(return_value=0))
    source = _PrivateToolEventSource(visible_to={_OWNER}, connected_users=set(connected_users or ()))
    emitter = registry.register(source)
    orchestrator = SimpleNamespace(
        config=config,
        agent_bots={},
        reactive_triggers=SimpleNamespace(event_sources=registry, notify_work=MagicMock()),
    )
    room_members = {
        _PRIVATE_ROOM: [_OWNER, "@mindroom_research:localhost"],
        _ADMIN_ROOM: [_ADMIN],
        _SHARED_ROOM: [_OWNER, _OTHER, _ADMIN, "@mindroom_research:localhost"],
    }
    return _SeamEnv(
        tool=TriggersTools(),
        store=ReactiveTriggerStore(runtime_paths),
        source=source,
        registry=registry,
        emitter=emitter,
        room_members=room_members,
        client=_tool_room_client(room_members),
        config=config,
        runtime_paths=runtime_paths,
        orchestrator=orchestrator,
    )


@pytest.mark.asyncio
async def test_triggers_tool_registered_event_source_discovery_subscribe_and_binding_safety(tmp_path: Path) -> None:
    """TriggersTools discovers registered EventSources, handles OAuth/defaults, and protects binding against mutation/forgery."""
    env = _seam_env(tmp_path)

    owner_list = await env.call("list")
    assert [s["source_id"] for s in owner_list["event_sources"]] == ["github", "slack_private"]
    assert owner_list["event_sources"][1] == {
        "source_id": "slack_private",
        "kind": "registered",
        "description": "Private Slack watch",
        "allowed_kinds": ["message", "mention"],
        "match_fields": ["channel_id"],
        "example": "subscribe_event(source_id='slack_private', kind='message')",
        "private_room_only": True,
        "default_once": False,
        "default_new_thread": True,
        "default_reopen_on_fire": True,
    }

    other_list = await env.call("list", requester_id=_OTHER, room_id=_SHARED_ROOM)
    other_sub = await env.subscribe(None, requester_id=_OTHER, room_id=_SHARED_ROOM, prompt="Watch")
    assert other_list["event_sources"] == []
    assert other_sub["status"] == "error"
    assert "unavailable" in other_sub["message"]

    need_oauth = await env.subscribe(prompt="Watch")
    assert (need_oauth["status"], need_oauth["oauth_connection_required"], need_oauth["connect_url"]) == (
        "error",
        True,
        "https://example.test/connect/slack",
    )

    env.source.connected_users.add(_OWNER)
    created = await env.subscribe("sl_1", prompt="Summarize Slack ping", match={"channel_id": ["C1", "C2"]})
    override_created = await env.subscribe(
        "sl_room",
        kind="mention",
        prompt="Post in room",
        target_thread_id="room",
        once=True,
        reopen_on_fire=False,
    )
    assert created["status"] == "ok", created
    target = created["trigger"]["target"]
    assert (
        created["trigger"]["once"],
        target["new_thread"],
        target["thread_key_from_event"],
        target["reopen_on_fire"],
    ) == (False, True, True, True)
    assert created["trigger"]["source"] == {
        "source_type": "external_event",
        "source_id": "slack_private",
        "kind": "message",
        "match": {"channel_id": ["C1", "C2"]},
    }
    assert "binding" not in json.dumps(created)
    assert "U_ALICE" not in json.dumps(created)
    override_target = override_created["trigger"]["target"]
    assert (
        override_created["trigger"]["once"],
        override_target["new_thread"],
        override_target["thread_key_from_event"],
        override_target["reopen_on_fire"],
    ) == (True, False, False, False)

    stored = env.store.get_trigger("sl_1")
    assert stored is not None
    assert isinstance(stored.source, ExternalEventSourceSpec)
    assert stored.source.binding == {"team_id": "T1", "slack_user_id": "U_ALICE"}
    assert env.source.validate_calls[-1][0].target_room_state is not None
    assert env.source.validate_calls[-1][0].credentials_manager is not None

    # Update passes a read-only MappingProxyType copy of binding (TypeError on in-place mutation) AND ignores forged returns.
    updated = await env.call("update", trigger_id="sl_1", match={"channel_id": ["C3"]})
    updated_prompt = await env.call("update", trigger_id="sl_1", prompt="Updated prompt")
    bad_update = await env.call("update", trigger_id="sl_1", match={"bogus": "x"})
    assert (updated["status"], updated_prompt["status"], bad_update["status"]) == ("ok", "ok", "error")
    assert env.source.mutation_blocked is True
    assert updated["trigger"]["source"]["match"] == {"channel_id": ["C3"]}
    assert "binding" not in json.dumps(updated)
    reloaded = env.store.get_trigger("sl_1")
    assert reloaded is not None
    assert isinstance(reloaded.source, ExternalEventSourceSpec)
    assert (reloaded.source.binding, reloaded.source.match, reloaded.source.source_origin) == (
        {"team_id": "T1", "slack_user_id": "U_ALICE"},
        {"channel_id": ["C3"]},
        "registered",
    )


@pytest.mark.asyncio
async def test_triggers_tool_registered_event_source_paused_test_history_and_watch_guard(tmp_path: Path) -> None:
    """Registered EventSource list paused_reason, dry-run test, calling-room history gating, and watch-turn guard."""
    env = _seam_env(tmp_path, connected_users={_OWNER})

    created = await env.subscribe("sl_1", prompt="Summarize Slack ping", match={"channel_id": ["C3"]})
    active_list = await env.call("list")
    assert created["status"] == "ok"
    assert active_list["reactive_triggers"][0]["paused_reason"] is None
    assert "binding" not in json.dumps(active_list)

    env.room_members[_PRIVATE_ROOM] = [_OWNER, _OTHER, "@mindroom_research:localhost"]
    assert (await env.call("list"))["reactive_triggers"] == []
    env.room_members[_PRIVATE_ROOM] = [_OWNER, "@mindroom_research:localhost"]

    dry_hit = await env.call("test", trigger_id="sl_1", sample_data={"channel_id": "C3"})
    dry_miss = await env.call("test", trigger_id="sl_1", sample_data={"channel_id": "C9"})
    assert (dry_hit["matched"], dry_hit["would_fire"], dry_miss["matched"], dry_miss["would_fire"]) == (
        True,
        True,
        False,
        False,
    )

    rule = env.store.get_trigger("sl_1")
    assert rule is not None
    assert env.store.enqueue_firing(
        "sl_1",
        "sl-ev-1",
        _ext_event(
            "slack_private",
            "sl-ev-1",
            actor="U_COWORKER",
            text="Private Slack DM about acquisition",
            data={"channel_id": "C3"},
        ),
        expected_rule_uid=rule.rule_uid,
    )
    firing_id = env.store.list_firings(trigger_id="sl_1")[0].id
    assert env.store.claim_firing(firing_id, now=1_001.0, triage_reason="Mentions secret acquisition deal") == "claimed"

    priv_hist = await env.call("history", trigger_id="sl_1")
    assert priv_hist["firings"][0]["event"]["text"] == "Private Slack DM about acquisition"
    assert priv_hist["firings"][0]["triage_reason"] == "Mentions secret acquisition deal"

    shared_scoped = await env.call("history", room_id=_SHARED_ROOM, trigger_id="sl_1")
    shared_unscoped = await env.call("history", room_id=_SHARED_ROOM)
    assert (shared_scoped["status"], shared_unscoped["count"]) == ("error", 0)

    admin_list = await env.admin_call("list")
    admin_hist_scoped = await env.admin_call("history", trigger_id="sl_1")
    admin_hist_unscoped = await env.admin_call("history")
    admin_test = await env.admin_call("test", trigger_id="sl_1")
    assert (
        admin_list["reactive_triggers"],
        admin_hist_scoped["status"],
        admin_hist_unscoped["count"],
        admin_test["status"],
    ) == ([], "error", 0, "error")
    assert "sl_1" not in json.dumps(admin_list)
    assert "paused_reason" not in json.dumps(admin_list)
    assert "acquisition" not in json.dumps(admin_hist_unscoped)

    restrictions = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
    for action in sorted(_WRITE_ALLOWED_PARAMS):
        res = await env.call(action, restrictions=restrictions)
        assert (res["status"], res["message"]) == ("error", "Ask me in a new message to change your triggers.")
    assert (await env.call("list", restrictions=restrictions))["status"] == "ok"
    assert (await env.call("history", restrictions=restrictions, trigger_id="sl_1"))["status"] == "ok"
    assert (await env.call("test", restrictions=restrictions, trigger_id="sl_1"))["status"] == "ok"
    assert (await env.call("delete", trigger_id="sl_1"))["status"] == "ok"


@pytest.mark.asyncio
async def test_watch_turn_mutation_refusal_precedes_parameter_validation(tmp_path: Path) -> None:
    """Invalid actions and stray arguments do not bypass capability enforcement."""
    env = _seam_env(tmp_path)
    restrictions = TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
    for action in ("delete", "bogus"):
        assert await env.call(action, repo="org/repo", restrictions=restrictions) == {
            "status": "error",
            "tool": "triggers",
            "message": "Ask me in a new message to change your triggers.",
        }


@pytest.mark.parametrize(("thread_id", "per_fire_root"), [("$existing", False), (None, True), (None, False)])
def test_dispatch_stamps_github_watch_authority_only_for_yaml_github(
    tmp_path: Path,
    thread_id: str | None,
    per_fire_root: bool,
) -> None:
    """GitHub authority requires a recorded verification kind and unambiguous live YAML configuration."""
    config, paths = _make_config(tmp_path)
    registry = EventSourceRegistry(lambda: config, AsyncMock())
    registry.register(_SimpleSource(), owner_plugin="acme")
    webhook_env_name = "TEST_WEBHOOK"
    github = GitHubEventSourceConfig(secret_env=webhook_env_name, allowed_repos=["org/repo"], subscribers=[_OWNER])
    config.triggers.event_sources.update(
        {
            "gh": github,
            "revoked": github.model_copy(update={"subscribers": [_OTHER]}),
            "hmac": HmacEventSourceConfig(secret_env=webhook_env_name, subscribers=[_OWNER]),
            "ed25519": Ed25519EventSourceConfig(public_key=_SAMPLE_PUBLIC_KEY, subscribers=[_OWNER]),
            # A later config publication collides with the already registered source.
            "acme_builds": github,
        },
    )
    for source_id, origin, verified_as, scoped in (
        ("gh", "yaml", "github", True),
        ("gh", "yaml", None, False),
        ("revoked", "yaml", "github", False),
        ("hmac", "yaml", "hmac", False),
        ("ed25519", "yaml", "ed25519", False),
        ("acme_builds", "registered", None, False),
        ("acme_builds", "yaml", "github", False),
    ):
        rule = _make_rule(
            source_id=source_id,
            source_origin=origin,
            target=TriggerTargetSpec(
                agent="research",
                room_id=_ROOM_B,
                thread_id=thread_id,
                new_thread=per_fire_root,
                prompt="Handle event.",
            ),
        )
        content, provenance = _build_dispatch_content(
            rule=rule,
            firing=_make_firing(rule, _ext_event(source_id, "delivery", verified_source_kind=verified_as)),
            triage_reason=None,
            thread_event_id=thread_id,
            latest_thread_event_id=thread_id,
            per_fire_root=per_fire_root,
            config=config,
            runtime_paths=paths,
            event_sources=registry,
        )
        content = stamped(content, provenance)
        assert content[HOOK_SOURCE_KEY] == f"event_source:{source_id}"
        assert TURN_RESTRICTIONS_KEY in content
        restrictions = turn_restrictions_from_trusted_content(content)
        assert restrictions.denied == {AUTOMATION_WRITE_CAPABILITY}
        assert restrictions.github_pr_scope == (
            GitHubPRScope(
                source_id=source_id,
                requester_id=_OWNER,
                agent_name="research",
                room_id=_ROOM_B,
                thread_id=thread_id,
                allowed_repos_digest=github_allowed_repos_digest(["org/repo"]),
            )
            if scoped
            else None
        )


@pytest.mark.asyncio
async def test_queued_hmac_firing_cannot_gain_github_authority_after_source_reload(tmp_path: Path) -> None:
    """The queued record, not a later config publication, names the verifier that authorized the event."""
    env = _seam_env(tmp_path)
    github = env.config.triggers.event_sources["github"]
    assert isinstance(github, GitHubEventSourceConfig)
    hmac_source = HmacEventSourceConfig(secret_env=github.secret_env, subscribers=[_OWNER])
    env.config.triggers.event_sources["shared"] = hmac_source
    rule = _make_rule(
        source_id="shared",
        source_origin="yaml",
        kind="push",
        target=TriggerTargetSpec(agent="research", room_id=_PRIVATE_ROOM, new_thread=True, prompt="Handle event."),
    )
    env.store.create_trigger(rule)
    event = _ext_event("shared", "delivery", kind="push", data={"repo": "org/app"})
    assert (
        fan_out_external_event(
            source_id="shared",
            source=hmac_source,
            event=event,
            store=env.store,
            config=env.config,
            runtime_paths=env.runtime_paths,
            now=1000.0,
        )
        == 1
    )
    (firing,) = env.store.list_due_firings(now=1000.0)
    assert firing.event.verified_source_kind == "hmac"
    assert firing.event.denied_capabilities == (AUTOMATION_WRITE_CAPABILITY,)
    env.config.triggers.event_sources["shared"] = github
    with (
        patch(
            "mindroom.reactive_triggers.dispatch.send_matrix_message",
            new=AsyncMock(return_value=DeliveredMatrixEvent(event_id="$wake", content_sent={})),
        ) as send,
    ):
        result = await dispatch_reactive_trigger(
            rule=rule,
            firing=firing,
            triage_reason=None,
            store=env.store,
            config=env.config,
            runtime_paths=env.runtime_paths,
            memberships=AgentReplyMembershipIndex(),
            target_bot=_bot(joined_rooms=(_PRIVATE_ROOM,)),
        )
    assert result.status == "delivered"
    content = stamped(send.await_args.args[2], send.await_args.kwargs["provenance"])
    assert content[HOOK_SOURCE_KEY] == "event_source:shared"
    assert TURN_RESTRICTIONS_KEY in content
    restrictions = turn_restrictions_from_trusted_content(content)
    assert restrictions == TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
    refused = await env.call("watch_pr", restrictions=restrictions, repo="org/app", number=1)
    assert refused["message"] == "Ask me in a new message to change your triggers."


@pytest.mark.asyncio
@pytest.mark.parametrize(("webhook_id", "expected_hook"), [("gh", "github_pr:gh"), (None, "github_pr:poll")])
async def test_pr_dispatch_is_a_leaf_turn(tmp_path: Path, webhook_id: str | None, expected_hook: str) -> None:
    """The provenance stamped on PR deliveries prevents every subsequent trigger mutation."""
    env = _seam_env(tmp_path)
    rule = _make_rule().model_copy(
        update={"source": GitHubPRSourceSpec(repo="org/repo", number=7, webhook_source_id=webhook_id)},
    )
    event = TriggerEvent(
        source_type="github_pr",
        source_id="org/repo#7",
        kind="pr.ci_passed",
        event_id="pr7",
        timestamp=1000,
    )
    content, provenance = _build_dispatch_content(
        rule=rule,
        firing=_make_firing(rule, event),
        triage_reason=None,
        thread_event_id="$root",
        latest_thread_event_id="$latest",
        per_fire_root=False,
        config=env.config,
        runtime_paths=env.runtime_paths,
    )
    content = stamped(content, provenance)
    assert content[HOOK_SOURCE_KEY] == expected_hook
    assert TURN_RESTRICTIONS_KEY in content
    restrictions = turn_restrictions_from_trusted_content(content)
    assert restrictions == TurnRestrictions(denied=frozenset({AUTOMATION_WRITE_CAPABILITY}))
    res = await env.call("watch_pr", restrictions=restrictions, repo="org/repo", number=7)
    assert (res["status"], res["message"]) == ("error", "Ask me in a new message to change your triggers.")


def test_event_source_descriptor_default_max_fires_validation() -> None:
    """EventSourceDescriptor validates default_max_fires_per_hour >= 1 (and rejects booleans and floats)."""
    assert EventSourceDescriptor(source_id="ok", description="Ok").default_max_fires_per_hour is None
    assert (
        EventSourceDescriptor(
            source_id="ok",
            description="Ok",
            default_max_fires_per_hour=60,
        ).default_max_fires_per_hour
        == 60
    )
    bad_limits: tuple[Any, ...] = (0, -5, True, False, 1.5)
    for bad in bad_limits:
        with pytest.raises(ValueError, match="default_max_fires_per_hour"):
            EventSourceDescriptor(source_id="ok", description="Ok", default_max_fires_per_hour=bad)
    with pytest.raises(ValidationError, match="binding is only allowed"):
        ExternalEventSourceSpec(source_id="ok", kind="ping", binding={"secret": "x"}, source_origin="yaml")


@pytest.mark.asyncio
async def test_registered_source_admin_visibility_and_unregistered_hiding(tmp_path: Path) -> None:
    """Exhaustive non-owner admin visibility & hidden-vs-absent error parity before and after unregistering."""
    env = _seam_env(tmp_path, connected_users={_OWNER})
    env.registry.register(
        FakeEventSource(
            "public_alerts",
            allowed_kinds=("alert",),
            delivery_decision=EventSourceAccessDenial(reason="owner-only pause detail"),
        ),
    )

    assert (await env.subscribe("owner_priv", prompt="Private watch"))["status"] == "ok"
    assert (await env.subscribe("owner_pub", source_id="public_alerts", kind="alert", prompt="Public alert"))[
        "status"
    ] == "ok"

    owner_rotate = await env.call("rotate_key", trigger_id="owner_priv", public_key=_SAMPLE_PUBLIC_KEY)
    assert (owner_rotate["status"], owner_rotate["message"]) == (
        "error",
        "Key rotation applies only to direct signed external triggers.",
    )

    admin_actions: tuple[tuple[str, dict[str, Any], str], ...] = (
        ("rotate_key", {"public_key": _SAMPLE_PUBLIC_KEY}, "external trigger not found: {tid}"),
        ("history", {}, "Reactive trigger not found: {tid}"),
        ("test", {}, "Reactive trigger not found: {tid}"),
        ("update", {"prompt": "Hijack"}, "Reactive trigger not found: {tid}"),
        ("set_enabled", {"enabled": False}, "external trigger not found: {tid}"),
        ("delete", {}, "external trigger not found: {tid}"),
    )

    async def _assert_admin_hidden_parity() -> dict[str, Any]:
        listed = await env.admin_call("list")
        assert "owner_priv" not in {t["trigger_id"] for t in listed["reactive_triggers"]}
        for action, extra, expected in admin_actions:
            hidden = await env.admin_call(action, trigger_id="owner_priv", **extra)
            absent = await env.admin_call(action, trigger_id="absent_trigger", **extra)
            assert (hidden["status"], hidden["message"]) == ("error", expected.format(tid="owner_priv"))
            assert (absent["status"], absent["message"]) == ("error", expected.format(tid="absent_trigger"))
            assert "Private watch" not in json.dumps(hidden)
        reloaded = env.store.get_trigger("owner_priv")
        assert reloaded is not None
        assert reloaded.enabled is True
        return listed

    admin_list = await _assert_admin_hidden_parity()
    listed_by_id = {t["trigger_id"]: t for t in admin_list["reactive_triggers"]}
    assert "owner_pub" in listed_by_id
    assert "paused_reason" not in listed_by_id["owner_pub"]
    assert "owner-only pause detail" not in json.dumps(admin_list)

    # Admin can still manage visible public triggers.
    assert (await env.admin_call("set_enabled", trigger_id="owner_pub", enabled=False))["status"] == "ok"
    assert (await env.admin_call("set_enabled", trigger_id="owner_pub", enabled=True))["status"] == "ok"
    assert (await env.admin_call("delete", trigger_id="owner_pub"))["status"] == "ok"
    assert env.store.get_trigger("owner_pub") is None

    # After unregistering slack_private, non-owner admin STILL gets exact absent-trigger error parity on every action.
    assert env.registry.unregister("slack_private", env.emitter.token) is True
    await _assert_admin_hidden_parity()


@pytest.mark.asyncio
async def test_admin_cannot_discover_or_delete_another_owners_unreadable_watch(tmp_path: Path) -> None:
    """An unreadable watch must remain hidden from non-owners, even trigger admins."""
    env = _seam_env(tmp_path, connected_users={_OWNER, _ADMIN})
    assert (await env.subscribe("owner_priv"))["status"] == "ok"
    with closing(sqlite3.connect(env.store.db_path)) as conn, conn:
        conn.execute("UPDATE reactive_triggers SET spec_json = '{' WHERE trigger_id = 'owner_priv'")

    assert (await env.call("list"))["unreadable_trigger_ids"] == ["owner_priv"]
    listed = await env.admin_call("list")
    assert listed["status"] == "ok"
    assert listed["triggers"] == []
    assert "unreadable_trigger_ids" not in listed

    hidden = await env.admin_call("delete", trigger_id="owner_priv")
    absent = await env.admin_call("delete", trigger_id="absent_trigger")
    assert absent["status"] == "error"
    assert hidden == {**absent, "message": absent["message"].replace("absent_trigger", "owner_priv")}
    assert env.store.get_trigger_row_identity("owner_priv") is not None


@pytest.mark.asyncio
async def test_registered_source_history_redaction_and_per_event_checks(tmp_path: Path) -> None:
    """check_history_access runs per firing event (caching only room state) and redacts denied firings."""
    env = _seam_env(tmp_path, connected_users={_OWNER, _ADMIN})
    env.source.visible_to.add(_ADMIN)

    def _enqueue(trigger_id: str, dedupe_key: str, ev_id: str, text: str, ts: float) -> None:
        rule = env.store.get_trigger(trigger_id)
        assert rule is not None
        assert env.store.enqueue_firing(
            trigger_id,
            dedupe_key,
            _ext_event("slack_private", ev_id, timestamp=ts, text=text),
            expected_rule_uid=rule.rule_uid,
        )

    # Non-admin owner: firing 1 allowed, firing 2 denied on the same rule.
    env.source.denied_event_ids.update({"owner-deny", "admin-ev-deny"})
    assert (await env.subscribe("owner_priv"))["status"] == "ok"
    _enqueue("owner_priv", "T1:C3:100.0", "owner-allow", "Allowed owner msg", 1_000.0)
    _enqueue("owner_priv", "T1:C3:100.1", "owner-deny", "Denied owner msg", 1_001.0)
    env.source.history_contexts.clear()
    env.client.room_get_state.reset_mock()
    owner_hist = await env.call("history", trigger_id="owner_priv")
    assert (owner_hist["count"], owner_hist["firings"][0]["event"]["event_id"]) == (1, "owner-allow")
    assert [ev.event_id if ev is not None else None for _, ev in env.source.history_contexts] == [
        None,
        "owner-deny",
        "owner-allow",
    ]
    assert env.client.room_get_state.await_count == 1

    # Admin owner on the SAME rule with TWO firings: firing 1 allowed (payload kept), firing 2 denied (redacted).
    env.room_members[_PRIVATE_ROOM] = [_ADMIN, "@mindroom_research:localhost"]
    assert (await env.subscribe("admin_priv", requester_id=_ADMIN, prompt="Admin private watch"))["status"] == "ok"
    _enqueue("admin_priv", "T_TEAM:C_ALLOWED:1700000.001", "admin-ev-allow", "Allowed admin DM", 2_000.0)
    _enqueue("admin_priv", "T_TEAM:C_SECRET:1700000.002", "admin-ev-deny", "Top secret denied DM", 2_001.0)
    firings_by_dedupe = {f.dedupe_key: f for f in env.store.list_firings(trigger_id="admin_priv")}
    assert env.store.mark_skipped(firings_by_dedupe["T_TEAM:C_ALLOWED:1700000.001"].id, "allowable note")
    assert env.store.mark_skipped(firings_by_dedupe["T_TEAM:C_SECRET:1700000.002"].id, "another person is in this room")
    env.source.history_contexts.clear()
    env.client.room_get_state.reset_mock()

    mixed_hist = await env.call("history", requester_id=_ADMIN, trigger_id="admin_priv")
    assert mixed_hist["count"] == 2
    assert [ev.event_id if ev is not None else None for _, ev in env.source.history_contexts] == [
        None,
        "admin-ev-deny",
        "admin-ev-allow",
    ]
    assert env.client.room_get_state.await_count == 1
    rows_by_id = {row["id"]: row for row in mixed_hist["firings"]}
    allowed_row = rows_by_id[firings_by_dedupe["T_TEAM:C_ALLOWED:1700000.001"].id]
    denied_row = rows_by_id[firings_by_dedupe["T_TEAM:C_SECRET:1700000.002"].id]
    assert (
        allowed_row["event"]["event_id"],
        allowed_row["event"]["text"],
        allowed_row["dedupe_key"],
        allowed_row["error_message"],
    ) == ("admin-ev-allow", "Allowed admin DM", "T_TEAM:C_ALLOWED:1700000.001", "allowable note")
    _assert_redacted(denied_row, "another person is in this room", "T_TEAM:C_SECRET", "Top secret")

    # The same admin in a shared room cannot even learn that the trigger exists.
    shared_hist = await env.call("history", requester_id=_ADMIN, room_id=_SHARED_ROOM, trigger_id="admin_priv")
    assert (shared_hist["status"], shared_hist["message"]) == ("error", "Reactive trigger not found: admin_priv")


@pytest.mark.asyncio
async def test_registered_and_yaml_external_sources_are_strictly_isolated(tmp_path: Path) -> None:
    """YAML webhooks never match/authorize registered rules, _emit_event never matches YAML rules, and subscribe fails closed on conflicts."""
    gh_cfg = GitHubEventSourceConfig(
        kind="github",
        secret_env="GH_SECRET",  # noqa: S106
        allowed_repos=["org/app"],
        allowed_events=["push"],
        subscribers=[_OWNER],
    )
    config, runtime_paths = _make_config(tmp_path, event_sources={"shared_id": gh_cfg})
    store = ReactiveTriggerStore(runtime_paths)

    shared_rule = functools.partial(_make_rule, source_id="shared_id", kind="push", match={"repo": "org/app"})
    reg_rule = shared_rule(trigger_id="reg_rule", source_origin="registered")
    yaml_rule = shared_rule(trigger_id="yaml_rule", source_origin="yaml")
    store.create_trigger(reg_rule)
    store.create_trigger(yaml_rule)

    event = _ext_event("shared_id", "ev-1", kind="push", data={"repo": "org/app"})

    # YAML webhook fan-out must match ONLY yaml_rule, NEVER reg_rule.
    enqueued = fan_out_external_event(
        source_id="shared_id",
        source=gh_cfg,
        event=event,
        store=store,
        config=config,
        runtime_paths=runtime_paths,
        now=1_000.0,
    )
    assert enqueued == 1
    assert len(store.list_firings(trigger_id="yaml_rule")) == 1
    assert store.list_firings(trigger_id="reg_rule") == []

    # Even with an empty EventSourceRegistry (registered source absent), dispatch NEVER falls back to YAML config.
    empty_registry = EventSourceRegistry(lambda: config, AsyncMock(return_value=0))
    assert (
        check_external_event_source_access(
            owner_user_id=_OWNER,
            source_spec=reg_rule.source,  # type: ignore[arg-type]
            event=event,
            config=config,
            runtime_paths=runtime_paths,
        )
        == "source_removed"
    )
    reg_dispatch_check = await check_reactive_source_access(
        rule=reg_rule,
        event=event,
        source_bot=None,
        config=config,
        runtime_paths=runtime_paths,
        memberships=AgentReplyMembershipIndex(),
        event_sources=empty_registry,
    )
    assert reg_dispatch_check == DispatchResult(status="skipped", reason="source_removed")

    # Service _emit_event matches ONLY source_origin=="registered" rules, NEVER source_origin=="yaml" rules.
    config_no_yaml, runtime_paths2 = _make_config(tmp_path / "svc")
    store2 = ReactiveTriggerStore(runtime_paths2)
    store2.create_trigger(reg_rule)
    store2.create_trigger(yaml_rule)
    service = ReactiveTriggerService(
        config_provider=lambda: config_no_yaml,
        runtime_paths=runtime_paths2,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=store2,
    )
    emitter = service.event_sources.register(FakeEventSource("shared_id"))
    assert await emitter.emit(kind="push", event_id="ev-2", data={"repo": "org/app"}) == 1
    assert len(store2.list_firings(trigger_id="reg_rule")) == 1
    assert store2.list_firings(trigger_id="yaml_rule") == []

    # If a source_id appears in BOTH YAML event_sources and EventSourceRegistry, subscribe_event fails closed.
    env = _seam_env(tmp_path / "conflict", connected_users={_OWNER})
    env.config.triggers.event_sources["slack_private"] = gh_cfg
    assert env.registry.get("slack_private") is not None
    conflict_res = await env.subscribe(prompt="Watch")
    assert conflict_res["status"] == "error"
    assert "conflict" in conflict_res["message"].lower()


@pytest.mark.asyncio
async def test_dynamic_descriptor_private_room_only_persisted_and_hides_trigger_in_tool(tmp_path: Path) -> None:
    """Descriptor-level private_room_only=True is persisted across subscribe/update and hides the rule from non-owners."""
    env = _seam_env(tmp_path, connected_users={_OWNER})
    env.registry.register(
        FakeEventSource(
            "dyn_private",
            allowed_kinds=("alert",),
            private_room_only=False,
            descriptor_private_room_only=True,
        ),
    )

    created = await env.subscribe(
        "dyn_priv_1",
        source_id="dyn_private",
        kind="alert",
        match={"env": "prod"},
        prompt="Secret dynamic alert",
    )
    updated = await env.call("update", trigger_id="dyn_priv_1", match={"env": "staging"})
    assert (created["status"], updated["status"]) == ("ok", "ok")
    stored = env.store.get_trigger("dyn_priv_1")
    assert stored is not None
    assert isinstance(stored.source, ExternalEventSourceSpec)
    assert stored.source.private_room_only is True

    admin_list = await env.admin_call("list")
    admin_disable = await env.admin_call("set_enabled", trigger_id="dyn_priv_1", enabled=False)
    admin_delete = await env.admin_call("delete", trigger_id="dyn_priv_1")
    assert "dyn_priv_1" not in {t["trigger_id"] for t in admin_list["reactive_triggers"]}
    assert (admin_disable["status"], admin_delete["status"]) == ("error", "error")


@pytest.mark.asyncio
async def test_broken_plugin_hooks_do_not_crash_triggers_list(tmp_path: Path) -> None:
    """Raising describe_for_user / check_delivery_access hooks are isolated during triggers(action='list')."""
    env = _seam_env(tmp_path, connected_users={_OWNER})
    env.registry.register(FakeEventSource("broken_describe", describe_error=RuntimeError("describe crashed")))
    env.registry.register(
        FakeEventSource("broken_access", allowed_kinds=("alert",), delivery_error=RuntimeError("access crashed")),
    )

    sub = await env.subscribe("broken_access_rule", source_id="broken_access", kind="alert", prompt="Handle alert")
    assert sub["status"] == "ok"
    listed = await env.call("list")

    assert listed["status"] == "ok"
    source_ids = {item["source_id"] for item in listed["event_sources"]}
    assert "broken_describe" not in source_ids
    assert {"slack_private", "broken_access"} <= source_ids
    by_id = {t["trigger_id"]: t for t in listed["reactive_triggers"]}
    assert by_id["broken_access_rule"]["paused_reason"] == "source_error"


@pytest.mark.asyncio
async def test_dry_run_test_unavailable_registered_source_errors_without_yaml_fallback_or_triage(
    tmp_path: Path,
) -> None:
    """Dry-run test on an unregistered plugin source reports unavailable and never falls back to YAML matching or triage."""
    env = _seam_env(tmp_path, connected_users={_OWNER})
    emitter = env.registry.register(
        FakeEventSource("plugin_alerts", allowed_kinds=("alert",), match_fields=("severity",)),
    )
    created = await env.subscribe(
        "plugin_alert_rule",
        source_id="plugin_alerts",
        kind="alert",
        match={"severity": "high"},
        triage_instructions="Only wake for urgent alerts.",
        prompt="Handle alert",
    )
    assert created["status"] == "ok", created

    assert env.registry.unregister("plugin_alerts", emitter.token) is True
    triage_mock = AsyncMock(return_value=TriageOutcome(act=True, reason="llm"))
    with patch("mindroom.custom_tools.triggers.evaluate_triage", new=triage_mock):
        res = await env.call("test", trigger_id="plugin_alert_rule", sample_data={"severity": "high"})
    assert res["status"] == "error"
    assert "unavailable" in res["message"].lower()
    assert "plugin_alerts" in res["message"]
    assert res.get("would_fire") is not True
    assert triage_mock.await_count == 0


@pytest.mark.asyncio
async def test_shared_room_hides_rule_after_descriptor_only_plugin_reload(tmp_path: Path) -> None:
    """A reloaded descriptor can make an existing public rule private without changing its saved spec."""
    env = _seam_env(tmp_path)
    source_id = "example_alerts"

    async def shared_call(action: str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        return await env.call(action, room_id=_SHARED_ROOM, **kwargs)

    args = {"source_id": source_id, "kind": "alert", "prompt": "Watch"}
    invalid_requests = ({"prompt": "x" * 4_001}, {"new_thread": True, "target_thread_id": "$example"})
    unavailable = {"status": "error", "tool": "triggers", "message": f"Event source {source_id!r} is unavailable."}
    for overrides in invalid_requests:
        assert await shared_call("subscribe_event", **(args | overrides)) == unavailable

    source = FakeEventSource(source_id, allowed_kinds=("alert",))
    env.registry.register(source, owner_plugin="example")
    created = await shared_call("subscribe_event", **args)
    assert created["status"] == "ok", created
    trigger_id = created["trigger"]["trigger_id"]
    assert [row["trigger_id"] for row in (await shared_call("list"))["reactive_triggers"]] == [trigger_id]
    with patch.object(source, "describe_for_user", wraps=source.describe_for_user) as describe:
        updated = await shared_call("update", trigger_id=trigger_id, match={"label": "example"})
        assert updated["status"] == "ok", updated
        describe.assert_awaited_once()
    before = env.store.get_trigger(trigger_id)
    assert before is not None
    assert isinstance(before.source, ExternalEventSourceSpec)
    assert not before.source.private_room_only

    private = FakeEventSource(source_id, allowed_kinds=("alert",), descriptor_private_room_only=True)
    env.registry.register(private, owner_plugin="example")
    assert (await shared_call("list"))["reactive_triggers"] == []
    for overrides in ({}, *invalid_requests):
        assert await shared_call("subscribe_event", **(args | overrides)) == unavailable
    for action, kwargs in (
        ("history", {}),
        ("test", {}),
        ("update", {"match": {"label": "example"}}),
        ("set_enabled", {"enabled": False}),
        ("delete", {}),
        ("rotate_key", {"public_key": "unused"}),
    ):
        absent = await shared_call(action, trigger_id="absent", **kwargs)
        denied = await shared_call(action, trigger_id=trigger_id, **kwargs)
        assert absent["status"] == "error"
        assert denied == {**absent, "message": absent["message"].replace("absent", trigger_id)}
    assert private.match_calls == private.delivery_contexts == []
    assert env.store.get_trigger(trigger_id) == before


_NOTICE_SCOPE = {"owner_user_id": _OWNER, "room_id": _PRIVATE_ROOM, "event_id": "build-42"}


def _notice_poster(user: str, device: str, joined: set[str]) -> SimpleNamespace:
    client = AsyncMock(user_id=user, device_id=device, olm=SimpleNamespace(device_id=device))
    client.rooms = {_PRIVATE_ROOM: nio.MatrixRoom(_PRIVATE_ROOM, user, encrypted=True)}

    def room_get_state_event(room_id: str, event_type: str, state_key: str = "") -> object:
        if event_type == "m.room.encryption":
            if client.rooms[room_id].encrypted:
                return nio.RoomGetStateEventResponse(
                    {"algorithm": "m.megolm.v1.aes-sha2"},
                    event_type,
                    state_key,
                    room_id,
                )
            return nio.RoomGetStateEventError("Not encrypted", "M_NOT_FOUND", room_id=room_id)
        return joined_member_state_response(room_id, event_type, state_key, joined_users=joined)

    client.room_get_state_event.side_effect = room_get_state_event
    gate = ResponseAdmissionGate()

    async def wait_for_admission() -> bool:
        await gate.wait_until_open()
        return True

    return SimpleNamespace(
        running=True,
        client=client,
        latest_thread_event_id_if_needed=AsyncMock(return_value="$latest"),
        new_work_admission_fence=functools.partial(admitted_response_decision, gate, wait_for_admission),
        gate=gate,
    )


@dataclass
class _NoticeWorld:
    config: Config
    paths: RuntimePaths
    bots: dict[str, Any]
    poster: SimpleNamespace
    joined: set[str]
    accepted: dict[tuple[str, str, str, str, str], dict[str, Any]]

    def service(self) -> tuple[ReactiveTriggerService, EventSourceEmitter]:
        service = ReactiveTriggerService(
            runtime_paths=self.paths,
            config_provider=lambda: self.config,
            bots=lambda: self.bots,
            memberships=AgentReplyMembershipIndex(),
        )
        source = _SimpleSource()
        source.denied_capabilities = frozenset({"test.notice-denial"})
        source.check_delivery_access = AsyncMock(side_effect=AssertionError("not a subscription delivery"))
        return service, service.event_sources.register(source, owner_plugin="acme")


@pytest.fixture
def notice_world(tmp_path: Path) -> _NoticeWorld:
    """Use real delivery and ledger paths with a transaction-deduplicating homeserver at the nio boundary."""
    config, paths = _make_config(tmp_path, reactive_enabled=False, aliases={_OWNER: [_OWNER_ALIAS]})
    state = MatrixState()
    state.add_room("private", _PRIVATE_ROOM, "#private:localhost", "Private")
    save_matrix_state(state, paths)
    joined = {_OWNER_ALIAS}
    poster = _notice_poster("@notice_poster:localhost", "DEVICE", joined)
    accepted: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    async def room_send(*, tx_id: str, content: dict[str, Any], **kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        assert poster.gate.in_flight_response_count == 1
        assert kwargs["ignore_unverified_devices"]
        assert kwargs["message_type"] == "m.room.message"
        assert tx_id.startswith("es_notice_")
        room_id = kwargs["room_id"]
        wire_type = "m.room.encrypted" if poster.client.rooms[room_id].encrypted else kwargs["message_type"]
        accepted.setdefault((poster.client.user_id, poster.client.device_id, room_id, wire_type, tx_id), content)
        await asyncio.sleep(0)  # Allow competing callers to reach the per-key lock.
        return nio.RoomSendResponse(f"${tx_id}", kwargs["room_id"])

    poster.client.room_send.side_effect = room_send
    return _NoticeWorld(config, paths, {ROUTER_AGENT_NAME: poster}, poster, joined, accepted)


@pytest.mark.asyncio
async def test_notice_lock_rejects_revoked_emitter_before_reporting_contention(notice_world: _NoticeWorld) -> None:
    """A held notice key does not make revocation retryable."""
    service, revoked = notice_world.service()
    replacement = service.event_sources.register(_SimpleSource(), owner_plugin="acme")
    lock = EventSourceNoticeLock()
    async with lock.for_emitter(replacement):
        with pytest.raises(EventSourceInactiveError):
            async with lock.for_emitter(revoked):
                pytest.fail("Revoked emitter acquired the notice lock")


@pytest.mark.asyncio
async def test_notice_is_neutral_and_identical_concurrent_calls_share_one_delivery(notice_world: _NoticeWorld) -> None:
    """Equivalent IDs and canonical JSON coalesce without a subscription or any target agent."""
    service, emitter = notice_world.service()
    poster = notice_world.poster
    other = service.event_sources.register(FakeEventSource("other"), owner_plugin="other")
    text = " **Build finished** @alice:localhost "
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text=text, thread_id="$root")
    first, second = await asyncio.gather(
        send(content={"com.example.card": {"b": 1, "a": 2}}),
        send(owner_user_id=_OWNER_ALIAS, room_id="private", content={"com.example.card": {"a": 2, "b": 1}}),
    )
    assert first == second
    assert not service._notice_locks
    poster.client.room_send.assert_awaited_once()
    poster.client._send.assert_not_awaited()  # No unencrypted bypass in an encrypted room.
    poster.latest_thread_event_id_if_needed.assert_awaited_once_with(_PRIVATE_ROOM, "$root")
    (content,) = notice_world.accepted.values()
    assert (content["msgtype"], content["body"], content["m.mentions"]) == ("m.notice", text, {})
    assert {"format", "formatted_body"}.isdisjoint(content)
    assert content[SKIP_MENTIONS_KEY] is content[EXACT_MENTIONS_KEY] is True
    assert content[EVENT_SOURCE_NOTICE_KEY] is True
    assert content[HOOK_SOURCE_KEY] == "event_source:acme_builds"
    assert content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] == 1
    assert content["m.relates_to"]["m.in_reply_to"]["event_id"] == "$latest"
    assert turn_restrictions_from_trusted_content(content).denied == {AUTOMATION_WRITE_CAPABILITY, "test.notice-denial"}

    lookup = functools.partial(emitter.notice_receipt, **_NOTICE_SCOPE)
    receipt = await lookup(owner_user_id=_OWNER_ALIAS, room_id="#private:localhost")
    assert receipt == EventSourceNoticeReceipt(
        source_id=emitter.source_id,
        room_id=_PRIVATE_ROOM,
        event_id="build-42",
        state="delivered",
        matrix_event_id=first,
        created_at=receipt.created_at,
        updated_at=receipt.updated_at,
        retention_seconds=FIRING_RETENTION_SECONDS,
    )
    assert receipt.created_at is not None
    assert receipt.updated_at is not None
    assert receipt.created_at <= receipt.updated_at
    assert (await lookup(owner_user_id=_OTHER)).state == "unknown"
    assert (await lookup(room_id=_ROOM_B)).state == "unknown"
    assert (await other.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"
    poster.client.room_get_state_event.reset_mock()
    notice_world.bots.clear()
    assert await send(content={"com.example.card": {"a": 2, "b": 1}}) == first
    with pytest.raises(EventSourceNoticeError) as conflict:
        await send(text=text.strip(), content={"com.example.card": {"a": 2, "b": 1}})
    assert (conflict.value.reason, conflict.value.retry) == ("payload_conflict", False)
    poster.client.room_get_state_event.assert_not_awaited()
    poster.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_notice_crash_replay_pins_payload_and_sender_and_rechecks_owner(notice_world: _NoticeWorld) -> None:
    """After Matrix accepts but the receipt write fails, a restarted service must reuse the pending intent."""
    service, emitter = notice_world.service()
    store = service.store
    assert store is not None
    with (
        patch.object(store, "mark_event_source_notice_delivered", side_effect=sqlite3.OperationalError("write failed")),
        pytest.raises(EventSourceNoticeError) as error,
    ):
        await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice", thread_id="$root")
    assert (error.value.reason, error.value.retry) == ("store_unavailable", True)
    poster = notice_world.poster
    first_send = poster.client.room_send.await_args
    assert first_send is not None
    ((_, _, _, _, tx_id),) = notice_world.accepted
    poster.latest_thread_event_id_if_needed.return_value = "$new-latest"

    _, restarted = notice_world.service()
    send = functools.partial(restarted.deliver_notice, **_NOTICE_SCOPE, text="Notice", thread_id="$root")
    pending = await restarted.notice_receipt(**_NOTICE_SCOPE)
    assert (pending.state, pending.matrix_event_id) == ("pending", None)
    poster.client.device_id = "REPLACEMENT"
    fallback = _notice_poster("@fallback:localhost", "DEVICE", notice_world.joined)
    notice_world.bots["fallback"] = fallback
    with pytest.raises(EventSourceNoticeError) as error:
        await send()
    assert (error.value.reason, error.value.retry) == ("pinned_sender_unavailable", True)
    fallback.client.room_send.assert_not_awaited()
    poster.client.device_id = "DEVICE"
    notice_world.joined.clear()
    with pytest.raises(EventSourceNoticeError) as error:
        await send()
    assert (error.value.reason, error.value.retry) == ("owner_not_joined", False)
    poster.client.room_send.assert_awaited_once()

    notice_world.joined.add(_OWNER_ALIAS)
    assert await send() == f"${tx_id}"
    assert poster.client.room_send.await_args_list == [first_send, first_send]
    poster.latest_thread_event_id_if_needed.assert_awaited_once()
    assert len(notice_world.accepted) == 1
    assert (await restarted.notice_receipt(**_NOTICE_SCOPE)).matrix_event_id == f"${tx_id}"


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_synced", [True, False], ids=["synced", "stale-plaintext-cache"])
async def test_notice_replay_cannot_change_the_wire_event_type(
    notice_world: _NoticeWorld,
    *,
    cache_synced: bool,
) -> None:
    """A plaintext acceptance may not be replayed in the encrypted transaction namespace after a restart."""
    notice_world.poster.client.rooms[_PRIVATE_ROOM].encrypted = False
    service, emitter = notice_world.service()
    store = service.store
    assert store is not None
    with (
        patch.object(store, "mark_event_source_notice_delivered", side_effect=sqlite3.OperationalError),
        pytest.raises(EventSourceNoticeError, match="store_unavailable"),
    ):
        await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
    ((_, _, _, wire_type, _),) = notice_world.accepted
    assert wire_type == "m.room.message"

    client = notice_world.poster.client
    client.rooms[_PRIVATE_ROOM].encrypted = cache_synced
    previous_state_read = client.room_get_state_event.side_effect

    def state_after_enabling_encryption(room_id: str, event_type: str, state_key: str = "") -> object:
        if event_type == "m.room.encryption":
            return nio.RoomGetStateEventResponse({"algorithm": "m.megolm.v1.aes-sha2"}, event_type, state_key, room_id)
        return previous_state_read(room_id, event_type, state_key)

    client.room_get_state_event.side_effect = state_after_enabling_encryption
    _, restarted = notice_world.service()
    with pytest.raises(EventSourceNoticeError, match="send_failed") as error:
        await restarted.deliver_notice(**_NOTICE_SCOPE, text="Notice")
    assert error.value.retry
    notice_world.poster.client.room_send.assert_awaited_once()
    assert len(notice_world.accepted) == 1
    assert (await restarted.notice_receipt(**_NOTICE_SCOPE)).state == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True], ids=["fresh", "pending"])
async def test_notice_rechecks_aliases_after_retrying_reload(notice_world: _NoticeWorld, *, pending: bool) -> None:
    """Refuse during reload; after it, removing an owner's only joined alias denies both new sends and replays."""
    _, emitter = notice_world.service()
    poster = notice_world.poster
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice")
    if pending:
        with (
            patch.object(poster.client, "room_send", return_value=nio.RoomSendError("unavailable")),
            pytest.raises(EventSourceNoticeError, match="send_failed"),
        ):
            await send()
    gate = poster.gate
    gate.close()
    try:
        with pytest.raises(EventSourceNoticeError, match="send_failed") as deferred:
            await send()
        assert deferred.value.retry
        notice_world.config = notice_world.config.model_copy(update={"authorization": AuthorizationConfig()})
    finally:
        gate.reopen()
    with pytest.raises(EventSourceNoticeError) as error:
        await send()
    assert (error.value.reason, error.value.retry) == ("owner_not_joined", False)
    poster.client.room_send.assert_not_awaited()
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == ("pending" if pending else "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [False, True], ids=["closed-admission", "old-send-in-flight"])
async def test_notice_replay_in_replacement_lifespan_does_not_wait_for_reload(  # noqa: PLR0915 - Full reload lifecycle.
    notice_world: _NoticeWorld,
    tmp_path: Path,
    *,
    in_flight: bool,
) -> None:
    """The replacement can yield after a retryable refusal and then reconcile on the surviving poster."""
    service, _ = notice_world.service()
    probe = _plugin_probe()
    lifespans = PluginLifespans(notice_world.paths, lambda: notice_world.config, event_sources=service.event_sources)
    poster = notice_world.poster
    accept = poster.client.room_send.side_effect
    accepted = asyncio.Event()
    finish_send = asyncio.Event()
    old_send: asyncio.Task[str] | None = None

    async def delayed_acknowledgment(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        result = await accept(**kwargs)
        accepted.set()
        await finish_send.wait()
        return result

    async def replay_notice(emitter: EventSourceEmitter) -> None:
        assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "pending"
        with pytest.raises(EventSourceNoticeError, match="send_failed") as deferred:
            await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
        assert deferred.value.retry

    probe.replay_notice = replay_notice

    async def publish(version: int) -> None:
        _write_event_source_plugin(
            tmp_path,
            "acme",
            source_id="acme_builds",
            probe_name=probe.__name__,
            version=version,
            replay_notice=version == 2,
        )
        notice_world.config = _with_plugins(notice_world.config, notice_world.paths, "acme")
        publish_test_plugins(notice_world.config, notice_world.paths)
        await lifespans.apply_published()

    async def leave_pending(emitter: EventSourceEmitter) -> asyncio.Task[str] | None:
        send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice")
        if in_flight:
            # A plugin-only reload need not drain the poster. Keep the old call in its send until v2 yields.
            poster.client.room_send.side_effect = delayed_acknowledgment
            return asyncio.create_task(send())
        with (
            patch.object(poster.client, "room_send", return_value=nio.RoomSendError("unavailable")),
            pytest.raises(EventSourceNoticeError, match="send_failed"),
        ):
            await send()
        poster.gate.close()
        return None

    try:
        await publish(1)
        old_send = await leave_pending(probe.emitters[1])
        if old_send is not None:
            await asyncio.wait_for(accepted.wait(), timeout=5)

        await publish(2)
        assert ("start", 2) in probe.events
        assert ("stop", 1, "reload") in probe.events
        if old_send is not None:
            assert not old_send.done()
            poster.client.room_send.assert_awaited_once()
            finish_send.set()
            with pytest.raises(EventSourceInactiveError):
                await old_send
            # Acknowledgment arrived after revocation, but the original call still settles the accepted receipt.
            assert (await probe.emitters[2].notice_receipt(**_NOTICE_SCOPE)).state == "delivered"
        else:
            poster.client.room_send.assert_not_awaited()
            poster.gate.reopen()
        assert await probe.emitters[2].deliver_notice(**_NOTICE_SCOPE, text="Notice")
        assert (await probe.emitters[2].notice_receipt(**_NOTICE_SCOPE)).state == "delivered"
        poster.client.room_send.assert_awaited_once()
    finally:
        poster.gate.reopen()
        if old_send is not None:
            old_send.cancel()
            await asyncio.gather(old_send, return_exceptions=True)
        await lifespans.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_before_write", [True, False])
async def test_notice_revocation_fences_write_but_not_receipt_commit(
    notice_world: _NoticeWorld,
    *,
    revoke_before_write: bool,
) -> None:
    """A revoked emitter cannot start a Matrix write or hide an already accepted send from its replacement."""
    service, emitter = notice_world.service()
    registry = service.event_sources
    revoke = functools.partial(registry.unregister, emitter.source_id, emitter.token)
    resolve = client_delivery.resolve_room_encryption_outcome
    original_send = notice_world.poster.client.room_send.side_effect

    async def revoke_after_encryption_read(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        result = await resolve(*args, **kwargs)
        if revoke_before_write and kwargs["operation"] == "deliver_event_source_notice":
            assert revoke()
        return result

    async def revoke_after_accept(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        result = await original_send(**kwargs)
        assert revoke()
        return result

    if not revoke_before_write:
        notice_world.poster.client.room_send.side_effect = revoke_after_accept
    with (
        patch.object(client_delivery, "resolve_room_encryption_outcome", side_effect=revoke_after_encryption_read),
        pytest.raises(EventSourceInactiveError),
    ):
        await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
    new = registry.register(_SimpleSource(), owner_plugin="acme")
    receipt = await new.notice_receipt(**_NOTICE_SCOPE)
    assert receipt.state == ("pending" if revoke_before_write else "delivered")
    assert len(notice_world.accepted) == (0 if revoke_before_write else 1)
    with pytest.raises(EventSourceInactiveError):
        await emitter.notice_receipt(**_NOTICE_SCOPE)


@pytest.mark.asyncio
async def test_notice_revocation_during_key_sharing_refuses_room_event_put(notice_world: _NoticeWorld) -> None:
    """Revocation inside nio's room_send must stop the PUT, but let the replacement replay the pending notice."""
    service, emitter = notice_world.service()
    registry = service.event_sources
    puts: list[str] = []

    async def accept(request: web.Request) -> web.Response:
        puts.append(request.path)
        return web.json_response({"event_id": "$accepted"})

    async def revoke_during_share(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(0)
        assert registry.unregister(emitter.source_id, emitter.token)

    app = web.Application()
    app.router.add_put("/_matrix/client/v3/rooms/{room_id}/send/m.room.encrypted/{tx_id}", accept)
    async with TestServer(app) as server:
        poster = notice_world.poster
        old_client = poster.client
        client = legacy_default_store_client(
            str(server.make_url("")),
            old_client.user_id,
            old_client.device_id,
            "fixture",
            notice_world.paths,
        )
        poster.client = client
        client.rooms = old_client.rooms
        client.rooms[_PRIVATE_ROOM].members_synced = True
        assert client.olm is not None
        try:
            with (
                patch.object(client, "room_get_state_event", old_client.room_get_state_event),
                patch.object(client.olm, "should_share_group_session", side_effect=[True, False, False]),
                patch.object(client, "share_group_session", side_effect=revoke_during_share) as share,
                patch.object(client, "encrypt", return_value=("m.room.encrypted", {"ciphertext": "test"})),
            ):
                with pytest.raises(EventSourceInactiveError):
                    await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
                share.assert_awaited_once()
                assert not puts
                new = registry.register(_SimpleSource(), owner_plugin="acme")
                assert (await new.notice_receipt(**_NOTICE_SCOPE)).state == "pending"
                assert await new.deliver_notice(**_NOTICE_SCOPE, text="Notice") == "$accepted"
                assert len(puts) == 1
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_notice_receipt_revocation_during_read(notice_world: _NoticeWorld) -> None:
    """Even a successful store read is fenced before returning to a revoked plugin."""
    service, emitter = notice_world.service()
    store = service.store
    assert store is not None

    def revoke_during_read(*_args: object, **kwargs: object) -> None:
        assert kwargs["receipt_only"] is True
        assert service.event_sources.unregister(emitter.source_id, emitter.token)

    with (
        patch.object(store, "get_event_source_notice", side_effect=revoke_during_read) as read,
        pytest.raises(EventSourceInactiveError),
    ):
        await emitter.notice_receipt(**_NOTICE_SCOPE)
    read.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"owner_user_id": "not a user"},
        {"event_id": " "},
        {"room_id": "#unresolved:localhost"},
        {"thread_id": " "},
        {"text": "  "},
        {"content": [("com.example.test", 1)]},
        {"content": {"com.example.test": float("nan")}},
        {"content": {"com.example.test": object()}},
        {"content": {"com.example.test": {1: "not a JSON key"}}},
        {"content": {"m.mentions": {}}},
        {"content": {"com.example.test": [{"io.mindroom.metadata": True}]}},
    ],
)
async def test_notice_rejects_invalid_arguments_before_matrix(
    notice_world: _NoticeWorld,
    overrides: dict[str, Any],
) -> None:
    """Invalid notice arguments are a loud ValueError, never coerced to an unintended message."""
    _, emitter = notice_world.service()
    with pytest.raises(ValueError, match="must"):
        await emitter.deliver_notice(**({**_NOTICE_SCOPE, "text": "Notice"} | overrides))
    notice_world.poster.client.room_get_state_event.assert_not_awaited()
    assert not notice_world.accepted


@pytest.mark.asyncio
@pytest.mark.parametrize("number", [1.5, 2**53, -(2**53)])
async def test_notice_rejects_noncanonical_numbers_without_reserving_key(
    notice_world: _NoticeWorld,
    number: float,
) -> None:
    """Invalid nested numbers cannot strand a key with a payload the homeserver would reject."""
    _, emitter = notice_world.service()
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice")
    with pytest.raises(ValueError, match="Matrix canonical JSON"):
        await send(content={"com.example.metadata": [{"number": number}]})
    notice_world.poster.client.room_get_state_event.assert_not_awaited()
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"
    assert await send(content={"com.example.metadata": [{"number": 2**53 - 1, "enabled": True}]})


@pytest.mark.asyncio
async def test_notice_thread_journal_failure_is_retryable(notice_world: _NoticeWorld) -> None:
    """An optional PostgreSQL-backed projection can fail without leaking its driver error to the plugin."""
    psycopg = pytest.importorskip("psycopg")
    _, emitter = notice_world.service()
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice", thread_id="$root")
    lookup = notice_world.poster.latest_thread_event_id_if_needed
    lookup.side_effect = psycopg.OperationalError("unavailable")
    with pytest.raises(EventSourceNoticeError) as error:
        await send()
    assert (error.value.reason, error.value.retry) == ("store_unavailable", True)
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"
    lookup.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await send()
    lookup.side_effect = None
    assert await send()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
async def test_notice_inline_size_uses_room_encryption(notice_world: _NoticeWorld, *, encrypted: bool) -> None:
    """A 50 kB body fits in plaintext, but Megolm's base64 envelope pushes it past the event limit."""
    _, emitter = notice_world.service()
    client = notice_world.poster.client
    client.rooms[_PRIVATE_ROOM].encrypted = encrypted
    text = "x" * 50_000

    if encrypted:
        with pytest.raises(EventSourceNoticeError) as error:
            await emitter.deliver_notice(**_NOTICE_SCOPE, text=text)
        assert (error.value.reason, error.value.retry) == ("payload_too_large", False)
        client.room_send.assert_not_awaited()
    else:
        assert await emitter.deliver_notice(**_NOTICE_SCOPE, text=text)
        (content,) = notice_world.accepted.values()
        assert content["body"] == text


@pytest.mark.asyncio
async def test_notice_homeserver_payload_too_large_is_not_retryable(notice_world: _NoticeWorld) -> None:
    """A server size rejection is permanent even when the payload passes local sizing."""
    _, emitter = notice_world.service()
    client = notice_world.poster.client
    with (
        patch.object(client, "room_send", return_value=nio.RoomSendError("Event too large", "M_TOO_LARGE")) as send,
        pytest.raises(EventSourceNoticeError) as error,
    ):
        await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
    assert (error.value.reason, error.value.retry) == ("payload_too_large", False)
    send.assert_awaited_once()
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("oversize", ["text", "metadata"])
async def test_notice_rejects_oversized_content_without_upload_or_reservation(
    notice_world: _NoticeWorld,
    oversize: str,
) -> None:
    """A notice must deliver every byte inline; no sidecar or preview may stand in for the requested payload."""
    _, emitter = notice_world.service()
    oversized = "x" * 70_000
    with (
        patch("mindroom.matrix.large_messages.upload_json_sidecar", return_value=(None, None)) as upload,
        pytest.raises(EventSourceNoticeError) as error,
    ):
        await emitter.deliver_notice(
            **_NOTICE_SCOPE,
            text=oversized if oversize == "text" else "Notice",
            content={"com.acme.card": oversized} if oversize == "metadata" else None,
        )
    assert (error.value.reason, error.value.retry) == ("payload_too_large", False)
    upload.assert_not_awaited()
    notice_world.poster.client.room_send.assert_not_awaited()
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"


@pytest.mark.asyncio
async def test_notice_uses_registration_plugin_namespaces(notice_world: _NoticeWorld, tmp_path: Path) -> None:
    """A source inherits its plugin's namespace even when its own ID has a suffix."""
    config = notice_world.config
    for name in ("acme", "other"):
        root = tmp_path / name
        root.mkdir()
        (root / "mindroom.plugin.json").write_text(json.dumps({"name": name, "reserved_namespaces": [f"com.{name}."]}))
        config.plugins.append(PluginEntryConfig(path=f"./{name}"))
    publish_test_plugins(config, notice_world.paths)
    _, emitter = notice_world.service()
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice")
    with pytest.raises(ValueError, match="another plugin reserves"):
        await send(content={"com.acme.card": [{"com.other.card": 1}]})
    assert not notice_world.accepted
    assert await send(content={"com.acme.card": {"title": "My plugin's card"}})


@pytest.mark.asyncio
async def test_delivered_notice_retry_survives_narrower_plugin_namespace(
    notice_world: _NoticeWorld,
    tmp_path: Path,
) -> None:
    """A newly reserved namespace blocks new sends, not returning an existing Matrix event ID."""
    for name, namespace in (("acme", "com.acme."), ("builds", "com.acme.builds.")):
        root = tmp_path / "plugins" / name
        root.mkdir(parents=True)
        (root / "mindroom.plugin.json").write_text(json.dumps({"name": name, "reserved_namespaces": [namespace]}))

    notice_world.config = _with_plugins(notice_world.config, notice_world.paths, "acme")
    publish_test_plugins(notice_world.config, notice_world.paths)
    _, emitter = notice_world.service()
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice", content={"com.acme.builds.id": 42})
    matrix_event_id = await send()

    notice_world.config = _with_plugins(notice_world.config, notice_world.paths, "acme", "builds")
    publish_test_plugins(notice_world.config, notice_world.paths)
    assert await send() == matrix_event_id
    with pytest.raises(ValueError, match="another plugin reserves"):
        await send(event_id="build-43")
    notice_world.poster.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_notice_access_and_store_fail_closed(notice_world: _NoticeWorld) -> None:
    """Unavailable room state and ledger are retryable; a managed owner is refused without Matrix I/O."""
    service, emitter = notice_world.service()
    store = service.store
    assert store is not None
    send = functools.partial(emitter.deliver_notice, **_NOTICE_SCOPE, text="Notice")
    with pytest.raises(EventSourceNoticeError) as error:
        await send(owner_user_id="@mindroom_research:localhost")
    assert (error.value.reason, error.value.retry) == ("owner_not_human", False)
    notice_world.poster.client.room_get_state_event.assert_not_awaited()
    notice_world.poster.client.room_get_state_event.side_effect = TimeoutError
    with pytest.raises(EventSourceNoticeError) as error:
        await send()
    assert (error.value.reason, error.value.retry) == ("room_state_unreadable", True)
    assert (await emitter.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"
    with patch.object(store, "get_event_source_notice", side_effect=sqlite3.OperationalError("read failed")):
        with pytest.raises(EventSourceReceiptReadError):
            await emitter.notice_receipt(**_NOTICE_SCOPE)
        with pytest.raises(EventSourceNoticeError) as error:
            await send()
        assert (error.value.reason, error.value.retry) == ("store_unavailable", True)
    assert not notice_world.accepted


@pytest.mark.asyncio
async def test_notice_cancellation_waits_for_accepted_receipt(notice_world: _NoticeWorld) -> None:
    """A cancellation racing Matrix's acknowledgment must not interrupt the delivered commit."""
    _, emitter = notice_world.service()
    send = notice_world.poster.client.room_send.side_effect

    async def cancel_after_accept(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        response = await send(**kwargs)
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        return response

    notice_world.poster.client.room_send.side_effect = cancel_after_accept
    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice"))
    receipt = await emitter.notice_receipt(**_NOTICE_SCOPE)
    assert receipt.state == "delivered"
    assert await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice") == receipt.matrix_event_id
    notice_world.poster.client.room_send.assert_awaited_once()


@pytest.mark.asyncio
async def test_notice_opportunistically_prunes_when_reactive_loop_is_inactive(notice_world: _NoticeWorld) -> None:
    """The first delivery after restart can prune delivered rows without a polling service."""
    service, emitter = notice_world.service()
    assert await emitter.deliver_notice(**_NOTICE_SCOPE, text="Notice")
    store = service.store
    assert store is not None
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        old = time.time() - FIRING_RETENTION_SECONDS - 1
        conn.execute("UPDATE event_source_notices SET updated_at = ?", (old,))
    restarted_service, restarted = notice_world.service()
    restarted_store = restarted_service.store
    assert restarted_store is not None
    send = functools.partial(restarted.deliver_notice, text="Notice", **_NOTICE_SCOPE)
    with patch.object(restarted_store, "prune_old_firings", wraps=restarted_store.prune_old_firings) as prune:
        assert await send(event_id="new")
        assert await send(event_id="newer")
    prune.assert_called_once()
    assert (await restarted.notice_receipt(**_NOTICE_SCOPE)).state == "unknown"
