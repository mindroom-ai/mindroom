"""Tests for the unified `triggers` toolkit (reactive + direct external triggers)."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest
from pydantic import ValidationError

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.matrix import MindRoomUserConfig
from mindroom.config.models import lazy_loading_prohibited_reason
from mindroom.config.personal_agents import (
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.tool_aliases import TOOL_ALIASES, canonical_tool_name
from mindroom.config.triggers import (
    Ed25519EventSourceConfig,
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
    TriggersConfig,
)
from mindroom.constants import RuntimePaths, resolve_primary_runtime_paths
from mindroom.custom_tools.triggers import TriggersTools, _is_room_scoped
from mindroom.event_journal.models import ConversationCursor
from mindroom.event_sources import EventSource, EventSourceRegistry
from mindroom.external_triggers.store import ExternalTriggerStore, ExternalTriggerTarget
from mindroom.matrix.conversation_reads import ConversationReader
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.polls import PollAnswer, PollStart, build_poll_start_content
from mindroom.matrix.state import MatrixState
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers import store as trigger_store_module
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomCursor,
    RoomMessageSourceSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.reactive_triggers.triage import TriageOutcome
from mindroom.requester_identity import runtime_matrix_domain
from mindroom.thread_tags import ThreadTagRecord, ThreadTagsError, ThreadTagsState
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import candidate_tool_registry
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.triggers import triggers_tools
from mindroom.tools.triggers import triggers_tools as module_triggers_tools
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.matrix_state_helpers import save_matrix_state
from tests.polls.conftest import admit_live, wire_event
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.support.common import loop_runs_while_blocked
from tests.support.delivery import make_thread_reply_lookup

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.conversation_hydration import ConversationHydrator
    from mindroom.reactive_triggers.models import DisabledReason

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_PUBLIC_KEY = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )


def _record_rooms(tmp_path: Path) -> None:
    state = MatrixState.load(_runtime_paths(tmp_path))
    for key, name in (("lobby", "Lobby"), ("other-room", "Other"), ("secret-room", "Secret")):
        state.add_room(key, f"!{key}:example.org", f"#{key}:example.org", name)
    save_matrix_state(state, _runtime_paths(tmp_path))


def _config(
    *,
    admin_users: list[str] | None = None,
    enabled: bool = True,
    reactive_enabled: bool = True,
    max_reactive_triggers_per_owner: int = 50,
    max_fires_per_hour: int = 60,
    event_sources: dict[str, Any] | None = None,
) -> Config:
    return Config.model_validate(
        {
            "models": {
                "default": {"provider": "openai", "id": "gpt-6-astra"},
                "fast": {"provider": "openai", "id": "gpt-6-mini"},
            },
            "judgments": {
                "default": {"provider": "llm", "model": "default"},
                "quick": {"provider": "llm", "model": "fast"},
                "typesafe": {"provider": "typesafe"},
            },
            "agents": {
                "watcher": {
                    "display_name": "Watcher",
                    "role": "Watch rooms and events.",
                    "model": "default",
                    "rooms": ["lobby"],
                    "access": {
                        "users": ["@owner:example.org", "@other-owner:example.org", "@admin:example.org"],
                    },
                },
                "other": {
                    "display_name": "Other",
                    "role": "Other agent.",
                    "model": "default",
                    "rooms": ["other-room"],
                    "access": {
                        "users": ["@owner:example.org", "@admin:example.org"],
                    },
                },
                "restricted": {
                    "display_name": "Restricted",
                    "role": "Restricted agent.",
                    "model": "default",
                    "rooms": ["secret-room"],
                    "access": {
                        "users": ["@admin:example.org"],
                    },
                },
            },
            "rooms": {
                "lobby": {"display_name": "Lobby"},
                "other-room": {"display_name": "Other"},
                "secret-room": {"display_name": "Secret"},
            },
            "triggers": TriggersConfig(
                enabled=enabled,
                reactive_enabled=reactive_enabled,
                admin_users=admin_users or [],
                max_reactive_triggers_per_owner=max_reactive_triggers_per_owner,
                max_fires_per_hour=max_fires_per_hour,
                event_sources=event_sources or {},
            ).model_dump(mode="json"),
        },
    )


def _room_state_client(
    *,
    user_id: str = "@mindroom_watcher:mindroom.chat",
    room_members: dict[str, list[str]] | None = None,
) -> SimpleNamespace:
    members_map = room_members or {}
    rooms = {
        room_id: SimpleNamespace(room_id=room_id, users={uid: SimpleNamespace(user_id=uid) for uid in members})
        for room_id, members in members_map.items()
    }

    async def room_get_state(room_id: str) -> object:
        if room_id not in members_map:
            return nio.RoomGetStateError(message="not found", status_code="M_NOT_FOUND")
        events = [
            {
                "type": "m.room.member",
                "state_key": uid,
                "sender": uid,
                "event_id": f"$mem_{idx}",
                "origin_server_ts": 1_000,
                "content": {"membership": "join"},
            }
            for idx, uid in enumerate(members_map[room_id])
        ]
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    return SimpleNamespace(
        user_id=user_id,
        rooms=rooms,
        room_get_state=AsyncMock(side_effect=room_get_state),
    )


def _make_orchestrator(
    *,
    bots: dict[str, object] | None = None,
) -> SimpleNamespace:
    reactive_triggers = SimpleNamespace(notify_work=MagicMock(), event_sources=None)
    return SimpleNamespace(
        agent_bots=bots or {},
        reactive_triggers=reactive_triggers,
    )


def _context(
    tmp_path: Path,
    *,
    requester_id: str = "@owner:example.org",
    room_id: str = "!lobby:example.org",
    thread_id: str | None = "$thread_root:example.org",
    config: Config | None = None,
    agent_name: str = "watcher",
    client: object | None = None,
    orchestrator: object | None = None,
    conversation_reader: object | None = None,
    relations: object | None = None,
) -> ToolRuntimeContext:
    reader = cast("Any", conversation_reader or make_conversation_reader_mock())
    if not hasattr(reader, "latest_room_cursor"):
        reader.latest_room_cursor = AsyncMock(return_value=None)
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=None,
        ),
        requester_id=requester_id,
        client=cast("Any", client or _room_state_client(room_members={"!lobby:example.org": [requester_id]})),
        config=config or _config(),
        runtime_paths=_runtime_paths(tmp_path),
        relations=cast("Any", relations or make_relation_lookup()),
        conversation_reader=reader,
        orchestrator=cast("Any", orchestrator),
    )


def _payload(raw: str) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(raw))


def _assert_redacted(row: dict[str, Any], *forbidden: str) -> None:
    assert row["event"] is None
    assert row["triage_reason"] is None
    assert {"dedupe_key", "error_message"}.isdisjoint(row)
    if forbidden:
        serialized = json.dumps(row)
        for secret in forbidden:
            assert secret not in serialized


@pytest.mark.asyncio
async def test_watch_room_creates_rule_with_origin_default_cursor_and_notify(tmp_path: Path) -> None:
    """watch_room defaults to target_thread_id='origin' in same room, stores journal cursor, and notifies runtime."""
    _record_rooms(tmp_path)
    ahead_ts = int(time.time() * 1000) + 5_000
    reader = make_conversation_reader_mock()
    reader.latest_room_cursor = AsyncMock(
        return_value=ConversationCursor(created_ts=ahead_ts, logical_event_id="$latest:example.org"),
    )
    orchestrator = _make_orchestrator()
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, conversation_reader=reader, orchestrator=orchestrator)):
        payload = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Alert me on urgent deploys.",
                pattern=r"\bdeploy\b",
                senders=["@alice:example.org"],
                triage_instructions="Fire only if a production deploy failed.",
                triage_judgment="quick",
                description="Prod deploy watch",
            ),
        )

    assert payload["status"] == "ok", payload
    assert payload["tool"] == "triggers"
    assert payload["action"] == "watch_room"
    trigger = payload["trigger"]
    assert trigger["trigger_id"].startswith("tr_")
    assert trigger["owner_user_id"] == "@owner:example.org"
    assert trigger["source"] == {
        "source_type": "room_message",
        "room_id": "!lobby:example.org",
        "thread_id": None,
        "senders": ["@alice:example.org"],
        "pattern": r"\bdeploy\b",
        "include_bots": False,
    }
    assert trigger["target"] == {
        "agent": "watcher",
        "room_id": "!lobby:example.org",
        "thread_id": "origin",
        "new_thread": False,
        "thread_key": None,
        "thread_key_from_event": False,
        "reopen_on_fire": False,
        "silent": False,
        "draft_only": False,
        "prompt": "Alert me on urgent deploys.",
    }
    assert trigger["triage"] == {
        "instructions": "Fire only if a production deploy failed.",
        "judgment": "quick",
        "threshold": 0.8,
    }
    assert trigger["once"] is False

    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    cursor = store.get_room_cursor(trigger["trigger_id"])
    assert cursor is not None
    assert cursor.created_ts == ahead_ts
    assert cursor.logical_event_id == "$latest:example.org"
    orchestrator.reactive_triggers.notify_work.assert_called_once()


@pytest.mark.asyncio
async def test_watch_room_cross_room_target_defaults_to_room_timeline(tmp_path: Path) -> None:
    """When targeting a different room with no target_thread_id, watch_room defaults to room timeline (None)."""
    _record_rooms(tmp_path)
    client = _room_state_client(
        room_members={
            "!lobby:example.org": ["@owner:example.org"],
            "!other-room:example.org": ["@owner:example.org"],
        },
    )
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, client=client)):
        payload = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Forward alert to other room.",
                target_agent="other",
                target_room_id="other-room",
            ),
        )

    assert payload["status"] == "ok", payload
    assert payload["trigger"]["target"]["agent"] == "other"
    assert payload["trigger"]["target"]["room_id"] == "!other-room:example.org"
    assert payload["trigger"]["target"]["thread_id"] is None


@pytest.mark.asyncio
async def test_watch_room_rejects_target_removed_on_reload(tmp_path: Path) -> None:
    """A live turn cannot create a trigger targeting a room removed from its agent's config."""
    _record_rooms(tmp_path)
    client = _room_state_client(
        room_members={
            "!lobby:example.org": ["@owner:example.org"],
            "!other-room:example.org": ["@owner:example.org"],
        },
    )
    config = _config()
    config.agents["watcher"].rooms.append("other-room")
    current = config.model_copy(deep=True)
    current.agents["watcher"].rooms.remove("other-room")
    context = _context(tmp_path, client=client, config=config)

    with tool_runtime_context(replace(context, config_provider=lambda: current)):
        payload = _payload(
            await TriggersTools().triggers_write(
                action="watch_room",
                prompt="Forward alert to other room.",
                target_room_id="other-room",
            ),
        )

    assert payload["status"] == "error", payload
    assert "must already be configured for target entity 'watcher'" in payload["message"]


@pytest.mark.asyncio
async def test_watch_room_rejects_unauthorized_or_unjoined_other_room(tmp_path: Path) -> None:
    """Watching another room requires both room membership and agent access in that room."""
    _record_rooms(tmp_path)
    client_not_joined = _room_state_client(
        room_members={
            "!lobby:example.org": ["@owner:example.org"],
            "!other-room:example.org": ["@admin:example.org"],
        },
    )
    client_no_access = _room_state_client(
        room_members={
            "!lobby:example.org": ["@owner:example.org"],
            "!secret-room:example.org": ["@owner:example.org", "@admin:example.org"],
        },
    )
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, client=client_not_joined)):
        not_joined = _payload(
            await tool.triggers_write(action="watch_room", prompt="Spy on other room", room_id="other-room"),
        )
    with tool_runtime_context(_context(tmp_path, client=client_no_access)):
        no_access = _payload(
            await tool.triggers_write(action="watch_room", prompt="Spy on secret room", room_id="secret-room"),
        )

    assert not_joined["status"] == "error"
    assert "joined" in not_joined["message"].lower()
    assert no_access["status"] == "error"
    assert "authorized" in no_access["message"].lower()


@pytest.mark.asyncio
async def test_watch_room_validation_triage_caps_expiry_and_quota(tmp_path: Path) -> None:
    """watch_room validates triage judgment aliases, policy caps, expiry bounds, thread conflicts, and quotas."""
    _record_rooms(tmp_path)
    config = _config(max_fires_per_hour=10, max_reactive_triggers_per_owner=1)
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, config=config)):
        unknown_judgment = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Watch",
                triage_instructions="Check urgency",
                triage_judgment="fast",
            ),
        )
        over_cap = _payload(await tool.triggers_write(action="watch_room", prompt="Watch", max_fires_per_hour=11))
        bad_expiry = _payload(await tool.triggers_write(action="watch_room", prompt="Watch", expires_in_hours=0))
        huge_expiry = _payload(await tool.triggers_write(action="watch_room", prompt="Watch", expires_in_hours=9000))
        nan_expiry = _payload(await tool.triggers_write(action="watch_room", prompt="Watch", expires_in_hours=math.nan))
        conflict = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Watch",
                target_thread_id="$t1:example.org",
                new_thread=True,
            ),
        )
        ok = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch", expires_in_hours=24, max_fires_per_hour=10),
        )
        over_quota = _payload(await tool.triggers_write(action="watch_room", prompt="Watch second"))

    assert unknown_judgment["status"] == "error"
    assert unknown_judgment["message"] == (
        "Unknown triage_judgment 'fast'. Available judgment aliases: default, quick, typesafe"
    )
    assert over_cap["status"] == "error"
    assert "10" in over_cap["message"]
    assert bad_expiry["status"] == "error"
    assert huge_expiry["status"] == "error"
    assert nan_expiry["status"] == "error"
    assert conflict["status"] == "error"
    assert ok["status"] == "ok", ok
    assert ok["trigger"]["expires_at"] is not None
    assert ok["trigger"]["expires_at"] > time.time() + 23 * 3600
    assert over_quota["status"] == "error"
    assert "limit" in over_quota["message"].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", [None, ""])
async def test_watch_room_triage_uses_dynamic_default(tmp_path: Path, alias: str | None) -> None:
    """Omitting the alias or supplying an empty string stores an unpinned default."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path)):
        result = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Watch",
                triage_instructions="  Check urgency  ",
                triage_judgment=alias,
            ),
        )
    assert result["status"] == "ok", result
    assert result["trigger"]["triage"] == {"instructions": "Check urgency", "judgment": None, "threshold": 0.8}


@pytest.mark.asyncio
async def test_watch_room_triage_requires_a_configured_default_when_omitting_alias(tmp_path: Path) -> None:
    """A model alias named default is not a judgment; point users at the judgment registry."""
    _record_rooms(tmp_path)
    config = _config()
    del config.judgments["default"]
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path, config=config)):
        omitted = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch", triage_instructions="Check urgency"),
        )
        named = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Watch",
                triage_instructions="Check urgency",
                triage_judgment="default",
            ),
        )
    assert omitted["status"] == named["status"] == "error"
    assert omitted["message"] == (
        "No triage_judgment specified and judgments.default is not configured. "
        "Available judgment aliases: quick, typesafe"
    )
    assert named["message"] == "Unknown triage_judgment 'default'. Available judgment aliases: quick, typesafe"


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["   ", "  disabled  "])
async def test_watch_room_rejects_invalid_triage_alias(tmp_path: Path, alias: str) -> None:
    """A blank alias other than the empty reset sentinel, and disabled, are invalid."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path)):
        result = _payload(
            await tool.triggers_write(
                action="watch_room",
                prompt="Watch",
                triage_instructions="Check urgency",
                triage_judgment=alias,
            ),
        )
    assert result["status"] == "error"
    assert "judgment" in result["message"]
    assert "Unknown triage_judgment" not in result["message"]


@pytest.mark.asyncio
async def test_watch_room_rejects_disabled_policy_and_cross_store_id_collision(tmp_path: Path) -> None:
    """watch_room enforces reactive_enabled and prevents trigger_id collisions across direct and reactive stores."""
    _record_rooms(tmp_path)
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, config=_config(reactive_enabled=False))):
        disabled = _payload(await tool.triggers_write(action="watch_room", prompt="Watch"))
    assert disabled["status"] == "error"
    assert "disabled" in disabled["message"].lower()

    with tool_runtime_context(_context(tmp_path)):
        direct = _payload(await tool.triggers_write(action="create", trigger_id="shared-id", public_key=_PUBLIC_KEY))
        assert direct["status"] == "ok", direct
        reactive_collision = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch", trigger_id="shared-id"),
        )
        assert reactive_collision["status"] == "error"

        reactive_ok = _payload(await tool.triggers_write(action="watch_room", prompt="Watch", trigger_id="reactive-id"))
        assert reactive_ok["status"] == "ok", reactive_ok
        direct_collision = _payload(
            await tool.triggers_write(action="create", trigger_id="reactive-id", public_key=_PUBLIC_KEY),
        )
        assert direct_collision["status"] == "error"


@pytest.mark.asyncio
async def test_trigger_tool_sqlite_work_does_not_block_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Watching, creating, editing and reading history open every reactive DB connection off-loop."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    loop = asyncio.get_running_loop()
    connect = trigger_store_module._connect

    def _connect_off_loop(path: Path) -> sqlite3.Connection:
        assert loop_runs_while_blocked(loop)
        return connect(path)

    monkeypatch.setattr(trigger_store_module, "_connect", _connect_off_loop)
    monkeypatch.setattr("mindroom.reactive_triggers.management.get_thread_tags", AsyncMock(return_value=None))
    with tool_runtime_context(_context(tmp_path)):
        watched = _payload(
            await tool.triggers_write(action="watch_thread", trigger_id="watch-sqlite", prompt="Wake me"),
        )
        direct = _payload(
            await tool.triggers_write(action="create", trigger_id="direct-sqlite", public_key=_PUBLIC_KEY),
        )
        updated = _payload(await tool.triggers_write(action="update", trigger_id="watch-sqlite", description="Edited"))
        history = _payload(await tool.triggers_read(action="history", trigger_id="watch-sqlite"))

    for result in (watched, direct, updated, history):
        assert result["status"] == "ok", result
    assert updated["trigger"]["description"] == "Edited"
    assert history["firings"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["manual", "once_consumed", "pr_closed", pytest.param(None, id="expired")])
async def test_watch_thread_quota_counts_only_active_triggers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: DisabledReason | None,
) -> None:
    """Inactive watches leave room for a new watch but cannot be re-enabled over quota."""
    _record_rooms(tmp_path)
    monkeypatch.setattr("mindroom.reactive_triggers.management.get_thread_tags", AsyncMock(return_value=None))
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    room = "!lobby:example.org"
    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="old-watch",
            owner_user_id="@owner:example.org",
            source=RoomMessageSourceSpec(room_id=room),
            target=TriggerTargetSpec(room_id=room, agent="watcher", prompt="Watch"),
            enabled=reason is None,
            disabled_reason=reason,
            expires_at=time.time() - 1 if reason is None else None,
            created_at=1000.0,
            updated_at=1000.0,
        ),
    )
    with tool_runtime_context(_context(tmp_path, config=_config(max_reactive_triggers_per_owner=1))):
        created = _payload(await tool.triggers_write(action="watch_thread", prompt="Watch"))
        assert created["status"] == "ok", created
        if reason is not None:
            res = _payload(await tool.triggers_write(action="set_enabled", trigger_id="old-watch", enabled=True))
            assert res["status"] == "error"
            assert res["message"] == "Owner @owner:example.org reached reactive trigger limit (1)"


@pytest.mark.asyncio
@pytest.mark.parametrize(("reason", "expected"), [("once_consumed", "manual"), ("pr_closed", "pr_closed")])
async def test_update_can_stage_a_consumed_watch_without_retiring_it(
    tmp_path: Path,
    reason: DisabledReason,
    expected: DisabledReason,
) -> None:
    """Edits preserve retirement; explicitly disabling a consumed one-shot instead stages it for reuse."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    room = "!lobby:example.org"
    room_source = RoomMessageSourceSpec(room_id=room)
    source = GitHubPRSourceSpec(repo="org/repo", number=1) if reason == "pr_closed" else room_source
    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id="retired-watch",
            owner_user_id="@owner:example.org",
            source=source,
            target=TriggerTargetSpec(room_id=room, agent="watcher", prompt="Watch"),
            enabled=False,
            disabled_reason=reason,
            once=reason == "once_consumed",
            created_at=1000.0,
            updated_at=1000.0,
        ),
    )
    with tool_runtime_context(_context(tmp_path)):
        edited = _payload(await tool.triggers_write(action="update", trigger_id="retired-watch", description="Edited"))
        assert edited["status"] == "ok", edited
        assert edited["trigger"]["disabled_reason"] == reason

        staged = _payload(
            await tool.triggers_write(action="update", trigger_id="retired-watch", once=False, enabled=False),
        )
        assert staged["status"] == "ok", staged
        assert staged["trigger"]["disabled_reason"] == expected
        assert staged["trigger"]["once"] is False

    saved = store.get_trigger("retired-watch")
    assert saved is not None
    store.prune_old_firings(now=saved.updated_at + 31 * 86400)
    assert store.get_trigger("retired-watch") == (saved if expected == "manual" else None)


@pytest.mark.asyncio
async def test_watch_thread_initializes_checkpoint_and_reports_already_in_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """watch_thread reads current tags, initializes checkpoint without firing, and reports already_in_state."""
    _record_rooms(tmp_path)
    now = datetime.now(UTC)
    tagged_state = ThreadTagsState(
        room_id="!lobby:example.org",
        thread_root_id="$thread_root:example.org",
        tags={"resolved": ThreadTagRecord(set_by="@owner:example.org", set_at=now)},
    )
    get_tags_mock = AsyncMock(side_effect=[None, tagged_state, ThreadTagsError("homeserver down")])
    monkeypatch.setattr("mindroom.reactive_triggers.management.get_thread_tags", get_tags_mock)

    tool = TriggersTools()
    with tool_runtime_context(
        _context(tmp_path, relations=make_thread_reply_lookup("$reply:example.org", "$thread_root:example.org")),
    ):
        not_tagged = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Follow up once resolved.",
                thread_id="$reply:example.org",
                trigger_id="watch-unresolved",
            ),
        )
        already_tagged = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Follow up once resolved again.",
                trigger_id="watch-resolved",
            ),
        )
        tag_error = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Will fail reading state.",
                trigger_id="watch-error",
            ),
        )

    assert not_tagged["status"] == "ok", not_tagged
    assert not_tagged["already_in_state"] is False
    assert "note" not in not_tagged
    assert not_tagged["trigger"]["source"]["thread_id"] == "$thread_root:example.org"
    assert not_tagged["trigger"]["target"]["thread_id"] == "$thread_root:example.org"
    assert not_tagged["trigger"]["once"] is True

    assert already_tagged["status"] == "ok", already_tagged
    assert already_tagged["already_in_state"] is True
    assert "future transition" in already_tagged["note"]

    assert tag_error["status"] == "error"
    assert "homeserver down" in tag_error["message"]

    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    cp1 = store.get_thread_checkpoint("watch-unresolved")
    cp2 = store.get_thread_checkpoint("watch-resolved")
    assert cp1 is not None
    assert cp1.tag_present is False
    assert cp2 is not None
    assert cp2.tag_present is True
    assert store.list_due_firings() == []


@pytest.mark.asyncio
async def test_watch_thread_requires_thread_id_outside_thread(tmp_path: Path) -> None:
    """watch_thread returns a clear error when called outside a thread without explicit thread_id."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path, thread_id=None)):
        payload = _payload(await tool.triggers_write(action="watch_thread", prompt="Wake me"))
    assert payload["status"] == "error"
    assert "thread_id" in payload["message"]


@pytest.mark.asyncio
async def test_subscribe_event_authorization_and_validation(tmp_path: Path) -> None:
    """subscribe_event enforces subscriber access, hides unauthorized sources, and validates kind/match."""
    _record_rooms(tmp_path)
    config = _config(
        admin_users=["@admin:example.org"],
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/app"],
                allowed_events=["pull_request", "release"],
                subscribers=["@owner:example.org"],
            ),
            "secret_ops": Ed25519EventSourceConfig(
                public_key=_PUBLIC_KEY,
                allowed_kinds=["deploy.done"],
                subscribers=["@admin:example.org"],
            ),
        },
    )
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config)):
        missing = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="nope",
                kind="pull_request.merged",
                prompt="Notify me",
            ),
        )
        unauthorized = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="secret_ops",
                kind="deploy.done",
                prompt="Notify me",
            ),
        )
        bad_repo = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="github",
                kind="pull_request.merged",
                prompt="Notify me",
                match={"repo": "evil/repo"},
            ),
        )
        bad_event = _payload(
            await tool.triggers_write(action="subscribe_event", source_id="github", kind="push", prompt="Notify me"),
        )
        ok = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="github",
                kind="pull_request.merged",
                prompt="Summarize merged PR",
                match={"repo": "org/app", "number": 42},
                triage_instructions="Only if breaking change",
                triage_judgment="typesafe",
                triage_threshold=0.9,
            ),
        )

    assert missing["status"] == "error"
    assert missing["message"] == "Event source 'nope' is unavailable. Available event sources: github"
    assert "secret_ops" not in missing["message"]
    assert unauthorized["status"] == "error"
    assert unauthorized["message"] == "Event source 'secret_ops' is unavailable. Available event sources: github"
    assert bad_repo["status"] == "error"
    assert bad_event["status"] == "error"
    assert ok["status"] == "ok", ok
    assert ok["trigger"]["source"] == {
        "source_type": "external_event",
        "source_id": "github",
        "kind": "pull_request.merged",
        "match": {"repo": "org/app", "number": 42},
    }
    assert ok["trigger"]["triage"]["judgment"] == "typesafe"
    assert ok["trigger"]["triage"]["threshold"] == 0.9
    assert ok["trigger"]["once"] is True

    # Admin can subscribe to sources where they are not explicitly listed in subscribers
    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config)):
        admin_ok = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="github",
                kind="release.published",
                prompt="Announce release",
            ),
        )
    assert admin_ok["status"] == "ok", admin_ok


@pytest.mark.asyncio
async def test_unified_list_disable_delete_and_rotate(tmp_path: Path) -> None:
    """list_triggers, disable_trigger, delete_trigger, and rotate_trigger_key work cleanly across both stores."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@admin:example.org"])
    orchestrator = _make_orchestrator()
    tool = TriggersTools()

    with tool_runtime_context(
        _context(tmp_path, requester_id="@owner:example.org", config=config, orchestrator=orchestrator),
    ):
        assert (
            _payload(await tool.triggers_write(action="create", trigger_id="direct-1", public_key=_PUBLIC_KEY))[
                "status"
            ]
            == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="watch_room", prompt="Watch", trigger_id="reactive-1"))["status"]
            == "ok"
        )

        listed = _payload(await tool.triggers_read(action="list"))
        assert listed["status"] == "ok"
        assert {item["trigger_id"] for item in listed["triggers"]} == {"direct-1", "reactive-1"}
        assert [item["trigger_id"] for item in listed["external_triggers"]] == ["direct-1"]
        assert listed["external_triggers"][0]["trigger_kind"] == "direct"
        assert listed["external_triggers"][0]["expires_at"] is None
        assert [item["trigger_id"] for item in listed["reactive_triggers"]] == ["reactive-1"]
        assert listed["reactive_triggers"][0]["trigger_kind"] == "reactive"

        rotate_reactive = _payload(
            await tool.triggers_write(action="rotate_key", trigger_id="reactive-1", public_key=_PUBLIC_KEY),
        )
        assert rotate_reactive["status"] == "error"
        assert rotate_reactive["message"] == "Key rotation applies only to direct signed external triggers."

        disabled_reactive = _payload(
            await tool.triggers_write(action="set_enabled", trigger_id="reactive-1", enabled=False),
        )
        assert disabled_reactive["status"] == "ok"
        assert disabled_reactive["trigger"]["enabled"] is False

        disabled_direct = _payload(
            await tool.triggers_write(action="set_enabled", trigger_id="direct-1", enabled=False),
        )
        assert disabled_direct["status"] == "ok"
        assert disabled_direct["trigger"]["enabled"] is False

        active_only = _payload(await tool.triggers_read(action="list", include_disabled=False))
        assert active_only["status"] == "ok"
        assert active_only["triggers"] == []

        orchestrator.reactive_triggers.notify_work.reset_mock()
        reenabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id="reactive-1", enabled=True))
        assert reenabled["status"] == "ok"
        assert reenabled["trigger"]["enabled"] is True
        orchestrator.reactive_triggers.notify_work.assert_called_once()

        reenabled_direct = _payload(
            await tool.triggers_write(action="set_enabled", trigger_id="direct-1", enabled=True),
        )
        assert reenabled_direct["tool"] == "triggers"
        assert reenabled_direct["trigger"]["enabled"] is True

    # Non-owner non-admin cannot disable or delete another owner's reactive trigger
    with tool_runtime_context(_context(tmp_path, requester_id="@other-owner:example.org", config=config)):
        other_list = _payload(await tool.triggers_read(action="list"))
        assert other_list["triggers"] == []
        assert (
            _payload(await tool.triggers_write(action="set_enabled", trigger_id="reactive-1", enabled=False))["status"]
            == "error"
        )
        assert _payload(await tool.triggers_write(action="delete", trigger_id="reactive-1"))["status"] == "error"

    # Admin can inspect and delete both direct and reactive triggers
    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config)):
        admin_list = _payload(await tool.triggers_read(action="list"))
        assert {item["trigger_id"] for item in admin_list["triggers"]} == {"direct-1", "reactive-1"}
        assert _payload(await tool.triggers_write(action="delete", trigger_id="reactive-1"))["status"] == "ok"
        assert _payload(await tool.triggers_write(action="delete", trigger_id="direct-1"))["status"] == "ok"
        assert _payload(await tool.triggers_read(action="list"))["triggers"] == []


@pytest.mark.asyncio
async def test_owner_can_list_and_delete_unreadable_reactive_trigger(tmp_path: Path) -> None:
    """The owner can discover and delete an incompatible rule, but another requester cannot."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@admin:example.org"])
    tool = TriggersTools()
    owner = _context(tmp_path, config=config)
    with tool_runtime_context(owner):
        for trigger_id in ("old_rule", "room_watch"):
            created = _payload(await tool.triggers_write(action="watch_room", trigger_id=trigger_id, prompt="Watch"))
            assert created["status"] == "ok", created

    store = ReactiveTriggerStore(owner.runtime_paths)
    legacy = {"instructions": "Decide if relevant", "provider": "llm", "model": "haiku", "timeout_seconds": 5.0}
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "UPDATE reactive_triggers SET spec_json = json_set(spec_json, '$.triage', json(?)) WHERE trigger_id = ?",
            (json.dumps(legacy), "old_rule"),
        )

    with tool_runtime_context(owner):
        listed = _payload(await tool.triggers_read(action="list"))
        assert [r["trigger_id"] for r in listed["triggers"]] == ["room_watch"]
        assert listed["unreadable_trigger_ids"] == ["old_rule"]
        duplicate = _payload(await tool.triggers_write(action="create", trigger_id="old_rule", public_key=_PUBLIC_KEY))
        assert "already exists" in duplicate["message"]

    with tool_runtime_context(_context(tmp_path, requester_id="@other-owner:example.org", config=config)):
        listed = _payload(await tool.triggers_read(action="list"))
        assert listed["status"] == "ok"
        assert "unreadable_trigger_ids" not in listed
        denied = _payload(await tool.triggers_write(action="delete", trigger_id="old_rule"))
        assert denied["status"] == "error"
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT 1 FROM reactive_triggers WHERE trigger_id = 'old_rule'").fetchone() is not None

    with tool_runtime_context(owner):
        assert _payload(await tool.triggers_write(action="delete", trigger_id="old_rule"))["status"] == "ok"
        assert "unreadable_trigger_ids" not in _payload(await tool.triggers_read(action="list"))
    with closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT 1 FROM reactive_triggers WHERE trigger_id = 'old_rule'").fetchone() is None


def test_triggers_registration_alias_and_deferral_policy(tmp_path: Path) -> None:
    """`triggers` is registered with alias `external_trigger_manager`, primary-runtime-only, unified, and deferrable."""
    assert TOOL_ALIASES["external_trigger_manager"] == "triggers"
    assert canonical_tool_name("external_trigger_manager") == "triggers"
    assert lazy_loading_prohibited_reason("triggers") is None
    assert lazy_loading_prohibited_reason("external_trigger_manager") is None

    registry = builtin_tool_registry()
    assert "triggers" in registry.entries
    assert "external_trigger_manager" not in registry.entries
    meta = registry.entries["triggers"]
    assert meta.requires_primary_runtime is True
    assert meta.requires_room_context is True
    assert meta.function_names == ("triggers_read", "triggers_write")
    assert meta.action_scoped_grants == ("triggers_read", "triggers_write")
    assert set(meta.approval_aliases) == {"triggers_write"}
    assert meta.approval_aliases["triggers_write"].judged_as == "script_write"
    assert "GitHub PRs" in meta.description

    runtime_paths = _runtime_paths(tmp_path)
    built_by_alias = get_tool_by_name(
        "external_trigger_manager",
        runtime_paths,
        tools=registry,
        worker_target=None,
    )
    assert isinstance(built_by_alias, TriggersTools)
    assert triggers_tools is module_triggers_tools
    assert triggers_tools() is TriggersTools


@pytest.mark.asyncio
async def test_watch_room_new_thread_with_thread_key_and_non_human_rejection(tmp_path: Path) -> None:
    """watch_room supports new_thread + thread_key, rejects thread_key without new_thread, and rejects bots."""
    _record_rooms(tmp_path)
    config = _config()
    config.bot_accounts = ["@bridgebot:example.org"]
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, config=config)):
        bad_key = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch", new_thread=False, thread_key="grp-1"),
        )
        ok_key = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch", new_thread=True, thread_key="grp-1"),
        )

    assert bad_key["status"] == "error"
    assert "thread_key" in bad_key["message"]
    assert ok_key["status"] == "ok", ok_key
    assert ok_key["trigger"]["target"]["new_thread"] is True
    assert ok_key["trigger"]["target"]["thread_id"] is None
    assert ok_key["trigger"]["target"]["thread_key"] == "grp-1"

    with tool_runtime_context(_context(tmp_path, requester_id="@bridgebot:example.org", config=config)):
        bot_watch_room = _payload(await tool.triggers_write(action="watch_room", prompt="Bot watch"))
        bot_watch_thread = _payload(await tool.triggers_write(action="watch_thread", prompt="Bot thread"))
        bot_subscribe = _payload(
            await tool.triggers_write(action="subscribe_event", source_id="github", kind="push", prompt="Bot sub"),
        )

    for res in (bot_watch_room, bot_watch_thread, bot_subscribe):
        assert res["status"] == "error"
        assert "human requester" in res["message"]


@pytest.mark.asyncio
async def test_watch_thread_removed_transition_and_origin_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """watch_thread supports transition='removed' and rejects target_thread_id='origin'."""
    _record_rooms(tmp_path)
    now = datetime.now(UTC)
    tagged_state = ThreadTagsState(
        room_id="!lobby:example.org",
        thread_root_id="$thread_root:example.org",
        tags={"blocked": ThreadTagRecord(set_by="@owner:example.org", set_at=now)},
    )
    monkeypatch.setattr(
        "mindroom.reactive_triggers.management.get_thread_tags",
        AsyncMock(side_effect=[None, tagged_state]),
    )
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path)):
        already_absent = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Alert when unblocked.",
                tag="blocked",
                transition="removed",
                trigger_id="rem-absent",
            ),
        )
        currently_present = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Alert when unblocked.",
                tag="blocked",
                transition="removed",
                trigger_id="rem-present",
            ),
        )
        origin_rejected = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Invalid origin",
                target_thread_id="origin",
            ),
        )

    assert already_absent["status"] == "ok", already_absent
    assert already_absent["already_in_state"] is True
    assert "future transition" in already_absent["note"]

    assert currently_present["status"] == "ok", currently_present
    assert currently_present["already_in_state"] is False
    assert "note" not in currently_present

    assert origin_rejected["status"] == "error"
    assert "origin" in origin_rejected["message"]


def test_config_canonicalizes_external_trigger_manager_and_allows_defer() -> None:
    """Config authoring canonicalizes external_trigger_manager to triggers and allows deferring either spelling."""
    cfg = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {
                "watcher": {
                    "display_name": "Watcher",
                    "tools": ["external_trigger_manager"],
                },
            },
        },
    )
    assert [entry.name for entry in cfg.agents["watcher"].tools] == ["triggers"]

    for tool_name in ("triggers", "external_trigger_manager"):
        deferred_cfg = Config.model_validate(
            {
                "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
                "agents": {
                    "watcher": {
                        "display_name": "Watcher",
                        "tools": [{tool_name: {"defer": True}}],
                    },
                },
            },
        )
        assert len(deferred_cfg.agents["watcher"].tools) == 1
        assert deferred_cfg.agents["watcher"].tools[0].name == "triggers"
        assert deferred_cfg.agents["watcher"].tools[0].defer is True


@pytest.mark.asyncio
async def test_watch_room_initial_cursor_clamps_older_journal_head_and_logs_read_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """watch_room never sets an initial cursor older than now_ms, preserves newer heads, and logs cursor read errors."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    now_ms = int(time.time() * 1000)
    older_ts = now_ms - 60_000
    ahead_ts = now_ms + 30_000

    # Older journal head -> clamped forward to now_ms with empty logical_event_id
    older_reader = make_conversation_reader_mock()
    older_reader.latest_room_cursor = AsyncMock(
        return_value=ConversationCursor(created_ts=older_ts, logical_event_id="$older:example.org"),
    )
    before_older_ms = int(time.time() * 1000)
    with tool_runtime_context(_context(tmp_path, conversation_reader=older_reader)):
        older_res = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch older", trigger_id="cursor-older"),
        )
    assert older_res["status"] == "ok", older_res

    # Newer journal head ahead of now_ms -> preserved
    ahead_reader = make_conversation_reader_mock()
    ahead_reader.latest_room_cursor = AsyncMock(
        return_value=ConversationCursor(created_ts=ahead_ts, logical_event_id="$ahead:example.org"),
    )
    with tool_runtime_context(_context(tmp_path, conversation_reader=ahead_reader)):
        ahead_res = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch ahead", trigger_id="cursor-ahead"),
        )
    assert ahead_res["status"] == "ok", ahead_res

    # Failing latest_room_cursor -> warning logged and falls back to now_ms
    failing_reader = make_conversation_reader_mock()
    failing_reader.latest_room_cursor = AsyncMock(side_effect=RuntimeError("journal offline"))
    warning_mock = MagicMock()
    monkeypatch.setattr("mindroom.custom_tools.triggers.logger.warning", warning_mock)
    before_fail_ms = int(time.time() * 1000)
    with tool_runtime_context(_context(tmp_path, conversation_reader=failing_reader)):
        fail_res = _payload(
            await tool.triggers_write(action="watch_room", prompt="Watch fail", trigger_id="cursor-fail"),
        )
    assert fail_res["status"] == "ok", fail_res
    warning_mock.assert_called_once()

    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    older_cursor = store.get_room_cursor("cursor-older")
    assert older_cursor is not None
    assert older_cursor.created_ts >= before_older_ms
    assert older_cursor.logical_event_id == ""

    ahead_cursor = store.get_room_cursor("cursor-ahead")
    assert ahead_cursor is not None
    assert ahead_cursor.created_ts == ahead_ts
    assert ahead_cursor.logical_event_id == "$ahead:example.org"

    fail_cursor = store.get_room_cursor("cursor-fail")
    assert fail_cursor is not None
    assert fail_cursor.created_ts >= before_fail_ms
    assert fail_cursor.logical_event_id == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", POLL_START_EVENT_TYPES)
async def test_watch_room_initial_cursor_ignores_future_poll_start(
    tmp_path: Path,
    journal_store: EventJournalStore,
    event_type: str,
) -> None:
    """A poll's skewed timestamp must not make a watch skip later eligible text."""
    _record_rooms(tmp_path)
    room_id = "!lobby:example.org"
    store = journal_store.principal("watcher")
    reader = ConversationReader(store=store, hydrator=cast("ConversationHydrator", MagicMock()))
    text_ts = int(time.time() * 1000) + 30_000
    poll_ts = text_ts + 30_000
    poll = PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Soup")), event_type=event_type)
    await admit_live(
        store,
        wire_event("$text", {"msgtype": "m.text", "body": "Hello"}, event_type="m.room.message", ts=text_ts),
        wire_event("$poll", build_poll_start_content(poll), event_type=event_type, ts=poll_ts),
        room_id=room_id,
        self_sender="@watcher:example.org",
    )
    assert await reader.latest_room_cursor(room_id) == ConversationCursor(poll_ts, "$poll")

    with tool_runtime_context(_context(tmp_path, conversation_reader=reader)):
        result = _payload(await TriggersTools().triggers_write(action="watch_room", prompt="Watch", trigger_id="watch"))

    assert result["status"] == "ok", result
    cursor = ReactiveTriggerStore(_runtime_paths(tmp_path)).get_room_cursor("watch")
    assert cursor == RoomCursor(created_ts=text_ts, logical_event_id="$text")


@pytest.mark.asyncio
async def test_list_triggers_includes_equivalent_requester_aliases(tmp_path: Path) -> None:
    """Non-admin list_triggers returns triggers owned by any equivalent alias of the requester."""
    _record_rooms(tmp_path)
    config = _config()
    config.authorization.aliases = {"@owner:example.org": ["@bridge-owner:example.org"]}
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config)):
        assert (
            _payload(await tool.triggers_write(action="create", trigger_id="alias-direct", public_key=_PUBLIC_KEY))[
                "status"
            ]
            == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="watch_room", prompt="Alias watch", trigger_id="alias-reactive"))[
                "status"
            ]
            == "ok"
        )

    with tool_runtime_context(_context(tmp_path, requester_id="@bridge-owner:example.org", config=config)):
        listed = _payload(await tool.triggers_read(action="list"))

    assert listed["status"] == "ok", listed
    assert {item["trigger_id"] for item in listed["triggers"]} == {"alias-direct", "alias-reactive"}
    assert [item["trigger_id"] for item in listed["external_triggers"]] == ["alias-direct"]
    assert [item["trigger_id"] for item in listed["reactive_triggers"]] == ["alias-reactive"]


@pytest.mark.asyncio
async def test_reenabling_disabled_room_message_trigger_advances_cursor_forward(tmp_path: Path) -> None:
    """Re-enabling a paused room_message trigger advances a stale cursor to now_ms without regressing newer cursors."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path)):
        created = _payload(
            await tool.triggers_write(action="watch_room", prompt="Pause test", trigger_id="paused-watch"),
        )
        assert created["status"] == "ok", created
        assert (
            _payload(await tool.triggers_write(action="set_enabled", trigger_id="paused-watch", enabled=False))[
                "status"
            ]
            == "ok"
        )

    # Simulate an old cursor from days ago by rewriting the cursor row in SQLite directly
    with store._write_transaction() as conn:
        conn.execute(
            "UPDATE room_cursors SET created_ts = ?, logical_event_id = ? WHERE trigger_id = ?",
            (1_000_000, "$stale:example.org", "paused-watch"),
        )
    stale_cursor = store.get_room_cursor("paused-watch")
    assert stale_cursor is not None
    assert stale_cursor.created_ts == 1_000_000

    before_reenable_ms = int(time.time() * 1000)
    with tool_runtime_context(_context(tmp_path)):
        reenabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id="paused-watch", enabled=True))
    assert reenabled["status"] == "ok", reenabled
    assert reenabled["trigger"]["enabled"] is True

    advanced_cursor = store.get_room_cursor("paused-watch")
    assert advanced_cursor is not None
    assert advanced_cursor.created_ts >= before_reenable_ms
    assert advanced_cursor.logical_event_id == ""

    # If the cursor is already ahead of now_ms, re-enabling preserves the newer cursor
    ahead_ts = int(time.time() * 1000) + 60_000
    with tool_runtime_context(_context(tmp_path)):
        assert (
            _payload(await tool.triggers_write(action="set_enabled", trigger_id="paused-watch", enabled=False))[
                "status"
            ]
            == "ok"
        )
    with store._write_transaction() as conn:
        conn.execute(
            "UPDATE room_cursors SET created_ts = ?, logical_event_id = ? WHERE trigger_id = ?",
            (ahead_ts, "$future:example.org", "paused-watch"),
        )
    with tool_runtime_context(_context(tmp_path)):
        assert (
            _payload(await tool.triggers_write(action="set_enabled", trigger_id="paused-watch", enabled=True))["status"]
            == "ok"
        )
    kept_cursor = store.get_room_cursor("paused-watch")
    assert kept_cursor is not None
    assert kept_cursor.created_ts == ahead_ts
    assert kept_cursor.logical_event_id == "$future:example.org"


@pytest.mark.asyncio
async def test_watch_thread_normalizes_tag_names_and_rejects_invalid_tags(tmp_path: Path) -> None:
    """watch_thread normalizes tag='needs_review' to 'needs-review' and rejects invalid tag names cleanly."""
    _record_rooms(tmp_path)
    config = _config()
    tool = TriggersTools()
    existing_state = ThreadTagsState(
        room_id="!lobby:example.org",
        thread_root_id="$thread1",
        tags={"needs-review": ThreadTagRecord(set_by="@owner:example.org", set_at=datetime.now(UTC))},
    )

    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.reactive_triggers.management.get_thread_tags", new=AsyncMock(return_value=existing_state)),
    ):
        created = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Follow up on review",
                tag="needs_review",
                transition="added",
                trigger_id="norm-tag-watch",
            ),
        )
        assert created["status"] == "ok", created
        assert created["trigger"]["source"]["tag"] == "needs-review"
        assert created["already_in_state"] is True

        for bad_tag in ("", "   ", "bad!tag", "!!!"):
            bad = _payload(await tool.triggers_write(action="watch_thread", prompt="Bad", tag=bad_tag))
            assert bad["status"] == "error", (bad_tag, bad)


@pytest.mark.asyncio
async def test_reenabling_thread_tag_trigger_refreshes_checkpoint_from_live_room_state(tmp_path: Path) -> None:
    """Re-enabling a disabled thread_tag rule refreshes thread_checkpoints from live room state without firing."""
    _record_rooms(tmp_path)
    config = _config()
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    # Create watch_thread(once=True) with resolved initially absent
    absent_state = ThreadTagsState(room_id="!lobby:example.org", thread_root_id="$thread1", tags={})
    present_state = ThreadTagsState(
        room_id="!lobby:example.org",
        thread_root_id="$thread1",
        tags={"resolved": ThreadTagRecord(set_by="@owner:example.org", set_at=datetime.now(UTC))},
    )

    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.reactive_triggers.management.get_thread_tags", new=AsyncMock(return_value=absent_state)),
    ):
        res = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="On resolve",
                tag="resolved",
                once=True,
                trigger_id="rearm-tag",
            ),
        )
        assert res["status"] == "ok", res

    # Simulate first firing consumed once=True with checkpoint tag_present=True
    rule = store.get_trigger("rearm-tag")
    assert rule is not None
    store.update_thread_checkpoint_and_enqueue(
        "rearm-tag",
        tag_present=True,
        state_event_id="$res1",
        firing_dedupe_key="$res1",
        event=TriggerEvent(
            source_type="thread_tag",
            source_id="!lobby:example.org",
            kind="thread_tag.added",
            event_id="$res1",
            timestamp=time.time(),
            room_id="!lobby:example.org",
            thread_id="$thread1",
        ),
        expected_rule_uid=rule.rule_uid,
    )
    assert store.claim_firing(1) == "claimed"
    assert store.mark_delivered(1, "$sent1") is True

    # Scenario A: thread reopened offline while disabled -> disable_trigger(enabled=True) refreshes checkpoint to False
    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.reactive_triggers.management.get_thread_tags", new=AsyncMock(return_value=absent_state)),
    ):
        reenabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id="rearm-tag", enabled=True))
    assert reenabled["status"] == "ok", reenabled
    cp = store.get_thread_checkpoint("rearm-tag")
    assert cp is not None
    assert cp.tag_present is False
    assert store.list_due_firings() == []

    # Scenario B: disabled again -> tag added while disabled -> re-enable refreshes checkpoint to True WITHOUT firing
    with tool_runtime_context(_context(tmp_path, config=config)):
        assert (
            _payload(await tool.triggers_write(action="set_enabled", trigger_id="rearm-tag", enabled=False))["status"]
            == "ok"
        )
    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.reactive_triggers.management.get_thread_tags", new=AsyncMock(return_value=present_state)),
    ):
        reenabled2 = _payload(await tool.triggers_write(action="set_enabled", trigger_id="rearm-tag", enabled=True))
    assert reenabled2["status"] == "ok", reenabled2
    cp2 = store.get_thread_checkpoint("rearm-tag")
    assert cp2 is not None
    assert cp2.tag_present is True
    assert store.list_due_firings() == []


@pytest.mark.asyncio
async def test_expired_watch_requires_extending_expiry_to_reenable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An expired watch is inactive, and rejected re-enables leave its checkpoint untouched."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    trigger_id = "expiring-watch"
    error = "Expired trigger cannot be re-enabled; extend its expiry first."
    now = time.time()
    monkeypatch.setattr("mindroom.custom_tools.triggers.time", SimpleNamespace(time=lambda: now))
    get_tags = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.reactive_triggers.management.get_thread_tags", get_tags)

    with tool_runtime_context(_context(tmp_path)):
        created = _payload(
            await tool.triggers_write(
                action="watch_thread",
                trigger_id=trigger_id,
                prompt="Follow up on review",
                expires_in_hours=1,
            ),
        )
        assert created["status"] == "ok", created
        initial = store.get_thread_checkpoint(trigger_id)
        assert initial is not None
        get_tags.reset_mock()
        now = created["trigger"]["expires_at"]

        active = _payload(await tool.triggers_read(action="list", include_disabled=False))
        assert active["reactive_triggers"] == []
        listed = _payload(await tool.triggers_read(action="list", include_disabled=True))
        [watch] = listed["reactive_triggers"]
        assert (watch["trigger_id"], watch["enabled"], watch["disabled_reason"]) == (trigger_id, False, "expired")
        dry_run = _payload(
            await tool.triggers_read(action="test", trigger_id=trigger_id, sample_data={"tag": "resolved"}),
        )
        assert dry_run["would_fire"] is False
        assert "currently expired" in dry_run["note"]

        unchanged = store.get_trigger(trigger_id)
        denied = _payload(await tool.triggers_write(action="set_enabled", trigger_id=trigger_id, enabled=True))
        assert (denied["status"], denied["message"]) == ("error", error)
        assert store.get_trigger(trigger_id) == unchanged
        disabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id=trigger_id, enabled=False))
        assert (disabled["status"], disabled["trigger"]["disabled_reason"]) == ("ok", "manual")

        for action in ("set_enabled", "update"):
            denied = _payload(await tool.triggers_write(action=action, trigger_id=trigger_id, enabled=True))
            assert (denied["status"], denied["message"]) == ("error", error)
        get_tags.assert_not_awaited()
        assert store.get_thread_checkpoint(trigger_id) == initial

        renewed = _payload(
            await tool.triggers_write(
                action="update",
                trigger_id=trigger_id,
                enabled=True,
                expires_in_hours=24,
            ),
        )
        assert renewed["status"] == "ok", renewed
        assert renewed["trigger"]["expires_at"] == now + 86400
        assert (renewed["trigger"]["enabled"], renewed["trigger"]["disabled_reason"]) == (True, None)
        get_tags.assert_awaited_once()


@pytest.mark.asyncio
async def test_renewing_expired_room_watch_advances_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a successful renewal of an expired room watch advances its cursor."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    trigger_id = "expiring-room-watch"
    now = time.time()
    monkeypatch.setattr("mindroom.custom_tools.triggers.time", SimpleNamespace(time=lambda: now))

    with tool_runtime_context(_context(tmp_path, config=_config(max_reactive_triggers_per_owner=1))):
        created = _payload(
            await tool.triggers_write(action="watch_room", trigger_id=trigger_id, prompt="Watch", expires_in_hours=1),
        )
        assert created["status"] == "ok", created
        initial = RoomCursor(created_ts=int(now * 1000), logical_event_id="")
        assert store.get_room_cursor(trigger_id) == initial
        now = created["trigger"]["expires_at"] + 60

        blocker = _payload(await tool.triggers_write(action="watch_room", trigger_id="blocker", prompt="Watch"))
        assert blocker["status"] == "ok", blocker
        rejected = _payload(await tool.triggers_write(action="update", trigger_id=trigger_id, expires_in_hours=24))
        assert rejected["status"] == "error"
        assert "reactive trigger limit" in rejected["message"]
        assert store.get_room_cursor(trigger_id) == initial

        assert store.delete_trigger("blocker")
        renewed = _payload(await tool.triggers_write(action="update", trigger_id=trigger_id, expires_in_hours=24))

    assert renewed["status"] == "ok", renewed
    assert renewed["trigger"]["enabled"] is True
    assert store.get_room_cursor(trigger_id) == RoomCursor(created_ts=int(now * 1000), logical_event_id="")


@pytest.mark.asyncio
async def test_renewing_expired_thread_watch_refreshes_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a successful renewal starts an expired thread watch from the current tag state, without firing."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    trigger_id = "expiring-thread-watch"
    now = time.time()
    monkeypatch.setattr("mindroom.custom_tools.triggers.time", SimpleNamespace(time=lambda: now))
    get_tags = AsyncMock(return_value=None)
    monkeypatch.setattr("mindroom.reactive_triggers.management.get_thread_tags", get_tags)

    with tool_runtime_context(_context(tmp_path, config=_config(max_reactive_triggers_per_owner=1))):
        created = _payload(
            await tool.triggers_write(action="watch_thread", trigger_id=trigger_id, prompt="Watch", expires_in_hours=1),
        )
        assert created["status"] == "ok", created
        initial = store.get_thread_checkpoint(trigger_id)
        assert initial is not None
        assert initial.tag_present is False
        now = created["trigger"]["expires_at"] + 60
        get_tags.reset_mock()
        get_tags.return_value = ThreadTagsState(
            room_id="!lobby:example.org",
            thread_root_id="$thread_root:example.org",
            tags={"resolved": ThreadTagRecord(set_by="@owner:example.org", set_at=datetime.fromtimestamp(now, UTC))},
        )

        blocker = _payload(await tool.triggers_write(action="watch_room", trigger_id="blocker", prompt="Watch"))
        assert blocker["status"] == "ok", blocker
        rejected = _payload(await tool.triggers_write(action="update", trigger_id=trigger_id, expires_in_hours=24))
        assert rejected["status"] == "error"
        assert "reactive trigger limit" in rejected["message"]
        assert store.get_thread_checkpoint(trigger_id) == initial

        assert store.delete_trigger("blocker")
        get_tags.reset_mock()
        renewed = _payload(await tool.triggers_write(action="update", trigger_id=trigger_id, expires_in_hours=24))

    assert renewed["status"] == "ok", renewed
    assert renewed["trigger"]["enabled"] is True
    get_tags.assert_awaited_once()
    refreshed = store.get_thread_checkpoint(trigger_id)
    assert refreshed is not None
    assert refreshed.tag_present is True
    assert store.list_due_firings() == []


@pytest.mark.asyncio
async def test_concurrent_cross_store_trigger_id_creation_is_serialized(tmp_path: Path) -> None:
    """Concurrent direct + reactive trigger creation with the same trigger_id allows at most one winner."""
    _record_rooms(tmp_path)
    config = _config()
    tool = TriggersTools()
    ctx = _context(tmp_path, config=config)

    async def _create_direct() -> dict[str, Any]:
        with tool_runtime_context(ctx):
            return _payload(await tool.triggers_write(action="create", trigger_id="race-id", public_key=_PUBLIC_KEY))

    async def _create_reactive() -> dict[str, Any]:
        with tool_runtime_context(ctx):
            return _payload(await tool.triggers_write(action="watch_room", prompt="Watch", trigger_id="race-id"))

    res_direct, res_reactive = await asyncio.gather(_create_direct(), _create_reactive())
    statuses = sorted([res_direct["status"], res_reactive["status"]])
    assert statuses == ["error", "ok"], (res_direct, res_reactive)


@pytest.mark.asyncio
async def test_unified_triggers_schema_size_and_required_arg_validation(tmp_path: Path) -> None:
    """TriggersTools exposes split `triggers_read` + `triggers_write` tools with strict boundary enforcement."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    adapted = adapt_toolkit(tool)
    by_name = {fn.name: fn for fn in adapted.functions}
    assert list(by_name) == ["triggers_read", "triggers_write"]
    assert (by_name["triggers_read"].offer_background_after, by_name["triggers_read"].offer_output_path) == (
        False,
        True,
    )
    assert (by_name["triggers_write"].offer_background_after, by_name["triggers_write"].offer_output_path) == (
        False,
        False,
    )
    assert len(by_name["triggers_read"].parameters["properties"]) == 8
    write = by_name["triggers_write"]
    assert len(write.parameters["properties"]) == 44
    assert write.parameters["properties"]["draft_only"]["type"] == "boolean"
    assert write.parameters["properties"]["silent"] == {"type": "boolean"}
    assert write.parameters["properties"]["triage_judgment"] == {"type": "string"}
    assert write.parameters["properties"]["heartbeat_interval_seconds"] == {"type": "integer"}
    assert write.description is not None
    for line in (
        "For polling, prefer `watch_script`; use `create` only for senders that can't run inside MindRoom.",
        "Before reporting success, have the real watcher process send a test delivery, not your shell.",
    ):
        assert line in write.description.splitlines()
    serialized_schema = json.dumps(
        [{"name": fn.name, "description": fn.description, "parameters": fn.parameters} for fn in adapted.functions],
    )
    assert len(serialized_schema.encode()) < 7500

    with tool_runtime_context(_context(tmp_path)):
        with pytest.raises(ValidationError, match="heartbeat_interval_seconds"):
            await write.entrypoint(action="update", trigger_id="direct", heartbeat_interval_seconds=0.0)
        write_cases: list[tuple[dict[str, Any], str]] = [
            ({"action": "watch_room"}, "prompt is required"),
            ({"action": "watch_thread"}, "prompt is required"),
            ({"action": "watch_pr"}, "repo is required"),
            ({"action": "watch_pr", "repo": "org/repo"}, "number is required"),
            ({"action": "watch_pr", "repo": "org/repo", "number": True}, "positive integer"),
            ({"action": "watch_pr", "repo": "org/repo", "number": 0}, "positive integer"),
            ({"action": "subscribe_event", "kind": "push", "prompt": "Go"}, "source_id is required"),
            ({"action": "subscribe_event", "source_id": "gh", "prompt": "Go"}, "kind is required"),
            ({"action": "subscribe_event", "source_id": "gh", "kind": "push"}, "prompt is required"),
            ({"action": "create", "public_key": _PUBLIC_KEY}, "trigger_id is required"),
            ({"action": "create", "trigger_id": "x"}, "public_key is required"),
            ({"action": "update", "prompt": "New"}, "trigger_id is required"),
            ({"action": "set_enabled"}, "trigger_id is required"),
            ({"action": "delete"}, "trigger_id is required"),
            ({"action": "rotate_key", "public_key": _PUBLIC_KEY}, "trigger_id is required"),
            ({"action": "rotate_key", "trigger_id": "x"}, "public_key is required"),
            ({"action": "list"}, "Use triggers_read(action='list') instead."),
            ({"action": "bogus"}, "Unsupported triggers_write action"),
        ]
        for kwargs, expected_msg in write_cases:
            res = _payload(await tool.triggers_write(**kwargs))
            assert res["status"] == "error", (kwargs, res)
            assert expected_msg in res["message"], (kwargs, res)
            if kwargs["action"] == "bogus":
                assert "Use " not in res["message"]

        read_cases: list[tuple[dict[str, Any], str]] = [
            ({"action": "test"}, "trigger_id is required"),
            ({"action": "watch_room"}, "Use triggers_write(action='watch_room') instead."),
            ({"action": "delete"}, "Use triggers_write(action='delete') instead."),
            ({"action": "bogus"}, "Unsupported triggers_read action"),
        ]
        for kwargs, expected_msg in read_cases:
            res = _payload(await tool.triggers_read(**kwargs))
            assert res["status"] == "error", (kwargs, res)
            assert expected_msg in res["message"], (kwargs, res)


@pytest.mark.asyncio
async def test_triggers_rejects_unsupported_parameters_per_action(tmp_path: Path) -> None:
    """Passing parameters unsupported by an action returns an error and creates no trigger."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path)):
        watch_thread_res = _payload(
            await tool.triggers_write(
                action="watch_thread",
                prompt="Notify me",
                triage_judgment="typesafe",
                triage_instructions="Only prod",
            ),
        )
        assert watch_thread_res["status"] == "error"
        assert "triage_instructions" in watch_thread_res["message"]
        assert "triage_judgment" in watch_thread_res["message"]
        assert ReactiveTriggerStore(_runtime_paths(tmp_path)).list_triggers() == []

        list_res = _payload(await tool.triggers_read(action="list", trigger_id="x", limit=5))
        assert list_res["status"] == "error"
        assert "trigger_id" in list_res["message"]
        assert "limit" in list_res["message"]

        history_res = _payload(await tool.triggers_read(action="history", include_disabled=True))
        assert history_res["status"] == "error"
        assert "include_disabled" in history_res["message"]

        delete_res = _payload(await tool.triggers_write(action="delete", trigger_id="x", enabled=False))
        assert delete_res["status"] == "error"
        assert "enabled" in delete_res["message"]

        bool_defaults_res = _payload(
            await tool.triggers_write(action="delete", trigger_id="x", new_thread=True),
        )
        assert bool_defaults_res["status"] == "error"
        assert "new_thread" in bool_defaults_res["message"]

        watch_pr_unsup = _payload(
            await tool.triggers_write(
                action="watch_pr",
                repo="org/repo",
                number=1,
                room_id="!lobby:example.org",
                triage_instructions="Only prod",
            ),
        )
        assert watch_pr_unsup["status"] == "error"
        assert "room_id" in watch_pr_unsup["message"]
        assert "triage_instructions" in watch_pr_unsup["message"]


@pytest.mark.asyncio
async def test_list_returns_safe_authorized_event_sources_metadata(tmp_path: Path) -> None:
    """Action `list` returns sorted authorized event_sources metadata without secrets, keys, or unauthorized sources."""
    _record_rooms(tmp_path)
    config = _config(
        admin_users=["@admin:example.org"],
        event_sources={
            "zeta_hmac": HmacEventSourceConfig(
                secret_env="ZETA_SECRET",  # noqa: S106
                allowed_kinds=["alert.fired", "alert.resolved"],
                subscribers=["@owner:example.org"],
            ),
            "alpha_gh": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["mindroom-ai/mindroom"],
                allowed_events=["pull_request", "release"],
                subscribers=["@owner:example.org"],
            ),
            "secret_ed25519": Ed25519EventSourceConfig(
                public_key=_PUBLIC_KEY,
                allowed_kinds=["ops.deploy"],
                subscribers=["@admin:example.org"],
            ),
        },
    )
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config)):
        owner_list = _payload(await tool.triggers_read(action="list"))
    assert owner_list["status"] == "ok"
    assert owner_list["event_sources"] == [
        {
            "source_id": "alpha_gh",
            "kind": "github",
            "allowed_repos": ["mindroom-ai/mindroom"],
            "allowed_events": ["pull_request", "release"],
        },
        {
            "source_id": "zeta_hmac",
            "kind": "hmac",
            "allowed_kinds": ["alert.fired", "alert.resolved"],
        },
    ]
    serialized = json.dumps(owner_list)
    assert "GH_SECRET" not in serialized
    assert "ZETA_SECRET" not in serialized
    assert _PUBLIC_KEY not in serialized
    assert "secret_ed25519" not in serialized

    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config)):
        admin_list = _payload(await tool.triggers_read(action="list"))
    assert [src["source_id"] for src in admin_list["event_sources"]] == ["alpha_gh", "secret_ed25519", "zeta_hmac"]
    assert "public_key" not in json.dumps(admin_list["event_sources"])
    assert "secret_env" not in json.dumps(admin_list["event_sources"])

    disabled_config = _config(reactive_enabled=False, event_sources=config.triggers.event_sources)
    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=disabled_config)):
        disabled_list = _payload(await tool.triggers_read(action="list"))
    assert disabled_list["event_sources"] == []


@pytest.mark.asyncio
async def test_update_modifies_reactive_rule_in_place_preserving_state_and_clearing_fields(tmp_path: Path) -> None:
    """Action `update` mutates fields in place, preserves rule_uid/fire_count/cursors/thread_keys, and clears fields."""
    _record_rooms(tmp_path)
    orchestrator = _make_orchestrator()
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path, orchestrator=orchestrator)):
        created = _payload(
            await tool.triggers_write(
                action="watch_room",
                trigger_id="edit-room",
                prompt="Initial prompt",
                description="Initial desc",
                pattern=r"\berror\b",
                senders=["@alice:example.org"],
                include_bots=True,
                triage_instructions="Only prod",
                triage_judgment="quick",
                new_thread=True,
                thread_key="alerts",
            ),
        )
        assert created["status"] == "ok", created
        assert created["trigger"]["source"]["include_bots"] is True

    before = store.get_trigger("edit-room")
    assert before is not None
    saved_cursor = RoomCursor(created_ts=int(time.time() * 1000) + 10_000, logical_event_id="$cur1")
    assert store.advance_room_cursor("edit-room", saved_cursor, expected_rule_uid=before.rule_uid) is True
    assert (
        store.save_thread_key_binding("edit-room", "alerts", "$root_alert", expected_rule_uid=before.rule_uid) is True
    )
    store.enqueue_firing(
        "edit-room",
        "$ev1",
        TriggerEvent(
            source_type="room_message",
            source_id="!lobby:example.org",
            kind="room.message",
            event_id="$ev1",
            timestamp=time.time(),
            room_id="!lobby:example.org",
            actor="@alice:example.org",
            text="error happened",
        ),
    )
    assert store.claim_firing(1) == "claimed"
    assert store.mark_delivered(1, "$sent1") is True
    after_fire = store.get_trigger("edit-room")
    assert after_fire is not None

    orchestrator.reactive_triggers.notify_work.reset_mock()
    with tool_runtime_context(_context(tmp_path, orchestrator=orchestrator)):
        updated = _payload(
            await tool.triggers_write(
                action="update",
                trigger_id="edit-room",
                prompt="Updated prompt",
                description="Updated desc",
                pattern="",
                senders=[],
                include_bots=False,
                triage_instructions="",
                cooldown_seconds=30,
                max_fires_per_hour=5,
                once=True,
            ),
        )
        assert updated["status"] == "ok", updated
        tr = updated["trigger"]
        assert (tr["target"]["prompt"], tr["description"], tr["source"]["pattern"], tr["source"]["senders"]) == (
            "Updated prompt",
            "Updated desc",
            None,
            [],
        )
        assert (tr["source"]["include_bots"], tr["triage"], tr["cooldown_seconds"], tr["max_fires_per_hour"]) == (
            False,
            None,
            30,
            5,
        )
        assert (tr["once"], tr["fire_count"], tr["last_fired_at"]) == (True, 1, after_fire.last_fired_at)
        orchestrator.reactive_triggers.notify_work.assert_called_once()

        tweak = _payload(await tool.triggers_write(action="update", trigger_id="edit-room", description="Tweaked"))
        assert tweak["status"] == "ok"
        assert (tweak["trigger"]["target"]["prompt"], tweak["trigger"]["cooldown_seconds"]) == ("Updated prompt", 30)

    persisted = store.get_trigger("edit-room")
    assert persisted is not None
    assert (persisted.rule_uid, persisted.fire_count) == (before.rule_uid, 1)
    assert store.get_room_cursor("edit-room") == saved_cursor
    assert store.get_thread_key_binding("edit-room", "alerts") == "$root_alert"


@pytest.mark.asyncio
async def test_update_triage_preserves_deleted_alias_until_explicit_reset(tmp_path: Path) -> None:
    """Rule edits and disabling work with a deleted alias; touching triage requires a usable alias."""
    _record_rooms(tmp_path)
    config = _config()
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path, config=config)):
        created = _payload(
            await tool.triggers_write(
                action="watch_room",
                trigger_id="edit-triage",
                prompt="Watch",
                triage_instructions="Check urgency",
                triage_judgment="  quick  ",
                triage_threshold=0.0,
            ),
        )
        assert created["status"] == "ok", created
        triage = {"instructions": "Check urgency", "judgment": "quick", "threshold": 0.0}
        assert created["trigger"]["triage"] == triage
        del config.judgments["quick"]

        untouched = _payload(
            await tool.triggers_write(action="update", trigger_id="edit-triage", enabled=False, prompt="New prompt"),
        )
        assert untouched["status"] == "ok", untouched
        assert untouched["trigger"]["enabled"] is False
        assert untouched["trigger"]["target"]["prompt"] == "New prompt"
        assert untouched["trigger"]["triage"] == triage

        missing = _payload(
            await tool.triggers_write(action="update", trigger_id="edit-triage", triage_threshold=0.9),
        )
        assert missing["status"] == "error"
        assert missing["message"] == "Unknown triage_judgment 'quick'. Available judgment aliases: default, typesafe"

        reset = _payload(await tool.triggers_write(action="update", trigger_id="edit-triage", triage_judgment=""))
        assert reset["status"] == "ok", reset
        assert reset["trigger"]["triage"] == {**triage, "judgment": None}

        for alias, threshold in [("", None), ("typesafe", None), (None, 0.0)]:
            blocked = _payload(
                await tool.triggers_write(
                    action="update",
                    trigger_id="edit-triage",
                    triage_instructions="",
                    triage_judgment=alias,
                    triage_threshold=threshold,
                ),
            )
            assert blocked["status"] == "error"
            assert "while clearing triage_instructions" in blocked["message"]

        cleared = _payload(
            await tool.triggers_write(action="update", trigger_id="edit-triage", triage_instructions=""),
        )
        assert cleared["status"] == "ok", cleared
        assert cleared["trigger"]["triage"] is None


@pytest.mark.asyncio
async def test_update_validates_external_match_and_rejects_invalid_updates(tmp_path: Path) -> None:
    """Action `update` re-validates external match filters and rejects direct, immutable, mismatched, or unauthorized edits."""
    _record_rooms(tmp_path)
    config = _config(
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/app", "org/other"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path, config=config)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", trigger_id="r1", prompt="Watch"))["status"] == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="create", trigger_id="d1", public_key=_PUBLIC_KEY))["status"]
            == "ok"
        )
        assert (
            _payload(
                await tool.triggers_write(
                    action="subscribe_event",
                    trigger_id="e1",
                    source_id="github",
                    kind="pull_request.merged",
                    prompt="PR",
                    match={"repo": "org/app"},
                ),
            )["status"]
            == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="update", trigger_id="e1", match={"repo": "evil/repo"}))["status"]
            == "error"
        )
        good_match = _payload(await tool.triggers_write(action="update", trigger_id="e1", match={"repo": "org/other"}))
        assert good_match["status"] == "ok"
        assert good_match["trigger"]["source"]["match"] == {"repo": "org/other"}

        for bad_kwargs in (
            {"trigger_id": "d1", "prompt": "x"},
            {"trigger_id": "r1"},
            {"trigger_id": "r1", "room_id": "other-room", "prompt": "x"},
            {"trigger_id": "r1", "match": {"repo": "org/app"}},
            {"trigger_id": "e1", "pattern": "abc"},
            {"trigger_id": "e1", "include_bots": True},
        ):
            assert _payload(await tool.triggers_write(action="update", **bad_kwargs))["status"] == "error", bad_kwargs

    with tool_runtime_context(_context(tmp_path, requester_id="@other-owner:example.org", config=config)):
        assert (
            _payload(await tool.triggers_write(action="update", trigger_id="r1", prompt="Hijack"))["status"] == "error"
        )


@pytest.mark.asyncio
async def test_direct_heartbeat_interval_create_update_and_clear_are_owner_only(tmp_path: Path) -> None:
    """Manage the heartbeat interval through the tool without permitting other direct edits."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@admin:example.org"])
    tool = TriggersTools()
    invalid_intervals: tuple[Any, ...] = (0, 30.0, True, 604801)
    with tool_runtime_context(_context(tmp_path, config=config)):
        for interval in invalid_intervals:
            invalid = await tool.triggers_write(
                action="create",
                trigger_id="sender",
                public_key=_PUBLIC_KEY,
                heartbeat_interval_seconds=interval,
            )
            assert _payload(invalid)["status"] == "error", invalid
        created = await tool.triggers_write(
            action="create",
            trigger_id="sender",
            public_key=_PUBLIC_KEY,
            heartbeat_interval_seconds=30,
            silent=True,
        )
        trigger = _payload(created)["trigger"]
        assert "silent" not in trigger
        assert trigger["target"]["silent"] is True
        updated = _payload(await tool.triggers_write(action="update", trigger_id="sender", silent=False))["trigger"]
        assert updated["target"]["silent"] is False
        assert updated["heartbeat_interval_seconds"] == 30
        assert trigger["heartbeat_interval_seconds"] == 30
        assert trigger["last_heartbeat_at"] is None
        assert trigger["heartbeat_alerted_at"] is None
        invalid_updates: tuple[dict[str, Any], ...] = (
            {"heartbeat_interval_seconds": False},
            {"heartbeat_interval_seconds": 0.0},
            {"heartbeat_interval_seconds": 60, "prompt": "x"},
        )
        for bad_args in invalid_updates:
            invalid = await tool.triggers_write(action="update", trigger_id="sender", **bad_args)
            assert _payload(invalid)["status"] == "error", invalid

        reactive = await tool.triggers_write(action="watch_room", trigger_id="reactive", prompt="Watch")
        assert _payload(reactive)["status"] == "ok"
        invalid = await tool.triggers_write(action="update", trigger_id="reactive", heartbeat_interval_seconds=60)
        assert _payload(invalid)["message"] == "heartbeat_interval_seconds is only supported for direct triggers."

    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config)):
        denied = _payload(
            await tool.triggers_write(action="update", trigger_id="sender", heartbeat_interval_seconds=60),
        )
        assert denied["status"] == "error"
        assert "only be changed by its owner" in denied["message"]

    with tool_runtime_context(_context(tmp_path, config=config)):
        for interval, expected in ((60, 60), (0, None)):
            updated = await tool.triggers_write(
                action="update",
                trigger_id="sender",
                heartbeat_interval_seconds=interval,
            )
            assert _payload(updated)["trigger"]["heartbeat_interval_seconds"] == expected


@pytest.mark.asyncio
async def test_history_pagination_owner_isolation_admin_visibility_and_truncation(tmp_path: Path) -> None:
    """Action `history` returns newest-first firings, clamps limit, enforces owner/admin access, and truncates text."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@admin:example.org"])
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", prompt="Owner", trigger_id="owner-r"))["status"]
            == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="create", trigger_id="direct-r", public_key=_PUBLIC_KEY))[
                "status"
            ]
            == "ok"
        )
    with tool_runtime_context(_context(tmp_path, requester_id="@other-owner:example.org", config=config)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", prompt="Other", trigger_id="other-r"))["status"]
            == "ok"
        )

    long_text = "x" * 400
    for idx, (tid, text) in enumerate([("owner-r", "first"), ("other-r", "secret"), ("owner-r", long_text)], start=1):
        store.enqueue_firing(
            tid,
            f"$ev{idx}",
            TriggerEvent(
                source_type="room_message",
                source_id="!lobby:example.org",
                kind="room.message",
                event_id=f"$ev{idx}",
                timestamp=1_000.0 + idx,
                room_id="!lobby:example.org",
                actor="@owner:example.org",
                text=text,
            ),
        )

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config)):
        owner_hist = _payload(await tool.triggers_read(action="history"))
        assert owner_hist["status"] == "ok"
        assert owner_hist["count"] == 2
        assert [row["dedupe_key"] for row in owner_hist["firings"]] == ["$ev3", "$ev1"]
        preview = owner_hist["firings"][0]["event"]["text"]
        assert len(preview) == 240
        assert preview.endswith("...")

        clamped = _payload(await tool.triggers_read(action="history", trigger_id="owner-r", limit=0))
        assert clamped["status"] == "ok"
        assert clamped["count"] == 1
        assert clamped["firings"][0]["dedupe_key"] == "$ev3"

        # Cannot inspect another owner's trigger or direct trigger
        assert _payload(await tool.triggers_read(action="history", trigger_id="other-r"))["status"] == "error"
        assert _payload(await tool.triggers_read(action="history", trigger_id="direct-r"))["status"] == "error"
        assert _payload(await tool.triggers_read(action="history", trigger_id="missing-r"))["status"] == "error"

    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config)):
        admin_hist = _payload(await tool.triggers_read(action="history", limit=500))
    assert admin_hist["status"] == "ok"
    assert [row["trigger_id"] for row in admin_hist["firings"]] == ["owner-r", "other-r", "owner-r"]
    for row in admin_hist["firings"]:
        _assert_redacted(row)


@pytest.mark.asyncio
async def test_dry_run_matches_and_runs_triage_without_side_effects(tmp_path: Path) -> None:
    """Action `test` runs deterministic matching and live triage without mutating SQLite or posting to Matrix."""
    _record_rooms(tmp_path)
    config = _config(
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/app"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path, config=config)):
        await tool.triggers_write(
            action="watch_room",
            trigger_id="test-room",
            prompt="Wake on deploy",
            pattern=r"\bdeploy\b",
            triage_instructions="Only prod failures",
            triage_judgment="quick",
            once=True,
        )
        await tool.triggers_write(
            action="subscribe_event",
            trigger_id="test-ext",
            source_id="github",
            kind="pull_request.merged",
            prompt="Merged",
            match={"repo": "org/app", "number": 7},
        )
        await tool.triggers_write(action="watch_thread", trigger_id="test-tag", prompt="Resolved", tag="resolved")
        await tool.triggers_write(action="create", trigger_id="test-direct", public_key=_PUBLIC_KEY)

    triage_mock = AsyncMock(
        side_effect=[
            TriageOutcome(act=True, reason="llm (gpt-6-mini)"),
            TriageOutcome(act=False, failure="timeout"),
        ],
    )
    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.custom_tools.triggers.evaluate_triage", new=triage_mock),
    ):
        miss = _payload(await tool.triggers_read(action="test", trigger_id="test-room", text="hello world"))
        assert (miss["matched"], miss["triage_decision"], miss["would_fire"]) == (False, None, False)
        assert (
            miss["note"]
            == "Dry run only: no state changed, no rate-limit/once quota consumed, and no Matrix message sent."
        )
        assert triage_mock.await_count == 0

        hit = _payload(await tool.triggers_read(action="test", trigger_id="test-room", text="prod deploy failed"))
        assert (hit["matched"], hit["triage_decision"], hit["triage_reason"], hit["would_fire"]) == (
            True,
            True,
            "llm (gpt-6-mini)",
            True,
        )
        assert hit["note"] == (
            "Dry run matched rule and triage "
            "(does not evaluate live policy, sender permissions, cooldown, or rate limits)."
        )

        fail_closed = _payload(await tool.triggers_read(action="test", trigger_id="test-room", text="deploy check"))
        assert (
            fail_closed["matched"],
            fail_closed["triage_decision"],
            fail_closed["triage_reason"],
            fail_closed["would_fire"],
        ) == (
            True,
            False,
            "timeout",
            False,
        )

        ext_hit = _payload(
            await tool.triggers_read(
                action="test",
                trigger_id="test-ext",
                sample_data={"repo": "org/app", "number": 7},
            ),
        )
        ext_miss = _payload(
            await tool.triggers_read(
                action="test",
                trigger_id="test-ext",
                sample_data={"repo": "org/app", "number": 8},
            ),
        )
        assert (ext_hit["would_fire"], ext_miss["matched"]) == (True, False)
        assert ext_hit["note"] == (
            "Dry run matched rule (does not evaluate live policy, sender permissions, cooldown, or rate limits)."
        )

        tag_hit = _payload(
            await tool.triggers_read(
                action="test",
                trigger_id="test-tag",
                sample_data={"tag": "resolved", "transition": "added"},
            ),
        )
        tag_miss = _payload(
            await tool.triggers_read(
                action="test",
                trigger_id="test-tag",
                sample_data={"tag": "resolved", "transition": "removed"},
            ),
        )
        assert (tag_hit["would_fire"], tag_miss["matched"]) == (True, False)

        assert _payload(await tool.triggers_read(action="test", trigger_id="test-direct"))["status"] == "error"

        await tool.triggers_write(action="set_enabled", trigger_id="test-ext", enabled=False)
        disabled_res = _payload(
            await tool.triggers_read(
                action="test",
                trigger_id="test-ext",
                sample_data={"repo": "org/app", "number": 7},
            ),
        )
        assert (disabled_res["matched"], disabled_res["would_fire"]) == (True, False)
        assert "disabled" in disabled_res["note"]

    room_rule = store.get_trigger("test-room")
    assert room_rule is not None
    assert (room_rule.enabled, room_rule.fire_count) == (True, 0)
    assert store.list_firings() == []


def _load_trigger_approval_rules(tmp_path: Path, *rules: str | tuple[str, str]) -> Config:
    runtime_paths = _runtime_paths(tmp_path)
    pairs = [(rule, "require_approval") if isinstance(rule, str) else rule for rule in rules]
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": ["triggers"]}},
        "tool_approval": {"rules": [{"match": match, "action": action} for match, action in pairs]},
    }
    return validate_config_with_runtime(data, runtime_paths)


@pytest.mark.parametrize(
    ("match", "retired"),
    [
        ("watch_room", "watch_room is now triggers_write"),
        ("watch_thread", "watch_thread is now triggers_write"),
        ("watch_pr", "watch_pr is now triggers_write"),
        ("subscribe_event", "subscribe_event is now triggers_write"),
        ("create_trigger", "create_trigger is now triggers_write"),
        ("list_triggers", "list_triggers is now triggers_read"),
        ("disable_trigger", "disable_trigger is now triggers_write"),
        ("delete_trigger", "delete_trigger is now triggers_write"),
        ("rotate_trigger_key", "rotate_trigger_key is now triggers_write"),
        ("triggers", "triggers was split into triggers_read and triggers_write"),
        ("watch_*", "watch_room is now triggers_write"),
        ("*_trigger", "create_trigger is now triggers_write"),
        ("*_trigger*", "create_trigger is now triggers_write"),
    ],
)
def test_an_approval_rule_that_stops_deciding_a_retired_trigger_function_fails(
    tmp_path: Path,
    match: str,
    retired: str,
) -> None:
    """A rule matching a retired trigger function (including old `triggers`) fails config load."""
    expected = rf"tool_approval\.rules\[1\]\.match {re.escape(repr(match))} .*{re.escape(retired)}"
    with pytest.raises(ConfigRuntimeValidationError, match=expected):
        _load_trigger_approval_rules(tmp_path, "run_shell_command", match)


def test_an_earlier_approval_rule_that_takes_triggers_from_a_retired_gate_fails(tmp_path: Path) -> None:
    """A non-exact rule matching `triggers_write` with a different decision from a retired trigger gate fails config load."""
    with pytest.raises(
        ConfigRuntimeValidationError,
        match=r"rules\[1\]\.match 'create_trigger' .*create_trigger is now triggers_write",
    ):
        _load_trigger_approval_rules(tmp_path, ("trigger*", "auto_approve"), ("create_trigger", "require_approval"))
    with pytest.raises(ConfigRuntimeValidationError, match=r"rules\[0\]\.match 'create_trigger'"):
        _load_trigger_approval_rules(tmp_path, ("create_trigger", "require_approval"), ("*", "auto_approve"))
    # Same effective decision for every retired function and `triggers_read`/`triggers_write` loads cleanly.
    assert _load_trigger_approval_rules(tmp_path, ("create_trigger", "require_approval"), ("*", "require_approval"))


@pytest.mark.parametrize("match", ["triggers_read", "triggers_write", "*"])
def test_approval_rules_that_decide_triggers_load(tmp_path: Path, match: str) -> None:
    """Exact `triggers_read`/`triggers_write` rules and uniform catch-all rules load cleanly."""
    assert _load_trigger_approval_rules(tmp_path, match).tool_approval.rules[0].match == match


def test_declarative_trigger_approval_rules_enforce_retired_name_safety(tmp_path: Path) -> None:
    """Conditional `triggers_read`/`triggers_write` rules load cleanly while retired rules fail closed."""
    base = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": ["triggers"]}},
    }
    for approval in (
        {
            "default": "require_approval",
            "rules": [{"match": "triggers_read", "arguments": {"action": "list"}, "action": "auto_approve"}],
        },
        {
            "default": "auto_approve",
            "rules": [{"match": "triggers_write", "arguments": {"action": "delete"}, "action": "require_approval"}],
        },
        {
            "default": "auto_approve",
            "rules": [
                {"match": "*", "agents": "guest", "action": "require_approval"},
                {"match": ["triggers_read", "triggers_write"], "action": "auto_approve"},
                {"match": "*", "action": "require_approval"},
            ],
        },
        {
            "default": "auto_approve",
            "rules": [
                {"match": "*", "arguments": {"action": "list"}, "action": "auto_approve"},
                {"match": ["triggers_read", "triggers_write"], "action": "auto_approve"},
                {"match": "*", "action": "require_approval"},
            ],
        },
    ):
        assert validate_config_with_runtime({**base, "tool_approval": approval}, _runtime_paths(tmp_path))

    for approval in (
        {"rules": [{"match": ["delete_trigger", "slack_post"], "action": "require_approval"}]},
        {"rules": [{"match": "delete_trigger", "agents": "research", "action": "require_approval"}]},
        {"rules": [{"match": "triggers", "action": "require_approval"}]},
        {
            "rules": [
                {"match": "triggers", "action": "require_approval"},
                {"match": "triggers_write", "action": "require_approval"},
            ],
        },
        {
            "default": "require_approval",
            "rules": [{"match": "triggers_*", "arguments": {"action": "list"}, "action": "auto_approve"}],
        },
        {
            "rules": [
                {"match": "delete_trigger", "agents": "ops", "action": "require_approval"},
                {"match": "*", "agents": "ops", "action": "auto_approve"},
                {"match": "triggers_write", "action": "require_approval"},
            ],
        },
    ):
        with pytest.raises(ConfigRuntimeValidationError, match="triggers"):
            validate_config_with_runtime({**base, "tool_approval": approval}, _runtime_paths(tmp_path))


@pytest.mark.parametrize(
    "rules",
    [
        [
            {"match": "delete_*", "action": "require_approval"},
            {"match": "triggers_write", "action": "require_approval"},
        ],
        [
            {"match": "triggers_write", "action": "require_approval"},
            {"match": "delete_*", "action": "require_approval"},
        ],
    ],
)
def test_explicit_triggers_rule_with_delete_glob_loads_in_either_order(
    tmp_path: Path,
    rules: list[dict[str, str]],
) -> None:
    """An explicit exact `triggers_write` rule allows `delete_*` alongside it in either order when filesystem+triggers are enabled."""
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": ["filesystem", "triggers"]}},
        "tool_approval": {"rules": rules},
    }
    loaded = validate_config_with_runtime(data, _runtime_paths(tmp_path))
    assert [rule.match for rule in loaded.tool_approval.rules] == [rule["match"] for rule in rules]


def test_retired_trigger_approval_rule_fails_even_when_another_toolkit_offers_same_name(tmp_path: Path) -> None:
    """`delete_trigger: require_approval` still fails when `triggers` is enabled even if another toolkit offers `delete_trigger`."""
    plugin_root = tmp_path / "plugins" / "other_trigger_plugin"
    plugin_root.mkdir(parents=True)
    (plugin_root / "mindroom.plugin.json").write_text(
        json.dumps({"name": "other_trigger_plugin", "tools_module": "tools.py", "skills": []}),
        encoding="utf-8",
    )
    (plugin_root / "tools.py").write_text(
        "from mindroom.plugin_api import Toolkit\n"
        "from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess\n"
        "from mindroom.tool_system.registration import register_tool_with_metadata\n"
        "\n"
        "class OtherTriggerTool(Toolkit):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__(name='other_trigger_tool', tools=[self.delete_trigger])\n"
        "    def delete_trigger(self) -> str:\n"
        "        return 'ok'\n"
        "\n"
        "@register_tool_with_metadata(\n"
        "    name='other_trigger_tool',\n"
        "    file_access=ToolFileAccess.NONE,\n"
        "    display_name='Other Trigger Tool',\n"
        "    description='Toolkit exposing delete_trigger',\n"
        "    category=ToolCategory.DEVELOPMENT,\n"
        "    function_names=('delete_trigger',),\n"
        ")\n"
        "def other_trigger_tools():\n"
        "    return OtherTriggerTool\n",
        encoding="utf-8",
    )
    runtime_paths = _runtime_paths(tmp_path)
    base_data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "plugins": ["./plugins/other_trigger_plugin"],
        "agents": {"a": {"display_name": "A", "tools": ["triggers", "other_trigger_tool"]}},
    }
    candidate, skipped = candidate_tool_registry(Config.model_validate(base_data), runtime_paths)
    assert skipped == ()
    assert "delete_trigger" in (candidate.entries["other_trigger_tool"].function_names or ())

    data = {
        **base_data,
        "tool_approval": {
            "default": "auto_approve",
            "rules": [{"match": "delete_trigger", "action": "require_approval"}],
        },
    }
    with pytest.raises(
        ConfigRuntimeValidationError,
        match=r"tool_approval\.rules\[0\]\.match 'delete_trigger' .*delete_trigger is now triggers",
    ):
        validate_config_with_runtime(data, runtime_paths)


@pytest.mark.parametrize("tool_name", ["triggers", "external_trigger_manager"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"exclude_tools": ["create_trigger"]},
        {"exclude_tools": ["watch_pr"]},
        {"include_tools": ["watch_pr"]},
        {"include_tools": "watch_room, list_triggers"},
        {"include_tools": ["triggers"]},
        {"exclude_tools": ["triggers"]},
    ],
)
def test_retired_trigger_include_exclude_overrides_fail_config_load(
    tmp_path: Path,
    tool_name: str,
    overrides: dict[str, object],
) -> None:
    """include_tools/exclude_tools naming a retired trigger function fails config load with migration guidance."""
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": [{tool_name: overrides}]}},
    }
    with pytest.raises(ConfigRuntimeValidationError, match=r"triggers\.(in|ex)clude_tools: .* was removed; .*triggers"):
        validate_config_with_runtime(data, _runtime_paths(tmp_path))


@pytest.mark.asyncio
async def test_history_hides_and_refuses_firings_after_owner_loses_source_access(tmp_path: Path) -> None:
    """History refuses/omits pending or finished firings once a non-admin owner loses source room or event access."""
    _record_rooms(tmp_path)
    gh_source = GitHubEventSourceConfig(
        secret_env="GH_SECRET",  # noqa: S106
        allowed_repos=["org/app"],
        allowed_events=["pull_request"],
        subscribers=["@owner:example.org"],
    )
    config = _config(admin_users=["@admin:example.org"], event_sources={"github": gh_source})
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    live_members: dict[str, list[str]] = {
        "!lobby:example.org": ["@owner:example.org"],
        "!other-room:example.org": ["@owner:example.org"],
    }
    client = _room_state_client(room_members=live_members)
    other_bot = SimpleNamespace(agent_name="other", running=True, client=client)
    orch = _make_orchestrator(bots={"other": other_bot})

    # Owner watches private room A (!other-room) targeting room B (!lobby), plus lobby and github
    with tool_runtime_context(_context(tmp_path, config=config, client=client, orchestrator=orch)):
        assert (
            _payload(
                await tool.triggers_write(
                    action="watch_thread",
                    trigger_id="watch-priv-tag",
                    room_id="!other-room:example.org",
                    thread_id="$priv_thread:example.org",
                    tag="resolved",
                    prompt="Report resolution",
                    target_room_id="!lobby:example.org",
                ),
            )["status"]
            == "ok"
        )
        assert (
            _payload(
                await tool.triggers_write(
                    action="watch_room",
                    trigger_id="watch-priv-msg",
                    room_id="!other-room:example.org",
                    prompt="Report msg",
                    target_room_id="!lobby:example.org",
                ),
            )["status"]
            == "ok"
        )
        assert (
            _payload(await tool.triggers_write(action="watch_room", trigger_id="watch-lobby", prompt="Lobby"))["status"]
            == "ok"
        )
        assert (
            _payload(
                await tool.triggers_write(
                    action="subscribe_event",
                    trigger_id="watch-gh",
                    source_id="github",
                    kind="pull_request.merged",
                    prompt="PR merged",
                    match={"repo": "org/app"},
                ),
            )["status"]
            == "ok"
        )

    # Record pending firings across all rules (including pending thread_tag firing in private room A)
    for trigger_id, event in (
        (
            "watch-lobby",
            TriggerEvent(
                source_type="room_message",
                source_id="!lobby:example.org",
                kind="room.message",
                event_id="$ev_lobby",
                timestamp=1_001.0,
                room_id="!lobby:example.org",
                actor="@owner:example.org",
                text="public lobby note",
            ),
        ),
        (
            "watch-priv-tag",
            TriggerEvent(
                source_type="thread_tag",
                source_id="!other-room:example.org",
                kind="thread_tag.added",
                event_id="$ev_priv_tag",
                timestamp=1_002.0,
                room_id="!other-room:example.org",
                thread_id="$priv_thread:example.org",
                actor="@secret_user:example.org",
                text="private resolution note",
            ),
        ),
        (
            "watch-priv-msg",
            TriggerEvent(
                source_type="room_message",
                source_id="!other-room:example.org",
                kind="room.message",
                event_id="$ev_priv_msg",
                timestamp=1_003.0,
                room_id="!other-room:example.org",
                actor="@secret_user:example.org",
                text="private room message",
            ),
        ),
        (
            "watch-gh",
            TriggerEvent(
                source_type="external_event",
                source_id="github",
                kind="pull_request.merged",
                event_id="$ev_gh",
                timestamp=1_004.0,
                actor="octocat",
                text="merged PR",
                data={"repo": "org/app"},
            ),
        ),
    ):
        store.enqueue_firing(trigger_id, event.event_id, event)

    # While still joined to both rooms, unscoped history returns all 4 firings and caches each room check once
    client.room_get_state.reset_mock()
    with tool_runtime_context(_context(tmp_path, config=config, client=client, orchestrator=orch)):
        before = _payload(await tool.triggers_read(action="history"))
    assert before["status"] == "ok"
    assert [row["dedupe_key"] for row in before["firings"]] == ["$ev_gh", "$ev_priv_msg", "$ev_priv_tag", "$ev_lobby"]
    assert client.room_get_state.await_count == 2

    # Owner leaves private room A (stale client.rooms.users intentionally still contains owner!)
    live_members["!other-room:example.org"] = ["@someone_else:example.org"]
    with tool_runtime_context(_context(tmp_path, config=config, client=client, orchestrator=orch)):
        scoped_left = _payload(await tool.triggers_read(action="history", trigger_id="watch-priv-tag"))
        unscoped_left = _payload(await tool.triggers_read(action="history"))
    assert scoped_left["status"] == "error"
    assert "no longer have access to the source for trigger watch-priv-tag" in scoped_left["message"].lower()
    assert unscoped_left["status"] == "ok"
    assert [row["dedupe_key"] for row in unscoped_left["firings"]] == ["$ev_gh", "$ev_lobby"]

    # Unreadable room state fails closed even if stale cached client.rooms still lists the owner
    del live_members["!other-room:example.org"]
    with tool_runtime_context(_context(tmp_path, config=config, client=client, orchestrator=orch)):
        scoped_unreadable = _payload(await tool.triggers_read(action="history", trigger_id="watch-priv-tag"))
        unscoped_unreadable = _payload(await tool.triggers_read(action="history"))
    assert scoped_unreadable["status"] == "error"
    assert [row["dedupe_key"] for row in unscoped_unreadable["firings"]] == ["$ev_gh", "$ev_lobby"]

    # Revoking external event source subscriber access also blocks scoped and unscoped history
    revoked_config = _config(
        admin_users=["@admin:example.org"],
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/app"],
                allowed_events=["pull_request"],
                subscribers=["@other-owner:example.org"],
            ),
        },
    )
    with tool_runtime_context(_context(tmp_path, config=revoked_config, client=client, orchestrator=orch)):
        scoped_gh = _payload(await tool.triggers_read(action="history", trigger_id="watch-gh"))
        unscoped_gh = _payload(await tool.triggers_read(action="history"))
    assert scoped_gh["status"] == "error"
    assert "no longer have access to the source for trigger watch-gh" in scoped_gh["message"].lower()
    assert [row["dedupe_key"] for row in unscoped_gh["firings"]] == ["$ev_lobby"]

    # A single-human admin room still lists operational firing metadata across owners.
    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=revoked_config)):
        admin_hist = _payload(await tool.triggers_read(action="history"))
    assert admin_hist["status"] == "ok"
    assert [row["trigger_id"] for row in admin_hist["firings"]] == [
        "watch-gh",
        "watch-priv-msg",
        "watch-priv-tag",
        "watch-lobby",
    ]
    for row in admin_hist["firings"]:
        _assert_redacted(row)


@pytest.mark.asyncio
async def test_dry_run_skips_target_self_and_non_human_bots_without_invoking_triage(tmp_path: Path) -> None:
    """Dry-run `test` applies live target-self and include_bots=False exclusions before matching and triage."""
    _record_rooms(tmp_path)
    runtime_paths = _runtime_paths(tmp_path)
    domain = runtime_matrix_domain(runtime_paths)
    state = MatrixState.load(runtime_paths)
    state.add_account("agent_retired", "renamed_retired", None, domain=domain)
    save_matrix_state(state, runtime_paths)
    base_data = _config().model_dump(mode="json")
    base_data["teams"] = {
        "ops_team": {
            "display_name": "Ops Team",
            "role": "Ops",
            "agents": ["watcher", "other"],
            "rooms": ["lobby"],
            "access": {"users": ["@owner:example.org"]},
        },
    }
    config = Config.model_validate(base_data)
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, config=config)):
        await tool.triggers_write(
            action="watch_room",
            trigger_id="dr-no-bots",
            prompt="React",
            pattern=r"deploy",
            include_bots=False,
            triage_instructions="Only prod",
            triage_judgment="quick",
        )
        await tool.triggers_write(
            action="watch_room",
            trigger_id="dr-with-bots",
            prompt="React",
            pattern=r"deploy",
            include_bots=True,
            triage_instructions="Only prod",
            triage_judgment="quick",
        )
        await tool.triggers_write(
            action="watch_room",
            trigger_id="dr-team-bots",
            prompt="Team react",
            pattern=r"deploy",
            include_bots=True,
            target_agent="ops_team",
            triage_instructions="Only prod",
            triage_judgment="quick",
        )

    watcher_id = f"@mindroom_watcher:{domain}"
    other_bot_id = f"@mindroom_other:{domain}"
    triage_mock = AsyncMock(return_value=TriageOutcome(act=True, reason="llm (gpt-6-mini)"))

    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch("mindroom.custom_tools.triggers.evaluate_triage", new=triage_mock),
    ):
        # Target agent's own ID is skipped for BOTH include_bots=False and include_bots=True without calling triage
        for tid in ("dr-no-bots", "dr-with-bots"):
            res = _payload(
                await tool.triggers_read(action="test", trigger_id=tid, text="prod deploy", actor=watcher_id),
            )
            assert (res["matched"], res["would_fire"], res["triage_decision"]) == (False, False, None)
            assert "target agent or team" in res["note"].lower()
        assert triage_mock.await_count == 0

        # Target team also skips member agent messages even when include_bots=True
        team_res = _payload(
            await tool.triggers_read(action="test", trigger_id="dr-team-bots", text="prod deploy", actor=other_bot_id),
        )
        assert (team_res["matched"], team_res["would_fire"], team_res["triage_decision"]) == (False, False, None)
        assert "target agent or team" in team_res["note"].lower()
        assert triage_mock.await_count == 0

        # Current and retired bots are both skipped for human-only watches, just as in live polling.
        for bot_id in (other_bot_id, f"@renamed_retired:{domain}"):
            bot_skip = _payload(
                await tool.triggers_read(action="test", trigger_id="dr-no-bots", text="prod deploy", actor=bot_id),
            )
            assert (bot_skip["matched"], bot_skip["would_fire"], bot_skip["triage_decision"]) == (False, False, None)
            assert "include_bots=false" in bot_skip["note"].lower()
        assert triage_mock.await_count == 0

        # Other bot IS allowed when include_bots=True and invokes triage
        bot_allow = _payload(
            await tool.triggers_read(action="test", trigger_id="dr-with-bots", text="prod deploy", actor=other_bot_id),
        )
        assert (bot_allow["matched"], bot_allow["would_fire"], bot_allow["triage_decision"]) == (True, True, True)
        assert triage_mock.await_count == 1


@pytest.mark.asyncio
async def test_admin_cannot_update_another_owners_reactive_trigger_for_personal_agent_or_team(
    tmp_path: Path,
) -> None:
    """Reactive trigger `update` is strictly owner-only (including private.per=user, personal, team, and shared); admins can still set_enabled/delete."""
    _record_rooms(tmp_path)
    runtime_paths = _runtime_paths(tmp_path)
    alice = "@alice:example.org"
    trigger_admin = "@trigger-admin:example.org"
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="mind",
                user_id=alice,
                username="alice",
                agent_name="mind_alice",
                matrix_username=None,
                user_display_name="Alice",
                source_room_id="!lobby:example.org",
            ),
        ],
    )
    roster_path = personal_agent_roster_path(runtime_paths)
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    roster_path.write_text(roster.model_dump_json(), encoding="utf-8")
    data = _config(admin_users=[trigger_admin]).model_dump(exclude_unset=True)
    data["agents"]["watcher"]["access"]["users"] = [alice, trigger_admin]
    data["agents"]["private_helper"] = {
        "display_name": "Private Helper",
        "model": "default",
        "rooms": ["lobby"],
        "private": {"per": "user"},
        "access": {"users": [alice, trigger_admin]},
    }
    data["personal_agents"] = {
        "mind": {"agent": {"display_name": "Mind", "model": "default", "rooms": ["lobby"]}},
    }
    data["teams"] = {
        "alice_crew": {
            "display_name": "Alice Crew",
            "role": "Personal crew",
            "agents": ["mind_alice"],
            "rooms": ["lobby"],
            "access": {"users": [alice]},
        },
    }
    config = validate_config_with_runtime(data, runtime_paths)
    tool = TriggersTools()

    with tool_runtime_context(_context(tmp_path, requester_id=alice, config=config)):
        for trigger_id, target_agent in (
            ("alice-personal", "mind_alice"),
            ("alice-team", "alice_crew"),
            ("alice-private", "private_helper"),
            ("alice-shared", "watcher"),
        ):
            created = _payload(
                await tool.triggers_write(
                    action="watch_room",
                    trigger_id=trigger_id,
                    prompt="Initial prompt",
                    target_agent=target_agent,
                ),
            )
            assert created["status"] == "ok", created

    with tool_runtime_context(_context(tmp_path, requester_id=trigger_admin, config=config)):
        for trigger_id in ("alice-personal", "alice-team", "alice-private", "alice-shared"):
            blocked = _payload(
                await tool.triggers_write(
                    action="update",
                    trigger_id=trigger_id,
                    prompt="Admin hijacked prompt",
                ),
            )
            assert blocked["status"] == "error"
            assert blocked["message"] == (
                "Only the trigger owner can update a reactive trigger; administrators can use set_enabled or delete."
            )

        disabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id="alice-private", enabled=False))
        assert disabled["status"] == "ok"
        assert disabled["trigger"]["enabled"] is False
        reenabled = _payload(await tool.triggers_write(action="set_enabled", trigger_id="alice-private", enabled=True))
        assert reenabled["status"] == "ok"
        assert reenabled["trigger"]["enabled"] is True

    with tool_runtime_context(_context(tmp_path, requester_id=alice, config=config)):
        for trigger_id in ("alice-personal", "alice-team", "alice-private", "alice-shared"):
            owned_updated = _payload(
                await tool.triggers_write(
                    action="update",
                    trigger_id=trigger_id,
                    prompt="Alice updated prompt",
                ),
            )
            assert owned_updated["status"] == "ok"
            assert owned_updated["trigger"]["target"]["prompt"] == "Alice updated prompt"

    with tool_runtime_context(_context(tmp_path, requester_id=trigger_admin, config=config)):
        deleted = _payload(await tool.triggers_write(action="delete", trigger_id="alice-private"))
        assert deleted["status"] == "ok"
        assert deleted["trigger_id"] == "alice-private"


def test_retired_trigger_approval_check_skips_configs_without_triggers(tmp_path: Path) -> None:
    """Configs without `triggers` (or its alias) are not rejected for globs like `delete_*`."""
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": ["filesystem"]}},
        "tool_approval": {
            "rules": [{"match": "delete_*", "action": "require_approval"}],
        },
    }
    loaded = validate_config_with_runtime(data, _runtime_paths(tmp_path))
    assert loaded.tool_approval.rules[0].match == "delete_*"


@pytest.mark.parametrize("match", ["triggers_*", "*trigger*"])
@pytest.mark.parametrize(
    "tools_config",
    [
        {"agents": {"a": {"display_name": "A", "tools": ["triggers"]}}},
        {"agents": {"a": {"display_name": "A", "tools": [{"triggers": {"defer": True}}]}}},
        {"agents": {"a": {"display_name": "A", "tools": [{"external_trigger_manager": {"defer": True}}]}}},
        {"defaults": {"tools": ["triggers"]}, "agents": {"a": {"display_name": "A"}}},
        {"defaults": {"tools": ["external_trigger_manager"]}, "agents": {"a": {"display_name": "A"}}},
    ],
)
def test_retired_trigger_approval_rule_weakening_require_approval_default_fails(
    tmp_path: Path,
    match: str,
    tools_config: dict[str, object],
) -> None:
    """Under default=require_approval, a broad glob now matching `triggers_read`/`triggers_write` with auto_approve fails."""
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        **tools_config,
        "tool_approval": {
            "default": "require_approval",
            "rules": [{"match": match, "action": "auto_approve"}],
        },
    }
    expected = rf"tool_approval\.rules\[0\]\.match {re.escape(repr(match))} .*triggers_(read|write).*watch_room"
    with pytest.raises(ConfigRuntimeValidationError, match=expected):
        validate_config_with_runtime(data, _runtime_paths(tmp_path))

    # A script rule matching a broad glob under default=require_approval also weakens the default
    script_path = tmp_path / "check_triggers.py"
    script_path.write_text("def check(tool_name, arguments, agent_name): return False\n", encoding="utf-8")
    script_data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        **tools_config,
        "tool_approval": {
            "default": "require_approval",
            "rules": [{"match": match, "script": "check_triggers.py"}],
        },
    }
    with pytest.raises(ConfigRuntimeValidationError, match=expected):
        validate_config_with_runtime(script_data, _runtime_paths(tmp_path))


def test_explicit_triggers_rule_and_same_decision_glob_load_under_require_approval_default(
    tmp_path: Path,
) -> None:
    """Exact `triggers_read`/`triggers_write` rules and non-weakening globs still load under default=require_approval."""
    for match, action in (
        ("triggers_read", "auto_approve"),
        ("triggers_write", "auto_approve"),
        ("triggers_*", "require_approval"),
        ("*", "auto_approve"),
    ):
        data = {
            "models": {"default": {"provider": "openai", "id": "x"}},
            "agents": {"a": {"display_name": "A", "tools": ["triggers"]}},
            "tool_approval": {
                "default": "require_approval",
                "rules": [{"match": match, "action": action}],
            },
        }
        loaded = validate_config_with_runtime(data, _runtime_paths(tmp_path))
        assert loaded.tool_approval.rules[0].match == match


def test_retired_trigger_approval_rule_changing_timeout_days_fails(tmp_path: Path) -> None:
    """A retired trigger rule with a different effective timeout_days than `triggers` fails config load."""
    data = {
        "models": {"default": {"provider": "openai", "id": "x"}},
        "agents": {"a": {"display_name": "A", "tools": ["triggers"]}},
        "tool_approval": {
            "default": "require_approval",
            "timeout_days": 7,
            "rules": [{"match": "delete_trigger", "action": "require_approval", "timeout_days": 1}],
        },
    }
    with pytest.raises(
        ConfigRuntimeValidationError,
        match=r"tool_approval\.rules\[0\]\.match 'delete_trigger' .*delete_trigger is now triggers",
    ):
        validate_config_with_runtime(data, _runtime_paths(tmp_path))

    same_timeout = {
        **data,
        "tool_approval": {
            "default": "require_approval",
            "timeout_days": 7,
            "rules": [{"match": "delete_trigger", "action": "require_approval", "timeout_days": 7}],
        },
    }
    assert validate_config_with_runtime(same_timeout, _runtime_paths(tmp_path)).tool_approval.timeout_days == 7.0


@pytest.mark.asyncio
async def test_history_same_room_verifies_live_membership_and_fails_closed(tmp_path: Path) -> None:
    """Same-room history still checks live room state and fails closed when left or unreadable."""
    _record_rooms(tmp_path)
    config = _config()
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    live_members: dict[str, list[str]] = {"!lobby:example.org": ["@owner:example.org"]}
    client = _room_state_client(room_members=live_members)

    with tool_runtime_context(_context(tmp_path, config=config, client=client)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", trigger_id="watch-lobby", prompt="Lobby"))["status"]
            == "ok"
        )

    store.enqueue_firing(
        "watch-lobby",
        "$ev_lobby",
        TriggerEvent(
            source_type="room_message",
            source_id="!lobby:example.org",
            kind="room.message",
            event_id="$ev_lobby",
            timestamp=1_001.0,
            room_id="!lobby:example.org",
            actor="@someone:example.org",
            text="same room message",
        ),
    )

    # Still joined in live room state -> visible
    with tool_runtime_context(_context(tmp_path, config=config, client=client)):
        scoped_ok = _payload(await tool.triggers_read(action="history", trigger_id="watch-lobby"))
        unscoped_ok = _payload(await tool.triggers_read(action="history"))
    assert [row["dedupe_key"] for row in scoped_ok["firings"]] == ["$ev_lobby"]
    assert [row["dedupe_key"] for row in unscoped_ok["firings"]] == ["$ev_lobby"]

    # Requester leaves live room state even though stale client.rooms still contains them
    live_members["!lobby:example.org"] = ["@someone:example.org"]
    with tool_runtime_context(_context(tmp_path, config=config, client=client)):
        scoped_left = _payload(await tool.triggers_read(action="history", trigger_id="watch-lobby"))
        unscoped_left = _payload(await tool.triggers_read(action="history"))
    assert scoped_left["status"] == "error"
    assert "no longer have access" in scoped_left["message"].lower()
    assert unscoped_left["status"] == "ok"
    assert unscoped_left["firings"] == []

    # Live room state becomes unreadable -> fails closed / omits rows
    del live_members["!lobby:example.org"]
    with tool_runtime_context(_context(tmp_path, config=config, client=client)):
        scoped_unreadable = _payload(await tool.triggers_read(action="history", trigger_id="watch-lobby"))
        unscoped_unreadable = _payload(await tool.triggers_read(action="history"))
    assert scoped_unreadable["status"] == "error"
    assert unscoped_unreadable["status"] == "ok"
    assert unscoped_unreadable["firings"] == []

    # Client without live state support also fails closed instead of using same-room shortcut
    no_live_client = SimpleNamespace(rooms=client.rooms)
    with tool_runtime_context(_context(tmp_path, config=config, client=no_live_client)):
        scoped_no_live = _payload(await tool.triggers_read(action="history", trigger_id="watch-lobby"))
        unscoped_no_live = _payload(await tool.triggers_read(action="history"))
    assert scoped_no_live["status"] == "error"
    assert unscoped_no_live["status"] == "ok"
    assert unscoped_no_live["firings"] == []


@pytest.mark.asyncio
async def test_history_rechecks_per_event_external_source_grants_for_non_admins(tmp_path: Path) -> None:
    """Removing one repo from allowed_repos omits only that repo's firings for a wildcard-repo rule."""
    _record_rooms(tmp_path)
    initial_config = _config(
        admin_users=["@admin:example.org"],
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/a", "org/b"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path, config=initial_config)):
        created = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                trigger_id="watch-prs",
                source_id="github",
                kind="pull_request.merged",
                prompt="Summarize merged PRs",
            ),
        )
        assert created["status"] == "ok"

    for idx, repo in enumerate(("org/a", "org/b"), start=1):
        store.enqueue_firing(
            "watch-prs",
            f"$pr_{repo}",
            TriggerEvent(
                source_type="external_event",
                source_id="github",
                kind="pull_request.merged",
                event_id=f"$pr_{repo}",
                timestamp=1_000.0 + idx,
                actor="octocat",
                text=f"merged in {repo}",
                data={"repo": repo},
            ),
        )

    narrowed_config = _config(
        admin_users=["@admin:example.org"],
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/a"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )

    with tool_runtime_context(_context(tmp_path, config=narrowed_config)):
        scoped = _payload(await tool.triggers_read(action="history", trigger_id="watch-prs"))
        scoped_limit1 = _payload(await tool.triggers_read(action="history", trigger_id="watch-prs", limit=1))
        unscoped = _payload(await tool.triggers_read(action="history"))
        unscoped_limit1 = _payload(await tool.triggers_read(action="history", limit=1))
    assert [row["dedupe_key"] for row in scoped["firings"]] == ["$pr_org/a"]
    assert [row["dedupe_key"] for row in scoped_limit1["firings"]] == ["$pr_org/a"]
    assert [row["dedupe_key"] for row in unscoped["firings"]] == ["$pr_org/a"]
    assert [row["dedupe_key"] for row in unscoped_limit1["firings"]] == ["$pr_org/a"]

    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=narrowed_config)):
        admin_scoped = _payload(await tool.triggers_read(action="history", trigger_id="watch-prs"))
        admin_unscoped = _payload(await tool.triggers_read(action="history"))
    assert len(admin_scoped["firings"]) == 2
    assert len(admin_unscoped["firings"]) == 2
    for row in (*admin_scoped["firings"], *admin_unscoped["firings"]):
        _assert_redacted(row)


@pytest.mark.asyncio
async def test_non_owner_admin_history_redacts_event_content_while_keeping_operational_metadata(
    tmp_path: Path,
) -> None:
    """Non-owner admins see operational firing metadata with event=None; admins viewing their own authorized trigger still see event."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@admin:example.org"])
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    live_members: dict[str, list[str]] = {
        "!lobby:example.org": ["@owner:example.org"],
        "!admin-room:example.org": ["@admin:example.org"],
    }
    client = _room_state_client(room_members=live_members)

    with tool_runtime_context(_context(tmp_path, requester_id="@owner:example.org", config=config, client=client)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", trigger_id="owner-private", prompt="Watch"))[
                "status"
            ]
            == "ok"
        )
    live_members["!lobby:example.org"] = ["@admin:example.org"]
    with tool_runtime_context(_context(tmp_path, requester_id="@admin:example.org", config=config, client=client)):
        assert (
            _payload(await tool.triggers_write(action="watch_room", trigger_id="admin-own", prompt="Watch own"))[
                "status"
            ]
            == "ok"
        )

    assert store.enqueue_firing(
        "owner-private",
        "$ev_secret",
        TriggerEvent(
            source_type="room_message",
            source_id="!lobby:example.org",
            kind="room.message",
            event_id="$ev_secret",
            timestamp=1_001.0,
            room_id="!lobby:example.org",
            actor="@secret-sender:example.org",
            title="Confidential Title",
            text="classified private room body",
        ),
    )
    owner_firing = store.list_firings(trigger_id="owner-private")[0]
    assert store.claim_firing(owner_firing.id, now=1_001.5, triage_reason="Private body summary") == "claimed"
    assert store.mark_skipped(owner_firing.id, "delivery rate limited")

    store.enqueue_firing(
        "admin-own",
        "$ev_admin",
        TriggerEvent(
            source_type="room_message",
            source_id="!lobby:example.org",
            kind="room.message",
            event_id="$ev_admin",
            timestamp=1_002.0,
            room_id="!lobby:example.org",
            actor="@teammate:example.org",
            title="Admin Visible Title",
            text="admin visible body",
        ),
    )

    admin_context = _context(
        tmp_path,
        requester_id="@admin:example.org",
        room_id="!admin-room:example.org",
        config=config,
        client=client,
    )
    with tool_runtime_context(admin_context):
        scoped_other = _payload(await tool.triggers_read(action="history", trigger_id="owner-private"))
        scoped_own = _payload(await tool.triggers_read(action="history", trigger_id="admin-own"))
        unscoped = _payload(await tool.triggers_read(action="history"))

    assert scoped_other["status"] == "ok"
    assert scoped_other["count"] == 1
    redacted_row = scoped_other["firings"][0]
    assert (redacted_row["id"], redacted_row["trigger_id"], redacted_row["status"]) == (
        owner_firing.id,
        "owner-private",
        "skipped",
    )
    _assert_redacted(
        redacted_row,
        "classified private room body",
        "@secret-sender:example.org",
        "Confidential Title",
        "delivery rate limited",
        "$ev_secret",
    )

    assert scoped_own["status"] == "ok"
    assert scoped_own["firings"][0]["event"]["text"] == "admin visible body"

    by_trigger = {row["trigger_id"]: row for row in unscoped["firings"]}
    _assert_redacted(by_trigger["owner-private"])
    assert by_trigger["admin-own"]["event"]["text"] == "admin visible body"

    # Once admin leaves the watched room, even their own trigger's event content is redacted.
    live_members["!lobby:example.org"] = ["@owner:example.org"]
    with tool_runtime_context(admin_context):
        scoped_own_after_leave = _payload(await tool.triggers_read(action="history", trigger_id="admin-own"))
        unscoped_after_leave = _payload(await tool.triggers_read(action="history"))
    for row in (*scoped_own_after_leave["firings"], *unscoped_after_leave["firings"]):
        _assert_redacted(row)


@pytest.mark.asyncio
async def test_history_paginates_past_more_than_100_revoked_external_source_firings(tmp_path: Path) -> None:
    """SQLite batch pagination ensures >100 newer revoked repo firings do not starve an older authorized repo firing."""
    _record_rooms(tmp_path)
    initial_config = _config(
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/a", "org/b"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )
    tool = TriggersTools()
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))

    with tool_runtime_context(_context(tmp_path, config=initial_config)):
        created = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                trigger_id="watch-prs",
                source_id="github",
                kind="pull_request.merged",
                prompt="Summarize merged PRs",
            ),
        )
        assert created["status"] == "ok"

    store.enqueue_firing(
        "watch-prs",
        "$pr_repo_a",
        TriggerEvent(
            source_type="external_event",
            source_id="github",
            kind="pull_request.merged",
            event_id="$pr_repo_a",
            timestamp=1_000.0,
            actor="octocat",
            text="merged in org/a",
            data={"repo": "org/a"},
        ),
    )
    for idx in range(105):
        store.enqueue_firing(
            "watch-prs",
            f"$pr_repo_b_{idx}",
            TriggerEvent(
                source_type="external_event",
                source_id="github",
                kind="pull_request.merged",
                event_id=f"$pr_repo_b_{idx}",
                timestamp=1_001.0 + idx,
                actor="octocat",
                text=f"merged in org/b #{idx}",
                data={"repo": "org/b"},
            ),
        )

    narrowed_config = _config(
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/a"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )

    with tool_runtime_context(_context(tmp_path, config=narrowed_config)):
        scoped = _payload(await tool.triggers_read(action="history", trigger_id="watch-prs", limit=1))
        unscoped = _payload(await tool.triggers_read(action="history", limit=1))

    assert scoped["status"] == "ok"
    assert scoped["count"] == 1
    assert [row["dedupe_key"] for row in scoped["firings"]] == ["$pr_repo_a"]
    assert unscoped["status"] == "ok"
    assert unscoped["count"] == 1
    assert [row["dedupe_key"] for row in unscoped["firings"]] == ["$pr_repo_a"]


@pytest.mark.asyncio
async def test_reactive_triggers_room_escape_and_reopen_on_fire(tmp_path: Path) -> None:
    """All reactive create actions support target_thread_id='room' and reopen_on_fire; update toggles reopen_on_fire."""
    _record_rooms(tmp_path)
    config = _config(
        event_sources={
            "github": GitHubEventSourceConfig(
                secret_env="GH_SECRET",  # noqa: S106
                allowed_repos=["org/repo"],
                allowed_events=["pull_request"],
                subscribers=["@owner:example.org"],
            ),
        },
    )
    tool = TriggersTools()
    cases: list[dict[str, Any]] = [
        {"action": "watch_room", "trigger_id": "wr-room", "prompt": "Watch room"},
        {"action": "watch_thread", "trigger_id": "wt-room", "prompt": "Watch thread"},
        {
            "action": "subscribe_event",
            "trigger_id": "se-room",
            "source_id": "github",
            "kind": "pull_request.merged",
            "prompt": "PR merged",
        },
    ]
    with tool_runtime_context(_context(tmp_path, config=config)):
        for kwargs in cases:
            created = _payload(await tool.triggers_write(**kwargs, target_thread_id="room", reopen_on_fire=True))
            assert created["status"] == "ok", (kwargs, created)
            assert created["trigger"]["target"]["thread_id"] is None
            assert created["trigger"]["target"]["reopen_on_fire"] is True

            conflict = _payload(
                await tool.triggers_write(
                    **{k: v for k, v in kwargs.items() if k != "trigger_id"},
                    target_thread_id="room",
                    new_thread=True,
                ),
            )
            assert conflict["status"] == "error"
            assert "mutually exclusive" in conflict["message"]

        for enabled in (True, False):
            updated = _payload(
                await tool.triggers_write(
                    action="update",
                    trigger_id="wr-room",
                    reopen_on_fire=enabled,
                    silent=enabled,
                ),
            )
            assert updated["status"] == "ok", updated
            assert updated["trigger"]["target"]["reopen_on_fire"] is enabled
            assert updated["trigger"]["target"]["silent"] is enabled

        bad = _payload(await tool.triggers_write(action="delete", trigger_id="wr-room", reopen_on_fire=True))
        assert bad["status"] == "error"
        assert "cannot be used with action='delete'" in bad["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_shared_room_lists_and_manages_only_contained_triggers(tmp_path: Path, admin: bool) -> None:
    """A shared multi-user room is not a place to inspect or manage private trigger records."""
    _record_rooms(tmp_path)
    owner = "@owner:example.org"
    other = "@other-owner:example.org"
    room = "!lobby:example.org"
    private = "!other-room:example.org"
    config = _config(admin_users=[owner] if admin else [])
    config.triggers.event_sources["example"] = HmacEventSourceConfig(
        secret_env="EXAMPLE_WEBHOOK_SECRET",  # noqa: S106
        subscribers=[owner],
        allowed_kinds=["example.event"],
    )
    tool = TriggersTools()
    write: Callable[..., Awaitable[str]] = tool.triggers_write
    store = ReactiveTriggerStore(_runtime_paths(tmp_path))
    direct = ExternalTriggerStore(_runtime_paths(tmp_path))
    for trigger_id, user_id, room_id, agent in (
        ("direct", owner, "lobby", "watcher"),
        ("wrong-room", owner, private, "other"),
        ("wrong-owner", other, room, "watcher"),
    ):
        direct.create_record(
            trigger_id=trigger_id,
            owner_user_id=user_id,
            created_by_agent_name="watcher",
            created_in_room_id=room,
            created_in_thread_id=None,
            target=ExternalTriggerTarget(agent=agent, room_id=room_id),
            public_key=_PUBLIC_KEY,
            config=config,
        )
    now = time.time()
    for trigger_id, src, agent in (
        ("room-watch", room, "watcher"),
        ("cross-room-watch", private, "watcher"),
        ("cross-agent-watch", room, "other"),
        ("unreadable", room, "watcher"),
    ):
        rule = store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id=trigger_id,
                owner_user_id=owner,
                target=TriggerTargetSpec(room_id=room, agent=agent, prompt="Watch"),
                source=RoomMessageSourceSpec(room_id=src),
                created_at=now,
                updated_at=now,
            ),
        )
        store.enqueue_firing(
            trigger_id,
            trigger_id,
            TriggerEvent(
                source_type="room_message",
                source_id=src,
                room_id=src,
                kind="room.message",
                event_id=f"${trigger_id}",
                timestamp=now,
            ),
            expected_rule_uid=rule.rule_uid,
        )
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute("UPDATE reactive_triggers SET spec_json = '{}' WHERE trigger_id = 'unreadable'")

    client = _room_state_client(room_members={room: [owner, other]})
    with tool_runtime_context(_context(tmp_path, config=config, client=client)):
        listed = _payload(await tool.triggers_read(action="list"))
        assert {row["trigger_id"] for row in listed["triggers"]} == {"direct", "room-watch"}
        assert listed["event_sources"] == []
        assert "unreadable_trigger_ids" not in listed
        client.room_get_state.reset_mock()
        history = _payload(await tool.triggers_read(action="history"))
        assert [row["trigger_id"] for row in history["firings"]] == ["room-watch"]
        client.room_get_state.assert_awaited_once_with(room)
        for hidden_id in ("wrong-room", "wrong-owner", "cross-room-watch", "cross-agent-watch", "unreadable"):
            for action in ("history", "test"):
                absent = _payload(await tool.triggers_read(action=action, trigger_id="absent"))
                denied = _payload(await tool.triggers_read(action=action, trigger_id=hidden_id))
                assert denied == {**absent, "message": absent["message"].replace("absent", hidden_id)}
            for action, kwargs in (
                ("update", {"prompt": "Do not change"}),
                ("set_enabled", {"enabled": True}),
                ("set_enabled", {"enabled": False}),
                ("delete", {}),
                ("rotate_key", {"public_key": _PUBLIC_KEY}),
            ):
                absent = _payload(await write(action=action, trigger_id="absent", **kwargs))
                denied = _payload(await write(action=action, trigger_id=hidden_id, **kwargs))
                assert denied == {**absent, "message": absent["message"].replace("absent", hidden_id)}
        assert (
            _payload(await tool.triggers_read(action="test", trigger_id="room-watch", text="hello"))["status"] == "ok"
        )
    assert {args.args for args in client.room_get_state.await_args_list} == {(room,)}
    assert all(record.enabled and record.version == 1 for record in direct.list_records())
    assert store.get_trigger_row_identity("unreadable") is not None


@pytest.mark.asyncio
async def test_shared_room_refuses_cross_room_and_agent_authoring_before_probes(tmp_path: Path) -> None:
    """Shared multi-user rooms cannot send an automation across room or agent boundaries."""
    _record_rooms(tmp_path)
    config = _config(admin_users=["@owner:example.org"])
    client = _room_state_client(room_members={"!lobby:example.org": ["@owner:example.org", "@bob:example.org"]})
    context = _context(tmp_path, config=config, client=client)
    tool = TriggersTools()
    write: Callable[..., Awaitable[str]] = tool.triggers_write
    with (
        tool_runtime_context(context),
        patch("mindroom.custom_tools.triggers.explicit_thread_root") as thread_root,
        patch("mindroom.custom_tools.triggers._read_initial_room_cursor") as cursor,
        patch("mindroom.custom_tools.triggers.ghpr.seed_github_pr_watch") as seed,
        patch("mindroom.custom_tools.triggers.resolve_script_check_source") as script_source,
    ):
        for action, kwargs in (
            ("watch_room", {"room_id": "other-room", "thread_id": "$example", "prompt": "Watch"}),
            ("watch_thread", {"room_id": "#other-room:example.org", "prompt": "Watch"}),
            ("watch_pr", {"target_agent": "other", "repo": "org/repo", "number": 1}),
            ("watch_script", {"target_room_id": "other-room", "prompt": "Watch"}),
            (
                "subscribe_event",
                {"target_agent": "other", "source_id": "example", "kind": "example", "prompt": "Watch"},
            ),
            ("create", {"target_room_id": "other-room", "target_thread_id": "$example", "public_key": _PUBLIC_KEY}),
        ):
            payload = _payload(await write(action=action, **kwargs))
            assert payload["status"] == "error", payload
            assert "current room and agent" in payload["message"]
        thread_root.assert_not_called()
        cursor.assert_not_called()
        seed.assert_not_called()
        script_source.assert_not_called()
    with tool_runtime_context(context):
        for action, kwargs in (
            ("watch_room", {"room_id": "lobby", "prompt": "Watch"}),
            ("watch_thread", {"prompt": "Watch"}),
            ("create", {"target_room_id": "#lobby:example.org", "public_key": _PUBLIC_KEY}),
        ):
            created = _payload(await write(action=action, **kwargs))
            assert created["status"] == "ok", created


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "scoped", "reads"),
    [
        ("shared worker", True, 0),
        ("single human plus managed accounts", False, 1),
        ("unowned generated username", True, 1),
        ("unpersisted internal username", True, 1),
        ("configured bot account", True, 1),
        ("joined", True, 1),
        ("invited", True, 1),
        ("world readable", True, 1),
        ("public", True, 1),
        ("restricted", True, 1),
        ("knock_restricted", True, 1),
        ("no join rules", False, 1),
        ("state unavailable", True, 1),
        ("no state method", True, 0),
        ("no room", True, 0),
        ("requester invited", True, 1),
    ],
)
async def test_room_scope_uses_authoritative_state(tmp_path: Path, case: str, scoped: bool, reads: int) -> None:
    """Ambiguous room membership must not grant access to personal triggers."""
    config = _config()
    if case == "shared worker":
        config.agents["watcher"].worker_scope = "shared"
    room = "!lobby:example.org"
    requester = "@owner:example.org"
    paths = _runtime_paths(tmp_path)
    domain = runtime_matrix_domain(paths)
    config.agents["watcher"].matrix_username = "watcher_bot"
    config.mindroom_user = MindRoomUserConfig(username="internal_user")
    state = MatrixState.load(paths)
    state.add_account("agent_watcher", "watcher_bot", None)
    if case != "unpersisted internal username":
        state.add_account("agent_user", "internal_user", None)
    save_matrix_state(state, paths)
    bot_id = f"@watcher_bot:{domain}"
    events = [
        {"type": "m.room.member", "state_key": requester, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": bot_id, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": f"@internal_user:{domain}", "content": {"membership": "join"}},
        {"type": "m.room.history_visibility", "state_key": "", "content": {"history_visibility": "shared"}},
    ]
    if case == "configured bot account":
        config.bot_accounts = [bot_id]  # An explicit bot account still counts as another reader.
    if case == "unowned generated username":
        events.append(
            {"type": "m.room.member", "state_key": f"@mindroom_watcher:{domain}", "content": {"membership": "join"}},
        )
    if case in {"joined", "invited"}:
        events.append(
            {
                "type": "m.room.member",
                "state_key": "@bob:example.org",
                "content": {"membership": "join" if case == "joined" else "invite"},
            },
        )
    if case == "world readable":
        events[3]["content"] = {"history_visibility": "world_readable"}
    if case != "no join rules":
        join_rule = case if case in {"public", "restricted", "knock_restricted"} else "invite"
        events.append({"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": join_rule}})
    if case == "requester invited":
        events[0]["content"] = {"membership": "invite"}
    get_state = AsyncMock(return_value=None if case == "state unavailable" else nio.RoomGetStateResponse(events, room))
    client = SimpleNamespace() if case == "no state method" else SimpleNamespace(room_get_state=get_state)
    context = _context(tmp_path, config=config, client=client)
    if case == "no room":
        object.__setattr__(context.target, "room_id", "")
    assert await _is_room_scoped(context, room_state_cache={}) is scoped
    assert get_state.await_count == reads


@pytest.mark.asyncio
async def test_shared_room_event_subscriptions_hide_private_and_unknown_sources(tmp_path: Path) -> None:
    """Private source discovery, validation, and rule metadata must not appear in a shared trace."""
    _record_rooms(tmp_path)
    room = "!lobby:example.org"
    owner = "@owner:example.org"
    tool = TriggersTools()
    config = _config(
        event_sources={
            "public-feed": HmacEventSourceConfig(
                secret_env="EXAMPLE_WEBHOOK_SECRET",  # noqa: S106
                subscribers=[owner],
                allowed_kinds=["example.event"],
            ),
        },
    )
    private = EventSource()
    private.source_id = "private-feed"
    private.private_room_only = True
    registry = EventSourceRegistry(lambda: config, AsyncMock(return_value=0))
    registry.register(private)
    orch = _make_orchestrator()
    orch.reactive_triggers.event_sources = registry
    context = _context(
        tmp_path,
        config=config,
        orchestrator=orch,
        client=_room_state_client(room_members={room: [owner, "@bob:example.org"]}),
    )
    store = ReactiveTriggerStore(context.runtime_paths)
    for source_id in ("private-feed", "missing-feed"):
        store.create_trigger(
            ReactiveTriggerRecord(
                trigger_id=source_id,
                owner_user_id=owner,
                source=ExternalEventSourceSpec(source_id=source_id, kind="example.event", source_origin="registered"),
                target=TriggerTargetSpec(room_id=room, agent="watcher", prompt="Watch"),
                created_at=1_000.0,
                updated_at=1_000.0,
            ),
        )
    with (
        tool_runtime_context(context),
        patch.object(private, "describe_for_user", wraps=private.describe_for_user) as describe,
    ):
        for source_id in ("private-feed", "missing-feed"):
            rejected = _payload(
                await tool.triggers_write(
                    action="subscribe_event",
                    source_id=source_id,
                    kind="example.event",
                    prompt="Watch",
                ),
            )
            assert rejected == {
                "status": "error",
                "tool": "triggers",
                "message": f"Event source {source_id!r} is unavailable.",
            }
        created = _payload(
            await tool.triggers_write(
                action="subscribe_event",
                source_id="public-feed",
                kind="example.event",
                prompt="Watch",
            ),
        )
        assert created["status"] == "ok", created
        listed = _payload(await tool.triggers_read(action="list"))
        assert listed["reactive_triggers"] == [created["trigger"]]
        assert listed["event_sources"] == []
        describe.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "create_args",
    [
        {"action": "create", "public_key": _PUBLIC_KEY},
        {"action": "watch_room", "prompt": "Check."},
        {"action": "watch_room", "prompt": "Check.", "thread_key": "sample"},
    ],
    ids=["direct", "reactive", "reactive-keyed"],
)
async def test_create_and_update_reject_silent_new_thread(tmp_path: Path, create_args: dict[str, Any]) -> None:
    """An update cannot silently replace an already configured per-fire thread with the shared timeline."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path)):
        args = create_args | {"trigger_id": "tr_silent_demo", "new_thread": True}
        rejected = _payload(await tool.triggers_write(**args, silent=True))
        assert rejected["status"] == "error"
        assert "Silent triggers cannot use new_thread=True" in rejected["message"]

        created = _payload(await tool.triggers_write(**args))
        assert created["status"] == "ok", created
        rejected = _payload(await tool.triggers_write(action="update", trigger_id="tr_silent_demo", silent=True))
        assert rejected["status"] == "error"
        assert "Silent triggers cannot use new_thread=True" in rejected["message"]

        listed = _payload(await tool.triggers_read(action="list"))
        key = "triggers" if create_args["action"] == "create" else "reactive_triggers"
        assert listed[key] == [created["trigger"]]


@pytest.mark.asyncio
async def test_silent_subscription_requires_placement_when_source_defaults_to_new_thread(tmp_path: Path) -> None:
    """A source defaulting to a keyed fresh thread needs an explicit room or fixed thread for silent wakes."""
    _record_rooms(tmp_path)
    config = _config()
    source = EventSource()
    source.source_id = "demo-feed"
    source.default_new_thread = source.default_thread_key_from_event = True
    registry = EventSourceRegistry(lambda: config, AsyncMock(return_value=0))
    registry.register(source)
    orchestrator = _make_orchestrator()
    orchestrator.reactive_triggers.event_sources = registry
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path, config=config, orchestrator=orchestrator)):
        args = {"source_id": "demo-feed", "kind": "check.finished", "prompt": "Check."}
        rejected = _payload(await tool.triggers_write(action="subscribe_event", **args, silent=True))
        assert rejected["status"] == "error"
        assert "Silent triggers cannot use new_thread=True" in rejected["message"]

        default = _payload(await tool.triggers_write(action="subscribe_event", **args))
        assert default["status"] == "ok", default
        assert default["trigger"]["target"]["thread_key_from_event"] is True
        rejected_update = _payload(
            await tool.triggers_write(action="update", trigger_id=default["trigger"]["trigger_id"], silent=True),
        )
        assert rejected_update["status"] == "error"
        assert "Silent triggers cannot use new_thread=True" in rejected_update["message"]

        created = _payload(
            await tool.triggers_write(action="subscribe_event", **args, silent=True, target_thread_id="room"),
        )
        assert created["status"] == "ok", created
        target = created["trigger"]["target"]
        assert target["silent"] is True
        assert target["new_thread"] is False
        assert target["thread_id"] is None


@pytest.mark.asyncio
async def test_shared_room_can_watch_pr_for_current_agent(tmp_path: Path) -> None:
    """A PR seed can be installed locally, without targeting another room or agent."""
    _record_rooms(tmp_path)
    config = _config()
    config.triggers.github_pr_polling_enabled = True
    config.agents["watcher"].worker_scope = "shared"
    with (
        tool_runtime_context(_context(tmp_path, config=config)),
        patch(
            "mindroom.custom_tools.triggers.ghpr.seed_github_pr_watch",
            return_value=SimpleNamespace(
                checkpoint=GitHubPRCheckpoint(next_poll_at=1_000.0, updated_at=1_000.0),
                auth_mode="anonymous",
                ci=None,
                note=None,
            ),
        ),
    ):
        created = _payload(
            await TriggersTools().triggers_write(
                action="watch_pr",
                repo="acme/demo",
                number=42,
                silent=True,
                draft_only=False,
            ),
        )
    assert created["status"] == "ok", created
    assert "silent" not in created["trigger"]
    assert created["trigger"]["target"]["silent"] is True
    assert created["trigger"]["target"]["reopen_on_fire"] is True
    assert (created["trigger"]["target"]["room_id"], created["trigger"]["target"]["agent"]) == (
        "!lobby:example.org",
        "watcher",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "create_args",
    [{"action": "create", "public_key": _PUBLIC_KEY}, {"action": "watch_room", "prompt": "Check."}],
    ids=["direct", "reactive"],
)
async def test_draft_only_target_create_and_update(tmp_path: Path, create_args: dict[str, Any]) -> None:
    """Both authoring paths default reopen, reject contradictory settings, and report the saved mode."""
    _record_rooms(tmp_path)
    tool = TriggersTools()
    with tool_runtime_context(_context(tmp_path)):
        create = create_args | {"trigger_id": "tr_draft"}
        update = {"action": "update", "trigger_id": "tr_draft"}
        for conflict in ({"reopen_on_fire": False}, {"silent": True}):
            rejected = _payload(await tool.triggers_write(**create, draft_only=True, **conflict))
            assert rejected["status"] == "error"
            assert "Draft-only triggers require" in rejected["message"]

        created = _payload(await tool.triggers_write(**create, draft_only=True))
        assert created["status"] == "ok", created
        assert created["trigger"]["target"]["draft_only"] is True
        assert created["trigger"]["target"]["reopen_on_fire"] is True

        for conflict in ({"reopen_on_fire": False}, {"silent": True}):
            rejected = _payload(await tool.triggers_write(**update, **conflict))
            assert rejected["status"] == "error"
            assert "Draft-only triggers require" in rejected["message"]

        disabled = _payload(await tool.triggers_write(**update, draft_only=False, reopen_on_fire=False))
        assert disabled["trigger"]["target"]["draft_only"] is False
        assert disabled["trigger"]["target"]["reopen_on_fire"] is False
        tightened = _payload(await tool.triggers_write(**update, draft_only=True))
        assert tightened["trigger"]["target"]["draft_only"] is True
        assert tightened["trigger"]["target"]["reopen_on_fire"] is True
        listed = _payload(await tool.triggers_read(action="list"))
        assert listed["triggers"][0]["target"]["draft_only"] is True
