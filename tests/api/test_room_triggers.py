"""Client and room trigger listings, watch redaction, owner-only mutations, and re-enable refresh."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import nio
import pytest
from fastapi.testclient import TestClient

from mindroom.api import room_reads, room_triggers
from mindroom.api.app_state import ExternalTriggerRuntime, ensure_app_state
from mindroom.api.main import app as main_app
from mindroom.api.room_triggers import ScriptCheckSummary
from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig
from mindroom.config.triggers import TriggersConfig
from mindroom.external_triggers.store import ExternalTriggerRecord, ExternalTriggerStore, ExternalTriggerTarget
from mindroom.matrix.state import MatrixState
from mindroom.reactive_triggers import management, store
from mindroom.reactive_triggers.event_sources import EventSource, EventSourceEmitter, EventSourceRegistry
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomCursor,
    RoomMessageSourceSpec,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    ThreadCheckpoint,
    ThreadTagSourceSpec,
    TriggerSourceSpec,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from tests.access_schema_support import joined_members_response
from tests.api.test_plugin_room_readers import _bound, _client, _never_answers
from tests.event_source_fakes import FakeEventSource, owner_only_room_check
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.test_external_trigger_store import _PUBLIC_KEY
from tests.test_plugin_routes import _api_state, _signed_in

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import Response

    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.models import DisabledReason

ROOM_A, ROOM_B, ROOM_C, UNREACHABLE = "!room-a:localhost", "!room-b:localhost", "!room-c:localhost", "!no-bot:localhost"
CLIENT_TRIGGERS = "/api/client/triggers"
ALICE, ALICE_BRIDGE, BOB, CAROL, DAVE = (
    "@alice:localhost",
    "@alice_bridge:localhost",
    "@bob:localhost",
    "@carol:localhost",
    "@dave:localhost",
)
pytestmark = pytest.mark.usefixtures("fake_plain_member_reads")


class _Harness:
    """FastAPI app serving room_triggers with live room membership, state, and trigger stores."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        admins: list[str] | None = None,
        aliases: dict[str, list[str]] | None = None,
        room_state_events: dict[str, list[dict[str, object]]] | None = None,
        max_reactive_triggers_per_owner: int = 50,
        max_github_pr_watches_per_owner: int = 20,
        max_script_checks_per_owner: int = 10,
        allow_local_script_checks: bool = False,
    ) -> None:
        self.paths: RuntimePaths = test_runtime_paths(tmp_path)
        assistant_tools = ["triggers", "script"] if allow_local_script_checks else []
        self.config = Config(
            administrators=admins or [],
            authorization=AuthorizationConfig(aliases=aliases or {}),
            defaults=DefaultsConfig(allow_shell_without_worker=allow_local_script_checks),
            triggers=TriggersConfig(
                admin_users=admins or [],
                max_reactive_triggers_per_owner=max_reactive_triggers_per_owner,
                max_github_pr_watches_per_owner=max_github_pr_watches_per_owner,
                max_script_checks_per_owner=max_script_checks_per_owner,
            ),
            agents={
                "assistant": AgentConfig(
                    display_name="Assistant",
                    rooms=["lobby", ROOM_A, ROOM_B, ROOM_C],
                    tools=assistant_tools,
                ),
                "ops": AgentConfig(display_name="Ops", rooms=[ROOM_B]),
            },
        )
        matrix_state = MatrixState()
        matrix_state.add_room("lobby", ROOM_A, "#lobby:localhost", "Lobby")
        save_matrix_state(matrix_state, self.paths)

        members = {ROOM_A: [ALICE, ALICE_BRIDGE, BOB, CAROL], ROOM_B: [ALICE, BOB], ROOM_C: [ALICE, BOB]}
        events = room_state_events or {}
        self.client = _client(joined_rooms=tuple(members))

        async def _joined(room_id: str) -> object:
            return (
                joined_members_response(room_id, self.client.user_id, *members[room_id])
                if room_id in members
                else nio.JoinedMembersError("not joined")
            )

        self.client.joined_members.side_effect = _joined
        self.client.room_get_state.side_effect = lambda rid: nio.RoomGetStateResponse(events.get(rid, []), rid)
        self.wake_reactive = MagicMock()
        self.app = _bound(self.client)
        self.app.include_router(room_triggers.router)
        self.app.include_router(room_triggers.client_router)
        state = ensure_app_state(self.app)
        state.api_state = _api_state(self.config, self.paths)
        state.external_trigger_runtime = ExternalTriggerRuntime(
            target_bot=lambda _name: None,
            config_generation=1,
            on_reactive_event=self.wake_reactive,
        )
        self.external_store = ExternalTriggerStore(self.paths)
        self.reactive_store = ReactiveTriggerStore(self.paths)
        self.http = TestClient(self.app)

    def use_event_sources(self, *sources: EventSource) -> tuple[EventSourceRegistry, dict[str, EventSourceEmitter]]:
        """Register event sources on this app's embedded runtime."""
        registry = EventSourceRegistry(lambda: self.config, AsyncMock(return_value=0))
        emitters = {src.source_id: registry.register(src) for src in sources}
        ensure_app_state(self.app).embedded = SimpleNamespace(  # type: ignore[assignment]
            reactive_triggers=SimpleNamespace(event_sources=registry),
        )
        return registry, emitters

    def add_webhook(
        self,
        trigger_id: str,
        *,
        owner: str = ALICE,
        room_id: str = ROOM_A,
        capability_hash: str | None = None,
        **extra: Any,  # noqa: ANN401
    ) -> ExternalTriggerRecord:
        target = ExternalTriggerTarget(
            room_id=room_id,
            thread_id=extra.pop("thread_id", None),
            new_thread=extra.pop("new_thread", False),
            reopen_on_fire=extra.pop("reopen_on_fire", False),
            agent="assistant",
        )
        base: dict[str, Any] = {
            "trigger_id": trigger_id,
            "owner_user_id": owner,
            "created_by_agent_name": "assistant",
            "created_in_room_id": ROOM_A,
            "created_in_thread_id": None,
            "target": target,
            "config": self.config,
            **extra,
        }
        if capability_hash is not None:
            return self.external_store.create_single_use_capability_record(
                **base,
                capability_token_hash=capability_hash,
            )
        base.setdefault("public_key", _PUBLIC_KEY)
        return self.external_store.create_record(**base)

    def add_reactive(
        self,
        trigger_id: str,
        source: TriggerSourceSpec,
        *,
        target_room: str = ROOM_A,
        agent: str = "assistant",
        prompt: str = "Handle trigger",
        **extra: Any,  # noqa: ANN401
    ) -> ReactiveTriggerRecord:
        ts = float(extra.pop("created_at", 1_764_000_100.0))
        cursor: RoomCursor | None = extra.pop("initial_cursor", None)
        checkpoint: ThreadCheckpoint | None = extra.pop("initial_checkpoint", None)
        gh_checkpoint: GitHubPRCheckpoint | None = extra.pop("initial_github_pr_checkpoint", None)
        sc_checkpoint: ScriptCheckCheckpoint | None = extra.pop("initial_script_check_checkpoint", None)
        target = TriggerTargetSpec(
            agent=agent,
            room_id=target_room,
            thread_id=extra.pop("thread_id", None),
            new_thread=extra.pop("new_thread", False),
            reopen_on_fire=extra.pop("reopen_on_fire", False),
            silent=extra.pop("silent", False),
            draft_only=extra.pop("draft_only", False),
            prompt=prompt,
        )
        record = ReactiveTriggerRecord(
            trigger_id=trigger_id,
            owner_user_id=ALICE,
            source=source,
            target=target,
            created_at=ts,
            updated_at=ts,
            **extra,
        )
        return self.reactive_store.create_trigger(
            record,
            initial_cursor=cursor,
            initial_checkpoint=checkpoint,
            initial_github_pr_checkpoint=gh_checkpoint,
            initial_script_check_checkpoint=sc_checkpoint,
        )

    def req(
        self,
        method: str,
        room_id: str,
        user_id: str | None,
        trigger_id: str | None = None,
        json: dict[str, object] | None = None,
    ) -> Response:
        path = f"/api/rooms/{room_id}/triggers" + (f"/{trigger_id}" if trigger_id else "")
        headers = {} if user_id is None else _signed_in(self.app, user_id)
        return self.http.request(method, path, headers=headers, json=json)


def test_room_triggers_routes_mounted_and_auth_gated(tmp_path: Path) -> None:
    """Routes are mounted on the main app and the listing distinguishes denial from an unavailable lookup."""
    main_http = TestClient(main_app)
    assert main_http.get(f"/api/rooms/{ROOM_A}/triggers").status_code == 401
    assert main_http.patch(f"/api/rooms/{ROOM_A}/triggers/tr_any", json={"enabled": False}).status_code == 401
    assert main_http.delete(f"/api/rooms/{ROOM_A}/triggers/tr_any").status_code == 401

    h = _Harness(tmp_path)
    denied = h.req("GET", ROOM_A, DAVE)
    assert (denied.status_code, denied.json()) == (403, {"detail": "Not a member of this room."})
    h.client.joined_members.side_effect = nio.LocalProtocolError("connection reset")
    failed = h.req("GET", ROOM_A, ALICE)
    assert (failed.status_code, failed.json()) == (503, {"detail": "Room membership lookup failed; try again."})
    ensure_app_state(h.app).room_members_for_listing = None
    unbound = h.req("GET", ROOM_A, ALICE)
    assert (unbound.status_code, unbound.json()) == (503, {"detail": "Room membership is unavailable."})


@pytest.mark.asyncio
async def test_room_trigger_listing_answers_while_refreshing_membership_is_blocked(tmp_path: Path) -> None:
    """A read-only listing does not wait for the roster read that refreshes crypto state."""
    h = _Harness(tmp_path)
    h.add_webhook("wh_joined")

    async def blocked_members(_room_id: str) -> dict[str, str | None]:
        await asyncio.Event().wait()
        return {}

    ensure_app_state(h.app).room_members = blocked_members
    headers = _signed_in(h.app, ALICE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=h.app), base_url="http://test") as http:
        async with asyncio.timeout(5):
            response = await http.get(f"/api/rooms/{ROOM_A}/triggers", headers=headers)

    assert response.status_code == 200
    assert [row["trigger_id"] for row in response.json()["triggers"]] == ["wh_joined"]


def test_client_triggers_match_joined_room_lists(tmp_path: Path) -> None:
    """The aggregate repeats sorted, alias-resolved room rows with the same target/watch redaction."""
    h = _Harness(tmp_path)
    h.add_webhook("wh_deploy", room_id="lobby")
    h.add_reactive("tr_same_b", RoomMessageSourceSpec(room_id="#lobby:localhost"), target_room="lobby", created_at=2)
    source = RoomMessageSourceSpec(room_id=ROOM_A)
    h.add_reactive("tr_same_a", source, target_room="lobby", created_at=2)
    h.add_reactive("tr_fired", source, created_at=1, last_fired_at=4)
    h.add_reactive("tr_created", source, created_at=3)
    h.add_reactive("tr_manual", source, created_at=5, enabled=False, disabled_reason="manual")
    h.add_reactive(
        "tr_watch",
        RoomMessageSourceSpec(room_id="lobby"),
        target_room=ROOM_B,
        thread_id="$thread",
        description="Cross-room triage",
        created_at=9,
    )

    for viewer, joined in ((ALICE, (ROOM_A, ROOM_B, ROOM_C)), (BOB, (ROOM_A, ROOM_B, ROOM_C)), (CAROL, (ROOM_A,))):
        resp = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, viewer), params={"user_id": ALICE})
        assert resp.status_code == 200
        rooms = resp.json()["rooms"]
        assert set(rooms) == set(joined) - {ROOM_C}
        for room_id in joined:
            room_resp = h.req("GET", room_id, viewer)
            assert room_resp.status_code == 200
            assert rooms.get(room_id, []) == room_resp.json()["triggers"]
        assert [(row["trigger_id"], row["relation"]) for row in rooms[ROOM_A]] == [
            ("wh_deploy", "target"),
            ("tr_fired", "target"),
            ("tr_created", "target"),
            ("tr_same_a", "target"),
            ("tr_same_b", "target"),
            ("tr_watch", "watch"),
            ("tr_manual", "target"),
        ]
        watch = rooms[ROOM_A][-2]
        if viewer == CAROL:
            assert (watch["target_room_id"], watch["target_thread_id"], watch["prompt"], watch["description"]) == (
                None,
                None,
                None,
                "",
            )
            assert ROOM_B not in resp.text
        else:
            assert watch["target_room_id"] == ROOM_B
            assert [(row["trigger_id"], row["relation"]) for row in rooms[ROOM_B]] == [("tr_watch", "target")]


def test_trigger_expiry_projection_and_owner_toggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expired callbacks disappear; expired watches remain visible but cannot be enabled."""
    h = _Harness(tmp_path)
    callback = h.add_webhook("callback_once", capability_hash=hashlib.sha256(b"example-token").hexdigest())
    assert callback.expires_at is not None
    expiry = callback.expires_at
    now = expiry - 1.0
    monkeypatch.setattr(room_triggers, "time", SimpleNamespace(time=lambda: now))
    source = RoomMessageSourceSpec(room_id=ROOM_A)
    h.add_reactive("tr_expiring", source, created_at=5, expires_at=expiry)
    h.add_reactive("tr_active", source, created_at=2)
    for reason in ("manual", "once_consumed", "pr_closed"):
        h.add_reactive(f"tr_{reason}", source, enabled=False, disabled_reason=reason, expires_at=expiry)

    live_rows = h.req("GET", ROOM_A, ALICE).json()["triggers"]
    assert live_rows[0]["trigger_id"] == callback.trigger_id
    assert live_rows[0]["expires_at"] == expiry * 1000

    now = float(expiry)
    rows = h.req("GET", ROOM_A, ALICE).json()["triggers"]
    assert [(row["trigger_id"], row["enabled"], row["disabled_reason"]) for row in rows] == [
        ("tr_active", True, None),
        ("tr_manual", False, "manual"),
        ("tr_once_consumed", False, "once_consumed"),
        ("tr_pr_closed", False, "pr_closed"),
        ("tr_expiring", False, "expired"),
    ]
    disabled = h.req("PATCH", ROOM_A, ALICE, "tr_expiring", {"enabled": False})
    assert disabled.status_code == 200
    assert (disabled.json()["enabled"], disabled.json()["disabled_reason"]) == (False, "manual")
    denied = h.req("PATCH", ROOM_A, ALICE, "tr_expiring", {"enabled": True})
    assert denied.status_code == 409
    assert denied.json()["detail"] == "Expired trigger cannot be re-enabled; extend its expiry first."
    h.wake_reactive.assert_not_called()


def test_reenable_rechecks_expiry_after_reading_thread_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A watch expiring during the Matrix read is not re-enabled or refreshed."""
    h = _Harness(tmp_path)
    expiry = time.time() + 60
    now = expiry - 1
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(room_triggers, "time", clock)
    monkeypatch.setattr(management, "time", clock)
    checkpoint = ThreadCheckpoint(tag_present=False, state_event_id="$old", updated_at=now)
    rule = h.add_reactive(
        "tr_expiring_tag",
        ThreadTagSourceSpec(room_id=ROOM_A, thread_id="$thread_root", tag="resolved"),
        enabled=False,
        disabled_reason="manual",
        expires_at=expiry,
        initial_checkpoint=checkpoint,
    )

    async def expire_during_read(*_args: object) -> bool:
        nonlocal now
        now = expiry
        return True

    monkeypatch.setattr(room_triggers, "read_in_room", expire_during_read)
    denied = h.req("PATCH", ROOM_A, ALICE, rule.trigger_id, {"enabled": True})
    assert denied.status_code == 409
    assert denied.json()["detail"] == "Expired trigger cannot be re-enabled; extend its expiry first."
    assert h.reactive_store.get_thread_checkpoint(rule.trigger_id) == checkpoint
    assert h.reactive_store.get_trigger(rule.trigger_id) == rule
    h.wake_reactive.assert_not_called()


def test_client_triggers_omit_failed_and_unjoined_memberships(tmp_path: Path) -> None:
    """Neither a denied nor a failed room lookup discloses that the room contains triggers."""
    h = _Harness(tmp_path)
    h.add_webhook("wh_joined")
    h.add_webhook("wh_unjoined", room_id=ROOM_B)
    h.add_reactive("tr_watch", RoomMessageSourceSpec(room_id=ROOM_A), target_room=UNREACHABLE)

    resp = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, CAROL))
    assert resp.status_code == 200
    assert resp.json() == {"rooms": {ROOM_A: h.req("GET", ROOM_A, CAROL).json()["triggers"]}}
    for omitted in (ROOM_B, UNREACHABLE, "wh_unjoined"):
        assert omitted not in resp.text


def test_client_triggers_require_bound_room_membership_even_without_matches(tmp_path: Path) -> None:
    """A healthy empty listing differs from an unbound membership reader, even with empty stores."""
    h = _Harness(tmp_path)
    headers = _signed_in(h.app, ALICE)
    assert h.http.get(CLIENT_TRIGGERS, headers=headers).json() == {"rooms": {}}
    ensure_app_state(h.app).room_members_for_listing = None
    resp = h.http.get(CLIENT_TRIGGERS, headers=headers)
    assert resp.status_code == 503
    assert resp.json() == {"detail": "Room membership is unavailable."}


def test_client_triggers_bound_membership_concurrency(tmp_path: Path) -> None:
    """The list probes each visible room once and caps simultaneous lookups."""
    h = _Harness(tmp_path)
    rooms = {f"!room-{idx}:localhost" for idx in range(20)}
    for idx, room_id in enumerate(sorted(rooms)):
        h.add_reactive(f"tr_{idx}", RoomMessageSourceSpec(room_id=room_id), target_room=room_id)
    checks: list[str] = []
    active = peak = 0

    async def _members(room_id: str) -> dict[str, str | None]:
        nonlocal active, peak
        checks.append(room_id)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return {ALICE: None}

    ensure_app_state(h.app).room_members_for_listing = _members
    resp = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, ALICE))
    assert resp.status_code == 200
    assert set(resp.json()["rooms"]) == rooms
    assert sorted(checks) == sorted(rooms)
    assert 1 < peak <= 16


def test_client_triggers_use_client_origin_cors_and_no_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Web and native client origins can read uncached rows; webhooks stay outside client CORS."""
    h = _Harness(tmp_path)
    h.add_webhook("wh_joined")
    origins = ("https://chat.example.org", "capacitor://localhost")
    paths = replace(
        h.paths,
        process_env={**h.paths.process_env, "MINDROOM_COMPUTER_ALLOWED_ORIGINS": json.dumps(origins)},
    )
    state = ensure_app_state(main_app)
    monkeypatch.setattr(state, "api_state", _api_state(h.config, paths))
    monkeypatch.setattr(state, "room_members_for_listing", ensure_app_state(h.app).room_members_for_listing)
    http = TestClient(main_app)
    auth = _signed_in(main_app, ALICE)

    for origin in origins:
        origin_headers = {"Origin": origin}
        unauth = http.get(CLIENT_TRIGGERS, headers=origin_headers, params={"user_id": ALICE})
        assert unauth.status_code == 401
        assert unauth.headers["cache-control"] == "no-store"
        headers = {**origin_headers, "Access-Control-Request-Headers": "authorization"}
        preflight = http.options(CLIENT_TRIGGERS, headers={**headers, "Access-Control-Request-Method": "GET"})
        resp = http.get(CLIENT_TRIGGERS, headers={**origin_headers, **auth})
        for allowed in (preflight, resp):
            assert allowed.status_code == 200
            assert allowed.headers["access-control-allow-origin"] == origin
            assert "access-control-allow-credentials" not in allowed.headers
            assert allowed.headers["cache-control"] == "no-store"
        assert resp.json()["rooms"][ROOM_A][0]["trigger_id"] == "wh_joined"
        webhook = "/api/triggers/wh_joined"
        blocked = http.options(webhook, headers={**headers, "Access-Control-Request-Method": "POST"})
        assert blocked.status_code == 400
        assert "access-control-allow-origin" not in blocked.headers
        assert "access-control-allow-origin" not in http.post(webhook, headers=origin_headers).headers


def test_list_allowlist_aliases_redaction_and_no_secrets(tmp_path: Path) -> None:
    """GET returns allowlisted target/watch rows, resolves aliases, strips secrets, and redacts cross-room watches."""
    h = _Harness(tmp_path)
    pub_key, cap_hash = _PUBLIC_KEY, hashlib.sha256(b"super-secret-capability-token").hexdigest()

    wh_key = h.add_webhook(
        "wh_deploy",
        room_id="lobby",
        thread_id="$deploy_thread",
        reopen_on_fire=True,
        public_key=pub_key,
        key_id="deploy-key-secret-id",
        description="Deploy notifications",
    )
    h.external_store.record_fired("wh_deploy", expected_uid=wh_key.uid, fired_at=1_764_000_000)
    wh_cap = h.add_webhook("wh_once", owner=BOB, room_id="#lobby:localhost", new_thread=True, capability_hash=cap_hash)
    same_room = h.add_reactive(
        "tr_same_room",
        RoomMessageSourceSpec(room_id=ROOM_A),
        thread_id="origin",
        prompt="Triage urgent",
        silent=True,
        description="Watch same room",
        enabled=False,
        disabled_reason="once_consumed",
        once=True,
        expires_at=1_764_050_000.25,
        last_fired_at=1_764_000_050.75,
    )
    h.add_reactive(
        "tr_watch_msg",
        RoomMessageSourceSpec(room_id=ROOM_A),
        target_room=ROOM_B,
        agent="ops",
        thread_id="$ops_thread",
        reopen_on_fire=True,
        description="Private ops escalation",
        prompt="Secret escalation instructions",
        created_at=2.0,
    )
    h.add_reactive(
        "tr_watch_unreachable",
        ThreadTagSourceSpec(room_id=ROOM_A, thread_id="$t1", tag="resolved"),
        target_room=UNREACHABLE,
        agent="ops",
        new_thread=True,
        prompt="Secret tag prompt",
        created_at=3.0,
    )
    h.add_reactive("tr_other_room", RoomMessageSourceSpec(room_id=ROOM_C), target_room=ROOM_C, created_at=4.0)

    alice_resp = h.req("GET", ROOM_A, ALICE)
    assert alice_resp.status_code == 200
    triggers = alice_resp.json()["triggers"]
    alice_rows = {row["trigger_id"]: row for row in triggers}
    assert len(triggers) == 5
    assert set(alice_rows) == {"wh_deploy", "wh_once", "tr_same_room", "tr_watch_msg", "tr_watch_unreachable"}

    expected_wh_deploy = {
        "trigger_id": "wh_deploy",
        "kind": "webhook",
        "relation": "target",
        "description": "Deploy notifications",
        "prompt": None,
        "agent": "assistant",
        "target_room_id": ROOM_A,
        "target_thread_id": "$deploy_thread",
        "thread_mode": "thread",
        "reopen_on_fire": True,
        "silent": False,
        "draft_only": False,
        "enabled": True,
        "disabled_reason": None,
        "once": False,
        "expires_at": None,
        "last_fired_at": 1_764_000_000_000,
        "owner_user_id": ALICE,
        "can_manage": True,
        "script_check": None,
        "source_id": None,
        "paused_reason": None,
    }
    assert alice_rows["wh_deploy"] == expected_wh_deploy
    for row in triggers:
        assert set(row) == set(expected_wh_deploy)
    for forbidden in (
        pub_key,
        "deploy-key-secret-id",
        wh_key.public_key_fingerprint or "",
        cap_hash,
        wh_key.uid,
        wh_cap.uid,
        same_room.rule_uid,
        "ed25519",
        "capability",
        "public_key",
        "key_id",
        "capability_token_hash",
    ):
        assert forbidden not in alice_resp.text

    assert {
        "kind": "room_message",
        "relation": "target",
        "prompt": "Triage urgent",
        "target_thread_id": None,
        "thread_mode": "origin",
        "reopen_on_fire": False,
        "silent": True,
        "enabled": False,
        "disabled_reason": "once_consumed",
        "once": True,
        "expires_at": 1_764_050_000_250,
        "last_fired_at": 1_764_000_050_750,
    }.items() <= alice_rows["tr_same_room"].items()
    assert {
        "once": True,
        "thread_mode": "new_thread",
        "target_room_id": ROOM_A,
        "can_manage": False,
    }.items() <= alice_rows["wh_once"].items()
    assert alice_rows["tr_watch_msg"]["prompt"] == "Secret escalation instructions"
    assert alice_rows["tr_watch_msg"]["reopen_on_fire"] is True
    assert alice_rows["tr_watch_unreachable"]["prompt"] == "Secret tag prompt"

    bob_rows = {row["trigger_id"]: row for row in h.req("GET", ROOM_A, BOB).json()["triggers"]}
    assert bob_rows["tr_watch_msg"]["prompt"] == "Secret escalation instructions"
    assert bob_rows["tr_watch_msg"]["reopen_on_fire"] is True
    assert bob_rows["tr_watch_unreachable"]["prompt"] is None
    assert bob_rows["tr_watch_unreachable"]["target_room_id"] is None

    carol_resp = h.req("GET", ROOM_A, CAROL)
    assert {
        "relation": "watch",
        "description": "",
        "prompt": None,
        "agent": None,
        "target_room_id": None,
        "target_thread_id": None,
        "thread_mode": "thread",
        "reopen_on_fire": False,
        "can_manage": False,
    }.items() <= {row["trigger_id"]: row for row in carol_resp.json()["triggers"]}["tr_watch_msg"].items()
    for leaked in ("Secret escalation instructions", "Private ops escalation", ROOM_B, "$ops_thread"):
        assert leaked not in carol_resp.text


def test_owner_only_patch_and_delete_reject_admins_and_foreign_room_triggers(tmp_path: Path) -> None:
    """PATCH/DELETE enforce 404 for foreign-room triggers and strict 403 for non-owners (including admins)."""
    h = _Harness(tmp_path, admins=[BOB], aliases={ALICE: [ALICE_BRIDGE]})
    h.add_webhook("wh_room_a", room_id="lobby")
    h.add_reactive("tr_watch_a_to_b", RoomMessageSourceSpec(room_id=ROOM_A), target_room=ROOM_B, agent="ops")
    h.add_reactive("tr_room_c", RoomMessageSourceSpec(room_id=ROOM_C), target_room=ROOM_C)

    for caller in (ALICE, BOB):
        assert h.req("PATCH", ROOM_A, caller, "tr_room_c", {"enabled": False}).status_code == 404
        assert h.req("DELETE", ROOM_A, caller, "tr_room_c").status_code == 404
    assert h.req("PATCH", ROOM_A, ALICE, "missing", {"enabled": False}).status_code == 404

    for trigger_id in ("wh_room_a", "tr_watch_a_to_b"):
        assert h.req("PATCH", ROOM_A, BOB, trigger_id, {"enabled": False}).status_code == 403
        assert h.req("DELETE", ROOM_A, BOB, trigger_id).status_code == 403

    alias_rows = {row["trigger_id"]: row for row in h.req("GET", ROOM_A, ALICE_BRIDGE).json()["triggers"]}
    assert alias_rows["wh_room_a"]["can_manage"] is True
    assert alias_rows["tr_watch_a_to_b"]["can_manage"] is True

    off = h.req("PATCH", ROOM_A, ALICE_BRIDGE, "wh_room_a", {"enabled": False})
    assert (off.status_code, off.json()["enabled"], off.json()["disabled_reason"], off.json()["thread_mode"]) == (
        200,
        False,
        "manual",
        "room",
    )
    on = h.req("PATCH", ROOM_A, ALICE_BRIDGE, "wh_room_a", {"enabled": True})
    assert (on.status_code, on.json()["enabled"], on.json()["disabled_reason"]) == (200, True, None)

    assert h.req("DELETE", ROOM_A, ALICE_BRIDGE, "wh_room_a").status_code == 204
    assert h.req("DELETE", ROOM_A, ALICE_BRIDGE, "tr_watch_a_to_b").status_code == 204
    assert h.req("GET", ROOM_A, ALICE).json() == {"triggers": []}


def test_room_api_cannot_manage_unreadable_rule_without_room_association(tmp_path: Path) -> None:
    """A broken row cannot hide a room's other rules or bypass room-scoped authorization."""
    h = _Harness(tmp_path, admins=[BOB])
    source = RoomMessageSourceSpec(room_id=ROOM_A)
    unreadable = h.add_reactive("tr_unreadable", source)
    h.add_reactive("tr_readable", source)
    with closing(sqlite3.connect(h.reactive_store.db_path)) as conn, conn:
        conn.execute("UPDATE reactive_triggers SET spec_json = '{}' WHERE trigger_id = ?", (unreadable.trigger_id,))

    for caller in (ALICE, BOB):
        listed = h.req("GET", ROOM_A, caller)
        assert listed.status_code == 200
        assert [row["trigger_id"] for row in listed.json()["triggers"]] == ["tr_readable"]
        assert h.req("DELETE", ROOM_A, caller, unreadable.trigger_id).status_code == 404
    assert h.reactive_store.get_trigger_row_identity(unreadable.trigger_id) == (unreadable.rule_uid, ALICE)


def test_reenable_refreshes_cursor_and_tag_checkpoint_wakes_drain_and_bounds_tag_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a successful re-enable refreshes cursor/checkpoint and wakes drain; tag reads can time out."""
    tag_event = {
        "type": THREAD_TAGS_EVENT_TYPE,
        "state_key": '["$thread_root","resolved"]',
        "content": {"set_by": ALICE, "set_at": "2026-11-24T12:00:00Z"},
    }
    h = _Harness(tmp_path, room_state_events={ROOM_A: [tag_event]}, max_reactive_triggers_per_owner=1)
    old_cursor = RoomCursor(created_ts=1_000, logical_event_id="$stale")
    old_checkpoint = ThreadCheckpoint(tag_present=False, state_event_id="$old", updated_at=100.0)
    h.add_reactive(
        "tr_msg",
        RoomMessageSourceSpec(room_id=ROOM_A),
        enabled=False,
        disabled_reason="manual",
        initial_cursor=old_cursor,
    )
    h.add_reactive(
        "tr_tag",
        ThreadTagSourceSpec(room_id=ROOM_A, thread_id="$thread_root", tag="resolved"),
        enabled=False,
        disabled_reason="once_consumed",
        once=True,
        initial_checkpoint=old_checkpoint,
    )
    h.add_reactive("tr_active", RoomMessageSourceSpec(room_id=ROOM_A))
    for trigger_id in ("tr_msg", "tr_tag"):
        rejected = h.req("PATCH", ROOM_A, ALICE, trigger_id, {"enabled": True})
        assert rejected.status_code == 409
        assert rejected.json()["detail"] == f"Owner {ALICE} reached reactive trigger limit (1)"
    assert h.reactive_store.get_room_cursor("tr_msg") == old_cursor
    assert h.reactive_store.get_thread_checkpoint("tr_tag") == old_checkpoint
    h.wake_reactive.assert_not_called()
    assert h.req("DELETE", ROOM_A, ALICE, "tr_active").status_code == 204

    before_ms = int(time.time() * 1000)
    msg_resp = h.req("PATCH", ROOM_A, ALICE, "tr_msg", {"enabled": True})
    assert (msg_resp.status_code, msg_resp.json()["enabled"], msg_resp.json()["disabled_reason"]) == (200, True, None)
    cursor = h.reactive_store.get_room_cursor("tr_msg")
    assert cursor is not None
    assert cursor.created_ts >= before_ms
    assert cursor.logical_event_id == ""
    assert h.wake_reactive.call_count == 1
    assert h.req("PATCH", ROOM_A, ALICE, "tr_msg", {"enabled": False}).status_code == 200

    tag_resp = h.req("PATCH", ROOM_A, ALICE, "tr_tag", {"enabled": True})
    assert (tag_resp.status_code, tag_resp.json()["enabled"], tag_resp.json()["disabled_reason"]) == (200, True, None)
    checkpoint = h.reactive_store.get_thread_checkpoint("tr_tag")
    assert checkpoint is not None
    assert checkpoint.tag_present is True
    assert h.wake_reactive.call_count == 2

    disable_resp = h.req("PATCH", ROOM_A, ALICE, "tr_tag", {"enabled": False})
    assert (disable_resp.status_code, disable_resp.json()["disabled_reason"]) == (200, "manual")
    assert h.wake_reactive.call_count == 2

    h.client.room_get_state.side_effect = nio.LocalProtocolError("connection reset")
    assert h.req("PATCH", ROOM_A, ALICE, "tr_tag", {"enabled": True}).status_code == 503

    h.client.room_get_state = _never_answers
    monkeypatch.setattr(room_reads, "_ROOM_READ_TIMEOUT_SECONDS", 0.05)
    assert h.req("PATCH", ROOM_A, ALICE, "tr_tag", {"enabled": True}).status_code == 503


def test_github_pr_trigger_projects_with_pr_closed_reopen_on_fire_and_reenable_reseeds(tmp_path: Path) -> None:
    """Room triggers API surfaces github_pr rows cleanly and re-enabling resets seeded=False on the checkpoint."""
    h = _Harness(tmp_path)
    checkpoint = GitHubPRCheckpoint(
        head_sha="deadbeef",
        seeded=True,
        next_poll_at=9_999_999_999.0,
        consecutive_errors=3,
        updated_at=1_764_000_100.0,
    )
    watch = h.add_reactive(
        "tr_pr_42",
        GitHubPRSourceSpec(repo="matrix-org/synapse", number=42),
        description="Watch PR matrix-org/synapse#42",
        prompt="Inspect PR #42 update",
        draft_only=True,
        thread_id="$thread_root",
        reopen_on_fire=True,
        initial_github_pr_checkpoint=checkpoint,
    )
    assert h.reactive_store.record_github_pr_error(
        watch.trigger_id,
        checkpoint,
        error_code="unavailable",
        error_message=None,
        expected_rule_uid=watch.rule_uid,
    )
    h.reactive_store.update_github_pr_checkpoint_and_enqueue(
        watch.trigger_id,
        checkpoint.model_copy(update={"pr_state": "closed"}),
        disable_reason="pr_closed",
    )
    assert len(h.reactive_store.list_due_health_notices()) == 1

    resp = h.req("GET", ROOM_A, ALICE)
    assert resp.status_code == 200
    rows = resp.json()["triggers"]
    assert len(rows) == 1
    row = rows[0]
    assert row["trigger_id"] == "tr_pr_42"
    assert row["kind"] == "github_pr"
    assert row["relation"] == "target"
    assert row["reopen_on_fire"] is True
    assert row["draft_only"] is True
    assert row["enabled"] is False
    assert row["disabled_reason"] == "pr_closed"
    assert row["target_thread_id"] == "$thread_root"

    reenable = h.req("PATCH", ROOM_A, ALICE, "tr_pr_42", {"enabled": True})
    assert reenable.status_code == 200
    assert (reenable.json()["enabled"], reenable.json()["disabled_reason"]) == (True, None)
    cp = h.reactive_store._get_github_pr_checkpoint("tr_pr_42")
    assert cp is not None
    assert cp.seeded is False
    assert cp.consecutive_errors == 0
    assert cp.next_poll_at <= time.time() + 1.0
    assert h.reactive_store.list_due_health_notices() == []
    assert h.wake_reactive.call_count == 1


@pytest.mark.parametrize(
    ("owner_cap", "pr_cap", "limit"),
    [(1, 5, "reactive trigger limit"), (5, 1, "GitHub PR watch limit")],
    ids=["owner", "github_pr"],
)
def test_reenabling_github_pr_trigger_over_quota_returns_409(
    tmp_path: Path,
    owner_cap: int,
    pr_cap: int,
    limit: str,
) -> None:
    """A quota-rejected PATCH leaves both the disabled PR watch and its seeded checkpoint unchanged."""
    h = _Harness(tmp_path, max_reactive_triggers_per_owner=owner_cap, max_github_pr_watches_per_owner=pr_cap)
    checkpoint = GitHubPRCheckpoint(head_sha="deadbeef", seeded=True, next_poll_at=2000.0, updated_at=1000.0)
    paused = h.add_reactive(
        "tr_pr_paused",
        GitHubPRSourceSpec(repo="matrix-org/synapse", number=1),
        enabled=False,
        disabled_reason="manual",
        initial_github_pr_checkpoint=checkpoint,
    )
    h.add_reactive("tr_pr_active", GitHubPRSourceSpec(repo="matrix-org/synapse", number=2), enabled=True)

    resp = h.req("PATCH", ROOM_A, ALICE, "tr_pr_paused", {"enabled": True})
    assert resp.status_code == 409
    assert limit in resp.json()["detail"]
    assert h.reactive_store.get_trigger("tr_pr_paused") == paused
    assert h.reactive_store._get_github_pr_checkpoint("tr_pr_paused") == checkpoint


@pytest.mark.parametrize("reason", ["manual", "once_consumed", "pr_closed"])
def test_reenabling_trigger_over_owner_quota_returns_409(tmp_path: Path, reason: DisabledReason) -> None:
    """PATCH re-enabling an inactive rule must not exceed the active owner quota."""
    h = _Harness(tmp_path, max_reactive_triggers_per_owner=1)
    source = RoomMessageSourceSpec(room_id=ROOM_A)
    paused = h.add_reactive("tr_paused", source, enabled=False, disabled_reason=reason)
    h.add_reactive("tr_active", source)

    resp = h.req("PATCH", ROOM_A, ALICE, "tr_paused", {"enabled": True})
    assert resp.status_code == 409
    assert resp.json()["detail"] == f"Owner {ALICE} reached reactive trigger limit (1)"
    assert h.reactive_store.get_trigger("tr_paused") == paused


def test_script_check_trigger_summary_owner_health_and_cross_room_redaction(tmp_path: Path) -> None:
    """Room triggers API projects script_check summary, owner-only health, and redacts cross-room watches."""
    h = _Harness(tmp_path)
    digest_same = hashlib.sha256(b"same-room-check").hexdigest()
    digest_cross = hashlib.sha256(b"cross-room-check").hexdigest()

    h.add_reactive(
        "tr_sc_same",
        ScriptCheckSourceSpec(
            agent="assistant",
            room_id=ROOM_A,
            source_digest=digest_same,
            poll_interval_seconds=120,
        ),
        target_room=ROOM_A,
        agent="assistant",
        description="Poll same-room feed",
        prompt="Summarize new items",
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            revision=2,
            source_utf8="def check():\n    return {'secret_same_source': True}\n",
            identity_json={"channel": "matrix", "session_id": "secret-session-same"},
            state={"secret_cursor": "cursor-xyz"},
            next_poll_at=1_764_001_000.0,
            consecutive_errors=2,
            last_error_code="timeout",
            last_error_message="Script check exceeded its time limit.",
            last_run_at=1_764_000_250.5,
            updated_at=1_764_000_250.5,
        ),
    )
    h.add_reactive(
        "tr_sc_cross",
        ScriptCheckSourceSpec(
            agent="ops",
            room_id=ROOM_A,
            source_digest=digest_cross,
            poll_interval_seconds=600,
        ),
        target_room=ROOM_B,
        agent="ops",
        description="Private ops script check",
        prompt="Secret ops escalation",
        created_at=1_764_000_200.0,
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            revision=1,
            source_utf8="def check():\n    return {'secret_cross_source': True}\n",
            identity_json={"channel": "matrix", "session_id": "secret-session-cross"},
            state={"secret_token": "tok-123"},
            next_poll_at=1_764_001_000.0,
            consecutive_errors=1,
            last_error_code="source_room_state_unreadable",
            last_run_at=1_764_000_300.25,
            updated_at=1_764_000_300.25,
        ),
    )

    # Owner gets summary + health in epoch ms and never receives source/identity/state
    alice_resp = h.req("GET", ROOM_A, ALICE)
    assert alice_resp.status_code == 200
    alice_rows = {row["trigger_id"]: row for row in alice_resp.json()["triggers"]}
    assert alice_rows["tr_sc_same"]["script_check"] == asdict(
        ScriptCheckSummary(
            executing_agent="assistant",
            poll_interval_seconds=120,
            source_digest=digest_same,
            last_run_at=1_764_000_250_500,
            consecutive_errors=2,
            last_error_code="timeout",
            last_error_message="Script check exceeded its time limit.",
            auto_wake_count=0,
        ),
    )
    assert alice_rows["tr_sc_cross"]["relation"] == "watch"
    assert alice_rows["tr_sc_cross"]["script_check"] == {
        "executing_agent": "ops",
        "poll_interval_seconds": 600,
        "source_digest": digest_cross,
        "last_run_at": 1_764_000_300_250,
        "consecutive_errors": 1,
        "last_error_code": "source_room_state_unreadable",
        "last_error_message": None,
        "auto_wake_count": 0,
    }
    for forbidden in (
        "secret_same_source",
        "secret_cross_source",
        "secret-session-same",
        "secret-session-cross",
        "secret_cursor",
        "cursor-xyz",
        "secret_token",
        "tok-123",
    ):
        assert forbidden not in alice_resp.text

    # Non-owner joined to both ROOM_A and ROOM_B gets summary with None health and no source/state
    bob_resp = h.req("GET", ROOM_A, BOB)
    assert bob_resp.status_code == 200
    bob_rows = {row["trigger_id"]: row for row in bob_resp.json()["triggers"]}
    assert bob_rows["tr_sc_same"]["can_manage"] is False
    assert bob_rows["tr_sc_same"]["script_check"] == {
        "executing_agent": "assistant",
        "poll_interval_seconds": 120,
        "source_digest": digest_same,
        "last_run_at": None,
        "consecutive_errors": None,
        "last_error_code": None,
        "last_error_message": None,
        "auto_wake_count": None,
    }
    assert bob_rows["tr_sc_cross"]["script_check"] == {
        "executing_agent": "ops",
        "poll_interval_seconds": 600,
        "source_digest": digest_cross,
        "last_run_at": None,
        "consecutive_errors": None,
        "last_error_code": None,
        "last_error_message": None,
        "auto_wake_count": None,
    }
    for forbidden in (
        "secret_same_source",
        "secret_cross_source",
        "cursor-xyz",
        "tok-123",
        "source_room_state_unreadable",
    ):
        assert forbidden not in bob_resp.text

    # Non-owner in ROOM_A who is NOT in ROOM_B gets redacted cross-room watch with script_check=None
    carol_resp = h.req("GET", ROOM_A, CAROL)
    assert carol_resp.status_code == 200
    carol_rows = {row["trigger_id"]: row for row in carol_resp.json()["triggers"]}
    assert carol_rows["tr_sc_same"]["script_check"] == {
        "executing_agent": "assistant",
        "poll_interval_seconds": 120,
        "source_digest": digest_same,
        "last_run_at": None,
        "consecutive_errors": None,
        "last_error_code": None,
        "last_error_message": None,
        "auto_wake_count": None,
    }
    assert carol_rows["tr_sc_cross"]["relation"] == "watch"
    assert carol_rows["tr_sc_cross"]["script_check"] is None
    for leaked in (
        digest_cross,
        "Private ops script check",
        "Secret ops escalation",
        ROOM_B,
        "secret_cross_source",
        "tok-123",
    ):
        assert leaked not in carol_resp.text

    # PATCH returns populated script_check summary for owner
    disable_resp = h.req("PATCH", ROOM_A, ALICE, "tr_sc_same", {"enabled": False})
    assert disable_resp.status_code == 200
    assert disable_resp.json()["script_check"] == {
        "executing_agent": "assistant",
        "poll_interval_seconds": 120,
        "source_digest": digest_same,
        "last_run_at": 1_764_000_250_500,
        "consecutive_errors": 2,
        "last_error_code": "timeout",
        "last_error_message": "Script check exceeded its time limit.",
        "auto_wake_count": 0,
    }


def test_listing_batches_only_joined_owner_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use one read for both rooms, even with disabled rules, missing checkpoints and an inaccessible room."""
    h = _Harness(tmp_path)
    source = ScriptCheckSourceSpec(agent="assistant", room_id=ROOM_A, source_digest="a" * 64, poll_interval_seconds=60)
    checkpoint = ScriptCheckCheckpoint(source_utf8="pass", updated_at=1, consecutive_errors=2)
    h.add_reactive("one", source, target_room=ROOM_B, initial_script_check_checkpoint=checkpoint)
    h.add_reactive("missing", source)
    h.add_reactive(
        "two",
        source,
        enabled=False,
        disabled_reason="manual",
        initial_script_check_checkpoint=checkpoint.model_copy(update={"consecutive_errors": 3}),
    )
    h.add_reactive(
        "unjoined",
        source.model_copy(update={"room_id": UNREACHABLE}),
        target_room=UNREACHABLE,
        initial_script_check_checkpoint=checkpoint,
    )
    with closing(sqlite3.connect(h.reactive_store.db_path)) as conn, conn:
        conn.execute("UPDATE script_check_checkpoints SET state_json = 'broken' WHERE trigger_id = 'unjoined'")

    statements: list[str] = []
    connect = store._connect

    def trace_connect(path: Path) -> sqlite3.Connection:
        conn = connect(path)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "_connect", trace_connect)
    response = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, ALICE))
    assert response.status_code == 200
    rooms = response.json()["rooms"]
    errors = {
        rid: {r["trigger_id"]: r["script_check"]["consecutive_errors"] for r in rows} for rid, rows in rooms.items()
    }
    assert errors == {
        ROOM_A: {"one": 2, "missing": None, "two": 3},
        ROOM_B: {"one": 2},
    }
    assert len([sql for sql in statements if "script_check_checkpoints" in sql]) == 1


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_script_check_checkpoint_read_does_not_follow_reused_trigger_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """A rule replaced after the owner's read or toggle must not expose its replacement's health."""
    h = _Harness(tmp_path)
    script = "def check():\n    return None\n"
    checkpoint = ScriptCheckCheckpoint(
        revision=1,
        source_utf8=script,
        identity_json={"channel": "matrix"},
        next_poll_at=1_764_001_000.0,
        updated_at=1_764_000_400.0,
    )
    source = ScriptCheckSourceSpec(
        agent="assistant",
        room_id=ROOM_A,
        source_digest=hashlib.sha256(script.encode()).hexdigest(),
        poll_interval_seconds=120,
    )
    record = h.add_reactive("tr_script", source, initial_script_check_checkpoint=checkpoint)

    def replace_rule() -> None:
        assert h.reactive_store.delete_trigger(record.trigger_id)
        h.reactive_store.create_trigger(
            record.model_copy(update={"rule_uid": "replacement", "owner_user_id": BOB}),
            initial_script_check_checkpoint=checkpoint.model_copy(
                update={
                    "last_run_at": checkpoint.updated_at,
                    "consecutive_errors": 2,
                    "auto_wake_count": 1,
                    "last_error_code": "script_error",
                    "last_error_message": "Private replacement diagnostic",
                },
            ),
        )

    if method == "GET":

        async def joined_members(room_id: str) -> nio.JoinedMembersResponse:
            replace_rule()
            return joined_members_response(room_id, h.client.user_id, ALICE, BOB)

        h.client.joined_members.side_effect = joined_members
        response = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, ALICE))
        assert response.status_code == 200
        (row,) = response.json()["rooms"][ROOM_A]
    else:

        def set_enabled_then_replace(*args: Any, **kwargs: Any) -> management.TriggerRecord:  # noqa: ANN401
            updated = management.set_trigger_enabled_sync(*args, **kwargs)
            replace_rule()
            return updated

        monkeypatch.setattr(room_triggers, "set_trigger_enabled_sync", set_enabled_then_replace)
        response = h.req("PATCH", ROOM_A, ALICE, record.trigger_id, {"enabled": False})
        assert response.status_code == 200
        row = response.json()
        assert row["enabled"] is False

    assert h.reactive_store.get_trigger_row_identity(record.trigger_id) == ("replacement", BOB)
    assert row["script_check"] == asdict(ScriptCheckSummary("assistant", 120, source.source_digest))


def test_script_check_quota_rejected_reenable_preserves_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra fresh #3: quota-rejected PATCH re-enable (409) leaves script_check checkpoint untouched."""
    monkeypatch.setattr(
        "mindroom.script_runs.manager.background_script_supervision_supported",
        lambda: True,
    )
    h = _Harness(tmp_path, max_script_checks_per_owner=1, allow_local_script_checks=True)
    digest = hashlib.sha256(b"def check():\n    return None\n").hexdigest()
    h.add_reactive(
        "tr_sc_active",
        ScriptCheckSourceSpec(agent="assistant", room_id=ROOM_A, source_digest=digest, poll_interval_seconds=120),
        target_room=ROOM_A,
        agent="assistant",
        enabled=True,
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            revision=1,
            source_utf8="def check():\n    return None\n",
            identity_json={"channel": "matrix"},
            next_poll_at=1_764_001_000.0,
            updated_at=1_764_000_000.0,
        ),
    )
    h.add_reactive(
        "tr_sc_disabled",
        ScriptCheckSourceSpec(agent="assistant", room_id=ROOM_A, source_digest=digest, poll_interval_seconds=120),
        target_room=ROOM_A,
        agent="assistant",
        enabled=False,
        disabled_reason="manual",
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            revision=2,
            source_utf8="def check():\n    return None\n",
            identity_json={"channel": "matrix"},
            next_poll_at=1_764_001_000.0,
            consecutive_errors=3,
            last_error_code="timeout",
            last_run_at=1_764_000_250.5,
            updated_at=1_764_000_250.5,
        ),
    )

    rejected = h.req("PATCH", ROOM_A, ALICE, "tr_sc_disabled", {"enabled": True})
    assert rejected.status_code == 409
    cp_after_409 = h.reactive_store.get_script_check_checkpoint("tr_sc_disabled")
    assert cp_after_409 is not None
    assert (
        cp_after_409.revision,
        cp_after_409.consecutive_errors,
        cp_after_409.last_error_code,
        cp_after_409.next_poll_at,
    ) == (2, 3, "timeout", 1_764_001_000.0)

    # Once quota has room, PATCH re-enable succeeds and resets errors + bumps revision transactionally.
    assert h.req("PATCH", ROOM_A, ALICE, "tr_sc_active", {"enabled": False}).status_code == 200
    allowed = h.req("PATCH", ROOM_A, ALICE, "tr_sc_disabled", {"enabled": True})
    assert allowed.status_code == 200
    assert allowed.json()["script_check"]["consecutive_errors"] == 0
    assert allowed.json()["script_check"]["last_error_code"] is None
    cp_after_200 = h.reactive_store.get_script_check_checkpoint("tr_sc_disabled")
    assert cp_after_200 is not None
    assert (cp_after_200.revision, cp_after_200.consecutive_errors, cp_after_200.last_error_code) == (3, 0, None)


def _private_room_source(source_id: str) -> FakeEventSource:
    return FakeEventSource(source_id, private_room_only=True, delivery_check=owner_only_room_check)


def _member_event(user_id: str, event_id: str, ts: int = 1_000) -> dict[str, object]:
    return {
        "type": "m.room.member",
        "state_key": user_id,
        "sender": user_id,
        "event_id": event_id,
        "origin_server_ts": ts,
        "content": {"membership": "join"},
    }


def test_client_triggers_filter_before_membership_and_keep_health_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private/removed sources never prompt a non-owner probe; public rows do not load or disclose owner health."""
    events = {ROOM_A: [_member_event(ALICE, "$owner"), _member_event(BOB, "$other")]}
    h = _Harness(tmp_path, room_state_events=events)
    registry, emitters = h.use_event_sources(
        _private_room_source("private"),
        FakeEventSource("removed"),
        FakeEventSource("public", delivery_check=owner_only_room_check),
    )
    for source_id, room in (("private", ROOM_B), ("removed", ROOM_C), ("public", ROOM_A)):
        h.add_reactive(
            f"tr_{source_id}",
            ExternalEventSourceSpec(source_id=source_id, kind="message", source_origin="registered"),
            target_room=room,
        )
    assert registry.unregister("removed", emitters["removed"].token)
    script = "def check():\n    return None\n"
    h.add_reactive(
        "tr_script",
        ScriptCheckSourceSpec(
            agent="assistant",
            room_id=ROOM_A,
            source_digest=hashlib.sha256(script.encode()).hexdigest(),
            poll_interval_seconds=120,
        ),
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            revision=1,
            source_utf8=script,
            identity_json={"channel": "matrix"},
            next_poll_at=1_764_000_500.0,
            consecutive_errors=2,
            last_error_code="timeout",
            last_run_at=1_764_000_400.0,
            updated_at=1_764_000_400.0,
            last_error_message="Time limit reached.",
            auto_wake_count=1,
        ),
    )
    owner = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, ALICE))
    assert owner.status_code == 200
    assert set(owner.json()["rooms"]) == {ROOM_A, ROOM_B, ROOM_C}
    owner_rows = {row["trigger_id"]: row for row in owner.json()["rooms"][ROOM_A]}
    assert owner_rows["tr_public"]["paused_reason"] == "Room has another member"
    owner_health = owner_rows["tr_script"]["script_check"]
    assert owner_health["last_error_message"] == "Time limit reached."
    assert owner_health["auto_wake_count"] == 1
    assert (owner_health["last_run_at"], owner_health["consecutive_errors"], owner_health["last_error_code"]) == (
        1_764_000_400_000,
        2,
        "timeout",
    )

    h.client.joined_members.reset_mock()
    h.client.room_get_state.reset_mock()
    checkpoint_read = MagicMock(return_value=None)
    monkeypatch.setattr(ReactiveTriggerStore, "get_script_check_checkpoints", checkpoint_read)
    member = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, BOB))
    assert member.status_code == 200
    h.client.joined_members.assert_awaited_once_with(ROOM_A)
    h.client.room_get_state.assert_not_awaited()
    assert member.json() == {"rooms": {ROOM_A: h.req("GET", ROOM_A, BOB).json()["triggers"]}}
    member_rows = {row["trigger_id"]: row for row in member.json()["rooms"][ROOM_A]}
    assert set(member_rows) == {"tr_public", "tr_script"}
    assert member_rows["tr_public"]["paused_reason"] is None
    assert member_rows["tr_script"]["script_check"] == {
        **owner_health,
        "last_run_at": None,
        "consecutive_errors": None,
        "last_error_code": None,
        "last_error_message": None,
        "auto_wake_count": None,
    }
    checkpoint_read.assert_not_called()


def test_trigger_listings_read_watch_target_state_once_per_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner pause checks use the watch target's state, independently of the room the watch appears in."""
    events = {
        ROOM_A: [_member_event(ALICE, "$owner_a")],
        ROOM_B: [_member_event(ALICE, "$owner_b"), _member_event(BOB, "$other")],
    }
    h = _Harness(tmp_path, room_state_events=events)
    source = FakeEventSource("room_check", delivery_check=owner_only_room_check)
    registry, _ = h.use_event_sources(source)
    # Exercise the pause hook for room-message watches as well as targets. Built-in watches have no registered hook.
    monkeypatch.setattr(registry, "for_rule", lambda _record: source)
    for trigger_id, target in (("tr_local", ROOM_A), ("tr_watch_a", ROOM_B), ("tr_watch_b", ROOM_B)):
        h.add_reactive(trigger_id, RoomMessageSourceSpec(room_id=ROOM_A), target_room=target)

    per_room = h.req("GET", ROOM_A, ALICE)
    assert per_room.status_code == 200
    rows = per_room.json()["triggers"]
    assert {row["trigger_id"]: row["paused_reason"] for row in rows} == {
        "tr_local": None,
        "tr_watch_a": "Room has another member",
        "tr_watch_b": "Room has another member",
    }
    assert sorted(args.args[0] for args in h.client.room_get_state.await_args_list) == [ROOM_A, ROOM_B]

    h.client.room_get_state.reset_mock()
    aggregate = h.http.get(CLIENT_TRIGGERS, headers=_signed_in(h.app, ALICE))
    assert aggregate.status_code == 200
    rooms = aggregate.json()["rooms"]
    assert rooms[ROOM_A] == rows
    assert [row["paused_reason"] for row in rooms[ROOM_B]] == ["Room has another member"] * 2
    assert sorted(args.args[0] for args in h.client.room_get_state.await_args_list) == [ROOM_A, ROOM_B]


def test_registered_event_source_hides_private_room_triggers_and_reports_owner_paused_reason(
    tmp_path: Path,
) -> None:
    """GET hides private_room_only triggers from non-owners, computes live owner paused_reason, and omits match/binding."""
    room_events: dict[str, list[dict[str, object]]] = {ROOM_A: [_member_event(ALICE, "$m1")]}
    h = _Harness(tmp_path, room_state_events=room_events)
    h.use_event_sources(_private_room_source("slack_priv"), FakeEventSource("public_src"))

    h.add_reactive(
        "tr_slack",
        ExternalEventSourceSpec(
            source_id="slack_priv",
            kind="message",
            match={"channel_id": ["C_SECRET"]},
            binding={"team_id": "T_SECRET", "slack_user_id": "U_SECRET"},
            source_origin="registered",
        ),
        description="My private Slack watch",
        prompt="Summarize private Slack DM",
        created_at=1.0,
    )
    h.add_reactive(
        "tr_public",
        ExternalEventSourceSpec(
            source_id="public_src",
            kind="deploy",
            match={"env": "prod"},
            binding={"token": "BIND_SECRET"},
            source_origin="registered",
        ),
        description="Deploy alerts",
        prompt="Announce deploy",
        created_at=2.0,
    )
    h.add_reactive(
        "tr_yaml",
        ExternalEventSourceSpec(source_id="github_wh", kind="push", match={"repo": "org/app"}),
        description="GitHub push",
        prompt="Review push",
        created_at=3.0,
    )

    # Owner sees all 3 triggers with source_id, live paused_reason=None, and zero match/binding leakage.
    h.client.room_get_state.reset_mock()
    alice_resp = h.req("GET", ROOM_A, ALICE)
    assert alice_resp.status_code == 200
    alice_rows = {row["trigger_id"]: row for row in alice_resp.json()["triggers"]}
    assert set(alice_rows) == {"tr_slack", "tr_public", "tr_yaml"}
    assert {tid: (row["source_id"], row["paused_reason"]) for tid, row in alice_rows.items()} == {
        "tr_slack": ("slack_priv", None),
        "tr_public": ("public_src", None),
        "tr_yaml": ("github_wh", None),
    }
    assert h.client.room_get_state.call_count == 1
    for secret in ("binding", "match", "C_SECRET", "T_SECRET", "U_SECRET", "BIND_SECRET"):
        assert secret not in alice_resp.text

    # When another person joins ROOM_A, owner sees live paused_reason and non-owner cannot see private_room_only trigger.
    room_events[ROOM_A].append(_member_event(BOB, "$m2", 2_000))
    alice_paused = {row["trigger_id"]: row for row in h.req("GET", ROOM_A, ALICE).json()["triggers"]}
    assert (alice_paused["tr_slack"]["paused_reason"], alice_paused["tr_public"]["paused_reason"]) == (
        "Room has another member",
        None,
    )

    bob_resp = h.req("GET", ROOM_A, BOB)
    assert bob_resp.status_code == 200
    bob_rows = {row["trigger_id"]: row for row in bob_resp.json()["triggers"]}
    assert set(bob_rows) == {"tr_public", "tr_yaml"}
    assert "tr_slack" not in bob_resp.text
    assert "My private Slack watch" not in bob_resp.text
    assert (bob_rows["tr_public"]["source_id"], bob_rows["tr_public"]["paused_reason"]) == ("public_src", None)

    # Owner PATCH also projects source_id and live paused_reason.
    patched = h.req("PATCH", ROOM_A, ALICE, "tr_slack", {"enabled": False})
    assert (patched.status_code, patched.json()["source_id"], patched.json()["paused_reason"]) == (
        200,
        "slack_priv",
        "Room has another member",
    )

    # Unreadable room state fails closed into paused_reason instead of failing GET with 503.
    h.client.room_get_state.side_effect = nio.LocalProtocolError("connection reset")
    alice_unreadable = h.req("GET", ROOM_A, ALICE)
    assert alice_unreadable.status_code == 200
    rows_unreadable = {row["trigger_id"]: row for row in alice_unreadable.json()["triggers"]}
    assert rows_unreadable["tr_slack"]["paused_reason"] == "Cannot verify private room state"


def test_unregistered_private_event_source_stays_hidden_from_non_owners(tmp_path: Path) -> None:
    """Disabling/unregistering a private_room_only plugin source keeps its stored rule hidden from non-owners."""
    h = _Harness(tmp_path)
    registry, emitters = h.use_event_sources(_private_room_source("slack_priv"), FakeEventSource("public_src"))
    h.add_reactive(
        "tr_slack",
        ExternalEventSourceSpec(
            source_id="slack_priv",
            kind="message",
            binding={"team_id": "T1"},
            source_origin="registered",
        ),
        description="Private Slack watch",
        prompt="Summarize",
        created_at=1.0,
    )
    h.add_reactive(
        "tr_yaml",
        ExternalEventSourceSpec(source_id="github_wh", kind="push"),
        description="GitHub push",
        prompt="Review",
        created_at=2.0,
    )

    assert registry.unregister("slack_priv", emitters["slack_priv"].token) is True
    bob_resp = h.req("GET", ROOM_A, BOB)
    assert bob_resp.status_code == 200
    assert {row["trigger_id"] for row in bob_resp.json()["triggers"]} == {"tr_yaml"}
    assert "tr_slack" not in bob_resp.text
    alice_rows = {row["trigger_id"]: row for row in h.req("GET", ROOM_A, ALICE).json()["triggers"]}
    assert "tr_slack" in alice_rows
    assert alice_rows["tr_slack"]["paused_reason"] is None


def test_dynamic_descriptor_private_room_only_hides_trigger_in_room_api(tmp_path: Path) -> None:
    """Persisted descriptor-level private_room_only hides a trigger in GET room triggers even when class-level is False."""
    h = _Harness(tmp_path)
    h.use_event_sources(
        FakeEventSource(
            "dyn_private",
            allowed_kinds=("alert",),
            private_room_only=False,
            descriptor_private_room_only=True,
        ),
    )
    h.add_reactive(
        "dyn_priv_api",
        ExternalEventSourceSpec(
            source_id="dyn_private",
            kind="alert",
            match={"env": "staging"},
            source_origin="registered",
            private_room_only=True,
        ),
        description="Dynamic private rule",
        prompt="Secret dynamic alert",
        created_at=1.0,
    )
    alice_rows = {row["trigger_id"]: row for row in h.req("GET", ROOM_A, ALICE).json()["triggers"]}
    bob_resp = h.req("GET", ROOM_A, BOB)
    assert bob_resp.status_code == 200
    assert "dyn_priv_api" in alice_rows
    assert "dyn_priv_api" not in bob_resp.text


def test_broken_plugin_check_delivery_access_returns_source_error_without_500(tmp_path: Path) -> None:
    """A raising check_delivery_access hook degrades to paused_reason='source_error' instead of 500."""
    h = _Harness(tmp_path)
    h.use_event_sources(FakeEventSource("exploding_src", delivery_error=RuntimeError("plugin crashed")))
    h.add_reactive(
        "tr_broken",
        ExternalEventSourceSpec(source_id="exploding_src", kind="alert", source_origin="registered"),
        description="Broken source trigger",
        prompt="Handle alert",
        created_at=1.0,
    )

    resp = h.req("GET", ROOM_A, ALICE)
    assert resp.status_code == 200
    rows = {row["trigger_id"]: row for row in resp.json()["triggers"]}
    assert rows["tr_broken"]["paused_reason"] == "source_error"


def test_hidden_private_trigger_returns_404_on_patch_and_delete_for_non_owner(tmp_path: Path) -> None:
    """Non-owners get 404 (matching absent IDs) on PATCH/DELETE of hidden private triggers, while visible triggers still return 403."""
    h = _Harness(tmp_path)
    registry, emitters = h.use_event_sources(_private_room_source("slack"))
    h.add_reactive(
        "tr_slack_priv",
        ExternalEventSourceSpec(
            source_id="slack",
            kind="message",
            binding={"team_id": "T1", "slack_user_id": "U1"},
            source_origin="registered",
            private_room_only=True,
        ),
        description="Private Slack watch",
        prompt="Summarize",
        created_at=1.0,
    )
    h.add_reactive(
        "tr_visible",
        ExternalEventSourceSpec(source_id="github_wh", kind="push"),
        description="GitHub push",
        prompt="Review",
        created_at=2.0,
    )

    assert h.req("PATCH", ROOM_A, BOB, "tr_slack_priv", {"enabled": False}).status_code == 404
    assert h.req("DELETE", ROOM_A, BOB, "tr_slack_priv").status_code == 404
    assert h.req("PATCH", ROOM_A, BOB, "tr_visible", {"enabled": False}).status_code == 403
    assert h.req("DELETE", ROOM_A, BOB, "tr_visible").status_code == 403

    # Still 404 after the registered source is unregistered.
    assert registry.unregister("slack", emitters["slack"].token) is True
    assert h.req("PATCH", ROOM_A, BOB, "tr_slack_priv", {"enabled": False}).status_code == 404
    assert h.req("DELETE", ROOM_A, BOB, "tr_slack_priv").status_code == 404

    # Owner can still toggle and delete their own private trigger.
    assert h.req("PATCH", ROOM_A, ALICE, "tr_slack_priv", {"enabled": False}).status_code == 200
    assert h.req("DELETE", ROOM_A, ALICE, "tr_slack_priv").status_code == 204
