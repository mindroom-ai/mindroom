"""API tests for authenticated external trigger ingress."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast
from unittest.mock import AsyncMock

import nio
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from mindroom import constants
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import config_lifecycle
from mindroom.api import external_triggers as external_triggers_api
from mindroom.api import main as api_main
from mindroom.api.app_state import app_state as get_app_state
from mindroom.api.auth import verify_user
from mindroom.api.auth_user import AuthSource, AuthUser
from mindroom.config.main import Config
from mindroom.delivery_replay import DeliveryEventClaim, DeliveryReplayStore
from mindroom.external_triggers import executor as trigger_executor
from mindroom.external_triggers import heartbeat as trigger_heartbeat
from mindroom.external_triggers import store as trigger_store
from mindroom.external_triggers.auth import (
    TriggerSignatureHeaders,
    _canonical_trigger_signing_payload,
    mint_trigger_capability,
    sign_trigger_request,
)
from mindroom.external_triggers.heartbeat import ExternalTriggerHeartbeatMonitor
from mindroom.external_triggers.models import HEARTBEAT_TRIGGER_KIND
from mindroom.external_triggers.store import (
    ExternalTriggerStore,
    ExternalTriggerTarget,
    TriggerDeliverySnapshot,
    external_trigger_replay_store,
)
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.state import MatrixState, resolve_room_id
from mindroom.orchestration.config_lifecycle import load_startup_config
from mindroom.response_admission import ResponseAdmissionGate, admitted_response_decision
from mindroom.thread_tags import ThreadTagsError, ThreadTagsPermissionError
from tests.access_schema_support import refresh_memberships
from tests.api.conftest import commit_tool_change
from tests.identity_helpers import persist_entity_accounts
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import bind_test_embedded_runtime, ready_runtime
from tests.support.config_reload import install_bots

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

    from httpx import Response

    from mindroom.bot import AgentBot

_OWNER = "@owner:example.org"
# The trigger room by its Matrix ID, and by its config key, which it resolves to while a test records no Matrix ID.
_TRIGGER_ROOM_IDS = ("!campground:example.org", "campground")


@pytest.fixture(autouse=True)
def target_joined_rooms(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Report the trigger's target as joined to the trigger's room, unless a test sets another answer."""
    joined_rooms = AsyncMock(return_value=list(_TRIGGER_ROOM_IDS))
    monkeypatch.setattr("mindroom.api.external_triggers.get_joined_rooms", joined_rooms)
    return joined_rooms


class _NamedThreadCall(Protocol):
    """Callable captured from asyncio.to_thread in API boundary tests."""

    __name__: str

    def __call__(self, *args: object, **kwargs: object) -> object: ...


@dataclass(frozen=True)
class TriggerApiContext:
    """Test runtime for one signed trigger API app."""

    client: TestClient
    private_key: Ed25519PrivateKey
    runtime_paths: constants.RuntimePaths


def _public_key_b64(private_key: Ed25519PrivateKey) -> str:
    public_key_bytes = private_key.public_key().public_bytes(
        encoding=Encoding.Raw,
        format=PublicFormat.Raw,
    )
    return base64.b64encode(public_key_bytes).decode("ascii")


def _body(**overrides: object) -> bytes:
    payload: dict[str, object] = {
        "kind": "campground.availability",
        "message": "Site 42 opened.",
        "event_id": "availability-42",
    }
    payload.update(overrides)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _sign(
    private_key: Ed25519PrivateKey,
    *,
    trigger_id: str = "campground",
    body: bytes,
    nonce: str = "nonce-1",
    timestamp: str | None = None,
) -> dict[str, str]:
    return sign_trigger_request(
        method="POST",
        path=f"/api/triggers/{trigger_id}",
        body=body,
        key_id="campground-main",
        timestamp=timestamp or str(int(time.time())),
        nonce=nonce,
        private_key=private_key,
    )


def _config_payload(
    *,
    max_body_bytes: int = 262144,
    owner_authorized: bool = True,
    private_research: bool = False,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "administrators": [_OWNER] if owner_authorized else [],
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "agents": {
            "research": {
                "display_name": "Research",
                "role": "test",
                "rooms": ["campground"],
                "access": {"users": [_OWNER] if owner_authorized else []},
            },
        },
        "rooms": {"campground": {"display_name": "Campground"}},
        "triggers": {
            "default_max_body_bytes": min(max_body_bytes, 65536),
            "max_body_bytes": max_body_bytes,
        },
    }
    if private_research:
        agents = cast("dict[str, dict[str, object]]", payload["agents"])
        agents["research"]["private"] = {"per": "user", "root": "research_data"}
    return payload


def _write_runtime_config(
    config_path: Path,
    *,
    max_body_bytes: int = 262144,
    owner_authorized: bool = True,
    private_research: bool = False,
    research_rooms: list[str] | None = None,
) -> Config:
    """Write normal MindRoom config; trigger records live in the trigger store."""
    payload = _config_payload(
        max_body_bytes=max_body_bytes,
        owner_authorized=owner_authorized,
        private_research=private_research,
    )
    if research_rooms is not None:
        agents = cast("dict[str, dict[str, object]]", payload["agents"])
        agents["research"]["rooms"] = research_rooms
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return Config.model_validate(payload)


def _create_record(runtime_paths: constants.RuntimePaths, config: Config, public_key: str) -> None:
    ExternalTriggerStore(runtime_paths).create_record(
        trigger_id="campground",
        owner_user_id=_OWNER,
        created_by_agent_name="research",
        created_in_room_id="campground",
        created_in_thread_id="$thread-root",
        target=ExternalTriggerTarget(room_id="campground", thread_id="$thread-root", agent="research"),
        public_key=public_key,
        key_id="campground-main",
        allowed_kinds=["campground.availability"],
        replay_window_seconds=30,
        max_body_bytes=65536,
        config=config,
    )


def _create_new_thread_record(trigger_api: TriggerApiContext, *, trigger_id: str = "campground-threads") -> str:
    """Create a reusable signed trigger that opens a per-fire thread on every delivery."""
    ExternalTriggerStore(trigger_api.runtime_paths).create_record(
        trigger_id=trigger_id,
        owner_user_id=_OWNER,
        created_by_agent_name="research",
        created_in_room_id="campground",
        created_in_thread_id=None,
        target=ExternalTriggerTarget(room_id="campground", thread_id=None, agent="research", new_thread=True),
        public_key=_public_key_b64(trigger_api.private_key),
        key_id="campground-main",
        allowed_kinds=["campground.availability"],
        replay_window_seconds=30,
        max_body_bytes=65536,
        config=Config.model_validate(_config_payload()),
    )
    return trigger_id


def _create_capability_record(
    trigger_api: TriggerApiContext,
    *,
    trigger_id: str = "callback_123",
) -> tuple[str, TriggerDeliverySnapshot]:
    config = Config.model_validate(_config_payload())
    token, token_hash = mint_trigger_capability()
    store = ExternalTriggerStore(trigger_api.runtime_paths)
    record = store.create_single_use_capability_record(
        trigger_id=trigger_id,
        owner_user_id=_OWNER,
        created_by_agent_name="research",
        created_in_room_id="campground",
        created_in_thread_id="$thread-root",
        target=ExternalTriggerTarget(room_id="campground", thread_id="$thread-root", agent="research"),
        capability_token_hash=token_hash,
        description="background task",
        allowed_kinds=["campground.availability"],
        config=config,
    )
    snapshot = store.delivery_snapshot(record.trigger_id, config=config, config_generation=1)
    assert snapshot is not None
    return token, snapshot


def _bind_runtime(
    *,
    agent_reply_memberships: AgentReplyMembershipIndex | None = None,
    response_admission_gate: ResponseAdmissionGate | None = None,
    wait_for_admission_or_shutdown: Callable[[], Awaitable[bool]] | None = None,
    keep_target_bot: bool = False,
    conversation_reader: object | None = None,
) -> object:
    client = object()
    bound = get_app_state(api_main.app).external_trigger_runtime
    admission_gate = response_admission_gate or ResponseAdmissionGate()
    runtime_config = config_lifecycle.require_api_state(api_main.app).snapshot.runtime_config
    assert runtime_config is not None

    async def wait_for_admission() -> bool:
        await admission_gate.wait_until_open()
        return True

    bind_test_embedded_runtime(
        api_main.app,
        agent_reply_memberships=agent_reply_memberships or AgentReplyMembershipIndex(),
        response_admission_gate=admission_gate,
    )
    target_bot = SimpleNamespace(
        client=client,
        running=True,
        conversation_reader=conversation_reader or object(),
        new_work_admission_fence=partial(
            admitted_response_decision,
            admission_gate,
            wait_for_admission_or_shutdown or wait_for_admission,
        ),
    )
    if keep_target_bot and bound is not None:
        target_bot = bound.target_bot("")
    api_main.bind_external_trigger_runtime(
        api_main.app,
        runtime_config=runtime_config,
        target_bot=lambda _entity_name: cast("AgentBot", target_bot),
    )
    return client


@pytest.mark.asyncio
async def test_uninitialized_api_state_maps_to_external_trigger_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the API-state initialization sentinel should be converted to trigger-unavailable."""

    def raise_uninitialized(_request: Request) -> object:
        msg = "MindRoom app state is not initialized"
        raise TypeError(msg)

    monkeypatch.setattr(config_lifecycle, "bind_current_request_snapshot", raise_uninitialized)

    with pytest.raises(HTTPException) as exc_info:
        await external_triggers_api._request_config_and_trigger_snapshot("campground", cast("Request", object()))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "External trigger configuration is not available"


@pytest.mark.asyncio
async def test_runtime_config_type_error_is_not_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Programming errors after snapshot binding should not become generic trigger 503s."""

    def raise_programming_error(_request: Request) -> tuple[Config, constants.RuntimePaths]:
        msg = "programming bug"
        raise TypeError(msg)

    monkeypatch.setattr(config_lifecycle, "bind_current_request_snapshot", lambda _request: object())
    monkeypatch.setattr(config_lifecycle, "read_committed_runtime_config", raise_programming_error)

    with pytest.raises(TypeError, match="programming bug"):
        await external_triggers_api._request_config_and_trigger_snapshot("campground", cast("Request", object()))


@pytest.mark.asyncio
async def test_external_trigger_target_accepts_grant_room_member(tmp_path: Path) -> None:
    """External trigger owners should pass target reply auth through the shared membership index."""
    payload = _config_payload()
    payload["administrators"] = []
    agents = cast("dict[str, dict[str, object]]", payload["agents"])
    agents["research"]["access"] = {"members_of_rooms": ["campground"]}
    config = Config.model_validate(payload)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "https://example.org"},
    )
    grant_room_id = "!campground:example.org"
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("campground", grant_room_id, "#campground:example.org", "Campground")
    save_matrix_state(state, runtime_paths)
    client = AsyncMock(spec=nio.AsyncClient)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[grant_room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_OWNER, None, None)],
        room_id=grant_room_id,
    )
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, client)
    _create_record(runtime_paths, config, _public_key_b64(Ed25519PrivateKey.generate()))
    snapshot = ExternalTriggerStore(runtime_paths).delivery_snapshot(
        "campground",
        config=config,
        config_generation=1,
    )
    assert snapshot is not None

    external_triggers_api._validate_snapshot_policy_and_auth(
        snapshot,
        config,
        runtime_paths,
        memberships,
    )


async def _owner_joined(*_args: object, **_kwargs: object) -> bool:
    return True


async def _owner_not_joined(*_args: object, **_kwargs: object) -> bool:
    return False


async def _membership_authorized_runtime(
    tmp_path: Path,
) -> tuple[Config, constants.RuntimePaths, AgentReplyMembershipIndex, nio.AsyncClient]:
    """Build a config and ready membership index for the trigger owner."""
    config_path = tmp_path / "config.yaml"
    payload = _config_payload()
    payload["administrators"] = []
    agents = cast("dict[str, dict[str, object]]", payload["agents"])
    agents["research"]["access"] = {"members_of_rooms": ["campground"]}
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = Config.model_validate(payload)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "https://example.org"},
    )
    grant_room_id = "!campground:example.org"
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("campground", grant_room_id, "#campground:example.org", "Campground")
    save_matrix_state(state, runtime_paths)
    membership_client = AsyncMock(spec=nio.AsyncClient)
    membership_client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[grant_room_id])
    membership_client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_OWNER, None, None)],
        room_id=grant_room_id,
    )
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, membership_client)
    return config, runtime_paths, memberships, membership_client


def _trigger_api_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    private_research: bool = False,
    reload_owned: bool = False,
) -> Iterator[TriggerApiContext]:
    private_key = Ed25519PrivateKey.generate()
    config_path = tmp_path / "config.yaml"
    config = _write_runtime_config(config_path, private_research=private_research)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008"},
    )
    if reload_owned:
        asyncio.run(load_startup_config(runtime_paths, api_enabled=True))
    else:
        api_main.initialize_api_app(api_main.app, runtime_paths)
        assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _create_record(runtime_paths, config, _public_key_b64(private_key))
    api_main.unbind_external_trigger_runtime(api_main.app)
    _bind_runtime()
    monkeypatch.setattr("mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room", _owner_joined)

    try:
        with TestClient(api_main.app) as client:
            yield TriggerApiContext(
                client=client,
                private_key=private_key,
                runtime_paths=runtime_paths,
            )
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


@pytest.fixture
def trigger_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TriggerApiContext]:
    """Return one initialized API app with a tool-managed trigger record."""
    yield from _trigger_api_context(tmp_path, monkeypatch)


@pytest.fixture
def reload_owned_trigger_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TriggerApiContext]:
    """Start with the same config publication as the embedded orchestrator."""
    yield from _trigger_api_context(tmp_path, monkeypatch, reload_owned=True)


@pytest.fixture
def private_trigger_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TriggerApiContext]:
    """Return one initialized API app with a private target trigger record."""
    yield from _trigger_api_context(tmp_path, monkeypatch, private_research=True)


def _post_signed(
    trigger_api: TriggerApiContext,
    *,
    body: bytes | None = None,
    nonce: str = "nonce-1",
    trigger_id: str = "campground",
    timestamp: str | None = None,
) -> Response:
    signed_body = body or _body()
    return trigger_api.client.post(
        f"/api/triggers/{trigger_id}",
        content=signed_body,
        headers=_sign(
            trigger_api.private_key,
            trigger_id=trigger_id,
            body=signed_body,
            nonce=nonce,
            timestamp=timestamp,
        ),
    )


def test_unknown_trigger_returns_404(trigger_api: TriggerApiContext) -> None:
    """Unknown trigger IDs are not authenticated as real endpoints."""
    response = _post_signed(trigger_api, trigger_id="missing")

    assert response.status_code == 404


@pytest.mark.parametrize("authorization", [None, "Bearer wrong"])
def test_capability_trigger_hides_missing_or_wrong_bearer(
    trigger_api: TriggerApiContext,
    authorization: str | None,
) -> None:
    """Capability endpoints stay undiscoverable without the exact bearer secret."""
    _token, snapshot = _create_capability_record(trigger_api)
    headers = {} if authorization is None else {"Authorization": authorization}

    response = trigger_api.client.post(
        f"/api/triggers/{snapshot.trigger_id}",
        content=_body(),
        headers=headers,
    )

    assert response.status_code == 404
    assert ExternalTriggerStore(trigger_api.runtime_paths).list_records(owner_user_id=_OWNER)


@pytest.mark.usefixtures("heartbeat_target")
@pytest.mark.parametrize("expire_mid_request", [False, True])
def test_expired_capability_returns_404_without_dispatch(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    *,
    expire_mid_request: bool,
) -> None:
    """Expiry after the final delivery snapshot is rejected by the post-claim scope check."""
    token, snapshot = _create_capability_record(trigger_api)
    record = ExternalTriggerStore(trigger_api.runtime_paths).get_record(snapshot.trigger_id)
    assert record is not None
    assert record.expires_at is not None
    expiry = record.expires_at
    now = expiry - 1 if expire_mid_request else expiry

    async def owner_joined(*_args: object, **_kwargs: object) -> bool:
        nonlocal now
        now = expiry
        return True

    membership = AsyncMock(side_effect=owner_joined)
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$unexpected-delivery", content_sent={}))
    monkeypatch.setattr(trigger_store, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(external_triggers_api, "is_external_trigger_owner_joined_target_room", membership)
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)
    response = trigger_api.client.post(
        f"/api/triggers/{snapshot.trigger_id}",
        content=_body(),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    assert membership.await_count == int(expire_mid_request)
    send.assert_not_awaited()


def test_capability_trigger_delivers_once_and_consumes_record(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful capability delivery uses the normal trigger executor then disappears."""
    token, snapshot = _create_capability_record(trigger_api)
    execute_snapshots: list[TriggerDeliverySnapshot] = []

    async def execute_external_trigger(*, snapshot: TriggerDeliverySnapshot, **_kwargs: object) -> str:
        execute_snapshots.append(snapshot)
        return "$matrix-event"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    response = trigger_api.client.post(
        f"/api/triggers/{snapshot.trigger_id}",
        content=_body(event_id="caller-controlled"),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 202
    assert response.json() == {
        "accepted": True,
        "duplicate": False,
        "trigger_id": snapshot.trigger_id,
        "event_id": snapshot.uid,
        "matrix_event_id": "$matrix-event",
    }
    assert len(execute_snapshots) == 1
    assert execute_snapshots[0].uid == snapshot.uid
    assert execute_snapshots[0].auth == "capability"
    assert execute_snapshots[0].delivery_mode == "single_use"
    assert (
        ExternalTriggerStore(trigger_api.runtime_paths).delivery_snapshot(
            snapshot.trigger_id,
            config=Config.model_validate(_config_payload()),
            config_generation=1,
        )
        is None
    )


def test_capability_trigger_survives_failed_delivery_for_retry(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-shot consumption happens only after Matrix delivery succeeds."""
    token, snapshot = _create_capability_record(trigger_api)
    delivery_results: list[str | None] = [None, "$matrix-event"]

    async def execute_external_trigger(**_kwargs: object) -> str | None:
        return delivery_results.pop(0)

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    request_kwargs = {
        "content": _body(),
        "headers": {"Authorization": f"Bearer {token}"},
    }

    first = trigger_api.client.post(f"/api/triggers/{snapshot.trigger_id}", **request_kwargs)
    assert first.status_code == 502
    assert ExternalTriggerStore(trigger_api.runtime_paths).list_records(owner_user_id=_OWNER)

    second = trigger_api.client.post(f"/api/triggers/{snapshot.trigger_id}", **request_kwargs)
    assert second.status_code == 202
    assert second.json()["event_id"] == snapshot.uid

    third = trigger_api.client.post(f"/api/triggers/{snapshot.trigger_id}", **request_kwargs)
    assert third.status_code == 404


def test_capability_duplicate_is_not_delivered_after_a_later_trigger_write_drops_its_replay_record(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A duplicate that read the trigger before another copy consumed it is refused once its record is gone."""
    token, snapshot = _create_capability_record(trigger_api)
    store = ExternalTriggerStore(trigger_api.runtime_paths)
    assert trigger_api.runtime_paths.control_state_root is not None
    replay_store = external_trigger_replay_store(trigger_api.runtime_paths.control_state_root)
    executed: list[TriggerDeliverySnapshot] = []

    async def other_copy_delivers_while_owner_is_checked(*_args: object, **_kwargs: object) -> bool:
        now = int(time.time())
        assert replay_store.claim_event_id(snapshot.replay_scope, snapshot.uid, now=now, ttl_seconds=300) is (
            DeliveryEventClaim.FRESH
        )
        replay_store.mark_event_delivered(snapshot.replay_scope, snapshot.uid, now=now, ttl_seconds=300)
        store.consume_single_use(snapshot.trigger_id, expected_uid=snapshot.uid)
        # An unrelated trigger write deletes the consumed trigger's replay records.
        _create_capability_record(trigger_api, trigger_id="callback_456")
        return True

    async def execute_external_trigger(*, snapshot: TriggerDeliverySnapshot, **_kwargs: object) -> str:
        executed.append(snapshot)
        return "$second-message"

    monkeypatch.setattr(
        "mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room",
        other_copy_delivers_while_owner_is_checked,
    )
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    response = trigger_api.client.post(
        f"/api/triggers/{snapshot.trigger_id}",
        content=_body(),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    assert executed == []


def test_trigger_invalidated_by_current_config_returns_404_before_replay_claim(
    trigger_api: TriggerApiContext,
) -> None:
    """Stored triggers that no longer target configured rooms are hidden as not found."""
    runtime_paths = trigger_api.runtime_paths
    _write_runtime_config(runtime_paths.config_path, research_rooms=[])
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded

    response = _post_signed(trigger_api, nonce="stale-target")

    assert response.status_code == 404
    assert response.json()["detail"] == "External trigger not found"
    assert not (runtime_paths.control_state_root / "external_triggers" / "replay").exists()


def test_oversized_nonce_or_event_id_is_refused_before_replay_claim(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validly signed requests cannot store long nonces or event ids in the shared replay store."""
    monkeypatch.setattr(
        "mindroom.api.external_triggers.execute_external_trigger",
        AsyncMock(return_value="$matrix-event"),
    )
    body, nonce, timestamp = _body(), "n" * 257, str(int(time.time()))
    # The bundled signer refuses long nonces, so sign the canonical payload directly as a hostile client would.
    signature = trigger_api.private_key.sign(
        _canonical_trigger_signing_payload(
            method="POST",
            path="/api/triggers/campground",
            timestamp=timestamp,
            nonce=nonce,
            body=body,
        ),
    )
    headers = TriggerSignatureHeaders(
        key_id="campground-main",
        timestamp=timestamp,
        nonce=nonce,
        signature=base64.b64encode(signature).decode("ascii"),
    )._to_mapping()

    long_nonce = trigger_api.client.post("/api/triggers/campground", content=body, headers=headers)
    long_event_id = _post_signed(trigger_api, body=_body(event_id="e" * 257))

    assert (long_nonce.status_code, long_event_id.status_code) == (401, 422)
    assert not (trigger_api.runtime_paths.control_state_root / "external_triggers" / "replay").exists()


def test_full_replay_scope_returns_429_and_still_refuses_replays(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trigger whose replay scope is full gets 429 for new claims, while a replayed nonce stays a 409."""
    monkeypatch.setattr(
        "mindroom.api.external_triggers.execute_external_trigger",
        AsyncMock(return_value="$matrix-event"),
    )
    monkeypatch.setattr("mindroom.delivery_replay._MAX_LIVE_CLAIMS_PER_SCOPE", 1)

    delivered = _post_signed(trigger_api, nonce="nonce-1")
    refused = _post_signed(trigger_api, nonce="nonce-2")
    replayed = _post_signed(trigger_api, nonce="nonce-1")

    assert (delivered.status_code, refused.status_code, replayed.status_code) == (202, 429, 409)
    assert refused.json()["detail"] == "External trigger replay limit reached"


def test_missing_signature_headers_return_401(trigger_api: TriggerApiContext) -> None:
    """Configured triggers require signature headers."""
    response = trigger_api.client.post("/api/triggers/campground", content=_body())

    assert response.status_code == 401


def test_tampered_signed_body_returns_401(trigger_api: TriggerApiContext) -> None:
    """HTTP boundary should reject bodies changed after signing."""
    signed_body = _body(message="Site 42 opened.")
    tampered_body = _body(message="Site 43 opened.")

    response = trigger_api.client.post(
        "/api/triggers/campground",
        content=tampered_body,
        headers=_sign(trigger_api.private_key, body=signed_body),
    )

    assert response.status_code == 401


def test_forged_signature_returns_401(trigger_api: TriggerApiContext) -> None:
    """HTTP boundary should reject signatures from an unconfigured key."""
    body = _body()

    response = trigger_api.client.post(
        "/api/triggers/campground",
        content=body,
        headers=_sign(Ed25519PrivateKey.generate(), body=body),
    )

    assert response.status_code == 401


def test_expired_signature_returns_401(trigger_api: TriggerApiContext) -> None:
    """HTTP boundary should reject signed requests outside the replay window."""
    body = _body()

    response = trigger_api.client.post(
        "/api/triggers/campground",
        content=body,
        headers=_sign(trigger_api.private_key, body=body, timestamp=str(int(time.time()) - 31)),
    )

    assert response.status_code == 401


def test_reused_nonce_returns_409(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP boundary should reject exact nonce reuse before dispatching again."""

    async def execute_external_trigger(**_kwargs: object) -> str:
        return "$matrix-event"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    first = _post_signed(trigger_api, nonce="same-nonce")
    second = _post_signed(trigger_api, nonce="same-nonce")

    assert first.status_code == 202
    assert second.status_code == 409


def test_disallowed_kind_returns_422(trigger_api: TriggerApiContext) -> None:
    """HTTP boundary should reject payload kinds outside the trigger allowlist."""
    response = _post_signed(trigger_api, body=_body(kind="campground.closed"), nonce="wrong-kind")

    assert response.status_code == 422


def test_non_finite_payload_value_returns_422_without_echoing_it(trigger_api: TriggerApiContext) -> None:
    """A rejected NaN, which JSON responses cannot render, gets a 422 that does not repeat the body."""
    response = _post_signed(trigger_api, body=_body(message=float("nan")), nonce="nan-message")

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert (error["type"], error["loc"], error["msg"]) == ("string_type", ["message"], "Input should be a valid string")
    assert "input" not in error


def test_delivery_uses_single_snapshot_for_auth_readiness_and_execute(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same delivery snapshot is used for readiness and execution."""
    execute_snapshots: list[TriggerDeliverySnapshot] = []

    async def execute_external_trigger(**kwargs: object) -> str:
        snapshot = kwargs["snapshot"]
        assert isinstance(snapshot, TriggerDeliverySnapshot)
        execute_snapshots.append(snapshot)
        return "$matrix-event"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    response = _post_signed(trigger_api)

    assert response.status_code == 202
    assert response.json()["matrix_event_id"] == "$matrix-event"
    assert execute_snapshots[0].owner_user_id == _OWNER


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["file", "dashboard", "tool"])
async def test_trigger_keeps_delivering_after_rejected_sync_mode_edit(
    reload_owned_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    writer: str,
) -> None:
    """The editor sees and can repair the saved YAML without replacing the live trigger config or binding."""
    trigger_api = reload_owned_trigger_api
    paths = trigger_api.runtime_paths
    app = api_main.app
    client = trigger_api.client
    before = config_lifecycle.require_api_state(app).snapshot
    assert before.runtime_config is not None
    runtime = ready_runtime(before.runtime_config, paths)
    binding = get_app_state(app).external_trigger_runtime
    assert binding is not None
    bot = binding.target_bot("research")
    assert bot is not None
    bot.stored_sync_mode = "classic"
    install_bots(runtime, {"research": bot})
    api_main.bind_embedded_runtime(app, runtime.embedded_runtime())
    execute = AsyncMock(return_value="$matrix-event")
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", execute)
    monkeypatch.setitem(app.dependency_overrides, verify_user, lambda: AuthUser(_OWNER, None, AuthSource.STANDALONE))
    assert _post_signed(trigger_api, nonce="before-rejection").status_code == 202

    generation_header = config_lifecycle.CONFIG_GENERATION_HEADER
    original_editor_generation = client.post("/api/config/load").headers[generation_header]
    edit = {**before.runtime_config.authored_model_dump(), "matrix_sync": {"mode": "sliding"}}
    if writer == "dashboard":
        client.put(
            "/api/config/save",
            json=edit,
            headers={generation_header: original_editor_generation},
        ).raise_for_status()
    elif writer == "tool":
        commit_tool_change(edit, paths, loaded=before.runtime_config)
    else:
        paths.config_path.write_text(yaml.safe_dump(edit), encoding="utf-8")
    if writer != "file":
        assert _post_signed(trigger_api, body=_body(event_id="pre-reload"), nonce="pre-reload").status_code == 202

    await runtime.config_reload._apply_queued_config_reload()

    assert runtime.config_reload.status.status == "failed"
    assert _post_signed(trigger_api, body=_body(event_id="after-rejection"), nonce="after-rejection").status_code == 202
    assert execute.call_args.kwargs["config"] is before.runtime_config
    authored = client.post("/api/config/load")
    assert authored.json()["matrix_sync"]["mode"] == "sliding"
    assert authored.headers[generation_header] != original_editor_generation
    restored = before.runtime_config.authored_model_dump()
    stale = client.put("/api/config/save", json=restored, headers={generation_header: original_editor_generation})
    assert stale.status_code == 409
    raw = client.get("/api/config/raw")
    assert yaml.safe_load(raw.json()["source"])["matrix_sync"]["mode"] == "sliding"
    assert raw.headers[generation_header] == authored.headers[generation_header]
    saved = client.put(
        "/api/config/raw",
        json={"source": yaml.safe_dump(restored)},
        headers={generation_header: raw.headers[generation_header]},
    )
    assert saved.status_code == 200
    assert config_lifecycle.require_api_state(app).snapshot.runtime_config is before.runtime_config

    await runtime.config_reload._apply_queued_config_reload()

    assert runtime.config_reload.status.status == "applied"
    assert client.post("/api/config/load").headers[generation_header] == saved.headers[generation_header]
    assert _post_signed(trigger_api, body=_body(event_id="after-restore"), nonce="after-restore").status_code == 202


@pytest.mark.asyncio
async def test_trigger_starts_when_mode_edit_saved_before_matrix_startup(
    reload_owned_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save while Matrix is unavailable must not prevent the startup config from binding delivery."""
    trigger_api = reload_owned_trigger_api
    app = api_main.app
    client = trigger_api.client
    startup = config_lifecycle.require_api_state(app).snapshot.runtime_config
    assert startup is not None
    runtime = ready_runtime(startup, trigger_api.runtime_paths)
    runtime.running = False
    binding = get_app_state(app).external_trigger_runtime
    assert binding is not None
    api_main.unbind_external_trigger_runtime(app)
    api_main.bind_embedded_runtime(app, runtime.embedded_runtime())
    monkeypatch.setitem(app.dependency_overrides, verify_user, lambda: AuthUser(_OWNER, None, AuthSource.STANDALONE))
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", AsyncMock(return_value="$matrix-event"))
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._CONFIG_RELOAD_DEBOUNCE_SECONDS", 0)

    edit = {**startup.authored_model_dump(), "matrix_sync": {"mode": "sliding"}}
    assert client.put("/api/config/save", json=edit).status_code == 200
    lifecycle = runtime.config_reload
    lifecycle.request_reload()
    assert lifecycle._reload_task is not None
    await asyncio.wait_for(lifecycle._reload_task, timeout=2)
    assert client.post("/api/config/load").json()["matrix_sync"]["mode"] == "sliding"

    bot = binding.target_bot("research")
    assert bot is not None
    bot.stored_sync_mode = "classic"
    install_bots(runtime, {"research": bot})
    runtime.running = True
    api_main.bind_external_trigger_runtime(app, runtime_config=startup, target_bot=binding.target_bot)
    lifecycle.startup_published(startup)
    assert lifecycle._reload_task is not None
    await asyncio.wait_for(lifecycle._reload_task, timeout=2)

    assert lifecycle.status.status == "failed"
    assert _post_signed(trigger_api).status_code == 202


@pytest.mark.asyncio
@pytest.mark.parametrize("incompatible_last", [True, False], ids=["same-then-mode", "mode-then-same"])
async def test_consecutive_saves_leave_trigger_on_applied_config(
    reload_owned_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    incompatible_last: bool,
) -> None:
    """Neither save may publish live; a rejected or unchanged reload leaves delivery available."""
    trigger_api = reload_owned_trigger_api
    app, client = api_main.app, trigger_api.client
    before = config_lifecycle.require_api_state(app).snapshot
    assert before.runtime_config is not None
    runtime = ready_runtime(before.runtime_config, trigger_api.runtime_paths)
    binding = get_app_state(app).external_trigger_runtime
    assert binding is not None
    bot = binding.target_bot("research")
    assert bot is not None
    bot.stored_sync_mode = "classic"
    install_bots(runtime, {"research": bot})
    api_main.bind_embedded_runtime(app, runtime.embedded_runtime())
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", AsyncMock(return_value="$matrix-event"))
    monkeypatch.setitem(app.dependency_overrides, verify_user, lambda: AuthUser(_OWNER, None, AuthSource.STANDALONE))

    authored = before.runtime_config.authored_model_dump()
    incompatible = {**authored, "matrix_sync": {"mode": "sliding"}}
    same_mode = {**authored, "defaults": {"enable_streaming": False}}
    first, second = (same_mode, incompatible) if incompatible_last else (incompatible, authored)
    header = config_lifecycle.CONFIG_GENERATION_HEADER
    first_save = client.put("/api/config/save", json=first, headers={header: str(before.editor_generation)})
    first_save.raise_for_status()
    second_save = client.put("/api/config/save", json=second, headers={header: first_save.headers[header]})
    second_save.raise_for_status()

    await runtime.config_reload._apply_queued_config_reload()

    assert runtime.config_reload.status.status == ("failed" if incompatible_last else "applied")
    assert _post_signed(trigger_api).status_code == 202
    assert config_lifecycle.require_api_state(app).snapshot.generation == before.generation
    loaded = client.post("/api/config/load")
    assert loaded.json().get("matrix_sync") == second.get("matrix_sync")
    assert loaded.headers[header] == second_save.headers[header]


def test_invalid_saved_config_does_not_interrupt_trigger_delivery(
    reload_owned_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The editor surfaces a failed disk load without invalidating the applied config."""
    trigger_api = reload_owned_trigger_api
    app, paths = api_main.app, trigger_api.runtime_paths
    before = config_lifecycle.require_api_state(app).snapshot
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", AsyncMock(return_value="$matrix-event"))
    monkeypatch.setitem(app.dependency_overrides, verify_user, lambda: AuthUser(_OWNER, None, AuthSource.STANDALONE))
    paths.config_path.write_text("agents: not-a-mapping\n", encoding="utf-8")

    assert not config_lifecycle.load_config_into_app(paths, app).loaded

    assert trigger_api.client.post("/api/config/load").status_code == 422
    assert _post_signed(trigger_api).status_code == 202
    after = config_lifecycle.require_api_state(app).snapshot
    assert after.generation == before.generation
    assert after.editor_generation == before.editor_generation + 1


def test_post_external_trigger_accepts_private_agent_target(
    private_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signed trigger requests deliver to private targets through normal runtime gating."""
    execute_snapshots: list[TriggerDeliverySnapshot] = []

    async def execute_external_trigger(**kwargs: object) -> str:
        snapshot = kwargs["snapshot"]
        assert isinstance(snapshot, TriggerDeliverySnapshot)
        execute_snapshots.append(snapshot)
        return "$delivered"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    response = _post_signed(private_trigger_api)

    assert response.status_code == 202
    assert response.json()["matrix_event_id"] == "$delivered"
    assert execute_snapshots[0].owner_user_id == _OWNER
    assert execute_snapshots[0].target.agent == "research"


@pytest.mark.parametrize(
    ("joined_rooms", "expected_status"),
    [
        pytest.param(list(_TRIGGER_ROOM_IDS), 202, id="joined"),
        pytest.param(["!other:example.org"], 503, id="joined-elsewhere"),
        pytest.param(None, 503, id="no-answer"),
        pytest.param(RuntimeError("sync lost"), 503, id="unreadable"),
    ],
)
def test_delivery_waits_for_the_target_to_be_joined_to_the_trigger_room(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    target_joined_rooms: AsyncMock,
    joined_rooms: list[str] | Exception | None,
    expected_status: int,
) -> None:
    """The target's own client must list the trigger's room; another room, no answer or a failed read is a 503."""

    async def execute_external_trigger(**_kwargs: object) -> str:
        return "$matrix-event"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    target_client = _bind_runtime()
    target_joined_rooms.side_effect = [joined_rooms]

    response = _post_signed(trigger_api)

    assert response.status_code == expected_status
    if expected_status == 503:
        assert response.json()["detail"] == "External trigger target runtime is not available"
    target_joined_rooms.assert_awaited_once_with(target_client)


@pytest.mark.asyncio
async def test_a_trigger_that_moved_rooms_while_it_waited_is_checked_against_the_room_it_delivers_to(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_joined_rooms: AsyncMock,
) -> None:
    """Readiness reads the snapshot taken behind the fence, the one delivery uses, not the one the request arrived with.

    The same bot stays the target and is joined only to the room the trigger named before it waited.
    """
    private_key = Ed25519PrivateKey.generate()
    config_path = tmp_path / "config.yaml"
    config = _write_runtime_config(config_path)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    api_main.initialize_api_app(api_main.app, runtime_paths)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _create_record(runtime_paths, config, _public_key_b64(private_key))
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    _bind_runtime(response_admission_gate=gate, wait_for_admission_or_shutdown=wait_for_admission)
    monkeypatch.setattr("mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room", _owner_joined)
    execute = AsyncMock(return_value="$matrix-event")
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute)
    target_joined_rooms.return_value = [resolve_room_id("campground", runtime_paths)]
    body = _body()
    request_task = None

    try:
        async with AsyncClient(transport=ASGITransport(app=api_main.app), base_url="http://testserver") as client:
            request_task = asyncio.create_task(
                client.post("/api/triggers/campground", content=body, headers=_sign(private_key, body=body)),
            )
            await asyncio.wait_for(wait_started.wait(), timeout=1)
            state = MatrixState.load(runtime_paths=runtime_paths)
            state.add_room("campground", "!moved:example.org", "#campground:example.org", "Campground")
            save_matrix_state(state, runtime_paths)
            gate.reopen()
            response = await request_task

        assert response.status_code == 503
        assert response.json()["detail"] == "External trigger target runtime is not available"
        target_joined_rooms.assert_awaited_once()
        execute.assert_not_awaited()
    finally:
        gate.reopen()
        if request_task is not None:
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_delivery_snapshot_read_runs_off_event_loop(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking trigger-store snapshot reads should not run on the event loop."""
    to_thread_calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def record_to_thread(call: _NamedThreadCall, *args: object, **kwargs: object) -> object:
        to_thread_calls.append(call.__name__)
        return await real_to_thread(call, *args, **kwargs)

    async def execute_external_trigger(**_kwargs: object) -> str:
        return "$matrix-event"

    monkeypatch.setattr(asyncio, "to_thread", record_to_thread)
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    response = _post_signed(trigger_api)

    assert response.status_code == 202
    assert "delivery_snapshot" in to_thread_calls


def test_replay_store_calls_stay_off_the_default_executor(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay work queues on its own threads, never on the default executor that chat turns share."""
    call_threads: dict[str, set[str]] = {}
    replay_calls = (
        "claim_nonce",
        "claim_event_id",
        "claim_thread_key",
        "bind_thread_root",
        "mark_event_delivered",
        "release_event_id",
        "release_thread_key",
    )

    def recording(name: str) -> Callable[..., object]:
        original = getattr(DeliveryReplayStore, name)

        def record_thread(store: DeliveryReplayStore, *args: object, **kwargs: object) -> object:
            call_threads.setdefault(name, set()).add(threading.current_thread().name)
            return original(store, *args, **kwargs)

        return record_thread

    for name in replay_calls:
        monkeypatch.setattr(DeliveryReplayStore, name, recording(name))
    outcomes = iter([None, "$root-a"])

    async def execute_external_trigger(**_kwargs: object) -> str | None:
        return next(outcomes)

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)

    failed = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")
    delivered = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-2")

    assert (failed.status_code, delivered.status_code) == (502, 202)
    assert sorted(call_threads) == sorted(replay_calls)
    thread_names = set().union(*call_threads.values())
    assert all(thread_name.startswith("mindroom-external-trigger-replay") for thread_name in thread_names)


def test_policy_caps_apply_at_request_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lowering policy caps after creation limits later trigger requests."""
    private_key = Ed25519PrivateKey.generate()
    config_path = tmp_path / "config.yaml"
    initial_config = _write_runtime_config(config_path, max_body_bytes=262144)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    api_main.initialize_api_app(api_main.app, runtime_paths)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _create_record(runtime_paths, initial_config, _public_key_b64(private_key))

    _write_runtime_config(config_path, max_body_bytes=1024)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _bind_runtime()
    monkeypatch.setattr("mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room", _owner_joined)

    try:
        with TestClient(api_main.app) as client:
            body = _body(message="x" * 2000)
            response = client.post(
                "/api/triggers/campground",
                content=body,
                headers=_sign(private_key, body=body),
            )

        assert response.status_code == 413
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_owner_permission_removed_blocks_delivery_before_replay_claim(
    trigger_api: TriggerApiContext,
) -> None:
    """Current authorization is checked before replay state is touched."""
    runtime_paths = trigger_api.runtime_paths
    _write_runtime_config(runtime_paths.config_path, owner_authorized=False)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _bind_runtime()

    response = _post_signed(trigger_api)

    assert response.status_code == 403
    assert not (runtime_paths.control_state_root / "external_triggers" / "replay").exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(("owner_authorized", "same_target_bot", "status"), [(False, True, 403), (True, False, 503)])
async def test_trigger_waiting_for_reload_rebinds_and_rechecks_current_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner_authorized: bool,
    same_target_bot: bool,
    status: int,
) -> None:
    """A request queued behind reload delivers neither from its stale snapshot nor through a bot it holds no fence of."""
    private_key = Ed25519PrivateKey.generate()
    config_path = tmp_path / "config.yaml"
    initial_config = _write_runtime_config(config_path)
    runtime_paths = constants.resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )
    api_main.initialize_api_app(api_main.app, runtime_paths)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _create_record(runtime_paths, initial_config, _public_key_b64(private_key))
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    _bind_runtime(
        response_admission_gate=gate,
        wait_for_admission_or_shutdown=wait_for_admission,
    )
    monkeypatch.setattr("mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room", _owner_joined)
    execute = AsyncMock(return_value="$matrix-event")
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute)
    body = _body()
    request_task = None

    try:
        async with AsyncClient(
            transport=ASGITransport(app=api_main.app),
            base_url="http://testserver",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/api/triggers/campground",
                    content=body,
                    headers=_sign(private_key, body=body),
                ),
            )
            await asyncio.wait_for(wait_started.wait(), timeout=1)

            _write_runtime_config(config_path, owner_authorized=owner_authorized)
            assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
            _bind_runtime(
                response_admission_gate=gate,
                wait_for_admission_or_shutdown=wait_for_admission,
                keep_target_bot=same_target_bot,
            )
            gate.reopen()
            response = await request_task

        assert response.status_code == status
        execute.assert_not_awaited()
        assert not (runtime_paths.control_state_root / "external_triggers" / "replay").exists()
    finally:
        gate.reopen()
        if request_task is not None:
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
        api_main.unbind_external_trigger_runtime(api_main.app)


@pytest.mark.asyncio
async def test_membership_authorized_trigger_waits_for_reload_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalidated grant snapshot must be rechecked after admission reopens."""
    private_key = Ed25519PrivateKey.generate()
    config, runtime_paths, memberships, membership_client = await _membership_authorized_runtime(tmp_path)

    api_main.initialize_api_app(api_main.app, runtime_paths)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    _create_record(runtime_paths, config, _public_key_b64(private_key))
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    memberships.invalidate(config, reason="config_reload")
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    _bind_runtime(
        agent_reply_memberships=memberships,
        response_admission_gate=gate,
        wait_for_admission_or_shutdown=wait_for_admission,
    )
    monkeypatch.setattr("mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room", _owner_joined)
    execute = AsyncMock(return_value="$matrix-event")
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute)
    body = _body()
    request_task = None

    try:
        async with AsyncClient(
            transport=ASGITransport(app=api_main.app),
            base_url="http://testserver",
        ) as client:
            request_task = asyncio.create_task(
                client.post(
                    "/api/triggers/campground",
                    content=body,
                    headers=_sign(private_key, body=body),
                ),
            )
            await asyncio.wait_for(wait_started.wait(), timeout=1)
            await refresh_memberships(memberships, config, runtime_paths, membership_client)
            gate.reopen()
            response = await request_task

        assert response.status_code == 202
        execute.assert_awaited_once()
    finally:
        gate.reopen()
        if request_task is not None:
            if not request_task.done():
                request_task.cancel()
            await asyncio.gather(request_task, return_exceptions=True)
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_owner_not_joined_blocks_delivery_before_replay_claim(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live owner room membership is checked before replay state is touched."""
    monkeypatch.setattr(
        "mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room",
        _owner_not_joined,
    )

    response = _post_signed(trigger_api)

    assert response.status_code == 403
    assert not (trigger_api.runtime_paths.control_state_root / "external_triggers" / "replay").exists()


def test_private_owner_not_joined_blocks_delivery_before_replay_claim(
    private_trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Private targets still require live owner membership before replay state is touched."""
    monkeypatch.setattr(
        "mindroom.api.external_triggers.is_external_trigger_owner_joined_target_room",
        _owner_not_joined,
    )

    response = _post_signed(private_trigger_api)

    assert response.status_code == 403
    assert not (private_trigger_api.runtime_paths.control_state_root / "external_triggers" / "replay").exists()


@pytest.mark.parametrize(
    ("reopen_error", "status_code", "detail"),
    [
        (ThreadTagsError("still resolved"), 502, "External trigger delivery failed"),
        (
            ThreadTagsPermissionError("insufficient power level"),
            403,
            "External trigger cannot reopen resolved thread due to insufficient permissions",
        ),
    ],
    ids=["concurrent-tag-change", "permission-denied"],
)
def test_draft_delivery_reopen_failure_releases_replay_claim(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    reopen_error: ThreadTagsError,
    status_code: int,
    detail: str,
) -> None:
    """A failed reopen posts nothing and the same event can be retried with a fresh nonce."""
    ExternalTriggerStore(trigger_api.runtime_paths).update_settings(
        "campground",
        draft_only=True,
        actor_user_id=_OWNER,
        config=Config.model_validate(_config_payload()),
    )
    state = MatrixState.load(runtime_paths=trigger_api.runtime_paths)
    state.add_account("agent_research", "mindroom_research", "fixture", domain="example.org")
    save_matrix_state(state, trigger_api.runtime_paths)
    _bind_runtime(conversation_reader=SimpleNamespace(latest_thread_event_id=AsyncMock(return_value="$thread-root")))
    reopen = AsyncMock(side_effect=[reopen_error, True])
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$draft", content_sent={}))
    monkeypatch.setattr(trigger_executor, "reopen_thread_if_resolved", reopen)
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)
    body = _body()
    headers = _sign(trigger_api.private_key, body=body, nonce="draft-retry")
    url = "/api/triggers/campground"

    failed = trigger_api.client.post(url, content=body, headers=headers)
    assert (failed.status_code, failed.json()["detail"]) == (status_code, detail)
    send.assert_not_awaited()
    assert trigger_api.client.post(url, content=body, headers=headers).status_code == 409
    retry = _post_signed(trigger_api, body=body, nonce="draft-fresh")
    assert retry.status_code == 202
    assert retry.json()["duplicate"] is False
    assert retry.json()["matrix_event_id"] == "$draft"
    send.assert_awaited_once()


def test_webhook_delivery_records_last_fired_at_only_on_non_duplicate_success(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """last_fired_at is set on successful non-duplicate delivery and untouched on failure or duplicates."""
    outcomes = iter([None, "$matrix-event"])

    async def execute_external_trigger(**_kwargs: object) -> str | None:
        return next(outcomes)

    monkeypatch.setattr(
        "mindroom.api.external_triggers.execute_external_trigger",
        execute_external_trigger,
    )
    store = ExternalTriggerStore(trigger_api.runtime_paths)
    body = _body()

    failed = _post_signed(trigger_api, nonce="nonce-fail", body=body)
    assert failed.status_code == 502
    failed_record = store.get_record("campground")
    assert failed_record is not None
    assert failed_record.last_fired_at is None

    delivered = _post_signed(trigger_api, nonce="nonce-ok", body=body)
    assert delivered.status_code == 202
    assert delivered.json()["duplicate"] is False
    delivered_record = store.get_record("campground")
    assert delivered_record is not None
    first_fired_at = delivered_record.last_fired_at
    assert first_fired_at is not None

    later = first_fired_at + 10
    monkeypatch.setattr(time, "time", lambda: float(later))
    duplicate = trigger_api.client.post(
        "/api/triggers/campground",
        content=body,
        headers=_sign(trigger_api.private_key, body=body, nonce="nonce-dup", timestamp=str(later)),
    )
    assert duplicate.status_code == 202
    assert duplicate.json()["duplicate"] is True
    after_dup = store.get_record("campground")
    assert after_dup is not None
    assert after_dup.last_fired_at == first_fired_at


def test_heartbeat_authentication_and_replay_without_dispatch(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heartbeats need authentication and a fresh nonce, but no message or allowed-kind entry."""
    execute, send = AsyncMock(), AsyncMock()
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", execute)
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)
    now = 1_800_000_000
    monkeypatch.setattr(external_triggers_api, "time", SimpleNamespace(time=lambda: now))
    body = json.dumps({"kind": HEARTBEAT_TRIGGER_KIND, "event_id": "ping"}).encode()
    forged = trigger_api.client.post(
        "/api/triggers/campground",
        content=body,
        headers=_sign(Ed25519PrivateKey.generate(), body=body, timestamp=str(now)),
    )
    assert forged.status_code == 401
    first = _post_signed(trigger_api, body=body, timestamp=str(now))
    assert first.status_code == 202
    assert first.json() == {
        "accepted": True,
        "duplicate": False,
        "trigger_id": "campground",
        "event_id": "ping",
        "matrix_event_id": None,
    }
    store = ExternalTriggerStore(trigger_api.runtime_paths)
    record = store.get_record("campground")
    assert record is not None
    assert record.last_heartbeat_at == now
    assert _post_signed(trigger_api, body=body, timestamp=str(now)).status_code == 409

    now += 1
    second = _post_signed(trigger_api, body=body, nonce="fresh-nonce", timestamp=str(now))
    assert second.status_code == 202
    assert second.json() == first.json()
    assert _post_signed(trigger_api, body=body, nonce="fresh-nonce", timestamp=str(now)).status_code == 409

    token, single_use = _create_capability_record(trigger_api)
    refused = trigger_api.client.post(
        f"/api/triggers/{single_use.trigger_id}",
        content=body,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert refused.status_code == 422
    assert refused.json()["detail"] == "External trigger heartbeat is only supported for reusable triggers"
    record = store.get_record("campground")
    assert record is not None
    assert record.last_heartbeat_at == now
    assert record.last_fired_at is None
    assert store.get_record(single_use.trigger_id) is not None
    execute.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_heartbeat_monitor_and_signed_deliveries_share_activity(
    trigger_api: TriggerApiContext,
    heartbeat_target: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Key rotation preserves a quiet period, and both kinds of delivery recover it."""
    config, runtime_paths = config_lifecycle.read_app_committed_runtime_config(api_main.app)
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$notice", content_sent={}))
    execute = AsyncMock(return_value="$delivery")
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)
    monkeypatch.setattr(external_triggers_api, "execute_external_trigger", execute)

    store = ExternalTriggerStore(runtime_paths)
    armed = store.update_settings("campground", heartbeat_interval_seconds=60, actor_user_id=_OWNER, config=config)
    now = armed.updated_at
    clock = SimpleNamespace(time=lambda: now)
    monkeypatch.setattr(external_triggers_api, "time", clock)
    monkeypatch.setattr(trigger_store, "time", clock)
    monitor = ExternalTriggerHeartbeatMonitor(
        runtime_paths=runtime_paths,
        api_enabled=True,
        config_provider=lambda: config,
        bots=lambda: {"research": heartbeat_target},
        memberships=get_app_state(api_main.app).runtime.agent_reply_memberships,
    )

    def check(timestamp: int) -> int:
        return asyncio.run(monitor._check_once(now=timestamp))

    first_deadline = armed.updated_at + 90  # 60s interval and the minimum 30s grace.
    assert check(first_deadline - 1) == 0
    assert check(first_deadline) == 1
    now = first_deadline + 1
    private_key = Ed25519PrivateKey.generate()
    rotated = store.rotate_key(
        "campground",
        public_key=_public_key_b64(private_key),
        key_id="campground-main",
        actor_user_id=_OWNER,
        config=config,
    )
    assert check(rotated.updated_at + 90) == 0
    rotated_api = replace(trigger_api, private_key=private_key)

    def post_at(timestamp: int, nonce: str, *, heartbeat: bool = True) -> Response:
        nonlocal now
        now = timestamp
        body = (
            json.dumps({"kind": HEARTBEAT_TRIGGER_KIND, "event_id": "availability"}).encode()
            if heartbeat
            else _body(event_id="availability")
        )
        return _post_signed(rotated_api, body=body, nonce=nonce, timestamp=str(now))

    first_recovery = rotated.updated_at + 91
    assert post_at(first_recovery, "recover-1").status_code == 202
    assert store.get_record("campground") == rotated.model_copy(
        update={"last_heartbeat_at": first_recovery, "heartbeat_alerted_at": None},
    )

    last_ping = first_recovery + 89
    assert post_at(last_ping, "healthy").status_code == 202
    assert send.await_count == 2  # Only the quiet and recovery notices so far.
    assert check(last_ping + 1) == 0  # The recovery's prior deadline has now passed.
    assert check(last_ping + 90) == 1
    second_recovery = last_ping + 91
    assert post_at(second_recovery, "recover-2").status_code == 202
    execute.assert_not_awaited()

    assert check(second_recovery + 90) == 1
    delivery = post_at(second_recovery + 91, "delivery", heartbeat=False)
    assert delivery.status_code == 202
    assert delivery.json()["duplicate"] is False
    assert delivery.json()["matrix_event_id"] == "$delivery"
    execute.assert_awaited_once()
    assert store.get_record("campground") == rotated.model_copy(
        update={"last_heartbeat_at": second_recovery, "last_fired_at": now, "heartbeat_alerted_at": None},
    )
    assert check(now + 89) == 0

    assert [call.kwargs["transaction_id"] for call in send.await_args_list] == [
        f"mindroom-heartbeat-quiet:{armed.uid}:{armed.updated_at}",
        f"mindroom-heartbeat-ping-recovered:{armed.uid}:{rotated.auth_epoch}:{first_recovery}:recover-1",
        f"mindroom-heartbeat-quiet:{armed.uid}:{last_ping}",
        f"mindroom-heartbeat-ping-recovered:{armed.uid}:{rotated.auth_epoch}:{second_recovery}:recover-2",
        f"mindroom-heartbeat-quiet:{armed.uid}:{second_recovery}",
        f"mindroom-heartbeat-recovered:{armed.uid}:availability",
    ]
    _assert_heartbeat_notices(send, armed_at=armed.updated_at, last_ping=last_ping, second_recovery=second_recovery)


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("api_enabled", [False, True])
@pytest.mark.asyncio
async def test_heartbeat_monitor_preserves_deadline_and_alert_across_restarts(
    heartbeat_target: AgentBot,
    monkeypatch: pytest.MonkeyPatch,
    *,
    api_enabled: bool,
) -> None:
    """With the API enabled, a reboot neither delays nor repeats an overdue alert."""
    config, runtime_paths = config_lifecycle.read_app_committed_runtime_config(api_main.app)
    store = ExternalTriggerStore(runtime_paths)
    interval = 7 * 86400
    armed = store.update_settings(
        "campground",
        heartbeat_interval_seconds=interval,
        actor_user_id=_OWNER,
        config=config,
    )
    now = armed.updated_at + interval + 301  # One second past the deadline, including 300s grace.
    monkeypatch.setattr(trigger_heartbeat, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(ExternalTriggerHeartbeatMonitor, "_run", lambda _: asyncio.Event().wait())
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$notice", content_sent={}))
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)

    expected_record = armed.model_copy(update={"heartbeat_alerted_at": now if api_enabled else None})
    expected_transaction_ids = [f"mindroom-heartbeat-quiet:{armed.uid}:{armed.updated_at}"] if api_enabled else []
    for expected_posts in (int(api_enabled), 0):
        monitor = ExternalTriggerHeartbeatMonitor(
            runtime_paths=runtime_paths,
            api_enabled=api_enabled,
            config_provider=lambda: config,
            bots=lambda: {"research": heartbeat_target},
            memberships=get_app_state(api_main.app).runtime.agent_reply_memberships,
        )
        await monitor.sync(config)
        try:
            assert monitor._loop.running is api_enabled
            assert await monitor._check_once() == expected_posts
        finally:
            await monitor.stop()
        assert not monitor._loop.running
        assert store.get_record("campground") == expected_record
        assert [call.kwargs["transaction_id"] for call in send.await_args_list] == expected_transaction_ids
        now += 1


@pytest.mark.asyncio
async def test_heartbeat_monitor_prunes_callbacks_only_after_expiry(trigger_api: TriggerApiContext) -> None:
    """A quiet tick never rewrites the store, but expiry causes durable removal."""
    config, paths = config_lifecycle.read_app_committed_runtime_config(api_main.app)
    store = ExternalTriggerStore(paths)
    existing_records = store.list_records()
    _, snapshot = _create_capability_record(trigger_api, trigger_id="deploy")
    record = store.get_record(snapshot.trigger_id)
    assert record is not None
    assert record.expires_at is not None
    monitor = ExternalTriggerHeartbeatMonitor(
        runtime_paths=paths,
        api_enabled=True,
        config_provider=lambda: config,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
    )

    inode = store.store_path.stat().st_ino
    assert await monitor._check_once(now=record.expires_at - 1) == 0
    assert store.store_path.stat().st_ino == inode
    assert await monitor._check_once(now=record.expires_at) == 0
    assert store.get_record(record.trigger_id, now=record.created_at) is None
    assert store.list_records() == existing_records


@pytest.fixture
def heartbeat_target(trigger_api: TriggerApiContext, monkeypatch: pytest.MonkeyPatch) -> AgentBot:
    """Give the bound fake bot a thread and live Matrix membership for the trigger owner."""
    runtime = get_app_state(api_main.app).external_trigger_runtime
    assert runtime is not None
    bot = runtime.target_bot("research")
    assert bot is not None
    matrix_client = AsyncMock(spec=nio.AsyncClient)
    matrix_client.room_get_state.return_value = nio.RoomGetStateResponse(
        events=[{"type": "m.room.member", "state_key": _OWNER, "content": {"membership": "join"}}],
        room_id=resolve_room_id("campground", trigger_api.runtime_paths),
    )
    monkeypatch.setattr(bot, "client", matrix_client)
    reader = AsyncMock()
    reader.latest_thread_event_id.return_value = "$latest"
    monkeypatch.setattr(bot, "conversation_reader", reader)
    return bot


def _assert_heartbeat_notices(send: AsyncMock, *, armed_at: int, last_ping: int, second_recovery: int) -> None:
    notices = [call.args[2] for call in send.await_args_list]
    for notice in notices:
        assert notice["msgtype"] == "m.notice"
        assert notice[constants.SKIP_MENTIONS_KEY] is True
        assert notice["m.mentions"] == {}
        assert notice["io.mindroom.external_trigger.id"] == "campground"
        assert notice["io.mindroom.external_trigger.kind"] == HEARTBEAT_TRIGGER_KIND
        assert notice["m.relates_to"]["event_id"] == "$thread-root"
        assert notice["m.relates_to"]["m.in_reply_to"]["event_id"] == "$latest"
        assert notice[constants.SOURCE_KIND_KEY] == "trigger_health"

    first_armed = datetime.fromtimestamp(armed_at, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    last_seen = datetime.fromtimestamp(last_ping, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    second_seen = datetime.fromtimestamp(second_recovery, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    assert [notice["body"] for notice in notices] == [
        f"⚠️ Trigger `campground` has gone quiet: no heartbeat received since armed at {first_armed}.",
        "✅ Trigger `campground` recovered: heartbeat received.",
        f"⚠️ Trigger `campground` has gone quiet: no heartbeat since {last_seen}.",
        "✅ Trigger `campground` recovered: heartbeat received.",
        f"⚠️ Trigger `campground` has gone quiet: no heartbeat since {second_seen}.",
        "✅ Trigger `campground` recovered: delivery received.",
    ]
    quiet = {"status": "failed", "trigger_id": "campground", "error_code": "heartbeat_missed"}
    recovered = {"status": "recovered", "trigger_id": "campground"}
    assert [notice["io.mindroom.trigger_health"] for notice in notices] == [
        {**quiet, "detail": f"No heartbeat received since armed at {first_armed}."},
        {**recovered, "detail": "Heartbeat received."},
        {**quiet, "detail": f"No heartbeat since {last_seen}."},
        {**recovered, "detail": "Heartbeat received."},
        {**quiet, "detail": f"No heartbeat since {second_seen}."},
        {**recovered, "detail": "Delivery received."},
    ]


def test_thread_key_groups_new_thread_deliveries_into_one_matrix_thread(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deliveries sharing a thread key continue the first delivery's Matrix thread."""
    continued: list[str | None] = []
    delivered_event_ids = iter(["$root-a", "$reply-a", "$root-b"])

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str:
        continued.append(continue_thread_event_id)
        return next(delivered_event_ids)

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)

    def post(event_id: str, thread_key: str, nonce: str) -> Response:
        return _post_signed(
            trigger_api,
            body=_body(event_id=event_id, thread_key=thread_key),
            nonce=nonce,
            trigger_id=trigger_id,
        )

    first = post("msg-1", "chat:C1:100", "nonce-1")
    second = post("msg-2", "chat:C1:100", "nonce-2")
    other = post("msg-3", "chat:C1:200", "nonce-3")

    assert [response.status_code for response in (first, second, other)] == [202, 202, 202]
    assert continued == [None, "$root-a", None]
    assert [response.json()["matrix_event_id"] for response in (first, second, other)] == [
        "$root-a",
        "$reply-a",
        "$root-b",
    ]


def test_thread_key_is_ignored_for_fixed_thread_targets(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fixed target thread already collects every delivery, so no key lookup happens."""
    continued: list[str | None] = []

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str:
        continued.append(continue_thread_event_id)
        return "$matrix-event"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    first = _post_signed(trigger_api, body=_body(event_id="msg-1", thread_key="slack:C1:100"), nonce="nonce-1")
    second = _post_signed(trigger_api, body=_body(event_id="msg-2", thread_key="slack:C1:100"), nonce="nonce-2")

    assert (first.status_code, second.status_code) == (202, 202)
    assert continued == [None, None]


def _new_thread_replay_store(trigger_api: TriggerApiContext) -> DeliveryReplayStore:
    control_state_root = trigger_api.runtime_paths.control_state_root
    assert control_state_root is not None
    return external_trigger_replay_store(control_state_root)


def _post_keyed(trigger_api: TriggerApiContext, trigger_id: str, event_id: str, nonce: str) -> Response:
    return _post_signed(
        trigger_api,
        body=_body(event_id=event_id, thread_key="chat:C1:100"),
        nonce=nonce,
        trigger_id=trigger_id,
    )


def test_failed_continuation_keeps_thread_key_bound(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient send failure on a follow-up must not split the conversation into a new root."""
    continued: list[str | None] = []
    outcomes = iter(["$root-a", None, "$reply-a"])

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str | None:
        continued.append(continue_thread_event_id)
        return next(outcomes)

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)

    first = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")
    failed = _post_keyed(trigger_api, trigger_id, "msg-2", "nonce-2")
    retried = _post_keyed(trigger_api, trigger_id, "msg-2", "nonce-3")

    assert (first.status_code, failed.status_code, retried.status_code) == (202, 502, 202)
    assert continued == [None, "$root-a", "$root-a"]
    assert retried.json()["matrix_event_id"] == "$reply-a"


def test_failed_first_delivery_releases_thread_key_reservation(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When opening the root fails, the next delivery with the key may open it instead of waiting."""
    continued: list[str | None] = []
    outcomes = iter([None, "$root-a", "$reply-a"])

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str | None:
        continued.append(continue_thread_event_id)
        return next(outcomes)

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)

    failed = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")
    opened = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-2")
    followed = _post_keyed(trigger_api, trigger_id, "msg-2", "nonce-3")

    assert (failed.status_code, opened.status_code, followed.status_code) == (502, 202, 202)
    assert continued == [None, None, "$root-a"]


def test_thread_key_being_opened_elsewhere_returns_409_for_retry(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent first delivery holds the key; the loser is told to retry, not given a second root."""
    executed: list[str | None] = []

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str:
        executed.append(continue_thread_event_id)
        return "$never"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)
    snapshot = ExternalTriggerStore(trigger_api.runtime_paths).delivery_snapshot(
        trigger_id,
        config=Config.model_validate(_config_payload()),
        config_generation=1,
    )
    assert snapshot is not None
    replay_store = _new_thread_replay_store(trigger_api)
    replay_store.claim_thread_key(
        snapshot.replay_scope,
        "chat:C1:100",
        room_id=snapshot.resolved_room_id,
        now=int(time.time()),
        pending_ttl_seconds=60,
    )

    response = _post_keyed(trigger_api, trigger_id, "msg-2", "nonce-1")

    assert response.status_code == 409
    assert response.json()["detail"] == "External trigger thread is being opened by another delivery"
    assert executed == []
    # The event id claim was rolled back, so the same event can be retried once the thread exists.
    assert (
        replay_store.claim_event_id(snapshot.replay_scope, "msg-2", now=int(time.time()), ttl_seconds=60)
        is DeliveryEventClaim.FRESH
    )


def test_full_thread_key_scope_returns_429_and_releases_the_event_claim(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinct thread keys past the live-claim limit are refused, and the refused event id stays retryable."""
    execute = AsyncMock(return_value="$root")
    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute)
    monkeypatch.setattr("mindroom.delivery_replay._MAX_LIVE_CLAIMS_PER_SCOPE", 2)
    trigger_id = _create_new_thread_record(trigger_api)
    snapshot = ExternalTriggerStore(trigger_api.runtime_paths).delivery_snapshot(
        trigger_id,
        config=Config.model_validate(_config_payload()),
        config_generation=1,
    )
    assert snapshot is not None
    replay_store = _new_thread_replay_store(trigger_api)
    for index in range(2):
        replay_store.claim_thread_key(
            snapshot.replay_scope,
            f"chat:C1:{index}",
            room_id=snapshot.resolved_room_id,
            now=int(time.time()),
            pending_ttl_seconds=60,
        )

    response = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")

    assert response.status_code == 429
    assert response.json()["detail"] == "External trigger replay limit reached"
    execute.assert_not_awaited()
    assert (
        replay_store.claim_event_id(snapshot.replay_scope, "msg-1", now=int(time.time()), ttl_seconds=60)
        is DeliveryEventClaim.FRESH
    )


def test_delivery_whose_expired_thread_key_no_longer_fits_is_still_marked_delivered(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A posted message keeps its event deduplicated even when its key cannot be bound in a full scope."""
    monkeypatch.setattr("mindroom.delivery_replay._MAX_LIVE_CLAIMS_PER_SCOPE", 2)
    trigger_id = _create_new_thread_record(trigger_api)
    snapshot = ExternalTriggerStore(trigger_api.runtime_paths).delivery_snapshot(
        trigger_id,
        config=Config.model_validate(_config_payload()),
        config_generation=1,
    )
    assert snapshot is not None
    replay_store = _new_thread_replay_store(trigger_api)

    async def execute_external_trigger(**_kwargs: object) -> str:
        # While this delivery posts, its reservation expires and other keys fill the scope.
        later = int(time.time()) + external_triggers_api._PENDING_THREAD_KEY_TTL_SECONDS + 1
        for index in range(2):
            replay_store.claim_thread_key(
                snapshot.replay_scope,
                f"chat:C1:{index}",
                room_id=snapshot.resolved_room_id,
                now=later,
                pending_ttl_seconds=60,
            )
        return "$root"

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)

    delivered = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")
    retried = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-2")

    assert (delivered.status_code, retried.status_code) == (202, 202)
    assert retried.json()["duplicate"] is True
    control_state_root = trigger_api.runtime_paths.control_state_root
    assert control_state_root is not None
    scope_file = f"{hashlib.sha256(snapshot.replay_scope.encode()).hexdigest()}.json"
    stored = json.loads((control_state_root / "external_triggers" / "replay" / scope_file).read_text(encoding="utf-8"))
    assert sorted(stored["threads"]) == ["chat:C1:0", "chat:C1:1"]


def test_exception_during_first_delivery_releases_thread_key_reservation(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception while opening the root releases the key just like a None result does."""
    continued: list[str | None] = []
    attempts = iter([RuntimeError("matrix unavailable"), "$root-a"])

    async def execute_external_trigger(*, continue_thread_event_id: str | None = None, **_kwargs: object) -> str:
        continued.append(continue_thread_event_id)
        outcome = next(attempts)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("mindroom.api.external_triggers.execute_external_trigger", execute_external_trigger)
    trigger_id = _create_new_thread_record(trigger_api)

    with pytest.raises(RuntimeError, match="matrix unavailable"):
        _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-1")
    opened = _post_keyed(trigger_api, trigger_id, "msg-1", "nonce-2")

    assert opened.status_code == 202
    assert continued == [None, None]


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("capability", [False, True], ids=["signed-reusable", "single-use-capability"])
@pytest.mark.parametrize(
    ("joined_id", "membership", "state_failure", "expected_status"),
    [
        pytest.param(_OWNER, "join", None, 202, id="canonical-raced-lookup"),
        pytest.param("@bridge_owner:example.org", "join", None, 202, id="alias-raced-lookup"),
        pytest.param(None, "join", None, 403, id="neither-joined"),
        pytest.param(_OWNER, "invite", None, 403, id="owner-invited"),
        pytest.param(_OWNER, "leave", None, 403, id="owner-left"),
        pytest.param(_OWNER, "ban", None, 403, id="owner-banned"),
        pytest.param(None, "join", "response", 503, id="membership-unavailable"),
        pytest.param(None, "join", "timeout", 503, id="membership-timeout"),
        pytest.param(None, "join", "invalid", 503, id="membership-invalid"),
        pytest.param("@bridgebot:example.org", "join", None, 403, id="excluded-bot"),
        pytest.param("@persisted_research:localhost", "join", None, 403, id="excluded-persisted-agent"),
        pytest.param("@mindroom_research:localhost", "join", None, 403, id="excluded-generated-agent"),
        pytest.param("@persisted_router:localhost", "join", None, 403, id="excluded-router"),
        pytest.param("@internal:localhost", "join", None, 403, id="excluded-internal-user"),
    ],
)
def test_trigger_endpoint_requires_live_human_equivalent_membership(
    trigger_api: TriggerApiContext,
    monkeypatch: pytest.MonkeyPatch,
    joined_id: str | None,
    membership: str,
    state_failure: str | None,
    expected_status: int,
    *,
    capability: bool,
) -> None:
    """Both endpoints bypass a raced member cache and distinguish denial from unreadable state."""
    payload = _config_payload()
    payload["bot_accounts"] = ["@bridgebot:example.org"]
    payload["mindroom_user"] = {"username": "internal"}
    payload["authorization"] = {
        "aliases": {
            _OWNER: [
                "@bridge_owner:example.org",
                "@bridgebot:example.org",
                "@persisted_research:localhost",
                "@mindroom_research:localhost",
                "@persisted_router:localhost",
                "@internal:localhost",
            ],
        },
    }
    runtime_paths = trigger_api.runtime_paths
    runtime_paths.config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    config, _ = config_lifecycle.read_app_committed_runtime_config(api_main.app)
    persist_entity_accounts(
        config,
        runtime_paths,
        usernames={"router": "persisted_router", "research": "persisted_research"},
    )
    _bind_runtime()
    app_state = get_app_state(api_main.app)
    runtime = app_state.external_trigger_runtime
    assert runtime is not None
    matrix_client = AsyncMock(spec=nio.AsyncClient)

    matrix_client.joined_members.side_effect = nio.LocalProtocolError("room membership changed during lookup")

    async def room_get_state(room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        if state_failure == "response":
            return nio.RoomGetStateError("forbidden", "M_FORBIDDEN", room_id=room_id)
        if state_failure == "timeout":
            raise TimeoutError
        if state_failure == "invalid":
            return nio.RoomGetStateResponse(
                events=[{"type": "m.room.member", "state_key": _OWNER, "content": None}],
                room_id=room_id,
            )
        events = (
            [{"type": "m.room.member", "state_key": joined_id, "content": {"membership": membership}}]
            if joined_id is not None
            else []
        )
        return nio.RoomGetStateResponse(events=events, room_id=room_id)

    matrix_client.room_get_state.side_effect = room_get_state
    conversation_reader = AsyncMock()
    conversation_reader.latest_thread_event_id.return_value = "$latest"
    target_bot = runtime.target_bot("research")
    assert target_bot is not None
    target_bot.client = matrix_client
    target_bot.conversation_reader = conversation_reader
    delivered_owners: list[str] = []

    async def send(
        client: object,
        _room_id: str,
        content: dict[str, object],
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        assert client is matrix_client
        delivered_owners.append(cast("str", content[constants.ORIGINAL_SENDER_KEY]))
        return DeliveredMatrixEvent(event_id="$delivered", content_sent=content)

    monkeypatch.setattr(
        external_triggers_api,
        "is_external_trigger_owner_joined_target_room",
        trigger_executor.is_external_trigger_owner_joined_target_room,
    )
    monkeypatch.setattr(trigger_executor, "send_matrix_message", send)
    if capability:
        token, snapshot = _create_capability_record(trigger_api)
        response = trigger_api.client.post(
            f"/api/triggers/{snapshot.trigger_id}",
            content=_body(),
            headers={"Authorization": f"Bearer {token}"},
        )
    else:
        response = _post_signed(trigger_api)

    assert response.status_code == expected_status
    assert delivered_owners == ([_OWNER] if expected_status == 202 else [])
    matrix_client.joined_members.assert_not_awaited()
    matrix_client.room_get_state.assert_awaited_once_with(resolve_room_id("campground", runtime_paths))
    if expected_status in {403, 503}:
        assert runtime_paths.control_state_root is not None
        assert not (runtime_paths.control_state_root / "external_triggers" / "replay").exists()
        if capability:
            assert (
                ExternalTriggerStore(runtime_paths).delivery_snapshot(
                    snapshot.trigger_id,
                    config=config,
                    config_generation=runtime.config_generation,
                )
                is not None
            )
