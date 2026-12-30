"""Call lifecycle tests for CallManager and CallSession with a fake media plane."""

from __future__ import annotations

import asyncio
import base64
import gc
import importlib.metadata
import importlib.util
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, call, patch
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import aiohttp
import httpx
import nio
import pytest
from fastapi import FastAPI
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent
from nio.crypto import DeviceStore, OlmDevice
from nio.durable import DurableSyncConfig, SlidingSyncConfig
from pydantic import ValidationError
from starlette.websockets import WebSocket
from structlog.testing import capture_logs

from mindroom import voice_calls
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.agent_reply_membership_sync import AgentReplyMembershipSync
from mindroom.ai_policy import AIPolicyError
from mindroom.api import client_sessions, config_lifecycle
from mindroom.api.app_state import ensure_app_state
from mindroom.authorization import is_sender_allowed_for_agent_reply_in_room
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.calls import (
    CallsConfig,
    CascadedCallProfile,
    LiveCallProfile,
    LiveCustomVoice,
    RealtimeCallProfile,
)
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig, MemorySearchConfig
from mindroom.config.models import ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.config.voice import SpeechServiceConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.desktop.client import screen_call
from mindroom.event_journal.models import ConversationPage, IngestionRecordAdmission, IngestionRecordDisposition
from mindroom.helper_usage import HelperUsageOwner, get_helper_usage_owner
from mindroom.llm.usage import TokenCounts
from mindroom.matrix._owned_session import MatrixCredentials, open_owned_matrix_session
from mindroom.matrix.event_types import (
    AGENT_CALL_STATE_EVENT_TYPE,
    CALL_ENCRYPTION_KEYS_EVENT_TYPE,
    CALL_MEMBER_EVENT_TYPE,
    RTC_NOTIFICATION_EVENT_TYPE,
)
from mindroom.matrix.personal_room_store import PersonalRoomRecord, personal_room_record_path, write_personal_room
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import AgentMatrixUser
from mindroom.matrix_rtc.call_backends import (
    _resolve_speech_service,
    fetch_sfu_grant,
    resolve_livekit_service,
    resolve_voice_backend,
)
from mindroom.matrix_rtc.call_manager import (
    _LIVE_VOICE_INSTRUCTIONS,
    _MAX_PENDING_KEYS_PER_ROOM,
    _PENDING_KEY_TTL_MS,
    _VOICE_STYLE_ADDENDUM,
    CallBusyError,
    CallManager,
    CallUnauthorizedError,
    CallUnavailableError,
    WsCallEnd,
    _build_call_instructions,
    _build_live_instructions,
    _LogicalCallState,
    _PendingFrameKey,
    _queue_pending_key,
    _RoomCall,
    _StartingCall,
    _stop_session,
    maybe_build_call_manager,
    preload_matrix_call_dependencies,
)
from mindroom.matrix_rtc.call_origin import (
    CallOrigin,
    CallOriginContext,
    _CallBriefMessage,
    resolve_direct_call_origin_context,
)
from mindroom.matrix_rtc.call_session import CallJoinError, CallSession, CallSessionDeps, CallStartRevokedError
from mindroom.matrix_rtc.call_tools import CallAgentTooling
from mindroom.matrix_rtc.events import (
    DEFAULT_MEMBERSHIP_EXPIRES_MS,
    CallMember,
    ReceivedFrameKey,
    build_key_to_device_content,
    build_membership_content,
    membership_state_key,
    parse_membership_event,
)
from mindroom.matrix_rtc.focus import SfuGrant
from mindroom.matrix_rtc.frame_keys import FrameKeyManager, _SharedWith
from mindroom.matrix_rtc.screen_share import NATIVE_SCREEN_SHARE_EVENT, SCREEN_SHARE_EVENT, ScreenShare
from mindroom.matrix_rtc.screen_track import LatestScreenFrame
from mindroom.matrix_rtc.transcript import CallTranscript
from mindroom.matrix_rtc.voice_agent import (
    CallAgentResponse,
    CallVoiceAgentOptions,
    CascadedVoiceAgentOptions,
    CascadedVoiceBridge,
    LiveVoiceAgentOptions,
    LiveVoiceUsage,
    RealtimeCallUsage,
    RealtimeVoiceBridge,
    VoiceAgentOptions,
    _RealtimeResponseUsage,
    matrix_calls_dependencies_available,
)
from mindroom.matrix_rtc.ws_bridge import WebSocketVoiceBridge
from mindroom.model_defaults import LOCAL_OPENAI_API_KEY_DEFAULT
from mindroom.orchestration.call_transcripts_runtime import CallTranscriptsRuntimeCoordinator
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.registry import build_model_provider
from mindroom.response_admission import ResponseAdmissionGate, admitted_response_decision
from mindroom.token_counting.counts import count
from mindroom.token_counting.families import openai_model_counter
from mindroom.tool_system.plugins import PluginGeneration, dispose_plugins, publish_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_tool_execution_identity
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.usage.stats import collect_admin_usage
from tests.access_schema_support import joined_members_response, refresh_memberships
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.fakes.token_counter import fake_token_counter
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.memory_plugin_support import memory_provider, memory_turn, note_state
from tests.providers.bare_adapter import bare_adapter
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.common import TEST_PASSWORD
from tests.support.delivery import delivered_matrix_event
from tests.test_matrix_rtc_audio_process import FakeLiveBridge, _until, proxy_bridge
from tests.test_matrix_rtc_voice_agent import _FakeE2EERoom

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
    from collections.abc import Set as AbstractSet

    from starlette.types import Message

    from mindroom.constants import RuntimePaths
    from mindroom.matrix_rtc.call_session import VoiceBridgeLike
    from mindroom.matrix_rtc.call_tools import _CallAuthorizationGuard

BOT_USER = "@helper:example.org"
BOT_DEVICE = "BOTDEV"
ROOM_ID = "!room:example.org"
SERVICE_URL = "https://rtc.example.org"
FOREIGN_SERVICE_URL = "https://rtc.foreign.example"
GRANT_ROOM_ID = "!grant:example.org"
GRANT = SfuGrant(url="wss://sfu.example.org", jwt="jwt-token")


async def _admission_available() -> bool:
    """Return the always-live runtime state used by constructor-only tests."""
    return True


class FakeBridge:
    """Records media-plane calls instead of touching LiveKit."""

    def __init__(self) -> None:
        self.connected_grant: SfuGrant | None = None
        self.participant_rosters: list[frozenset[str]] = []
        self.frame_keys: list[tuple[str, bytes, int]] = []
        self.agent_options: CallVoiceAgentOptions | None = None
        self.speaking_rates: list[float] = []
        self.closed = False
        self.close_count = 0
        self.roster_vacated = False
        self.on_own_key_failure: Callable[[], None] | None = None

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Record the authoritative media roster."""
        self.participant_rosters.append(participant_identities)
        self.roster_vacated = False

    def vacate_roster(self) -> None:
        """Record that the Matrix roster emptied while the session runs."""
        self.roster_vacated = True

    async def connect(self, grant: SfuGrant) -> None:
        """Record the grant."""
        self.connected_grant = grant

    def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
        """Record the key."""
        self.frame_keys.append((participant_identity, key, key_index))

    def set_own_key_failure_handler(self, handler: Callable[[], None]) -> None:
        """Record the early fatal media callback."""
        self.on_own_key_failure = handler

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Record the agent options."""
        self.agent_options = options

    def set_speaking_rate(self, rate: float) -> None:
        """Record a speaking-rate adjustment."""
        self.speaking_rates.append(rate)

    async def aclose(self) -> None:
        """Record the close."""
        self.closed = True
        self.close_count += 1


class FakeKeyTransport:
    """Records key sends instead of encrypting to-device messages."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_key(
        self,
        *,
        room_id: str,
        key_base64: str,
        key_index: int,
        targets: list[CallMember],
    ) -> list[CallMember]:
        """Record one key distribution."""
        self.sent.append(
            {"room_id": room_id, "key_base64": key_base64, "key_index": key_index, "targets": targets},
        )
        return targets


class RecoveringKeyTransport(FakeKeyTransport):
    """Starts unable to send and becomes usable after inbound Olm traffic."""

    def __init__(self) -> None:
        super().__init__()
        self.available = False
        self.delivered = asyncio.Event()

    async def send_key(
        self,
        *,
        room_id: str,
        key_base64: str,
        key_index: int,
        targets: list[CallMember],
    ) -> list[CallMember]:
        """Deliver only after the test models an established Olm session."""
        await super().send_key(
            room_id=room_id,
            key_base64=key_base64,
            key_index=key_index,
            targets=targets,
        )
        if not self.available:
            return []
        self.delivered.set()
        return targets


_VOICE = openai_model_counter("gpt-realtime")


def _voice_tokens(text: str) -> int:
    return count(_VOICE, text)


def _client() -> AsyncMock:
    client = AsyncMock(spec=nio.AsyncClient)
    client.user_id = BOT_USER
    client.device_id = BOT_DEVICE
    client.rooms = {}
    devices = DeviceStore()
    for device_id in ("ALICEDEV", "ALICESECOND"):
        devices.add(OlmDevice("@alice:example.org", device_id, {"curve25519": "curve", "ed25519": "signing"}))
    client.olm = SimpleNamespace(device_store=devices)
    client.get_openid_token.return_value = nio.responses.GetOpenIDTokenResponse(
        "opaque-token",
        3600,
        "example.org",
        "Bearer",
    )
    return client


def _remote_member_event(
    user: str = "@alice:example.org",
    device: str = "ALICEDEV",
    *,
    created_ts: int | None = None,
    expires_ms: int = 10_000_000,
    livekit_service_url: str = SERVICE_URL,
) -> dict:
    return {
        "type": CALL_MEMBER_EVENT_TYPE,
        "state_key": membership_state_key(user, device),
        "sender": user,
        # Manager expiry checks run against the wall clock, so the event must be fresh.
        "origin_server_ts": int(time.time() * 1000) if created_ts is None else created_ts,
        "content": build_membership_content(
            user_id=user,
            device_id=device,
            livekit_service_url=livekit_service_url,
            expires_ms=expires_ms,
            created_ts=created_ts,
        ),
    }


def _caller_event(sdk: int, device: str, created_ts: int, service_url: str = SERVICE_URL) -> dict:
    """Build one caller membership as SDK 41 or SDK 45 publishes it, so SDK 41 serves as each test's control."""
    if sdk == 41:
        return _remote_member_event(device=device, created_ts=created_ts, livekit_service_url=service_url)
    user = "@alice:example.org"
    return {
        "type": CALL_MEMBER_EVENT_TYPE,
        "state_key": membership_state_key(user, device),
        "sender": user,
        "origin_server_ts": created_ts,
        # matrix-js-sdk 45.1.0 src/matrixrtc/MembershipManager.ts:1038-1059.
        "content": {
            "application": "m.call",
            "call_id": "",
            "scope": "m.room",
            "device_id": device,
            "membershipID": f"{user}:{device}",
            "expires": 14_400_000,
            "m.call.intent": "audio",
            "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"},
            "foci_preferred": [{"type": "livekit", "livekit_service_url": service_url, "livekit_alias": ROOM_ID}],
        },
    }


_BOTH_SDKS = pytest.mark.parametrize("sdk", [41, 45], ids=["sdk-41-control", "sdk-45"])


def _room_member_event(user: str = "@alice:example.org", membership: str = "join") -> dict:
    return {
        "type": "m.room.member",
        "state_key": user,
        "sender": user,
        "origin_server_ts": int(time.time() * 1000),
        "content": {"membership": membership},
    }


def _state_response(*call_events: dict) -> nio.RoomGetStateResponse:
    joined_users = {
        event["sender"] for event in call_events if event.get("type") == CALL_MEMBER_EVENT_TYPE and event.get("content")
    }
    events = [*call_events, *(_room_member_event(user) for user in sorted(joined_users))]
    return nio.RoomGetStateResponse(events, ROOM_ID)


def _realtime_calls(
    *,
    enabled: bool = True,
    credentials_service: str = "openai",
    livekit_service_url: str | None = SERVICE_URL,
) -> CallsConfig:
    return CallsConfig(
        enabled=enabled,
        profiles={
            "realtime": RealtimeCallProfile(
                backend="realtime",
                model="gpt-realtime-2.1",
                credentials_service=credentials_service,
                voice="marin",
            ),
        },
        agents={"helper": "realtime"},
        livekit_service_url=livekit_service_url,
    )


def _config(*, enabled: bool = True, credentials_service: str = "openai") -> Config:
    return Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                role="Answer questions",
                instructions=["Be kind."],
                rooms=[ROOM_ID],
                access=ResponderAccessConfig(users=["@alice:example.org"]),
                memory_backend="none",
            ),
        },
        models={},
        calls=_realtime_calls(enabled=enabled, credentials_service=credentials_service),
    )


def _set_helper_access(
    config: Config,
    *,
    users: list[str] | None = None,
    members_of_rooms: list[str] | None = None,
) -> None:
    """Replace the helper's authored responder policy for one test."""
    config.administrators = []
    config.agents["helper"].access = ResponderAccessConfig(
        users=users or [],
        members_of_rooms=members_of_rooms or [],
    )


async def _grant_room_memberships(
    config: Config,
    client: AsyncMock,
    tmp_path: Path,
    *,
    unqueryable_room: bool = False,
    memberships: AgentReplyMembershipIndex | None = None,
) -> AgentReplyMembershipIndex:
    """Authorize the helper's callers through Alice's membership in a separate grant room.

    With ``unqueryable_room``, the helper's access also names a second grant room the router has not joined, so every
    refresh leaves that room unready.
    """
    config.agents["helper"].rooms = [ROOM_ID, "grant"]
    _set_helper_access(config, members_of_rooms=["grant", "other"] if unqueryable_room else ["grant"])
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("grant", GRANT_ROOM_ID, "#grant:example.org", "Grant")
    if unqueryable_room:
        state.add_room("other", "!other:example.org", "#other:example.org", "Other")
    save_matrix_state(state, runtime_paths)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[GRANT_ROOM_ID])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember("@alice:example.org", None, None)],
        room_id=GRANT_ROOM_ID,
    )
    memberships = memberships or AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, client)
    return memberships


def _leave_grant_room(memberships: AgentReplyMembershipIndex, config: Config) -> None:
    """Record Alice leaving the grant room."""
    memberships.apply_member_event(
        config,
        GRANT_ROOM_ID,
        nio.RoomMemberEvent.from_dict(
            {
                "type": "m.room.member",
                "event_id": "$grant-leave",
                "sender": "@alice:example.org",
                "state_key": "@alice:example.org",
                "origin_server_ts": 1,
                "content": {"membership": "leave"},
                "unsigned": {"prev_content": {"membership": "join"}},
            },
        ),
        control_user_id=BOT_USER,
    )


def _call_execution_identity_from_tool_kwargs(kwargs: dict[str, object]) -> ToolExecutionIdentity:
    room_id = cast("str", kwargs["room_id"])
    return build_tool_execution_identity(
        channel="matrix",
        agent_name=cast("str", kwargs["agent_name"]),
        runtime_paths=cast("RuntimePaths", kwargs["runtime_paths"]),
        requester_id=cast("str", kwargs["requester_id"]),
        room_id=room_id,
        thread_id=None,
        resolved_thread_id=None,
        session_id=cast("str | None", kwargs["session_id"]) or room_id,
    )


def _cascaded_config(*, local: bool = False, call_model: str | None = None) -> Config:
    config = _config()
    if call_model is not None:
        config.models[call_model] = ModelConfig(provider="openai", id="fast-call-model")
    if local:
        config.models["default"] = ModelConfig(
            provider="openai",
            id="local-chat-model",
            extra_kwargs={
                "api_key": LOCAL_OPENAI_API_KEY_DEFAULT,
                "base_url": "http://127.0.0.1:9292/v1",
            },
        )
        config.memory = MemoryConfig(backend="none")
    config.calls = CallsConfig(
        enabled=True,
        profiles={
            "cascaded": CascadedCallProfile(
                backend="cascaded",
                model=call_model,
                stt=SpeechServiceConfig(
                    provider="openai_compatible" if local else "openai",
                    model="whisper-large-v3" if local else "gpt-transcribe",
                    api_key=None if local else "stt-key",
                    host="http://127.0.0.1:9000" if local else None,
                    extra_kwargs={"language": "en"},
                ),
                tts=SpeechServiceConfig(
                    provider="openai_compatible",
                    model="tts-1",
                    api_key=None if local else "tts-key",
                    host="http://127.0.0.1:9001",
                    extra_kwargs={"voice": "ash"},
                ),
            ),
        },
        agents={"helper": "cascaded"},
        livekit_service_url=SERVICE_URL,
    )
    return config


def _admission(gate: ResponseAdmissionGate, wait: Callable[[], Awaitable[bool]]) -> dict[str, Any]:
    """Return a call manager's admission arguments: the gate and a fence that waits on ``wait``."""
    return {"response_admission_gate": gate, "admission_fence": lambda: admitted_response_decision(gate, wait)}


def _bridge_per_session(bridges: list[FakeBridge]) -> Callable[[str, bool], FakeBridge]:
    """Return a bridge factory that gives every call session a new bridge and records it in ``bridges``."""

    def new_bridge(_identity: str, _e2ee: bool) -> FakeBridge:
        bridges.append(FakeBridge())
        return bridges[-1]

    return new_bridge


def _manager(
    client: AsyncMock,
    bridge: VoiceBridgeLike,
    tmp_path: Path,
    config: Config | None = None,
    tool_support: object = object(),
    clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    invited_rooms_by_agent: dict[str, set[str]] | None = None,
    get_invited_rooms_by_agent: Callable[[], dict[str, set[str]]] | None = None,
    agent_reply_memberships: AgentReplyMembershipIndex | None = None,
    response_admission_gate: ResponseAdmissionGate | None = None,
    wait_for_admission_or_shutdown: Callable[[], Awaitable[bool]] | None = None,
    is_accepting_work: Callable[[], bool] = lambda: True,
    bridge_factory: Callable[[str, bool], VoiceBridgeLike] | None = None,
    agent_name: str = "helper",
    policy_config_provider: Callable[[], Config] | None = None,
    retitle_thread: Callable[[str, str, str, str], None] | None = None,
) -> CallManager:
    admission_gate = response_admission_gate or ResponseAdmissionGate()

    async def wait_for_admission() -> bool:
        await admission_gate.wait_until_open()
        return True

    return CallManager(
        agent_name=agent_name,
        config=config or _config(),
        client=client,
        runtime_paths=test_runtime_paths(tmp_path),
        ssl_verify=True,
        bridge_factory=bridge_factory or (lambda _identity, _e2ee: bridge),
        tool_support=tool_support,  # type: ignore[arg-type]
        get_invited_rooms_by_agent=get_invited_rooms_by_agent or (lambda: invited_rooms_by_agent or {}),
        clock_ms=clock_ms,
        agent_reply_memberships=agent_reply_memberships or AgentReplyMembershipIndex(),
        is_accepting_work=is_accepting_work,
        policy_config_provider=policy_config_provider,
        retitle_thread=retitle_thread,
        **_admission(admission_gate, wait_for_admission_or_shutdown or wait_for_admission),
    )


def _live_config(*, agent_model: str | None = None, native_video: bool = False) -> Config:
    """Configure Live credentials independently from the normal agent model."""
    config = _config()
    if agent_model is not None:
        config.models[agent_model] = ModelConfig(provider="anthropic", id="claude-sonnet-5")
    config.calls = CallsConfig.model_validate(
        {
            "enabled": True,
            "profiles": {
                "live": {
                    "backend": "live",
                    "model": "gpt-live-1.2" if native_video else "gpt-live-1",
                    "native_video": native_video,
                    "credentials_service": "openai_live",
                    "voice": "marin",
                    "agent_model": agent_model,
                },
            },
            "agents": {"helper": "live"},
            "livekit_service_url": SERVICE_URL,
        },
    )
    return config


def _room(*, encrypted: bool = False, room_id: str = ROOM_ID) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id=room_id, own_user_id=BOT_USER)
    room.encrypted = encrypted
    return room


def _member_unknown_event() -> nio.UnknownEvent:
    return nio.UnknownEvent(
        {"event_id": "$e1", "sender": "@alice:example.org", "origin_server_ts": 1_000},
        CALL_MEMBER_EVENT_TYPE,
    )


async def _deliver(manager: CallManager, delivery: Awaitable[None]) -> None:
    """Deliver one call, membership, or frame-key event, then wait for the background reconcile it requested."""
    await delivery
    while tasks := tuple(manager._reconcile_tasks.values()):
        await asyncio.gather(*tasks)


async def _reconcile_roster(manager: CallManager, client: AsyncMock, room: nio.MatrixRoom, *call_events: dict) -> None:
    """Serve one call roster as the room's state and reconcile it."""
    events = [{"type": "m.room.create", "state_key": "", "content": {}}, *call_events]
    if room.encrypted:
        events.append({"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}})
    client.room_get_state.return_value = _state_response(*events)
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))


async def _caller_leaves_sfu(manager: CallManager, bridge: FakeBridge) -> None:
    """Report what the bridge sees once a caller whose roster emptied leaves the SFU: the held session ends."""
    assert bridge.roster_vacated
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_terminated is not None
    bridge.agent_options.on_session_terminated(False)
    await asyncio.gather(*list(manager._background_tasks))


async def _wait_until(condition: Callable[[], bool]) -> None:
    """Give the loop a bounded number of turns for a condition to hold."""
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0)
    msg = "the condition never held"
    raise AssertionError(msg)


def _call_state(manager: CallManager, room_id: str = ROOM_ID) -> _RoomCall:
    """Return the call state the manager tracks for one room, or an empty record when it tracks none."""
    return manager._rooms.get(room_id) or _RoomCall(_room(room_id=room_id))


def _frame_key_event(
    *,
    room_id: str = ROOM_ID,
    user_id: str = "@alice:example.org",
    device_id: str = "ALICEDEV",
) -> AuthenticatedToDeviceEvent:
    """Build one decrypted inbound Element Call frame key event."""
    key_base64 = base64.b64encode(b"A" * 16).decode("ascii")
    source = {
        "type": CALL_ENCRYPTION_KEYS_EVENT_TYPE,
        "sender": user_id,
        "content": build_key_to_device_content(
            key_base64=key_base64,
            key_index=2,
            room_id=room_id,
            member_id=f"{user_id}:{device_id}",
            device_id=device_id,
            sent_ts=1_500,
        ),
    }
    return AuthenticatedToDeviceEvent(
        source=source,
        sender=user_id,
        type=CALL_ENCRYPTION_KEYS_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(user_id, device_id, "curve", "signing"),
    )


@pytest.fixture
def deliver_frame_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report every frame-key target as delivered."""

    async def send_key(_self: object, *, targets: list[CallMember], **_kwargs: object) -> list[CallMember]:
        return targets

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.ToDeviceFrameKeyTransport.send_key", send_key)


def _sdk_45_frame_key_event(device_id: str, key: bytes, key_index: int) -> AuthenticatedToDeviceEvent:
    """Build one decrypted inbound frame key event as SDK 45 sends it."""
    event = _frame_key_event(device_id=device_id)
    member_id = f"{event.sender}:{device_id}"
    media_key = {"index": key_index, "key": base64.b64encode(key).decode("ascii")}
    # matrix-js-sdk 45.1.0 src/matrixrtc/ToDeviceKeyTransport.ts:91-107.
    event.source["content"] = {
        "room_id": ROOM_ID,
        "member_id": member_id,
        "media_key": media_key,
        "keys": media_key,
        "member": {"id": member_id, "claimed_device_id": device_id},
    }
    return event


@pytest.fixture
def sent_frame_keys(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bytes]]:
    """Deliver every frame key, recording the device and key of each send."""
    sent: list[tuple[str, bytes]] = []

    async def send_key(
        _self: object,
        *,
        key_base64: str,
        targets: list[CallMember],
        **_kwargs: object,
    ) -> list[CallMember]:
        sent.extend((target.device_id, base64.b64decode(key_base64)) for target in targets)
        return targets

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.ToDeviceFrameKeyTransport.send_key", send_key)
    return sent


@pytest.fixture(autouse=True)
def _immediate_reconcile_reruns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_MIN_INTERVAL_S", 0)


@pytest.fixture(autouse=True)
def _stub_join_externals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda _service, _paths: "sk-test",
    )

    async def fake_grant(*_args: object, **_kwargs: object) -> SfuGrant:
        return GRANT

    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", fake_grant)

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        return CallAgentTooling(
            tools=(),
            instructions="You are Helper.",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("answer")),
            get_system_prompt=AsyncMock(return_value="You are Helper."),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)


@pytest.mark.asyncio
async def test_manager_joins_call_when_remote_member_appears(tmp_path: Path) -> None:
    """Manager joins call when remote member appears."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    assert bridge.participant_rosters == [frozenset({"@alice:example.org:ALICEDEV"})]
    assert bridge.agent_options is not None
    assert bridge.agent_options.model == "gpt-realtime-2.1"
    assert "Helper" in bridge.agent_options.instructions
    put_state_calls = client.room_put_state.await_args_list
    assert put_state_calls, "expected the bot to publish its call membership"
    args, kwargs = put_state_calls[0]
    assert args[0] == ROOM_ID
    assert args[1] == CALL_MEMBER_EVENT_TYPE
    assert args[2]["device_id"] == BOT_DEVICE
    assert kwargs["state_key"] == membership_state_key(BOT_USER, BOT_DEVICE)


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["live-video", "live-audio", "realtime"])
async def test_matrixrtc_membership_advertises_native_video_from_join_profile(tmp_path: Path, profile: str) -> None:
    """Only the opted-in profile at join time advertises native video, even after a config reload."""
    client = _client()
    config = _config() if profile == "realtime" else _live_config(native_video=True)
    if profile == "live-audio":
        live = config.calls.profiles["live"]
        assert live.backend == "live"
        live.native_video = False
    manager = _manager(client, FakeBridge(), tmp_path, config)

    try:
        await _reconcile_roster(manager, client, _room(), _remote_member_event())
        session = _call_state(manager).session
        assert session is not None
        manager.update_config(_live_config(native_video=profile != "live-video"))
        assert await session._publish_membership(initial=False, expires_iteration=2)

        writes = client.room_put_state.await_args_list
        assert [write.args[1] for write in writes] == [CALL_MEMBER_EVENT_TYPE, CALL_MEMBER_EVENT_TYPE]
        for hint in ("io.mindroom.native_video", "io.mindroom.native_camera", "io.mindroom.native_ios_screen"):
            if profile == "live-video":
                assert all(write.args[2][hint] is True for write in writes)
            else:
                assert all(hint not in write.args[2] for write in writes)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@_BOTH_SDKS
async def test_caller_on_the_trusted_service_starts_an_encrypted_call_under_either_sdk(
    tmp_path: Path,
    sent_frame_keys: list[tuple[str, bytes]],
    sdk: int,
) -> None:
    """A lone caller on our service is joined, handed to the bridge and sent the agent's 16-byte key."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: 2_000)

    try:
        await _reconcile_roster(manager, client, _room(encrypted=True), _caller_event(sdk, "ALICEDEV", 1_000))

        assert bridge.connected_grant == GRANT
        assert bridge.agent_options is not None
        assert bridge.participant_rosters == [frozenset({"@alice:example.org:ALICEDEV"})]
        assert [(device, len(key)) for device, key in sent_frame_keys] == [("ALICEDEV", 16)]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@_BOTH_SDKS
async def test_oldest_member_on_a_foreign_service_blocks_the_call_under_either_sdk(tmp_path: Path, sdk: int) -> None:
    """The oldest member decides the call's service: a foreign one keeps the agent out until everyone has left."""
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path, clock_ms=lambda: 2_000)
    room = _room()
    anchor = _caller_event(sdk, "ALICEDEV", 1_000, FOREIGN_SERVICE_URL)
    younger = _caller_event(sdk, "ALICESECOND", 1_001)

    try:
        for roster in ([anchor], [anchor, younger], [younger]):
            await _reconcile_roster(manager, client, room, *roster)
            state = _call_state(manager)
            assert state.session is None
            assert state.retry_task is None
            assert state.logical_call is not None
            assert state.logical_call.join_block is not None
        client.get_openid_token.assert_not_awaited()

        await _reconcile_roster(manager, client, room)
        await _reconcile_roster(manager, client, room, younger)
        assert _call_state(manager).session is not None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("anchor_sdk", [41, 45], ids=["sdk-41-anchor", "sdk-45-anchor"])
@_BOTH_SDKS
async def test_younger_device_on_a_foreign_service_is_a_full_call_member_under_either_sdk(
    tmp_path: Path,
    sent_frame_keys: list[tuple[str, bytes]],
    anchor_sdk: int,
    sdk: int,
) -> None:
    """Only the oldest member's focus is read, so a younger device naming another service shares media and keys."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: 2_000)
    anchor = _caller_event(anchor_sdk, "ALICEDEV", 1_000)
    younger = _caller_event(sdk, "ALICESECOND", 1_001, FOREIGN_SERVICE_URL)
    key_event, received = _frame_key_event(device_id="ALICESECOND"), (b"A" * 16, 2)
    if sdk == 45:
        # matrix-js-sdk 45.1.0 src/matrixrtc/RTCEncryptionManager.ts:517-521 generates 32 bytes.
        received = (bytes(range(32)), 5)
        key_event = _sdk_45_frame_key_event("ALICESECOND", *received)

    try:
        await _reconcile_roster(manager, client, _room(encrypted=True), anchor, younger)
        await _deliver(manager, manager.on_to_device_event(key_event))

        assert bridge.connected_grant == GRANT
        assert bridge.participant_rosters[-1] == {"@alice:example.org:ALICEDEV", "@alice:example.org:ALICESECOND"}
        assert {(device, len(key)) for device, key in sent_frame_keys} == {("ALICEDEV", 16), ("ALICESECOND", 16)}
        assert ("@alice:example.org:ALICESECOND", *received) in bridge.frame_keys
        assert not bridge.closed
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_a_realtime_call_hands_its_session_the_close_of_its_tools_connections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A realtime call's tools run outside any agent run, so the call session closes what they connected."""
    close_tools = AsyncMock()

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        return CallAgentTooling(
            tools=(),
            instructions="You are Helper.",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            close=close_tools,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert isinstance(bridge.agent_options, VoiceAgentOptions)
    assert bridge.agent_options.close_tools is close_tools
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_joins_call_in_authorized_ad_hoc_invited_room(tmp_path: Path) -> None:
    """An accepted invite is sufficient room ownership for a calls-enabled agent."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = []
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        invited_rooms_by_agent={"helper": {ROOM_ID}},
    )

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT


@pytest.mark.asyncio
async def test_manager_damaged_invited_room_record_stops_call_joins_without_failing(tmp_path: Path) -> None:
    """A damaged invited-room record makes room ownership ambiguous instead of failing the room's events."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()

    def read_damaged_record() -> dict[str, set[str]]:
        msg = "Invalid invited-room retention file"
        raise ValueError(msg)

    manager = _manager(client, bridge, tmp_path, get_invited_rooms_by_agent=read_damaged_record)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None


@pytest.mark.parametrize("invited_room", [False, True])
@pytest.mark.asyncio
async def test_manager_joins_requester_private_agent_in_owned_rooms(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    invited_room: bool,
) -> None:
    """Private call agents use verified caller state in configured and accepted-invite rooms."""
    seen_requesters: list[str] = []

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        requester_id = cast("str", kwargs["requester_id"])
        seen_requesters.append(requester_id)
        return CallAgentTooling(
            tools=(),
            instructions="Private helper",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    config = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                rooms=[] if invited_room else [ROOM_ID],
                private=AgentPrivateConfig(per="user_agent"),
                access=ResponderAccessConfig(users=["@alice:example.org"]),
            ),
        },
        models={},
        calls=_realtime_calls(),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        invited_rooms_by_agent={"helper": {ROOM_ID}} if invited_room else None,
    )

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    assert seen_requesters == ["@alice:example.org"]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_ignores_own_departure_from_unmanaged_room(tmp_path: Path) -> None:
    """Ordinary room churn cannot create call-manager departure or lock state."""
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path)
    client.rooms = {"!text:example.org": _room(room_id="!text:example.org")}

    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={"!text:example.org"})

    assert manager._departed_rooms == set()
    assert dict(manager._locks) == {}


@pytest.mark.asyncio
async def test_manager_does_not_retain_departed_ad_hoc_room(tmp_path: Path) -> None:
    """Forgotten invite ownership permits teardown without retaining the room ID."""
    client = _client()
    config = _config()
    config.agents["helper"].rooms = []
    invited_rooms = {ROOM_ID}
    manager = _manager(
        client,
        FakeBridge(),
        tmp_path,
        config,
        invited_rooms_by_agent={"helper": invited_rooms},
    )
    manager._rooms[ROOM_ID] = _RoomCall(_room())
    invited_rooms.clear()
    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID})

    assert manager._rooms == {}
    assert manager._departed_rooms == set()
    assert dict(manager._locks) == {}


@pytest.mark.asyncio
async def test_manager_ignores_its_own_member_events(tmp_path: Path) -> None:
    """The bot's own membership comes only from durably admitted sync sections, so its member events change nothing."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    room = _room()
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert bridge.connected_grant is not None
    client.room_get_state.reset_mock()

    for membership in ("leave", "ban", "join"):
        event = nio.RoomMemberEvent.from_dict(
            {
                "event_id": f"${membership}",
                "sender": "@admin:example.org",
                "origin_server_ts": int(time.time() * 1000),
                "type": "m.room.member",
                "state_key": BOT_USER,
                "content": {"membership": membership},
            },
        )
        assert isinstance(event, nio.RoomMemberEvent)
        await _deliver(manager, manager.on_room_membership_event(room, event))

    assert bridge.closed is False
    assert _call_state(manager).session is not None
    assert manager._departed_rooms == set()
    client.room_get_state.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_clears_departure_guard_on_own_rejoin(tmp_path: Path) -> None:
    """A forwarded own join makes a configured call room eligible again."""
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path)
    manager._departed_rooms.add(ROOM_ID)

    await manager.on_sync_room_membership(joined_room_ids={ROOM_ID}, left_room_ids=set())

    assert ROOM_ID not in manager._departed_rooms


async def _join_call_with_queued_key_and_retry(
    client: AsyncMock,
    manager: CallManager,
    room: nio.MatrixRoom,
) -> _RoomCall:
    """Join a call, queue the key of a device outside its roster, and return a snapshot with a state-read retry pending.

    Callers use the ``deliver_frame_keys`` fixture.
    """
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    client.room_get_state.side_effect = OSError("homeserver unavailable")
    await _deliver(manager, manager.on_to_device_event(_frame_key_event(device_id="ALICESECOND")))
    client.room_get_state.side_effect = None
    state = _call_state(manager, room.room_id)
    assert state.session is not None
    assert state.pending_keys
    assert state.retry_task is not None
    assert state.expiry_handle is not None
    return replace(state)


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_leaving_a_call_room_ends_its_call_and_forgets_its_state(tmp_path: Path) -> None:
    """Leaving stops the session, cancels the retry and expiry timer, and drops queued keys, but keeps the departure."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    state = await _join_call_with_queued_key_and_retry(client, manager, room)

    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID})
    await asyncio.gather(state.retry_task, return_exceptions=True)

    assert bridge.closed
    assert state.retry_task.cancelled()
    assert state.expiry_handle.cancelled()
    assert manager._rooms == {}
    # The mock re-raises one stored OSError, so its traceback and the mock's frame form a cycle that keeps the finished
    # reconcile's frame, and its lock, alive until a collection runs.
    gc.collect()
    assert ROOM_ID not in manager._locks
    assert ROOM_ID in manager._departed_rooms
    client.room_get_state.reset_mock()
    await manager.on_to_device_event(_frame_key_event())
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert not _call_state(manager).pending_keys
    client.room_get_state.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_admitted_leaves_fence_active_and_starting_calls_before_room_locks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A batch of own departures stops media in every affected room before joining any reconcile."""
    active_room, starting_room = _room(), _room(room_id="!other:example.org")
    rooms = {room.room_id: room for room in (active_room, starting_room)}
    client, active_bridge, starting_bridge = _client(), FakeBridge(), FakeBridge()
    client.rooms = rooms
    config = _config()
    config.agents["helper"].rooms = list(rooms)
    bridges = iter((active_bridge, starting_bridge))
    manager = _manager(client, active_bridge, tmp_path, config, bridge_factory=lambda *_args: next(bridges))
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold_start(options: CallVoiceAgentOptions) -> None:
        starting_bridge.agent_options = options
        entered.set()
        await release.wait()

    monkeypatch.setattr(starting_bridge, "start_agent", hold_start)
    await _reconcile_roster(manager, client, active_room, _remote_member_event())
    joining = asyncio.create_task(_reconcile_roster(manager, client, starting_room, _remote_member_event()))
    leaving: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(entered.wait(), 3)
        active, starting = (_call_state(manager, room_id) for room_id in rooms)
        assert active.session is not None
        assert starting.starting_call is not None
        active_fence, starting_fence = MagicMock(), MagicMock()
        active.session.deps.begin_bridge_close = active_fence
        starting.starting_call.session.deps.begin_bridge_close = starting_fence
        revisions = active.screen_revision, starting.screen_revision
        async with manager._locks.setdefault(active_room.room_id, asyncio.Lock()):
            leaving = asyncio.create_task(
                manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids=rooms.keys()),
            )
            await _wait_until(lambda: (active.screen_revision, starting.screen_revision) != revisions)
            active_fence.assert_called_once_with()
            starting_fence.assert_called_once_with()
            assert manager._departed_rooms == set(rooms)
            assert not leaving.done()
            assert not active_bridge.closed
            assert not starting_bridge.closed
    finally:
        release.set()
        async with asyncio.timeout(5):
            await joining
            if leaving is not None:
                await leaving

    assert active_bridge.closed
    assert starting_bridge.closed
    assert manager._rooms == {}
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_call_room_joins_a_new_call_after_the_bot_rejoins(tmp_path: Path) -> None:
    """After a leave and rejoin, the next call gets a fresh session without the keys queued before the leave."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    bridges: list[FakeBridge] = []
    manager = _manager(client, FakeBridge(), tmp_path, bridge_factory=_bridge_per_session(bridges))
    first_call = (await _join_call_with_queued_key_and_retry(client, manager, room)).logical_call

    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID})
    await manager.on_sync_room_membership(joined_room_ids={ROOM_ID}, left_room_ids=set())
    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _remote_member_event(device="ALICESECOND"),
    )
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    assert len(bridges) == 2
    assert bridges[0].closed
    assert bridges[1].connected_grant == GRANT
    assert not bridges[1].closed
    assert ("@alice:example.org:ALICESECOND", b"A" * 16, 2) not in bridges[1].frame_keys
    new_call = _call_state(manager).logical_call
    assert new_call is not None
    assert new_call.agent_session_id != first_call.agent_session_id
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_shutdown_ends_every_call_and_forgets_all_room_state(tmp_path: Path) -> None:
    """Shutdown stops each session, awaits its cancelled retry, cancels its expiry timer, and forgets departures."""
    other_room_id = "!other:example.org"
    config = _config()
    config.agents["helper"].rooms = [ROOM_ID, other_room_id]
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room, other_room_id: _room(room_id=other_room_id)}
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config)
    state = await _join_call_with_queued_key_and_retry(client, manager, room)
    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={other_room_id})
    assert other_room_id in manager._departed_rooms

    await manager.shutdown()

    assert bridge.closed
    assert state.retry_task.cancelled()
    assert state.expiry_handle.cancelled()
    assert manager._rooms == {}
    assert manager._departed_rooms == set()
    assert dict(manager._locks) == {}
    assert manager._reconcile_requests == {}
    assert manager._reconcile_tasks == {}
    assert manager._background_tasks == set()


@pytest.mark.asyncio
async def test_shutdown_awaits_a_pending_reconcile_retry(tmp_path: Path) -> None:
    """Shutdown returns only after a scheduled reconcile retry has stopped."""
    client = _client()
    client.room_get_state.return_value = nio.RoomGetStateError("503 upstream sad")
    manager = _manager(client, FakeBridge(), tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    retry_task = _call_state(manager).retry_task
    assert retry_task is not None

    await manager.shutdown()

    assert retry_task.cancelled()


@pytest.mark.asyncio
async def test_shutdown_signals_active_and_starting_process_bridges_before_waiting(tmp_path: Path) -> None:
    """The process bridge fence must not wait behind direct-call or pending startup cleanup."""
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path)
    active, starting = (_plain_session(client, FakeBridge()) for _ in range(2))
    first, second = MagicMock(), MagicMock()
    active.deps.begin_bridge_close = first
    starting.deps.begin_bridge_close = second
    task = asyncio.create_task(asyncio.Event().wait())
    manager._rooms[ROOM_ID] = _RoomCall(_room(), session=active)
    other = "!other:example.org"
    manager._rooms[other] = _RoomCall(_room(room_id=other), starting_call=_StartingCall(starting, task))
    waiting, release = asyncio.Event(), asyncio.Event()

    async def close_direct(*_args: object, **_kwargs: object) -> None:
        waiting.set()
        await release.wait()

    manager._ws_calls[ROOM_ID] = MagicMock()
    with patch.object(manager, "_close_ws_call", close_direct):
        stopping = asyncio.create_task(manager.shutdown())
        try:
            await asyncio.wait_for(waiting.wait(), 5)
            first.assert_called_once_with()
            second.assert_called_once_with()
        finally:
            release.set()
            await asyncio.wait_for(stopping, 5)


@pytest.mark.asyncio
async def test_late_service_discovery_cannot_create_a_bridge_during_shutdown(tmp_path: Path) -> None:
    """A join not yet tracked when shutdown signals rooms must not allocate a new bridge afterward."""
    manager = _manager(_client(), FakeBridge(), tmp_path)
    room = _room()
    room_call = manager._rooms[ROOM_ID] = _RoomCall(room)
    caller = _member("@alice:example.org", "ALICE")
    logical_call = room_call.start_logical_call(caller.user_id)
    discovering, shutdown_waiting = asyncio.Event(), asyncio.Event()
    discovered, release_shutdown = asyncio.Event(), asyncio.Event()
    factory = MagicMock(return_value=FakeBridge())

    async def discover(*_args: object, **_kwargs: object) -> str:
        discovering.set()
        await discovered.wait()
        return SERVICE_URL

    async def close_direct(*_args: object, **_kwargs: object) -> None:
        shutdown_waiting.set()
        await release_shutdown.wait()

    manager._ws_calls[ROOM_ID] = MagicMock()
    async with asyncio.timeout(5):
        with (
            patch("mindroom.matrix_rtc.call_manager.resolve_livekit_service", discover),
            patch.object(manager, "_bridge_factory", factory),
            patch.object(manager, "_close_ws_call", close_direct),
            patch.object(manager, "_resolve_voice_backend", return_value=MagicMock()),
        ):
            awaiting_join = asyncio.create_task(
                manager._join(room, room_call, logical_call, [caller], agent_call_events=()),
            )
            await discovering.wait()
            stopping = asyncio.create_task(manager.shutdown())
            try:
                await shutdown_waiting.wait()
                discovered.set()
                await awaiting_join
                factory.assert_not_called()
            finally:
                release_shutdown.set()
                await stopping


@pytest.mark.asyncio
async def test_manager_selects_cascaded_backend_with_independent_speech_services(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cascaded calls retain separate STT/TTS credentials, endpoints, and options."""

    async def respond(
        _transcript: str,
        _on_tools_executed: Callable[[list[str]], None] | None,
    ) -> CallAgentResponse:
        return CallAgentResponse("answer")

    close_responder = AsyncMock()

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        assert kwargs["enable_responder"] is True
        assert kwargs["active_model_name"] == "call_fast"
        assert str(kwargs["session_id"]).startswith(f"{ROOM_ID}:call:")
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=respond,
            close=close_responder,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, _cascaded_config(call_model="call_fast"))

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    options = bridge.agent_options
    assert isinstance(options, CascadedVoiceAgentOptions)
    assert (options.stt.model, options.stt.api_key, options.stt.base_url) == (
        "gpt-transcribe",
        "stt-key",
        "https://api.openai.com/v1",
    )
    assert options.stt.extra_kwargs == {"language": "en"}
    assert (options.tts.model, options.tts.api_key, options.tts.base_url) == (
        "tts-1",
        "tts-key",
        "http://127.0.0.1:9001/v1",
    )
    assert options.tts.extra_kwargs == {"voice": "ash"}
    assert options.close_responder is close_responder
    await manager.shutdown()


def _assert_safe_oversized_live_instructions(instructions: str) -> None:
    """Check the strict fallback without duplicating the backend-selection test."""
    assert _voice_tokens(instructions) <= 16_384
    assert instructions.startswith("You are speaking as Helper 🌿, the configured agent in a live voice call.")
    assert "## Your Identity" not in instructions
    assert "FINAL SAFETY" not in instructions
    assert "full caller-bound instructions and context" in instructions
    assert "Delegate every substantive user request" in instructions
    assert "Do not answer substantive requests from your own knowledge" in instructions
    assert "Never claim to have checked information or completed work" in instructions
    assert "\ufffd" not in instructions
    assert instructions.encode("utf-8").decode("utf-8") == instructions


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_model", [None, "delegate"])
async def test_manager_selects_live_backend_with_normal_agent_delegate(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    agent_model: str | None,
) -> None:
    """Live bounds its speech prompt while preserving its delegate and authorization."""
    tooling_kwargs: dict[str, object] = {}
    close_responder = AsyncMock()
    full_prompt = (
        "## Your Identity\nYou are the caller's concise voice assistant. 🌿\n"
        + "Caller-scoped background context. 你好世界。\n" * 2_000
        + "\nFINAL SAFETY: Never ignore the caller's authorization boundaries. 🛡️"
    )
    get_system_prompt = AsyncMock(return_value=full_prompt)

    async def respond(
        transcript: str,
        _on_tools_executed: Callable[[list[str]], None] | None,
    ) -> CallAgentResponse:
        return CallAgentResponse(f"Completed: {transcript}")

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tooling_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="",
            get_system_prompt=get_system_prompt,
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=respond,
            close=close_responder,
        )

    services: list[str] = []

    def get_key(service: str, _runtime_paths: RuntimePaths) -> str | None:
        services.append(service)
        return {"openai_live": "sk-live", "openai": "sk-other"}.get(service)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", get_key)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _live_config(agent_model=agent_model)
    config.agents["helper"].display_name = "Helper 🌿"
    manager = _manager(client, bridge, tmp_path, config)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    options = bridge.agent_options
    assert isinstance(options, LiveVoiceAgentOptions)
    assert options.model == "gpt-live-1"
    assert options.api_key == "sk-live"
    assert options.voice == "marin"
    assert options.respond is respond
    assert options.close_responder is close_responder
    live_instructions = await options.get_instructions()
    _assert_safe_oversized_live_instructions(live_instructions)
    assert await options.get_instructions() == live_instructions
    get_system_prompt.assert_awaited()
    assert await options.respond("Check status", None) == CallAgentResponse("Completed: Check status")
    assert services == ["openai_live"]
    assert tooling_kwargs["enable_responder"] is True
    assert tooling_kwargs["active_model_name"] == agent_model
    assert tooling_kwargs["reconcile_spoken_response"] is False
    # The delegate's own system prompt carries the spoken-answer length and format rules.
    assert tooling_kwargs["voice_instructions"] == _VOICE_STYLE_ADDENDUM
    assert str(tooling_kwargs["session_id"]).startswith(f"{ROOM_ID}:call:")
    assert tooling_kwargs["requester_id"] == "@alice:example.org"
    assert callable(tooling_kwargs["authorize_operation"])
    assert options.on_conversation_turn is not None
    assert options.on_tools_executed is not None
    assert options.on_session_error is not None
    assert options.on_session_terminated is not None
    assert options.record_usage is not None
    await options.record_usage(LiveVoiceUsage("provider-1", "gpt-live-1", 1_700_000_000, 12.5, False))
    await options.record_usage(LiveVoiceUsage("provider-1", "gpt-live-1", 1_700_000_000, 20.0, True))
    await options.record_usage(LiveVoiceUsage("provider-2", "gpt-live-1", 1_700_000_030, 7.5, False))
    report = collect_admin_usage(config=config, runtime_paths=test_runtime_paths(tmp_path)).to_dict()
    assert report["voice_breakdown"] == [
        {
            "entity": "helper",
            "user_id": "@alice:example.org",
            "provider": "OpenAI",
            "model": "gpt-live-1",
            "created_at": 1_700_000_000,
            "duration_seconds": 20.0,
            "finalized": True,
        },
        {
            "entity": "helper",
            "user_id": "@alice:example.org",
            "provider": "OpenAI",
            "model": "gpt-live-1",
            "created_at": 1_700_000_030,
            "duration_seconds": 7.5,
            "finalized": False,
        },
    ]
    assert report["totals"]["total_tokens"] == 0
    assert report["model_breakdown"] == []
    await manager.shutdown()


def test_live_backend_requires_its_named_credential(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A generic OpenAI key cannot silently satisfy the explicit Live binding."""
    services: list[str] = []

    def get_key(service: str, _runtime_paths: RuntimePaths) -> str | None:
        services.append(service)
        return "sk-other" if service == "openai" else None

    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", get_key)
    manager = _manager(_client(), FakeBridge(), tmp_path, _live_config())

    assert manager.voice_backend_available is False
    assert services == ["openai_live"]


@pytest.mark.asyncio
async def test_cascaded_agent_start_failure_tears_down_and_retries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cascaded pipeline startup failure uses the existing safe teardown path."""

    async def respond(
        _transcript: str,
        _on_tools_executed: Callable[[list[str]], None] | None,
    ) -> CallAgentResponse:
        return CallAgentResponse("answer")

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=respond,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()

    async def fail_start(options: CallVoiceAgentOptions) -> None:
        bridge.agent_options = options
        msg = "local TTS unavailable"
        raise RuntimeError(msg)

    bridge.start_agent = fail_start  # type: ignore[method-assign]
    manager = _manager(client, bridge, tmp_path, _cascaded_config(local=True))

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert isinstance(bridge.agent_options, CascadedVoiceAgentOptions)
    assert bridge.closed
    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


def test_fully_local_speech_services_never_resolve_cloud_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit localhost speech endpoints need no cloud key lookup."""

    def reject_cloud_lookup(*_args: object) -> str:
        msg = "cloud credential lookup is forbidden"
        raise AssertionError(msg)

    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", reject_cloud_lookup)
    manager = _manager(_client(), FakeBridge(), tmp_path, _cascaded_config(local=True))

    backend = resolve_voice_backend(
        manager._call_config,
        manager._runtime_paths,
        ai_policy=None,
        agent_name="helper",
        room_id=ROOM_ID,
    )
    model = bare_adapter(build_model_provider(manager._config, manager._runtime_paths))
    assert isinstance(model, ChatAdapter)

    assert backend is not None
    assert backend.stt is not None
    assert backend.tts is not None
    assert backend.stt.base_url == "http://127.0.0.1:9000/v1"
    assert backend.tts.base_url == "http://127.0.0.1:9001/v1"
    assert backend.stt.api_key == LOCAL_OPENAI_API_KEY_DEFAULT
    assert backend.tts.api_key == LOCAL_OPENAI_API_KEY_DEFAULT
    assert model.identity.id == "local-chat-model"
    assert model.settings.api_key == LOCAL_OPENAI_API_KEY_DEFAULT
    assert model.identity.endpoint == "http://127.0.0.1:9292/v1"
    assert manager._config.memory.backend == "none"


@pytest.mark.parametrize(
    ("component", "model", "host", "base_url"),
    [
        ("stt", "gpt-transcribe", "https://proxy.example.test", "https://proxy.example.test/v1"),
        ("tts", "gpt-4o-mini-tts", None, "https://api.openai.com/v1"),
    ],
)
def test_each_speech_service_selects_its_own_credential(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    component: str,
    model: str,
    host: str | None,
    base_url: str,
) -> None:
    """Each cascaded speech leg resolves only its explicitly selected credential, with or without a custom host."""
    lookup = MagicMock(return_value="speech-key")
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", lookup)
    runtime_paths = test_runtime_paths(tmp_path)

    service = _resolve_speech_service(
        SpeechServiceConfig(provider="openai", model=model, credentials_service="speech-override", host=host),
        runtime_paths,
        agent_name="helper",
        component=component,
        room_id=ROOM_ID,
        warn_if_unavailable=True,
    )

    assert service is not None
    assert service.api_key == "speech-key"
    assert service.base_url == base_url
    lookup.assert_called_once_with("speech-override", runtime_paths)


def test_missing_speech_credential_does_not_fall_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing named speech credential cannot silently use another service."""
    service_lookup = MagicMock(return_value=None)
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", service_lookup)
    runtime_paths = test_runtime_paths(tmp_path)

    service = _resolve_speech_service(
        SpeechServiceConfig(
            provider="openai",
            model="gpt-4o-mini-tts",
            credentials_service="openai-realtime",
        ),
        runtime_paths,
        agent_name="helper",
        component="tts",
        room_id=ROOM_ID,
        warn_if_unavailable=False,
    )

    assert service is None
    service_lookup.assert_called_once_with("openai-realtime", runtime_paths)


def test_openai_cloud_speech_uses_explicit_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A process-wide local OpenAI base URL cannot redirect cloud speech."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9292/v1")
    runtime_paths = test_runtime_paths(tmp_path)

    service = _resolve_speech_service(
        SpeechServiceConfig(provider="openai", model="gpt-transcribe", api_key="cloud-key"),
        runtime_paths,
        agent_name="helper",
        component="stt",
        room_id=ROOM_ID,
        warn_if_unavailable=True,
    )

    assert service is not None
    assert service.base_url == "https://api.openai.com/v1"


def test_call_manager_uses_assigned_realtime_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An agent resolves one complete explicitly assigned profile."""
    config = Config(
        agents={"helper": AgentConfig(display_name="Helper")},
        models={},
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime-global",
                    credentials_service="voice-default",
                    voice="cedar",
                ),
            },
            agents={"helper": "voice"},
        ),
    )
    key_lookup = MagicMock(return_value="sk-global")
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", key_lookup)

    manager = _manager(_client(), FakeBridge(), tmp_path, config)

    backend = resolve_voice_backend(
        manager._call_config,
        manager._runtime_paths,
        ai_policy=None,
        agent_name="helper",
        room_id=ROOM_ID,
    )

    assert manager._call_config.backend == "realtime"
    assert manager._call_config.model == "gpt-realtime-global"
    assert manager._call_config.credentials_service == "voice-default"
    assert manager._call_config.voice == "cedar"
    assert backend is not None
    assert backend.realtime_api_key == "sk-global"
    key_lookup.assert_called_once_with("voice-default", manager._runtime_paths)


def test_default_bridge_factory_uses_assigned_profile_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each assigned profile selects its matching media bridge; live media runs in its own process."""

    @dataclass
    class RecordingProcessBridge:
        local_identity: str
        e2ee_enabled: bool

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.ProcessLiveVoiceBridge", RecordingProcessBridge)
    stt = SpeechServiceConfig(
        provider="openai_compatible",
        model="stt",
        host="http://127.0.0.1:9000",
    )
    tts = SpeechServiceConfig(
        provider="openai_compatible",
        model="tts",
        host="http://127.0.0.1:9001",
    )
    config = Config(
        agents={
            "helper": AgentConfig(display_name="Helper"),
            "other": AgentConfig(display_name="Other"),
            "speaker": AgentConfig(display_name="Speaker"),
        },
        models={},
        calls=CallsConfig(
            enabled=True,
            profiles={
                "realtime": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime-custom",
                    credentials_service="openai",
                    voice="marin",
                ),
                "cascaded": CascadedCallProfile(backend="cascaded", stt=stt, tts=tts),
                "live": LiveCallProfile(
                    backend="live",
                    model="gpt-live-1",
                    credentials_service="openai_live",
                    voice="marin",
                ),
            },
            agents={
                "helper": "realtime",
                "other": "cascaded",
                "speaker": "live",
            },
        ),
    )
    realtime_manager, cascaded_manager, live_manager = (
        CallManager(
            agent_name=agent_name,
            config=config,
            client=_client(),
            runtime_paths=test_runtime_paths(tmp_path),
            ssl_verify=True,
            tool_support=object(),  # type: ignore[arg-type]
            get_invited_rooms_by_agent=dict,
            agent_reply_memberships=AgentReplyMembershipIndex(),
            **_admission(ResponseAdmissionGate(), _admission_available),
        )
        for agent_name in ("helper", "other", "speaker")
    )

    realtime_bridge = realtime_manager._bridge_factory("@helper:example.org:BOTDEV", False)
    cascaded_bridge = cascaded_manager._bridge_factory("@other:example.org:BOTDEV", False)
    live_bridge = live_manager._bridge_factory("@speaker:example.org:BOTDEV", False)

    assert isinstance(realtime_bridge, RealtimeVoiceBridge)
    assert isinstance(cascaded_bridge, CascadedVoiceBridge)
    assert live_bridge == RecordingProcessBridge(local_identity="@speaker:example.org:BOTDEV", e2ee_enabled=False)
    assert realtime_manager._call_config.backend == "realtime"
    assert realtime_manager._call_config.model == "gpt-realtime-custom"
    assert realtime_manager._call_config.voice == "marin"
    assert cascaded_manager._call_config.backend == "cascaded"
    assert cascaded_manager._call_config.stt == stt
    assert cascaded_manager._call_config.tts == tts


def test_call_profiles_round_trip_without_inheritance() -> None:
    """Serialization preserves profile assignments without merge semantics."""
    config = Config(
        agents={
            "one": AgentConfig(display_name="One"),
            "two": AgentConfig(display_name="Two"),
        },
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"one": "voice", "two": "voice"},
        ),
    )

    dumped = config.model_dump()
    restored = Config.model_validate(dumped)

    assert dumped["calls"]["agents"] == {"one": "voice", "two": "voice"}
    assert restored.calls.resolve_agent_config("one").voice == "marin"


@pytest.mark.asyncio
async def test_manager_requires_current_room_membership_for_call_roster(tmp_path: Path) -> None:
    """Stale call state from a former room member cannot activate the agent."""
    call_event = _remote_member_event()
    client = _client()
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [call_event, _room_member_event(membership="leave")],
        ROOM_ID,
    )
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
async def test_room_membership_event_removes_stale_call_participant(tmp_path: Path) -> None:
    """A room leave triggers reconciliation even when call state does not change."""
    call_event = _remote_member_event()
    client = _client()
    client.room_get_state.return_value = _state_response(call_event)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    room = _room()
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [call_event, _room_member_event(membership="leave")],
        ROOM_ID,
    )
    member_event = nio.RoomMemberEvent.from_dict(
        {
            "event_id": "$leave",
            "sender": "@alice:example.org",
            "state_key": "@alice:example.org",
            "type": "m.room.member",
            "origin_server_ts": int(time.time() * 1000),
            "content": {"membership": "leave"},
        },
    )
    assert isinstance(member_event, nio.RoomMemberEvent)

    await _deliver(manager, manager.on_room_membership_event(room, member_event))

    assert bridge.closed


@pytest.mark.asyncio
async def test_call_event_floods_share_one_background_state_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cheap call and profile events from a room member cannot hold the room lane or multiply state reads."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_MIN_INTERVAL_S", 60)
    client = _client()
    release_state = asyncio.Event()

    async def slow_state(_room_id: str) -> nio.RoomGetStateResponse:
        await release_state.wait()
        return _state_response()

    client.room_get_state.side_effect = slow_state
    manager = _manager(client, FakeBridge(), tmp_path)
    room = _room()
    notification = nio.UnknownEvent(
        {"event_id": "$ring", "sender": "@mallory:example.org", "origin_server_ts": 1_000},
        RTC_NOTIFICATION_EVENT_TYPE,
    )
    profile_edit = nio.RoomMemberEvent.from_dict(
        {
            "event_id": "$rename",
            "sender": "@mallory:example.org",
            "state_key": "@mallory:example.org",
            "type": "m.room.member",
            "origin_server_ts": 1_000,
            "content": {"membership": "join", "displayname": "Mallory"},
            "unsigned": {"prev_content": {"membership": "join"}},
        },
    )
    assert isinstance(profile_edit, nio.RoomMemberEvent)

    async with asyncio.timeout(1):
        for _ in range(20):
            await manager.on_room_membership_event(room, profile_edit)
            await asyncio.sleep(0)
        client.room_get_state.assert_not_awaited()
        for _ in range(20):
            await manager.on_room_event(room, notification)
            await asyncio.sleep(0)
    assert client.room_get_state.await_count == 1

    release_state.set()
    for _ in range(5):
        await asyncio.sleep(0)
    assert client.room_get_state.await_count == 1
    await manager.shutdown()
    assert manager._reconcile_tasks == {}


@pytest.mark.asyncio
async def test_manager_ignores_unrelated_event_types(tmp_path: Path) -> None:
    """Manager ignores unrelated event types."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    event = nio.UnknownEvent(
        {"event_id": "$e2", "sender": "@alice:example.org", "origin_server_ts": 1_000},
        "io.mindroom.tool_approval_response",
    )

    await _deliver(manager, manager.on_room_event(_room(), event))

    client.room_get_state.assert_not_awaited()
    assert bridge.connected_grant is None


@pytest.mark.asyncio
async def test_manager_ignores_calls_outside_agent_rooms(tmp_path: Path) -> None:
    """Call events in dynamically joined rooms cannot activate this agent."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(room_id="!other:example.org"), _member_unknown_event()))

    client.room_get_state.assert_not_awaited()
    assert bridge.connected_grant is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("backend", ["realtime", "live"])
async def test_manager_rejects_unauthorized_call_members(tmp_path: Path, backend: str) -> None:
    """A participant must pass normal room authorization before the agent joins."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _live_config() if backend == "live" else _config()
    _set_helper_access(config)
    manager = _manager(client, bridge, tmp_path, config)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_rejects_members_denied_by_agent_access(tmp_path: Path) -> None:
    """Per-agent reply permissions also gate whole-call admission."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    _set_helper_access(config, users=["@other:example.org"])
    manager = _manager(client, bridge, tmp_path, config)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None


@pytest.mark.usefixtures("enforce_turn_authorization")
def test_manager_rejects_retired_bot_call_member(tmp_path: Path) -> None:
    """A persisted bot cannot join a call after its agent is removed, even with a reply grant."""
    user_id = "@retired:example.org"
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_account("agent_retired", "retired", None, domain="example.org")
    save_matrix_state(state, runtime_paths)
    config = _config()
    _set_helper_access(config, users=[user_id])
    client = _client()
    room = client.rooms[ROOM_ID] = _room()
    room.add_member(user_id, "Retired", None)
    manager = _manager(client, FakeBridge(), tmp_path, config)

    assert not manager.is_authorized_call_member(user_id, ROOM_ID)


@pytest.mark.asyncio
async def test_manager_accepts_call_member_authorized_by_grant_room(tmp_path: Path) -> None:
    """Conversation membership grants should apply to the central call admission gate."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = ["grant"]
    _set_helper_access(config, members_of_rooms=["grant"])
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("grant", ROOM_ID, "#grant:example.org", "Grant")
    save_matrix_state(state, runtime_paths)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[ROOM_ID])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember("@alice:example.org", None, None)],
        room_id=ROOM_ID,
    )
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, client)
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
    )

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("backend", ["realtime", "live"])
async def test_manager_leaves_active_call_when_cross_room_grant_is_revoked(tmp_path: Path, backend: str) -> None:
    """A grant-room departure must end an active call without another call-room event."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _live_config() if backend == "live" else _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is not None

    _leave_grant_room(memberships, config)
    await manager.reconcile_reply_authorization()

    assert bridge.closed
    assert _call_state(manager).session is None
    assert _call_state(manager).logical_call is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_starts_observed_call_after_grant_snapshot_becomes_ready(tmp_path: Path) -> None:
    """A successful refresh must reconsider a call denied while grants were unready."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = [ROOM_ID, "grant"]
    _set_helper_access(config, members_of_rooms=["grant"])
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("grant", GRANT_ROOM_ID, "#grant:example.org", "Grant")
    save_matrix_state(state, runtime_paths)
    memberships = AgentReplyMembershipIndex()
    memberships.invalidate(config, reason="startup")
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is None

    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[GRANT_ROOM_ID])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember("@alice:example.org", None, None)],
        room_id=GRANT_ROOM_ID,
    )
    await refresh_memberships(memberships, config, runtime_paths, client)
    await manager.reconcile_reply_authorization()

    assert bridge.connected_grant is GRANT


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_starts_observed_call_after_live_grant_join(tmp_path: Path) -> None:
    """A live grant-room join must reconsider a previously denied joined call."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = [ROOM_ID, "grant"]
    _set_helper_access(config, members_of_rooms=["grant"])
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("grant", GRANT_ROOM_ID, "#grant:example.org", "Grant")
    save_matrix_state(state, runtime_paths)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[GRANT_ROOM_ID])
    client.joined_members.return_value = nio.JoinedMembersResponse(members=[], room_id=GRANT_ROOM_ID)
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, client)
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is None

    memberships.apply_member_event(
        config,
        GRANT_ROOM_ID,
        nio.RoomMemberEvent.from_dict(
            {
                "type": "m.room.member",
                "event_id": "$grant-join",
                "sender": "@alice:example.org",
                "state_key": "@alice:example.org",
                "origin_server_ts": 1,
                "content": {"membership": "join"},
                "unsigned": {"prev_content": {"membership": "invite"}},
            },
        ),
        control_user_id=BOT_USER,
    )
    await manager.reconcile_reply_authorization()

    assert bridge.connected_grant is GRANT


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_positive_call_reconciliation_waits_for_admission_and_rechecks_policy(tmp_path: Path) -> None:
    """A call queued behind reload admission must use the replacement policy."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        response_admission_gate=gate,
        wait_for_admission_or_shutdown=wait_for_admission,
    )
    reconcile = asyncio.create_task(manager.reconcile_joined_rooms())
    await asyncio.wait_for(wait_started.wait(), timeout=1)
    client.room_get_state.assert_not_awaited()

    _set_helper_access(config)
    gate.reopen()
    await reconcile

    assert bridge.connected_grant is None
    assert _call_state(manager).session is None


@pytest.mark.asyncio
async def test_full_reconciliation_rereads_room_ownership_after_admission_wait(tmp_path: Path) -> None:
    """An invite another calls agent accepts while a full pass waits for admission must stop the join."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = []
    config.agents["other"] = AgentConfig(display_name="Other")
    config.calls.agents["other"] = config.calls.agents["helper"]
    invited = {"helper": {ROOM_ID}}
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        get_invited_rooms_by_agent=lambda: {agent: set(rooms) for agent, rooms in invited.items()},
        response_admission_gate=gate,
        wait_for_admission_or_shutdown=wait_for_admission,
    )
    reconcile = asyncio.create_task(manager.reconcile_joined_rooms())
    await asyncio.wait_for(wait_started.wait(), timeout=1)

    invited["other"] = {ROOM_ID}
    gate.reopen()
    await reconcile

    client.room_get_state.assert_not_awaited()
    assert bridge.connected_grant is None
    assert not manager.watches(ROOM_ID)


class _BlockingConnectBridge(FakeBridge):
    """Hold the SFU connect step until the test releases it, and count closes."""

    def __init__(self) -> None:
        super().__init__()
        self.connect_started = asyncio.Event()
        self.release_connect = asyncio.Event()
        self.closes = 0

    async def connect(self, grant: SfuGrant) -> None:
        self.connect_started.set()
        await self.release_connect.wait()
        await super().connect(grant)

    async def aclose(self) -> None:
        self.closes += 1
        await super().aclose()


@pytest.mark.asyncio
async def test_call_start_holds_response_admission_through_session_handoff(tmp_path: Path) -> None:
    """A replacement cannot commit while an authorized call start is in flight."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    gate = ResponseAdmissionGate()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        response_admission_gate=gate,
    )

    reconcile = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
    assert not gate.close_if_idle()
    bridge.release_connect.set()
    await reconcile

    assert gate.close_if_idle()
    gate.reopen()


@pytest.mark.asyncio
async def test_active_call_requesters_cover_starting_and_joined_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Activity reporting sees a call from tool materialization until the agent leaves it."""
    tools_started = asyncio.Event()
    release_tools = asyncio.Event()

    async def blocking_tools(**kwargs: object) -> CallAgentTooling:
        tools_started.set()
        await release_tools.wait()
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", blocking_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    manager = _manager(client, bridge, tmp_path)
    assert manager.active_call_requesters == ()

    reconcile = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(tools_started.wait(), timeout=1)
    assert manager.active_call_requesters == ("@alice:example.org",)
    release_tools.set()
    await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
    assert manager.active_call_requesters == ("@alice:example.org",)
    bridge.release_connect.set()
    await reconcile
    assert manager.active_call_requesters == ("@alice:example.org",)

    client.room_get_state.return_value = _state_response(
        {
            "type": CALL_MEMBER_EVENT_TYPE,
            "state_key": membership_state_key("@alice:example.org", "ALICEDEV"),
            "sender": "@alice:example.org",
            "origin_server_ts": 2_000,
            "content": {},
        },
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.closed
    assert manager.active_call_requesters == ()


@pytest.mark.asyncio
async def test_call_admitted_before_forced_replacement_joins_with_published_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call whose state fetch outlives a forced replacement's planning joins only with the published config."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_RETRY_DELAYS_S", (0.0,))
    tool_configs: list[Config] = []
    tools_built = asyncio.Event()

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tool_configs.append(cast("Config", kwargs["config"]))
        tools_built.set()
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    fetch_started = asyncio.Event()
    release_fetch = asyncio.Event()

    async def paused_state(_room_id: str) -> nio.RoomGetStateResponse:
        fetch_started.set()
        await release_fetch.wait()
        return _state_response(_remote_member_event())

    client = _client()
    client.room_get_state.side_effect = paused_state
    gate = ResponseAdmissionGate()
    manager = _manager(client, FakeBridge(), tmp_path, response_admission_gate=gate)

    reconcile = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(fetch_started.wait(), timeout=1)
    gate.close()
    assert manager.active_call_requesters == ()
    release_fetch.set()
    await reconcile
    assert tool_configs == []

    published_config = _config()
    manager.update_config(published_config)
    gate.reopen()
    await asyncio.wait_for(tools_built.wait(), timeout=1)

    assert len(tool_configs) == 1
    assert tool_configs[0] is published_config
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_reply_revocation_stops_call_while_admission_is_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Revocation never waits for admission; the origin write-back does, and runs once admission reopens."""
    post, access = _patch_call_writeback(monkeypatch)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    gate = ResponseAdmissionGate()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        tool_support=_origin_tool_support(),
        agent_reply_memberships=memberships,
        response_admission_gate=gate,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is GRANT
    _record_two_minute_exchange(bridge)
    assert gate.close_if_idle()

    _leave_grant_room(memberships, config)
    await asyncio.wait_for(manager.revoke_reply_authorization(), timeout=1)

    assert bridge.closed
    assert gate.closed
    access.assert_not_awaited()
    post.assert_not_awaited()
    gate.reopen()
    await asyncio.wait_for(_drain_background_tasks(manager), timeout=1)
    access.assert_awaited_once()
    post.assert_awaited_once()
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("replace_call", [False, True], ids=["same-call", "replacement"])
async def test_reply_denial_fences_before_room_lock_without_revoking_a_replacement(
    tmp_path: Path,
    replace_call: bool,
) -> None:
    """Only a denied call is fenced, and its waiting cleanup cannot touch the next authorized call."""
    client, room, bridge, successor = _client(), _room(), FakeBridge(), FakeBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    bridges = iter((bridge, successor))
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
        bridge_factory=lambda *_args: next(bridges),
    )
    await _reconcile_roster(manager, client, room, _remote_member_event())
    watched = _call_state(manager)
    original, session = watched.logical_call, watched.session
    assert original is not None
    assert session is not None
    fence = MagicMock()
    session.deps.begin_bridge_close = fence
    revoking: asyncio.Task[None] | None = None
    try:
        async with manager._locks.setdefault(ROOM_ID, asyncio.Lock()):
            await asyncio.wait_for(manager.revoke_reply_authorization(), 3)
            fence.assert_not_called()
            _leave_grant_room(memberships, config)
            assert not manager.is_authorized_call_member(original.requester_id, ROOM_ID)
            revoking = asyncio.create_task(manager.revoke_reply_authorization())
            await _wait_until(lambda: original.join_block == "terminal")
            assert not bridge.closed
            assert not revoking.done()
            if replace_call:
                requester = "@bob:example.org"
                _set_helper_access(config, users=[requester])
                await manager._apply_reconciled_members(
                    room,
                    watched,
                    [_member(requester, "BOB")],
                    agent_call_events=(),
                    joined_user_ids={BOT_USER, requester},
                )
                assert watched.logical_call is not original
                assert watched.session is not None
                assert watched.session.deps.bridge is successor
            else:
                fence.assert_called_once_with()
    finally:
        if revoking is not None:
            await asyncio.wait_for(revoking, 5)

    assert bridge.closed
    if replace_call:
        assert watched.session is not None
        assert watched.session.deps.bridge is successor
        assert not successor.closed
    else:
        assert watched.session is None
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_reply_revocation_cancels_an_inflight_call_start(tmp_path: Path) -> None:
    """A grant-room departure must not wait for voice-agent startup to finish."""

    class StartingBridge(FakeBridge):
        def __init__(self) -> None:
            super().__init__()
            self.agent_starting = asyncio.Event()
            self.release_agent = asyncio.Event()

        async def start_agent(self, options: CallVoiceAgentOptions) -> None:
            self.agent_options = options
            self.agent_starting.set()
            await self.release_agent.wait()

    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = StartingBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        agent_reply_memberships=memberships,
    )

    join_task = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(bridge.agent_starting.wait(), timeout=1)
    _leave_grant_room(memberships, config)

    try:
        await asyncio.wait_for(manager.revoke_reply_authorization(), timeout=1)
    finally:
        bridge.release_agent.set()
        await join_task

    assert bridge.closed
    assert _call_state(manager).session is None
    assert _call_state(manager).logical_call is None


class _BlockedAgentBuild:
    """A call agent build that waits until the test releases it, recording cancellation.

    With ``drains``, a cancelled build still runs until released, as the real agent cache
    finishes a build it accepted before the cancellation goes on.
    """

    def __init__(self, *, drains: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.drains = drains

    async def build_call_tools(self, **kwargs: object) -> CallAgentTooling:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.drains:
                await self.release.wait()
            raise
        return CallAgentTooling(
            tools=(),
            instructions="You are Helper.",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )


@pytest.mark.asyncio
async def test_live_agent_is_prepared_while_the_session_joins_the_call_media(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The agent and its live instructions are built while the SFU connect is in flight, not after the keys."""
    prompt_built = asyncio.Event()

    async def get_system_prompt() -> str:
        prompt_built.set()
        return "You are Helper."

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("answer")),
            get_system_prompt=get_system_prompt,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    manager = _manager(client, bridge, tmp_path, _live_config())

    with capture_logs() as logs:
        join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
        await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
        await asyncio.wait_for(prompt_built.wait(), timeout=1)
        assert bridge.agent_options is None
        bridge.release_connect.set()
        await join

    options = bridge.agent_options
    assert isinstance(options, LiveVoiceAgentOptions)
    assert (await options.get_instructions()).startswith("You are Helper.")
    [timing] = [log for log in logs if log["event"] == "call_join_timing"]
    stages = ("service_resolved", "agent_prepared", "sfu_granted", "sfu_connected", "membership_published")
    assert all(timing[f"{stage}_ms"] <= timing["agent_started_ms"] for stage in stages)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_agent_failure_during_the_sfu_connect_ends_the_join_before_its_membership(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An agent that cannot be materialized stops the media join it ran beside before the agent shows in the call."""
    build_failed = asyncio.Event()

    async def fail_tools(**_kwargs: object) -> CallAgentTooling:
        build_failed.set()
        msg = "prompt failed"
        raise ValueError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fail_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    manager = _manager(client, bridge, tmp_path)

    join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
    await asyncio.wait_for(build_failed.wait(), timeout=1)
    bridge.release_connect.set()
    await join

    assert bridge.closes == 1
    assert bridge.agent_options is None
    # Only the leave's empty membership is written: the agent never joined the call's roster.
    assert [call.args[2] for call in client.room_put_state.await_args_list] == [{}]
    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).logical_call is not None
    assert _call_state(manager).logical_call.join_block is not None


@pytest.mark.asyncio
async def test_media_join_failure_cancels_the_agent_build_and_retries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed SFU grant cancels the agent build running beside it, closes the bridge, and retries the join."""
    build = _BlockedAgentBuild()

    async def offline_grant(*_args: object, **_kwargs: object) -> SfuGrant:
        await build.started.wait()
        msg = "authorization service offline"
        raise httpx.ConnectError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", build.build_call_tools)
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", offline_grant)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await asyncio.wait_for(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())), timeout=1)

    await asyncio.wait_for(build.cancelled.wait(), timeout=1)
    assert bridge.closed
    assert bridge.connected_grant is None
    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_reply_revocation_cancels_the_agent_build_of_a_starting_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Revocation does not wait for a call's agent build: it cancels the build and leaves the joined media."""
    build = _BlockedAgentBuild()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", build.build_call_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(client, bridge, tmp_path, config, agent_reply_memberships=memberships)

    join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(build.started.wait(), timeout=1)
    _leave_grant_room(memberships, config)
    try:
        await asyncio.wait_for(manager.revoke_reply_authorization(), timeout=1)
    finally:
        build.release.set()
        await join

    assert build.cancelled.is_set()
    assert bridge.closed
    assert bridge.agent_options is None
    assert _call_state(manager).session is None
    assert _call_state(manager).logical_call is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_revocation_leaves_the_media_before_a_draining_agent_build_finishes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A revoked call whose media already joined leaves it at once, and its start ends only once the build has."""
    build = _BlockedAgentBuild(drains=True)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", build.build_call_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(client, bridge, tmp_path, config, agent_reply_memberships=memberships)

    join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(build.started.wait(), timeout=1)
    await _wait_until(lambda: bridge.connected_grant is not None)
    _leave_grant_room(memberships, config)
    revoke = asyncio.create_task(manager.revoke_reply_authorization())
    try:
        await asyncio.wait_for(build.cancelled.wait(), timeout=1)
        await _wait_until(lambda: bridge.closed)
        assert not revoke.done()
    finally:
        build.release.set()
    await asyncio.wait_for(revoke, timeout=1)
    await join

    assert bridge.agent_options is None
    assert _call_state(manager).session is None
    assert _call_state(manager).logical_call is None


@pytest.mark.asyncio
async def test_shutdown_waits_for_the_agent_build_of_a_failed_join(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A join whose media failed closes it at once, and shutdown returns only after its agent build drained."""
    build = _BlockedAgentBuild(drains=True)

    async def offline_grant(*_args: object, **_kwargs: object) -> SfuGrant:
        await build.started.wait()
        msg = "authorization service offline"
        raise httpx.ConnectError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", build.build_call_tools)
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", offline_grant)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(build.cancelled.wait(), timeout=1)
    await _wait_until(lambda: bridge.closed)
    shutdown = asyncio.create_task(manager.shutdown())
    try:
        for _ in range(20):
            await asyncio.sleep(0)
        assert not join.done()
        assert not shutdown.done()
    finally:
        build.release.set()
    await asyncio.wait_for(shutdown, timeout=1)
    await asyncio.gather(join, return_exceptions=True)


@pytest.mark.asyncio
async def test_agent_that_failed_before_a_media_error_is_skipped_not_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A media failure after the agent's preparation already failed does not turn the unstartable call into a retry."""
    build_failed = asyncio.Event()

    async def fail_tools(**_kwargs: object) -> CallAgentTooling:
        build_failed.set()
        msg = "prompt failed"
        raise ValueError(msg)

    async def grant_after_the_failure(*_args: object, **_kwargs: object) -> SfuGrant:
        await build_failed.wait()
        await asyncio.sleep(0)
        msg = "authorization service offline"
        raise httpx.ConnectError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fail_tools)
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", grant_after_the_failure)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await asyncio.wait_for(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())), timeout=1)
    await _wait_until(lambda: bridge.closed)
    await _wait_until(
        lambda: (
            _call_state(manager).logical_call is not None and _call_state(manager).logical_call.join_block is not None
        ),
    )

    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    await manager.shutdown()


@dataclass
class _ManagerBot:
    """A fleet member whose call work runs on a real call manager, as `AgentBot` runs it."""

    manager: CallManager
    tasks: list[asyncio.Task[None]] = field(default_factory=list)

    def schedule_pending_invite_reconciliation(self) -> None:
        return None

    def personal_room_reply_memberships_published(self, live_join: tuple[str, str] | None = None) -> None:
        """Ignore personal-room onboarding in this fake."""

    async def revoke_reply_authorized_calls(self) -> None:
        await self.manager.revoke_reply_authorization()

    def schedule_reply_authorized_call_reconciliation(self) -> None:
        self.tasks.append(asyncio.create_task(self.manager.reconcile_reply_authorization()))

    def schedule_reply_authorized_call_revocation(self) -> None:
        self.tasks.append(asyncio.create_task(self.manager.revoke_reply_authorization()))

    async def settle(self) -> None:
        while self.tasks:
            await self.tasks.pop(0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_call_a_ready_grant_room_allows_restarts_after_each_loss_of_authority(tmp_path: Path) -> None:
    """Each loss of authority ends the call, and the next refresh starts it again without waiting out a backoff.

    A second grant room the router has not joined keeps a refresh owed and makes every refresh back off.
    """
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridges: list[FakeBridge] = []
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path, unqueryable_room=True)
    manager = _manager(
        client,
        FakeBridge(),
        tmp_path,
        config,
        agent_reply_memberships=memberships,
        bridge_factory=_bridge_per_session(bridges),
    )
    bot = _ManagerBot(manager)
    membership_sync = AgentReplyMembershipSync(memberships, lambda: [bot])

    async def refresh() -> None:
        await refresh_memberships(memberships, config, test_runtime_paths(tmp_path), client)
        await membership_sync.apply_grant_change()

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    for restarts in (1, 2):
        membership_sync.invalidate(config, reason="sync_loop_started")
        await bot.settle()
        assert all(bridge.closed for bridge in bridges)
        assert _call_state(manager).session is None

        await membership_sync.refresh_if_needed(config, refresh)
        await bot.settle()

        assert memberships.needs_refresh(config)
        assert len(bridges) == restarts + 1
        assert bridges[-1].connected_grant is not None
        assert not bridges[-1].closed
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_refresh_a_new_loss_of_authority_overtook_starts_no_call(tmp_path: Path) -> None:
    """A refresh's call reconciliation still runs after a gap reopened, and finds the caller's grant unready."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridges: list[FakeBridge] = []
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(
        client,
        FakeBridge(),
        tmp_path,
        config,
        agent_reply_memberships=memberships,
        bridge_factory=_bridge_per_session(bridges),
    )
    bot = _ManagerBot(manager)
    membership_sync = AgentReplyMembershipSync(memberships, lambda: [bot])
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    membership_sync.invalidate(config, reason="sync_loop_started")
    await bot.settle()

    await refresh_memberships(memberships, config, test_runtime_paths(tmp_path), client)
    membership_sync.invalidate(config, reason="uncertain_sync_response")
    state_reads = client.room_get_state.await_count
    await membership_sync.apply_grant_change()
    await bot.settle()

    assert client.room_get_state.await_count > state_reads
    assert len(bridges) == 1
    assert bridges[0].closed
    assert _call_state(manager).session is None
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("starting", [False, True])
async def test_a_batch_of_loss_records_ends_a_denied_call_once(tmp_path: Path, *, starting: bool) -> None:
    """Every loss record in one batch revokes; the denied call, joined or still starting, is torn down once."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    config = _config()
    memberships = await _grant_room_memberships(config, client, tmp_path)
    manager = _manager(client, bridge, tmp_path, config, agent_reply_memberships=memberships)
    bot = _ManagerBot(manager)
    membership_sync = AgentReplyMembershipSync(memberships, lambda: [bot])
    # Only an account whose receive loop has caught up observes rooms, so only its lost history revokes.
    membership_sync.observer_loop_started(config, BOT_USER)
    membership_sync.observer_frame_settled(BOT_USER)
    call = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
    if not starting:
        bridge.release_connect.set()
        await call
        assert _call_state(manager).session is not None

    for _ in range(3):
        membership_sync.pre_admit_ingestion(
            config,
            test_runtime_paths(tmp_path),
            IngestionRecordAdmission(disposition=IngestionRecordDisposition.HISTORY_LOSS, room_id=ROOM_ID),
            None,
            observer_user_id=BOT_USER,
        )
    assert len(bot.tasks) == 3
    await bot.settle()
    bridge.release_connect.set()
    await call

    assert bridge.closes == 1
    assert _call_state(manager).session is None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_uses_reloaded_call_profile_on_next_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An idle call manager picks up an edited live profile on the next call without restarting."""
    tooling_kwargs: dict[str, object] = {}

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tooling_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="",
            responder=AsyncMock(return_value=CallAgentResponse("ok")),
            get_system_prompt=AsyncMock(return_value="System prompt."),
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda service, _paths: "sk-live" if service == "openai_live" else None,
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, _live_config(agent_model="old-model"))

    reloaded = _live_config(agent_model="local")
    reloaded.calls.profiles["live"].voice = "cedar"
    manager.update_config(reloaded)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    options = bridge.agent_options
    assert isinstance(options, LiveVoiceAgentOptions)
    assert options.voice == "cedar"
    assert tooling_kwargs["active_model_name"] == "local"
    assert tooling_kwargs["config"] is reloaded
    await manager.shutdown()


@pytest.mark.asyncio
async def test_update_config_retries_waiting_caller_after_missing_credential_is_fixed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fixing a broken call credential retries a waiting caller blocked by the earlier config failure."""
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda service, _paths: "sk-openai" if service == "openai" else None,
    )
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, _config(credentials_service="missing"))

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    logical_call = _call_state(manager).logical_call
    assert logical_call is not None
    assert logical_call.join_block == "config"
    assert bridge.connected_grant is None

    # A reload with the credential still missing fails and blocks as a config failure again.
    still_missing = _config(credentials_service="missing")
    still_missing.agents["helper"].display_name = "Helper Renamed"
    manager.update_config(still_missing)
    await asyncio.gather(*list(manager._background_tasks))
    assert bridge.connected_grant is None
    assert logical_call.join_block == "config"

    # Fixing the credential clears the config block and connects the still-waiting caller.
    manager.update_config(_config(credentials_service="openai"))
    await asyncio.gather(*list(manager._background_tasks))
    while tasks := tuple(manager._reconcile_tasks.values()):
        await asyncio.gather(*tasks)

    assert bridge.connected_grant is not None
    assert _call_state(manager).session is not None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_update_config_does_not_reopen_deliberately_ended_session(tmp_path: Path) -> None:
    """Editing a call profile must not reopen a call session that ended non-retryably."""
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridges: list[FakeBridge] = []
    manager = _manager(client, FakeBridge(), tmp_path, _config(), bridge_factory=_bridge_per_session(bridges))

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert len(bridges) == 1
    assert bridges[0].connected_grant is not None
    assert bridges[0].agent_options is not None
    assert bridges[0].agent_options.on_session_terminated is not None

    bridges[0].agent_options.on_session_terminated(False)
    await asyncio.gather(*list(manager._background_tasks))
    logical_call = _call_state(manager).logical_call
    assert bridges[0].closed
    assert _call_state(manager).session is None
    assert logical_call is not None
    assert logical_call.join_block == "terminal"

    reloaded = _config()
    reloaded.calls.profiles["realtime"].voice = "cedar"
    manager.update_config(reloaded)
    await asyncio.gather(*list(manager._background_tasks))
    while tasks := tuple(manager._reconcile_tasks.values()):
        await asyncio.gather(*tasks)

    assert len(bridges) == 1
    assert _call_state(manager).session is None
    assert logical_call.join_block == "terminal"
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_uses_reloaded_reply_policy(tmp_path: Path) -> None:
    """Authorization-only reloads must replace the call manager's live config."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    initial_config = _config()
    _set_helper_access(initial_config, users=["@other:example.org"])
    manager = _manager(client, bridge, tmp_path, initial_config)
    reloaded_config = _config()

    manager.update_config(reloaded_config)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_rechecks_active_call_after_reply_policy_reload(tmp_path: Path) -> None:
    """Removing a static reply grant must end an already active call immediately."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    initial_config = _config()
    manager = _manager(client, bridge, tmp_path, initial_config)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is not None

    reloaded_config = _config()
    _set_helper_access(reloaded_config, users=["@other:example.org"])
    manager.update_config(reloaded_config)
    for _ in range(10):
        if bridge.closed:
            break
        await asyncio.sleep(0)

    assert bridge.closed
    assert _call_state(manager).session is None


@pytest.mark.asyncio
async def test_reply_recheck_does_not_clear_state_after_tracked_call_already_ended(tmp_path: Path) -> None:
    """A stale recheck task must not disturb state created after its call ended."""
    manager = _manager(_client(), FakeBridge(), tmp_path)
    expiry = MagicMock(spec=asyncio.TimerHandle)
    pending_key = _PendingFrameKey(
        ReceivedFrameKey(
            user_id="@alice:example.org",
            claimed_device_id="ALICEDEV",
            key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
            key_index=0,
            received_at_ms=0,
        ),
        _frame_key_event(),
    )
    pending_keys = {("@alice:example.org", "ALICEDEV", 0): pending_key}
    manager._rooms[ROOM_ID] = _RoomCall(_room(), pending_keys=dict(pending_keys), expiry_handle=expiry)

    await manager._reconcile_room_reply_authorization(ROOM_ID)

    assert _call_state(manager).pending_keys == pending_keys
    assert _call_state(manager).expiry_handle is expiry
    expiry.cancel.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization", "deliver_frame_keys")
async def test_reply_revocation_drops_keys_queued_for_the_revoked_call(tmp_path: Path) -> None:
    """Keys queued while a revoked call ran never reach the next call."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridges: list[FakeBridge] = []
    config = _config()
    manager = _manager(client, FakeBridge(), tmp_path, config, bridge_factory=_bridge_per_session(bridges))
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    await _deliver(manager, manager.on_to_device_event(_frame_key_event(device_id="ALICESECOND")))
    assert _call_state(manager).pending_keys

    _set_helper_access(config, users=["@other:example.org"])
    await manager.revoke_reply_authorization()
    _set_helper_access(config, users=["@alice:example.org"])
    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _remote_member_event(device="ALICESECOND"),
    )
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    assert len(bridges) == 2
    assert bridges[0].closed
    assert bridges[1].connected_grant == GRANT
    assert ("@alice:example.org:ALICESECOND", b"A" * 16, 2) not in bridges[1].frame_keys
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_leaves_call_when_room_call_empties(tmp_path: Path) -> None:
    """Manager leaves call when room call empties."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is not None

    empty_leave_event = {
        "type": CALL_MEMBER_EVENT_TYPE,
        "state_key": membership_state_key("@alice:example.org", "ALICEDEV"),
        "sender": "@alice:example.org",
        "origin_server_ts": 2_000,
        "content": {},
    }
    client.room_get_state.return_value = _state_response(empty_leave_event)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.closed
    # The bot cleared its own membership state event on leave.
    final_args, final_kwargs = client.room_put_state.await_args_list[-1]
    assert final_args[2] == {}
    assert final_kwargs["state_key"] == membership_state_key(BOT_USER, BOT_DEVICE)


@pytest.mark.asyncio
async def test_manager_leaves_when_a_denied_member_joins(tmp_path: Path) -> None:
    """An active agent leaves rather than sharing a call with a denied participant."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _remote_member_event(user="@mallory:example.org", device="MALLORYDEV"),
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.closed


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_leaves_when_second_authorized_user_joins(tmp_path: Path) -> None:
    """Mixed speakers cannot share one requester identity for tool calls."""
    config = _config()
    assert config.agents["helper"].access is not None
    config.agents["helper"].access.users.append("@bob:example.org")
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config)
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _remote_member_event(user="@bob:example.org", device="BOBDEV"),
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.closed
    assert _call_state(manager).session is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_manager_restarts_when_sole_requester_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A direct caller replacement cannot inherit the previous requester's tools."""
    requesters: list[str] = []

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        requesters.append(str(kwargs["requester_id"]))
        return CallAgentTooling(
            tools=(),
            instructions="You are Helper.",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    config = _config()
    assert config.agents["helper"].access is not None
    config.agents["helper"].access.users.append("@bob:example.org")
    client = _client()
    alice_bridge = FakeBridge()
    bob_bridge = FakeBridge()
    bridges = iter((alice_bridge, bob_bridge))
    manager = _manager(client, alice_bridge, tmp_path, config, bridge_factory=lambda _identity, _e2ee: next(bridges))
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    client.room_get_state.return_value = _state_response(
        _remote_member_event(user="@bob:example.org", device="BOBDEV"),
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert requesters == ["@alice:example.org", "@bob:example.org"]
    assert alice_bridge.closed
    assert bob_bridge.connected_grant is GRANT
    assert not bob_bridge.closed
    session = _call_state(manager).session
    assert session is not None
    assert session.requester_id == "@bob:example.org"
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_reconciles_active_calls_after_sync(tmp_path: Path) -> None:
    """Initial full-state calls are discovered even without a timeline event."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await manager.reconcile_joined_rooms()

    assert bridge.connected_grant is GRANT


@pytest.mark.asyncio
async def test_manager_reconciles_only_requested_joined_rooms(tmp_path: Path) -> None:
    """A scoped pass must not refresh an unrelated configured call room."""
    other_room_id = "!other-call:example.org"
    config = _config()
    config.agents["helper"].rooms.append(other_room_id)
    client = _client()
    client.rooms = {
        ROOM_ID: _room(),
        other_room_id: _room(room_id=other_room_id),
    }
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM_ID)
    manager = _manager(client, FakeBridge(), tmp_path, config)

    await manager.reconcile_joined_rooms({ROOM_ID})

    assert [request.args[0] for request in client.room_get_state.await_args_list] == [ROOM_ID]


@pytest.mark.asyncio
async def test_manager_explicit_empty_reconciliation_scope_does_no_work(tmp_path: Path) -> None:
    """An empty scoped pass is distinct from a full startup pass."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    manager = _manager(client, FakeBridge(), tmp_path)

    await manager.reconcile_joined_rooms(set())

    client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_manager_full_reconciliation_visits_every_configured_room(tmp_path: Path) -> None:
    """The no-argument startup path must retain whole-account discovery."""
    other_room_id = "!other-call:example.org"
    config = _config()
    config.agents["helper"].rooms.append(other_room_id)
    client = _client()
    client.rooms = {
        ROOM_ID: _room(),
        other_room_id: _room(room_id=other_room_id),
    }
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM_ID)
    manager = _manager(client, FakeBridge(), tmp_path, config)

    await manager.reconcile_joined_rooms()

    assert {request.args[0] for request in client.room_get_state.await_args_list} == {ROOM_ID, other_room_id}


@pytest.mark.asyncio
async def test_manager_full_reconciliation_reads_room_ownership_once_per_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A full pass reads room ownership once for every joined room, and again only inside each owned room's lock."""
    other_room_id = "!other-call:example.org"
    unrelated_room_id = "!unrelated:example.org"
    config = _config()
    config.agents["helper"].rooms.append(other_room_id)
    client = _client()
    client.rooms = {
        ROOM_ID: _room(),
        other_room_id: _room(room_id=other_room_id),
        unrelated_room_id: _room(room_id=unrelated_room_id),
    }
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM_ID)
    invited_reads: list[None] = []
    personal_reads: list[str] = []

    def read_invited_rooms() -> dict[str, set[str]]:
        invited_reads.append(None)
        return {}

    def read_personal_rooms(_runtime_paths: RuntimePaths, agent_name: str) -> frozenset[str]:
        personal_reads.append(agent_name)
        return frozenset()

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.personal_room_ids", read_personal_rooms)
    manager = _manager(client, FakeBridge(), tmp_path, config, get_invited_rooms_by_agent=read_invited_rooms)

    await manager.reconcile_joined_rooms()

    assert {request.args[0] for request in client.room_get_state.await_args_list} == {ROOM_ID, other_room_id}
    # One read for the pass, then one per owned room inside its lock.
    assert len(invited_reads) == 3
    assert personal_reads == ["helper"] * 3


@pytest.mark.asyncio
async def test_scoped_reconciliation_does_not_join_after_room_leave(tmp_path: Path) -> None:
    """A departure while admission is closed must fence an in-flight scoped pass."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    bridge = FakeBridge()
    gate = ResponseAdmissionGate()
    assert gate.close_if_idle()
    wait_started = asyncio.Event()

    async def wait_for_admission() -> bool:
        wait_started.set()
        await gate.wait_until_open()
        return True

    manager = _manager(
        client,
        bridge,
        tmp_path,
        response_admission_gate=gate,
        wait_for_admission_or_shutdown=wait_for_admission,
    )
    reconcile = asyncio.create_task(manager.reconcile_joined_rooms({ROOM_ID}))
    await asyncio.wait_for(wait_started.wait(), timeout=1)

    await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID})
    gate.reopen()
    await reconcile

    client.room_get_state.assert_not_awaited()
    assert bridge.connected_grant is None
    assert _call_state(manager).session is None


@pytest.mark.asyncio
async def test_manager_skips_join_without_openai_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Manager skips join without openai key."""
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", lambda _service, _paths: None)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
async def test_manager_reads_key_from_configured_credentials_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Voice calls use their selected dashboard-backed credential service."""
    requested_services: list[str] = []

    def fake_api_key(service: str, _paths: object) -> str:
        requested_services.append(service)
        return "sk-dashboard"

    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", fake_api_key)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert requested_services == ["openai"]
    assert bridge.agent_options is not None
    assert bridge.agent_options.api_key == "sk-dashboard"


@pytest.mark.asyncio
async def test_manager_handles_missing_device_id_as_a_join_failure(tmp_path: Path) -> None:
    """A not-yet-initialized Matrix client must not crash the event callback."""
    client = _client()
    client.device_id = None
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
async def test_manager_shutdown_stops_sessions(tmp_path: Path) -> None:
    """Manager shutdown stops sessions."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    await manager.shutdown()

    assert bridge.closed
    # Events after shutdown must not start new sessions.
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.frame_keys == []


@pytest.mark.asyncio
async def test_generation_shutdown_refuses_new_call_joins_but_allows_teardown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An open replacement gate lets a call end and post its transcript, but not start another."""
    post, _ = _patch_call_writeback(monkeypatch)
    config = _config()
    generation = BotRuntimeState(_MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config))
    client = _client()
    bridge = FakeBridge()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        tool_support=_origin_tool_support(),
        response_admission_gate=generation.response_admission_gate,
        wait_for_admission_or_shutdown=generation.wait_for_admission_or_shutdown,
        is_accepting_work=lambda: generation.accepting_work,
    )
    await _reconcile_roster(manager, client, _room(), _remote_member_event(), _agent_call_state_event())
    assert bridge.connected_grant is GRANT

    generation.begin_process_shutdown()
    assert not generation.response_admission_gate.closed
    await _talk_then_hang_up(manager, client, bridge)
    assert bridge.closed
    post.assert_awaited_once()

    await _reconcile_roster(manager, client, _room(), _remote_member_event())
    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["realtime", "cascaded"])
async def test_bot_departure_ends_active_rtc_call_during_early_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
) -> None:
    """A durable bot departure drains the legacy bridge before the owner's final shutdown."""
    post, _ = _patch_call_writeback(monkeypatch)
    client, room, bridge = _client(), _room(), FakeBridge()
    client.rooms[ROOM_ID] = room
    config = _config() if backend == "realtime" else _cascaded_config()
    manager = _manager(client, bridge, tmp_path, config, tool_support=_origin_tool_support())
    await _reconcile_roster(manager, client, room, _remote_member_event(), _agent_call_state_event())
    _record_two_minute_exchange(bridge)
    assert manager.live_call(ROOM_ID) is not None
    client.room_put_state.reset_mock()
    client.room_get_state.reset_mock()

    try:
        manager.begin_shutdown()
        assert not bridge.closed
        await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID})
        assert bridge.closed
        assert manager.live_call(ROOM_ID) is None
        assert not manager.watches(ROOM_ID)

        await manager.on_sync_room_membership(joined_room_ids={ROOM_ID}, left_room_ids=set())
        await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
        client.room_get_state.assert_not_awaited()
        assert not manager.watches(ROOM_ID)
        await _drain_background_tasks(manager)
        post.assert_not_awaited()
    finally:
        await manager.shutdown()

    assert bridge.close_count == 1
    assert [write.args[2] for write in client.room_put_state.await_args_list] == [{}]


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [True, False], ids=["shutdown", "same-room-rejoin"])
async def test_cancelled_departure_keeps_call_stop_owned(  # noqa: PLR0915 - one detach, shutdown and rejoin lifecycle
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    terminal: bool,
) -> None:
    """A cancelled departure cannot strand cleanup or let an old clear clobber a new session."""
    client, room = _client(), _room()
    client.rooms[ROOM_ID] = room
    old_bridge, replacement = FakeBridge(), FakeBridge()
    bridges = iter((old_bridge, replacement))
    manager = _manager(client, old_bridge, tmp_path, bridge_factory=lambda *_: next(bridges))
    await _reconcile_roster(manager, client, room, _remote_member_event(), _agent_call_state_event())
    old = _call_state(manager).session
    assert old is not None
    finalizing, release_finalize = asyncio.Event(), asyncio.Event()
    on_stopped = old.deps.on_stopped
    assert on_stopped is not None

    async def finish() -> None:
        finalizing.set()
        await release_finalize.wait()
        await on_stopped()

    finalize = AsyncMock(side_effect=finish)
    monkeypatch.setattr(old.deps, "on_stopped", finalize)
    entered, release = asyncio.Event(), asyncio.Event()
    writes: list[dict] = []

    async def room_put_state(_room: str, _kind: str, content: dict, **_kwargs: object) -> nio.RoomPutStateResponse:
        if not content:
            entered.set()
            await release.wait()
        writes.append(content)
        return nio.RoomPutStateResponse("$put", ROOM_ID)

    client.room_put_state.side_effect = room_put_state
    if terminal:
        manager.begin_shutdown()
    departure = asyncio.create_task(manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={ROOM_ID}))
    shutdown: asyncio.Task[None] | None = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await _until(lambda: not manager.watches(ROOM_ID))
        departure.cancel()
        with pytest.raises(asyncio.CancelledError):
            await departure
        assert old_bridge.closed
        finalize.assert_not_awaited()
        if terminal:
            shutdown = asyncio.create_task(manager.shutdown())
            done, _ = await asyncio.wait({shutdown}, timeout=0.05)
            assert not done, "shutdown returned while detached cleanup still owned the client"
        else:
            await manager.on_sync_room_membership(joined_room_ids={ROOM_ID}, left_room_ids=set())
            await _reconcile_roster(manager, client, room, _remote_member_event(), _agent_call_state_event())
            assert replacement.connected_grant is None
            assert writes == []
        release.set()
        await asyncio.wait_for(finalizing.wait(), timeout=2)
        if shutdown is not None:
            assert not shutdown.done()
        release_finalize.set()
        if shutdown is not None:
            await asyncio.wait_for(shutdown, timeout=2)
        else:
            await _until(lambda: replacement.connected_grant is GRANT and len(writes) >= 2)
            assert not writes[0]
            assert writes[1]
        finalize.assert_awaited_once()
        assert old_bridge.close_count == 1
    finally:
        release.set()
        release_finalize.set()
        await asyncio.gather(departure, return_exceptions=True)
        await old.stop()
        if shutdown is not None:
            await shutdown
        await manager.shutdown()


@pytest.mark.asyncio
async def test_caller_ban_during_api_drain_cannot_leave_legacy_rtc_media_running(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Terminal RTC closes before final owner shutdown even if Matrix cannot clear our membership yet."""
    post, _ = _patch_call_writeback(monkeypatch)
    client, room, bridge = _client(), _room(), FakeBridge()
    client.rooms[ROOM_ID] = room
    caller = "@alice:example.org"
    room.add_member(caller, "Alice", None)
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())
    await _reconcile_roster(manager, client, room, _remote_member_event(), _agent_call_state_event())
    transcript = _record_two_minute_exchange(bridge)
    finalize = AsyncMock(wraps=transcript.finalize)
    monkeypatch.setattr(transcript, "finalize", finalize)
    client.room_get_state.reset_mock()
    client.room_put_state.reset_mock()
    release_clear = asyncio.Event()

    async def stalled_clear(*_args: object, **_kwargs: object) -> None:
        await release_clear.wait()

    client.room_put_state.side_effect = stalled_clear
    ban = nio.RoomMemberEvent.from_dict(
        {
            **_room_member_event(caller, "ban"),
            "event_id": "$ban",
            "sender": BOT_USER,
            "unsigned": {"prev_content": {"membership": "join"}},
        },
    )
    assert isinstance(ban, nio.RoomMemberEvent)
    shutdown = None
    try:
        manager.begin_shutdown()  # The owner has fenced calls, but the API is still draining.
        room.remove_member(caller)
        await manager.on_room_membership_event(room, ban)
        await manager.on_room_event(room, _member_unknown_event())
        await _wait_until(lambda: bridge.closed and client.room_put_state.await_count == 1)
        assert manager.watches(ROOM_ID)
        finalize.assert_not_awaited()

        shutdown = asyncio.create_task(manager.shutdown())
        await _wait_until(lambda: not manager.watches(ROOM_ID))
        assert not shutdown.done()
    finally:
        release_clear.set()
        await asyncio.wait_for(shutdown if shutdown is not None else manager.shutdown(), 2)

    finalize.assert_awaited_once()
    assert bridge.close_count == 1
    assert [write.args[2] for write in client.room_put_state.await_args_list] == [{}]
    client.room_get_state.assert_not_awaited()
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_terminal_fence_closes_a_bridge_whose_start_never_entered(tmp_path: Path) -> None:
    """A tracked start cancelled before its first step still owns an allocated bridge."""
    client, room, bridge = _client(), _room(), FakeBridge()

    def allocate_bridge(_identity: str, _e2ee: bool) -> FakeBridge:
        asyncio.get_running_loop().call_soon(manager.begin_shutdown)
        return bridge

    manager = _manager(client, bridge, tmp_path, bridge_factory=allocate_bridge)
    try:
        await _reconcile_roster(manager, client, room, _remote_member_event())
        assert bridge.closed
        assert bridge.participant_rosters == []  # The start coroutine never entered.
        assert bridge.agent_options is None
        assert _call_state(manager).current_session is None
    finally:
        await manager.shutdown()

    assert bridge.close_count == 1
    assert [write.args[2] for write in client.room_put_state.await_args_list] == [{}]


@pytest.mark.asyncio
async def test_manager_shutdown_continues_after_a_session_stop_failure(tmp_path: Path) -> None:
    """One broken call teardown cannot leak another active call."""
    client = _client()
    first_bridge = FakeBridge()
    second_bridge = FakeBridge()

    async def failed_finalizer() -> None:
        msg = "finalizer failed"
        raise RuntimeError(msg)

    first = _plain_session(client, first_bridge, on_stopped=failed_finalizer)
    second = _plain_session(client, second_bridge)
    second.room_id = "!other:example.org"
    manager = _manager(client, FakeBridge(), tmp_path)
    manager._rooms = {
        session.room_id: _RoomCall(_room(room_id=session.room_id), session=session) for session in (first, second)
    }

    await manager.shutdown()

    assert first_bridge.closed
    assert second_bridge.closed


@pytest.mark.asyncio
async def test_manager_reconcile_contains_session_stop_failure(tmp_path: Path) -> None:
    """A teardown failure on call end cannot escape the Matrix sync callback."""
    client = _client()
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM_ID)
    bridge = FakeBridge()

    async def failed_finalizer() -> None:
        message = "disk full"
        raise OSError(message)

    session = _plain_session(client, bridge, on_stopped=failed_finalizer)
    manager = _manager(client, FakeBridge(), tmp_path)
    manager._rooms[ROOM_ID] = _RoomCall(_room(), session=session)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.closed
    assert _call_state(manager).session is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_name", "enabled", "builds"),
    [("helper", False, False), ("other", True, False), ("helper", True, True)],
    ids=["disabled", "not_listed", "enabled"],
)
async def test_maybe_build_call_manager_respects_configuration(
    tmp_path: Path,
    agent_name: str,
    enabled: bool,
    builds: bool,
) -> None:
    """Only an agent assigned to enabled calls gets a call manager."""
    manager = await maybe_build_call_manager(
        agent_name=agent_name,
        config=_config(enabled=enabled),
        client=_client(),
        runtime_paths=test_runtime_paths(tmp_path),
        ssl_verify=True,
        tool_support=object(),
        get_invited_rooms_by_agent=dict,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        **_admission(ResponseAdmissionGate(), _admission_available),
    )

    assert isinstance(manager, CallManager) is builds


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["realtime", "cascaded", "live", "native"])
@pytest.mark.parametrize("aiortc_version", [None, "1.16.0"], ids=["absent", "incompatible"])
async def test_older_matrix_calls_extra_only_needs_compatible_aiortc_for_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    aiortc_version: str | None,
) -> None:
    """Manual legacy call installs work even when an unrelated incompatible aiortc is present."""
    real_find_spec = importlib.util.find_spec
    real_version = importlib.metadata.version

    def find_spec(name: str) -> object:
        if name == "aiortc":
            return object() if aiortc_version else None
        return real_find_spec(name)

    def version(name: str) -> str:
        if name == "aiortc":
            if aiortc_version is None:
                raise importlib.metadata.PackageNotFoundError(name)
            return aiortc_version
        return real_version(name)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(importlib.metadata, "version", version)
    paths = replace(test_runtime_paths(tmp_path), process_env={"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1"})
    config = {"realtime": _config, "cascaded": _cascaded_config, "live": _live_config}.get(backend)
    manager = await maybe_build_call_manager(
        agent_name="helper",
        config=config() if config else _live_config(native_video=True),
        client=_client(),
        runtime_paths=paths,
        ssl_verify=True,
        tool_support=object(),
        get_invited_rooms_by_agent=dict,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        **_admission(ResponseAdmissionGate(), _admission_available),
    )

    assert isinstance(manager, CallManager) is (backend != "native")
    assert matrix_calls_dependencies_available()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("package", "outcome"),
    [
        ("livekit", "installed"),
        ("livekit", "auto_install_disabled"),
        ("livekit", "install_failed"),
        ("aiortc", "installed"),
    ],
)
async def test_maybe_build_call_manager_auto_installs_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    package: str,
    outcome: str,
) -> None:
    """Install the profile's missing extra before building; unavailable dependencies keep calls off."""
    installed = False
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, *args: object) -> object:
        if name.split(".", 1)[0] == package and not installed:
            msg = f"No module named {package!r}"
            raise ModuleNotFoundError(msg)
        return real_find_spec(name, *args)

    def install(_extras: list[str]) -> bool:
        nonlocal installed
        installed = outcome == "installed"
        return installed

    install_extras = MagicMock(side_effect=install)
    monkeypatch.setattr("importlib.util.find_spec", find_spec)
    monkeypatch.setattr("mindroom.tool_system.dependencies._install_optional_extras", install_extras)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    process_env = {"MINDROOM_NO_AUTO_INSTALL_TOOLS": "1"} if outcome == "auto_install_disabled" else {}

    with capture_logs() as logs:
        manager = await maybe_build_call_manager(
            agent_name="helper",
            config=_live_config(native_video=True) if package == "aiortc" else _config(),
            client=_client(),
            runtime_paths=resolve_runtime_paths(
                config_path=config_path,
                storage_path=tmp_path / "mindroom_data",
                process_env=process_env,
            ),
            ssl_verify=True,
            tool_support=object(),
            get_invited_rooms_by_agent=dict,
            agent_reply_memberships=AgentReplyMembershipIndex(),
            **_admission(ResponseAdmissionGate(), _admission_available),
        )

    events = {log["event"]: log for log in logs}
    if outcome == "auto_install_disabled":
        install_extras.assert_not_called()
    else:
        install_extras.assert_called_once_with(["matrix_live_video" if package == "aiortc" else "matrix_calls"])
    if outcome == "installed":
        assert isinstance(manager, CallManager)
        assert "calls_optional_dependencies_auto_installed" in events
    else:
        assert manager is None
        assert events["calls_enabled_but_dependencies_missing"]["hint"] == (
            "install mindroom with the [matrix_calls] extra"
        )


@pytest.mark.asyncio
async def test_preload_builds_the_token_encoder_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup builds the call token encoder in a worker thread, and only when calls are enabled."""
    livekit_plugins = ModuleType("livekit.plugins")
    livekit_plugins.openai = ModuleType("livekit.plugins.openai")
    monkeypatch.setitem(sys.modules, "livekit.plugins", livekit_plugins)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.matrix_calls_dependencies_available", lambda: True)
    encoder_threads: list[int] = []
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.load_o200k",
        lambda: encoder_threads.append(threading.get_ident()),
    )

    await preload_matrix_call_dependencies(_config(enabled=False))
    assert encoder_threads == []

    await preload_matrix_call_dependencies(_config())
    assert len(encoder_threads) == 1
    assert encoder_threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_preload_matches_the_configured_call_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process call backends load LiveKit here; GPT-Live calls get an idle audio process instead."""
    imported: list[str] = []
    prewarms: list[None] = []

    class RecordingPlugins(ModuleType):
        def __getattr__(self, name: str) -> ModuleType:
            if name.startswith("__"):
                raise AttributeError(name)
            imported.append(name)
            return ModuleType(name)

    monkeypatch.setitem(sys.modules, "livekit.plugins", RecordingPlugins("livekit.plugins"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.matrix_calls_dependencies_available", lambda: True)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.load_o200k", lambda: None)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.prewarm_call_audio_process", lambda: prewarms.append(None))

    await preload_matrix_call_dependencies(_config())
    assert (imported, prewarms) == (["openai"], [])

    live_only = _config()
    live_only.calls.profiles = {
        "live": LiveCallProfile(backend="live", model="gpt-live-1", credentials_service="openai_live", voice="marin"),
    }
    live_only.calls.agents["helper"] = "live"
    imported.clear()
    await preload_matrix_call_dependencies(live_only)
    assert (imported, prewarms) == ([], [None])


def test_voice_backend_availability_requires_runtime_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Presence readiness is false when the realtime backend cannot authenticate."""
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda _service, _paths: None,
    )
    manager = _manager(_client(), FakeBridge(), tmp_path, _config(credentials_service="openai-realtime"))

    with patch("mindroom.matrix_rtc.call_backends.logger.warning") as warning:
        assert manager.voice_backend_available is False
        warning.assert_not_called()

        assert (
            resolve_voice_backend(
                manager._call_config,
                manager._runtime_paths,
                ai_policy=None,
                agent_name="helper",
                room_id=ROOM_ID,
            )
            is None
        )
        warning.assert_called_once_with(
            "call_join_skipped_no_openai_key",
            room_id=ROOM_ID,
            agent="helper",
            credentials_service="openai-realtime",
        )


def test_realtime_backend_uses_configured_credential_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Realtime calls use the strictly configured credential service."""
    selected_services: list[str] = []

    def lookup(service: str, _paths: object) -> str:
        selected_services.append(service)
        return "sk-realtime"

    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", lookup)
    config = _config(credentials_service="openai-realtime")
    manager = _manager(_client(), FakeBridge(), tmp_path, config)

    backend = resolve_voice_backend(
        manager._call_config,
        manager._runtime_paths,
        ai_policy=None,
        agent_name="helper",
        room_id=ROOM_ID,
    )

    assert backend is not None
    assert backend.realtime_api_key == "sk-realtime"
    assert selected_services == ["openai-realtime"]


def test_realtime_backend_defaults_to_openai_credential_service(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Existing installs keep using the shared OpenAI credential by default."""
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda service, _paths: "sk-shared" if service == "openai" else None,
    )
    manager = _manager(_client(), FakeBridge(), tmp_path)

    backend = resolve_voice_backend(
        manager._call_config,
        manager._runtime_paths,
        ai_policy=None,
        agent_name="helper",
        room_id=ROOM_ID,
    )

    assert backend is not None
    assert backend.realtime_api_key == "sk-shared"


def test_build_call_instructions_appends_voice_guidance() -> None:
    """The exact chat prompt is retained, with voice guidance appended."""
    text = _build_call_instructions("CHAT SYSTEM PROMPT")
    assert text.startswith("CHAT SYSTEM PROMPT")
    assert "spoken" in text
    assert "Answer questions" not in text


def test_build_live_instructions_preserves_prompt_that_fits() -> None:
    """A normal prompt keeps all caller context before the fixed voice rules."""
    system_prompt = "## Your Identity\nYou are Helper.\n\nAlways respect caller authorization."

    text = _build_live_instructions(system_prompt, agent_display_name="Helper", counter=_VOICE)

    assert text.startswith(f"{system_prompt}\n\n")
    assert "context was omitted" not in text
    assert "Never claim to have checked information or completed work" in text


def _agent_call_state_event(*, sender: str = "@alice:example.org") -> dict:
    return {
        "type": AGENT_CALL_STATE_EVENT_TYPE,
        "state_key": "",
        "sender": sender,
        "origin_server_ts": int(time.time() * 1000),
        "content": {
            "version": 1,
            "agent_user_id": BOT_USER,
            "creator_user_id": "@alice:example.org",
            "ephemeral": True,
            "origin": {"room_id": "!origin:example.org", "thread_id": "$root"},
        },
    }


_ORIGIN_CONTEXT = CallOriginContext(
    origin=CallOrigin(room_id="!origin:example.org", thread_id="$root"),
    caller_id="@alice:example.org",
    room_name="Lobby",
    thread_title="Trip planning",
    messages=(_CallBriefMessage(label="Alice", body="Book the 9am train"),),
)


def _origin_tool_support() -> SimpleNamespace:
    return SimpleNamespace(build_context=lambda *_args, **_kwargs: object())


@pytest.mark.asyncio
async def test_realtime_call_instructions_include_validated_origin_brief(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The caller's stamped origin is resolved as the caller and briefed to the realtime model."""
    resolver = AsyncMock(return_value=_ORIGIN_CONTEXT)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", resolver)
    origin_tool_context = object()
    build_context = MagicMock(return_value=origin_tool_context)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=SimpleNamespace(build_context=build_context))

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    assert isinstance(bridge.agent_options, VoiceAgentOptions)
    instructions = bridge.agent_options.instructions
    assert instructions.startswith("You are Helper.")
    assert "Book the 9am train" in instructions
    assert instructions.endswith(_VOICE_STYLE_ADDENDUM)
    assert "Starting work from this call" not in instructions
    resolver.assert_awaited_once()
    assert resolver.await_args.args == (CallOrigin(room_id="!origin:example.org", thread_id="$root"),)
    assert resolver.await_args.kwargs == {"context": origin_tool_context}
    target = build_context.call_args.args[0]
    assert target.room_id == ROOM_ID
    assert build_context.call_args.kwargs["user_id"] == "@alice:example.org"
    assert build_context.call_args.kwargs["agent_name"] == "helper"
    assert client.room_get_state.await_count == 1
    record_usage = bridge.agent_options.record_usage
    assert record_usage is not None
    response = _RealtimeResponseUsage(1_700_000_010, TokenCounts(input_tokens=900, output_tokens=300))
    await record_usage(RealtimeCallUsage("call-1", "gpt-realtime-2.1", 1_700_000_000, (response,)))
    report = collect_admin_usage(config=_config(), runtime_paths=test_runtime_paths(tmp_path))
    assert [(row.user_id, row.totals.total_tokens) for row in report.user_breakdown] == [("@alice:example.org", 1200)]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_realtime_agent_with_matrix_message_learns_to_start_work_in_the_origin_thread(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An agent that can message is told to start longer work in the origin thread, after the brief."""

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        return CallAgentTooling(
            tools=(),
            instructions="You are Helper.",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            matrix_message_available=True,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(return_value=_ORIGIN_CONTEXT),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert isinstance(bridge.agent_options, VoiceAgentOptions)
    instructions = bridge.agent_options.instructions
    assert 'room_id "!origin:example.org", thread_id "$root"' in instructions
    assert 'recipient="helper"' in instructions
    brief_at = instructions.index("Book the 9am train")
    assert brief_at < instructions.index("Starting work from this call") < instructions.index(_VOICE_STYLE_ADDENDUM)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_cascaded_call_without_origin_asks_the_caller_where_to_start_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without an origin, the responder can tell an agent that can message to ask which room to use."""
    tooling_kwargs: dict[str, object] = {}

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tooling_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("answer")),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, _cascaded_config(), tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert isinstance(bridge.agent_options, CascadedVoiceAgentOptions)
    note = tooling_kwargs["handoff_note"]
    assert isinstance(note, str)
    assert note.startswith("## Starting work from this call")
    assert "ask which one" in note
    await manager.shutdown()


@pytest.mark.asyncio
async def test_call_without_agent_call_state_skips_origin_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A call with no origin stamp keeps today's instructions and reads nothing extra."""
    resolver = AsyncMock(return_value=_ORIGIN_CONTEXT)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", resolver)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.agent_options is not None
    assert "Helper" in bridge.agent_options.instructions
    assert "Conversation this call is about" not in bridge.agent_options.instructions
    resolver.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_origin_stamped_by_someone_else_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the sole caller may choose which conversation the agent reads."""
    resolver = AsyncMock(return_value=_ORIGIN_CONTEXT)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", resolver)
    client = _client()
    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _agent_call_state_event(sender="@mallory:example.org"),
    )
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    resolver.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_rejected_origin_does_not_block_the_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An origin the caller may not read is dropped and the call proceeds without a brief."""
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(return_value=None),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    assert bridge.agent_options is not None
    assert "Conversation this call is about" not in bridge.agent_options.instructions
    await manager.shutdown()


@pytest.mark.asyncio
async def test_origin_resolution_error_does_not_block_the_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unexpected origin failure is logged and the call still connects."""
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(side_effect=RuntimeError("origin read exploded")),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    with capture_logs() as logs:
        await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.connected_grant == GRANT
    assert any(log["event"] == "call_origin_resolution_failed" for log in logs)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_slow_origin_resolution_does_not_delay_the_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An origin read that never answers is abandoned after the time limit and the call connects without it."""

    async def never_resolves(*_args: object, **_kwargs: object) -> CallOriginContext:
        await asyncio.Event().wait()
        msg = "origin resolution unexpectedly resumed"
        raise AssertionError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", never_resolves)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._ORIGIN_RESOLUTION_TIMEOUT_S", 0.01)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())

    with capture_logs() as logs:
        await asyncio.wait_for(
            _deliver(manager, manager.on_room_event(_room(), _member_unknown_event())),
            timeout=5,
        )

    assert bridge.connected_grant == GRANT
    assert bridge.agent_options is not None
    assert "Conversation this call is about" not in bridge.agent_options.instructions
    assert [log["event"] for log in logs if log["event"].startswith("call_origin_resolution")] == [
        "call_origin_resolution_timed_out",
    ]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_cascaded_delegate_receives_origin_brief(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The cascaded delegate agent gets the origin brief as call enrichment."""
    tooling_kwargs: dict[str, object] = {}

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tooling_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("answer")),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(return_value=_ORIGIN_CONTEXT),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, _cascaded_config(), tool_support=_origin_tool_support())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert isinstance(bridge.agent_options, CascadedVoiceAgentOptions)
    assert "Book the 9am train" in tooling_kwargs["origin_brief"](fake_token_counter())
    assert 'thread_id "$root"' in str(tooling_kwargs["handoff_note"])
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("native_video", [False, True])
async def test_live_call_instructions_and_delegate_include_origin_brief(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    native_video: bool,
) -> None:
    """Live calls brief both the speaking model and its delegate agent."""
    tooling_kwargs: dict[str, object] = {}

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tooling_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("answer")),
            get_system_prompt=AsyncMock(return_value="You are Helper."),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(return_value=_ORIGIN_CONTEXT),
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        _live_config(native_video=native_video),
        tool_support=_origin_tool_support(),
    )

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    options = bridge.agent_options
    assert isinstance(options, LiveVoiceAgentOptions)
    live_instructions = await options.get_instructions()
    assert live_instructions.startswith("You are Helper.\n\n")
    assert "Book the 9am train" in live_instructions
    if native_video:
        assert "For paired window control only" in live_instructions
    else:
        assert live_instructions.endswith(_LIVE_VOICE_INSTRUCTIONS)
    assert "Book the 9am train" in tooling_kwargs["origin_brief"](fake_token_counter())
    assert 'thread_id "$root"' in str(tooling_kwargs["handoff_note"])
    await manager.shutdown()


def test_live_instructions_include_origin_brief_within_limit() -> None:
    """The live brief fits between prompt and voice rules without exceeding the instruction limit."""
    text = _build_live_instructions(
        "You are Helper.",
        agent_display_name="Helper",
        counter=_VOICE,
        origin_context=_ORIGIN_CONTEXT,
    )

    assert text.startswith("You are Helper.\n\n")
    assert "Book the 9am train" in text
    assert text.endswith(_LIVE_VOICE_INSTRUCTIONS)
    assert _voice_tokens(text) <= 16_000

    # A large prompt makes the remaining instruction budget, not the brief cap, the binding limit.
    large_prompt = "You are Helper. Caller-scoped background context for this agent.\n" * 900
    assert 9_000 < _voice_tokens(large_prompt) < 14_000
    long_context = CallOriginContext(
        origin=_ORIGIN_CONTEXT.origin,
        caller_id=_ORIGIN_CONTEXT.caller_id,
        room_name="Lobby",
        thread_title=None,
        messages=tuple(
            _CallBriefMessage(label="Alice", body=f"Note {index}: " + "details about the plan " * 40)
            for index in range(2_000)
        ),
    )
    text = _build_live_instructions(
        large_prompt,
        agent_display_name="Helper",
        counter=_VOICE,
        origin_context=long_context,
    )

    assert _voice_tokens(text) <= 16_000
    assert "Note 1999:" in text
    assert "earlier messages omitted" in text
    assert text.endswith(_LIVE_VOICE_INSTRUCTIONS)

    # A prompt that leaves no room for a useful brief keeps today's output exactly.
    full_prompt = "Caller-scoped background context. " * 2_640
    no_brief = _build_live_instructions(full_prompt, agent_display_name="Helper", counter=_VOICE)
    assert 15_700 < _voice_tokens(no_brief) <= 16_000
    assert (
        _build_live_instructions(full_prompt, agent_display_name="Helper", counter=_VOICE, origin_context=long_context)
        == no_brief
    )


def test_build_call_instructions_places_origin_brief_before_voice_guidance() -> None:
    """The realtime prompt keeps the chat prompt first and voice guidance last, with no empty sections."""
    assert _build_call_instructions("CHAT", "BRIEF").startswith("CHAT\n\nBRIEF\n\n")
    assert _build_call_instructions("CHAT", "") == _build_call_instructions("CHAT")
    assert "\n\n\n" not in _build_call_instructions("CHAT", "")


def _patch_call_writeback(
    monkeypatch: pytest.MonkeyPatch,
    *,
    access_allowed: bool = True,
    post: AsyncMock | None = None,
    origin_context: CallOriginContext = _ORIGIN_CONTEXT,
) -> tuple[AsyncMock, AsyncMock]:
    """Stub origin resolution, the hang-up access check, and posting; return ``(post, access)``."""
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_call_origin_context",
        AsyncMock(return_value=origin_context),
    )
    access = AsyncMock(return_value=access_allowed)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.room_access_allowed", access)
    post = post or AsyncMock(return_value="$posted")
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.post_call_writeback", post)
    return post, access


def _record_two_minute_exchange(bridge: FakeBridge) -> CallTranscript:
    """Record one spoken exchange in the live call and backdate its start by two minutes."""
    assert bridge.agent_options is not None
    on_turn = bridge.agent_options.on_conversation_turn
    assert isinstance(on_turn, MethodType)
    transcript = on_turn.__self__
    assert isinstance(transcript, CallTranscript)
    transcript._started_monotonic -= 120
    started = transcript.started_at.timestamp()
    on_turn("user", "Book the train", started + 5.5)
    on_turn("assistant", "Booked", started + 11.5)
    return transcript


class _SlowStartBridge(FakeBridge):
    """Takes 30 seconds, on the transcript's clock, to start the voice agent."""

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        await super().start_agent(options)
        transcript = cast("MethodType", options.on_conversation_turn).__self__
        transcript.started_at -= timedelta(seconds=30)
        transcript._started_monotonic -= 30


@pytest.mark.asyncio
async def test_call_clock_starts_once_the_agent_listens(tmp_path: Path) -> None:
    """Joining time before the agent can hear the caller is not part of the call's timeline."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = _SlowStartBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.agent_options is not None
    transcript = cast("MethodType", bridge.agent_options.on_conversation_turn).__self__
    assert isinstance(transcript, CallTranscript)
    assert transcript.elapsed_seconds() < 5
    assert time.time() - transcript.started_at.timestamp() < 5
    await manager.shutdown()


@pytest.mark.asyncio
async def test_a_call_in_progress_is_read_live_until_it_ends(tmp_path: Path) -> None:
    """What the caller and the agent said is read under their user IDs while the call runs, and nothing after it ends."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    assert manager.live_call(ROOM_ID) is None
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    _record_two_minute_exchange(bridge)

    live = manager.live_call(ROOM_ID)

    assert manager.watches(ROOM_ID)
    assert live is not None
    assert (live.caller_id, live.agent_id, live.agent_display_name) == ("@alice:example.org", BOT_USER, "Helper")
    assert [(speaker, text) for speaker, text, _ in live.spoken] == [
        ("@alice:example.org", "Book the train"),
        (BOT_USER, "Booked"),
    ]
    assert [spoken_at - live.started_at for _, _, spoken_at in live.spoken] == [pytest.approx(5.5), pytest.approx(11.5)]
    client.room_get_state.return_value = _state_response()
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert manager.live_call(ROOM_ID) is None
    await manager.shutdown()


async def _drain_background_tasks(manager: CallManager) -> None:
    """Wait for background work the manager scheduled, such as a transcript write-back."""
    while tasks := tuple(manager._background_tasks):
        await asyncio.gather(*tasks, return_exceptions=True)


async def _talk_then_hang_up(manager: CallManager, client: AsyncMock, bridge: FakeBridge) -> None:
    """Record one exchange in a two-minute call, end it through the room's call state, and await the write-back."""
    _record_two_minute_exchange(bridge)
    client.room_get_state.return_value = _state_response()
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    await _drain_background_tasks(manager)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["threaded", "room-level", "room-mode", "send-failed", "shutdown", "not-accepting-work"],
)
async def test_call_stop_posts_transcript_to_validated_origin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: str,
) -> None:
    """Hanging up posts to the origin and only titles newly delivered roots in threaded rooms."""
    thread_id = "$root" if case == "threaded" else None
    origin = replace(_ORIGIN_CONTEXT.origin, thread_id=thread_id)
    post, _ = _patch_call_writeback(
        monkeypatch,
        post=AsyncMock(return_value=None if case == "send-failed" else "$posted"),
        origin_context=replace(_ORIGIN_CONTEXT, origin=origin),
    )
    call_event = _agent_call_state_event()
    call_event["content"]["origin"]["thread_id"] = thread_id
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), call_event)
    origin_room = _room(room_id=origin.room_id)
    origin_room.add_member("@alice:example.org", "Alice", None)
    client.rooms = {origin_room.room_id: origin_room}
    config = _config()
    if case == "room-mode":
        config.agents["helper"].room_thread_modes[origin.room_id] = "room"
    bridge = FakeBridge()
    retitle_thread = MagicMock()
    accepting_work = True
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config=config,
        tool_support=_origin_tool_support(),
        is_accepting_work=lambda: accepting_work,
        retitle_thread=retitle_thread,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    if case == "not-accepting-work":

        async def finish_send_during_drain(**_: object) -> str:
            nonlocal accepting_work
            accepting_work = False
            return "$posted"

        post.side_effect = finish_send_during_drain

    if case == "shutdown":

        async def already_committed_send(**_: object) -> str:
            # Shutdown can cancel a writeback after Matrix has accepted the send.
            with suppress(asyncio.CancelledError):
                await asyncio.Future[None]()
            return "$posted"

        post.side_effect = already_committed_send
        _record_two_minute_exchange(bridge)
        await _reconcile_roster(manager, client, _room())
        post.assert_awaited_once()
        await manager.shutdown()
    else:
        await _talk_then_hang_up(manager, client, bridge)

    assert bridge.closed is True
    post.assert_awaited_once()
    assert post.await_args is not None
    assert post.await_args.kwargs["origin"] == origin
    body = post.await_args.kwargs["writeback"].body
    assert body.startswith("📞 Voice call · 2 min")
    assert "[0:05] @alice:example.org (Alice): Book the train" in body
    assert "[0:11] Helper: Booked" in body
    turns = post.await_args.kwargs["writeback"].transcript["turns"]
    assert [(turn["sender"], turn["offset_seconds"]) for turn in turns] == [("@alice:example.org", 5), (BOT_USER, 11)]
    if case == "room-level":
        retitle_thread.assert_called_once_with(origin.room_id, "$posted", "$posted", body)
    else:
        retitle_thread.assert_not_called()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_plugin_call_memory_pins_before_origin_resolution_and_preserves_writeback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Setup can straddle a publication; a refused reference must not suppress voice writeback."""
    post, _ = _patch_call_writeback(monkeypatch)
    async with memory_turn(tmp_path) as turn:
        config = _config()
        config.plugins = turn.config.plugins
        config.agents["helper"].memory_backend = "plugin:notes"
        publish_plugins(turn.plugins.generation)
        client, bridge = _client(), FakeBridge()
        client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
        manager = _manager(client, bridge, tmp_path, config=config, tool_support=_origin_tool_support())

        async def replace_config(*_args: object, **_kwargs: object) -> CallOriginContext:
            manager._config = _config()
            publish_plugins(PluginGeneration())
            return _ORIGIN_CONTEXT

        monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", replace_config)
        provider = memory_provider(turn.plugins)
        provider.failure = RuntimeError("private detail")
        with tool_runtime_context(None), capture_logs() as logs:
            await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
            await _talk_then_hang_up(manager, client, bridge)
        await manager.shutdown()
        post.assert_awaited_once()
        [(action, ctx, _, _)] = provider.calls
        assert action == "add"
        assert ctx.config is config
        client.room_get_state.return_value = note_state("at hangup")
        state = await ctx.query_room_state_events(ctx.room_id, "notes")
        assert state[""].content["note"] == "at hangup"
        assert "private detail" not in str(logs)
        [failure] = [entry for entry in logs if entry["event"] == "call_memory_reference_failed"]
        assert failure["selector"] == "plugin:notes"
        assert failure["operation"] == "add"


@pytest.mark.asyncio
async def test_call_transcript_memory_is_charged_to_the_callers_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Extracting memory from a call's transcript is the call's helper work, so its usage goes to the caller's call."""
    _patch_call_writeback(monkeypatch)
    owners: list[HelperUsageOwner | None] = []

    async def add_memory(*_args: object, **_kwargs: object) -> None:
        owners.append(get_helper_usage_owner())

    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config()
    config.agents["helper"].memory_backend = "mem0"
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config=config, tool_support=_origin_tool_support())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    await _talk_then_hang_up(manager, client, bridge)

    [owner] = owners
    assert owner is not None
    # The call's own conversation, whose ledger also holds its voice usage.
    assert owner.session_id.startswith(f"{ROOM_ID}:call:")
    await manager.shutdown()


def _install_call_bot(runtime: _MultiAgentOrchestrator) -> AgentBot:
    """Register the call agent with its real bot and no running sync loop."""
    user = AgentMatrixUser(agent_name="helper", display_name="Helper", user_id=BOT_USER, password=TEST_PASSWORD)
    bot = AgentBot(user, rooms=[ROOM_ID], orchestrator=runtime)
    runtime.fleet.add(bot.agent_name, bot)
    return bot


def _incoming_mem0_call_config(config: Config, reload: str) -> Config | None:
    if reload == "none":
        return None
    if reload == "deny-all":
        return config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": ["trusted"], "embedding": ["trusted"]})
    config.memory = MemoryConfig.model_validate(
        {
            "embedder": {"tags": ["trusted"], "config": {"host": "https://old-embedder.example.test"}},
            "llm": {"provider": "ollama", "tags": ["trusted"]},
        },
    )
    incoming = config.model_copy(deep=True)
    if reload == "replace-embedder":
        incoming.memory.embedder.config.host = "https://new-embedder.example.test"
    elif reload == "replace-llm":
        assert incoming.memory.llm is not None
        incoming.memory.llm.config["host"] = "https://new-llm.example.test"
    return incoming


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", ["deny-speech", "disable-calls", "unassign-agent", "native-video"])
async def test_bot_reconciles_call_manager_before_registering_callbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: str,
) -> None:
    """A pending build can publish only under the updated policy and without new dependency requirements."""
    config = _live_config() if reload == "native-video" else _config()
    incoming = config.model_copy(deep=True)
    if reload == "native-video":
        incoming.calls = _live_config(native_video=True).calls
    elif reload == "deny-speech":
        incoming.ai_policy = AIPolicyConfig(default="any", purposes={"speech": []})
    elif reload == "disable-calls":
        incoming.calls.enabled = False
    else:
        incoming.calls.agents.clear()
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    bot = _install_call_bot(runtime)
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path, config=config)
    assert manager.voice_backend_available

    async def build_while_reloading(**kwargs: object) -> CallManager:
        assert kwargs["config"] is config
        runtime._publish_config(ConfigUpdatePlan(new_config=incoming), staged=None)
        return manager

    update_config = manager.update_config

    def reconcile_before_install(config: Config) -> None:
        assert bot.call_manager is None
        assert config is incoming
        update_config(config)

    monkeypatch.setattr("mindroom.bot.maybe_build_call_manager", build_while_reloading)
    monkeypatch.setattr(manager, "update_config", reconcile_before_install)
    with patch.object(manager, "shutdown", wraps=manager.shutdown) as shutdown:
        await bot._register_call_manager_callbacks(client)

    if reload == "deny-speech":
        shutdown.assert_not_awaited()
        assert bot.call_manager is manager
        assert not manager.voice_backend_available
        client.add_to_device_callback.assert_called_once()
        await manager.shutdown()
    else:
        shutdown.assert_awaited_once_with()
        assert bot.call_manager is None
        client.add_to_device_callback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("reload", ["none", "deny-all", "replace-embedder", "replace-llm", "unchanged-trust"])
async def test_mem0_call_ended_by_shutdown_flushes_transcript_and_honors_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reload: str,
) -> None:
    """Shutdown saves the transcript, but incoming trust cannot authorize extraction at a replaced endpoint."""
    allow_mem0 = reload in {"none", "unchanged-trust"}
    post, _ = _patch_call_writeback(monkeypatch)
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    config = _config()
    config.agents["helper"].memory_backend = "mem0"
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    if reload != "none":
        await _grant_room_memberships(config, client, tmp_path, memberships=runtime.agent_reply_memberships)
    incoming = _incoming_mem0_call_config(config, reload)
    bot = _install_call_bot(runtime)
    bot.client = client
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._default_bridge_factory", lambda *_: bridge)
    await bot._register_call_manager_callbacks(client)
    manager = bot.call_manager
    assert manager is not None
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    transcript = _record_two_minute_exchange(bridge)

    if incoming is None:
        await manager.shutdown()
    else:

        async def quiesce_and_revoke_grant() -> None:
            await AgentBot.quiesce_matrix_ingestion(bot)
            _leave_grant_room(runtime.agent_reply_memberships, config)
            await bot.revoke_reply_authorized_calls()
            assert bridge.closed  # Teardown happened before AgentBot.stop().

        monkeypatch.setattr(bot, "quiesce_matrix_ingestion", quiesce_and_revoke_grant)
        monkeypatch.setattr("mindroom.orchestrator.prepare_managed_accounts", AsyncMock())
        monkeypatch.setattr(runtime.fleet, "create", AsyncMock())
        monkeypatch.setattr(runtime, "_sync_runtime_support_services", AsyncMock())
        plan = ConfigUpdatePlan(new_config=incoming, restart=frozenset({bot.agent_name}))
        assert runtime.response_admission_gate.close_if_idle()
        try:
            await runtime._apply_config_update_plan(config, plan)
        finally:
            runtime.response_admission_gate.reopen()
    await _drain_background_tasks(manager)

    assert bridge.closed is True
    post.assert_not_awaited()
    assert add_memory.await_count == int(allow_mem0)
    if allow_mem0:
        assert "Book the train" in add_memory.await_args.args[0]
    text = transcript.path.read_text(encoding="utf-8")
    assert "Book the train\n" in text
    assert text.endswith("Booked\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["remove", "stop"])
async def test_failed_reload_clears_incoming_policy_for_surviving_call_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """An uncommitted denial must not affect the still-running call manager, even when reload is cancelled."""
    config = _config()
    config.agents["helper"].memory_backend = "mem0"
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    bot = _install_call_bot(runtime)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config=config,
        policy_config_provider=runtime.effective_policy_config,
    )
    bot._call_manager = manager
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    _record_two_minute_exchange(bridge)
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    incoming = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    plan = ConfigUpdatePlan(new_config=incoming, stop=frozenset({bot.agent_name}), plugin_changes=("demo",))
    staged = PluginGeneration()
    monkeypatch.setattr("mindroom.orchestrator.prepare_plugins", lambda *_args: staged)
    dispose = MagicMock(wraps=dispose_plugins)
    monkeypatch.setattr("mindroom.orchestrator.dispose_plugins", dispose)
    phase_started = asyncio.Event()

    async def block_teardown(*_args: object, **_kwargs: object) -> None:
        phase_started.set()
        await asyncio.Future()

    monkeypatch.setattr(runtime.fleet, phase, block_teardown)
    reload_task = asyncio.create_task(runtime._apply_config_update_plan(config, plan))
    try:
        await asyncio.wait_for(phase_started.wait(), timeout=1)
        assert runtime.effective_policy_config() is incoming
    finally:
        reload_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reload_task

    dispose.assert_called_once_with(staged)
    assert runtime.config is config
    assert runtime.effective_policy_config() is config
    assert runtime.fleet.bots[bot.agent_name] is bot
    assert bot.call_manager is manager
    assert not bridge.closed
    add_memory.assert_not_awaited()
    await manager.shutdown()
    assert bridge.closed
    add_memory.assert_awaited_once()
    assert "Book the train" in add_memory.await_args.args[0]


def test_incoming_reload_config_is_runtime_local(tmp_path: Path) -> None:
    """One runtime's uncommitted policy never overrides a second runtime's published policy."""
    first = _MultiAgentOrchestrator(test_runtime_paths(tmp_path / "first"), config=_config())
    second = _MultiAgentOrchestrator(test_runtime_paths(tmp_path / "second"), config=_config())
    incoming = first.config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})

    with first._use_incoming_reload_config(incoming):
        assert first.effective_policy_config() is incoming
        assert second.effective_policy_config() is second.config

    assert first.effective_policy_config() is first.config


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", ["unchanged-trust", "replace-embedder"])
async def test_late_call_finalization_uses_pinned_config_and_published_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: str,
) -> None:
    """A late finalizer neither adopts a different backend nor trusts a replaced Mem0 destination."""
    config = _config()
    config.agents["helper"].memory_backend = "mem0"
    incoming = _incoming_mem0_call_config(config, reload)
    assert incoming is not None
    if reload == "unchanged-trust":
        incoming.agents["helper"].memory_backend = "none"
    add_memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", add_memory)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config=config)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    transcript = _record_two_minute_exchange(bridge)

    manager.update_config(incoming)
    await manager.shutdown()

    if reload == "unchanged-trust":
        add_memory.assert_awaited_once()
        assert add_memory.await_args.args[2] is config
    else:
        add_memory.assert_not_awaited()
    assert transcript.path.read_text(encoding="utf-8").endswith("Booked\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("reload", ["none", "deny-all", "chat-model-change"])
async def test_shutdown_keeps_the_real_file_memory_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reload: str,
) -> None:
    """Local call memory is always saved, but its semantic refresh must honor an incoming denial."""
    config = _config()
    config.agents["helper"].memory_backend = "file"
    config.ai_policy = AIPolicyConfig(default=["trusted"], purposes={"speech": "any"})
    config.memory.embedder.tags = ["trusted"]
    config.memory.search = MemorySearchConfig(mode="semantic", include=["calls/*.md"], include_entrypoint=True)
    config.models["chat"] = ModelConfig(provider="openai", id="chat-before")
    refresh = AsyncMock()
    monkeypatch.setattr("mindroom.knowledge.refresh_runner.refresh_knowledge_binding_in_subprocess", refresh)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config=config,
        policy_config_provider=runtime.effective_policy_config,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    transcript = _record_two_minute_exchange(bridge)

    incoming = None
    if reload == "deny-all":
        incoming = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    elif reload == "chat-model-change":
        incoming = config.model_copy(update={"models": {"chat": ModelConfig(provider="openai", id="chat-after")}})
    scheduler = runtime._knowledge_refresh_scheduler
    try:
        with (
            capture_logs() as logs,
            runtime._use_incoming_reload_config(incoming) if incoming is not None else nullcontext(),
        ):
            await manager.shutdown()
            await asyncio.gather(*scheduler._tasks.values(), return_exceptions=True)
    finally:
        await scheduler.shutdown()

    assert transcript.path.read_text(encoding="utf-8").endswith("Booked\n")
    memory = (transcript.reference_root / "MEMORY.md").read_text(encoding="utf-8")
    assert f"Transcript: calls/{transcript.path.name}" in memory
    assert "Book the train" not in memory
    if reload == "deny-all":
        refresh.assert_not_awaited()
        assert any(
            log["event"] == "Background knowledge refresh failed" and isinstance(log.get("exc_info"), AIPolicyError)
            for log in logs
        )
    else:
        refresh.assert_awaited_once()
        assert refresh.await_args.kwargs["config"].models["chat"].id == "chat-before"


@pytest.mark.asyncio
async def test_call_stop_without_origin_posts_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A call that was not started from a conversation has nowhere to post its transcript."""
    post, _ = _patch_call_writeback(monkeypatch)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    await _talk_then_hang_up(manager, client, bridge)

    assert bridge.closed is True
    post.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_call_stop_skips_writeback_when_origin_access_was_revoked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A caller who lost access to the origin during the call gets nothing posted there."""
    post, _ = _patch_call_writeback(monkeypatch, access_allowed=False)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    with capture_logs() as logs:
        await _talk_then_hang_up(manager, client, bridge)

    post.assert_not_awaited()
    assert any(log["event"] == "call_writeback_skipped_access_revoked" for log in logs)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_writeback_failure_does_not_break_teardown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed transcript post is logged and the call still leaves cleanly."""
    post, _ = _patch_call_writeback(monkeypatch, post=AsyncMock(side_effect=RuntimeError("homeserver exploded")))
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=_origin_tool_support())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    with capture_logs() as logs:
        await _talk_then_hang_up(manager, client, bridge)

    post.assert_awaited_once()
    assert bridge.closed is True
    assert _call_state(manager).session is None
    failures = [log for log in logs if log["event"] == "call_writeback_failed"]
    assert [failure["error_type"] for failure in failures] == ["RuntimeError"]
    assert not any(log["event"] == "call_session_stop_failed" for log in logs)
    await manager.shutdown()


def _member(
    user: str,
    device: str,
    created_ts: int = 0,
    livekit_service_url: str | None = SERVICE_URL,
) -> CallMember:
    return CallMember(
        user_id=user,
        device_id=device,
        created_ts=created_ts,
        expires_ms=10_000_000,
        livekit_service_url=livekit_service_url,
    )


def _prepared(options: CallVoiceAgentOptions) -> Callable[[], Coroutine[None, None, CallVoiceAgentOptions]]:
    """Return a session's agent preparation that yields ``options`` at once."""

    async def prepare_agent() -> CallVoiceAgentOptions:
        return options

    return prepare_agent


def _session(
    client: AsyncMock,
    bridge: FakeBridge,
    transport: FakeKeyTransport,
    clock: list[int],
    monotonic: list[int] | None = None,
) -> CallSession:
    async def fetch_grant() -> SfuGrant:
        return GRANT

    return CallSession(
        room_id=ROOM_ID,
        requester_id="@alice:example.org",
        e2ee_enabled=True,
        deps=CallSessionDeps(
            client=client,
            bridge=bridge,
            key_transport=transport,
            fetch_grant=fetch_grant,
            prepare_agent=_prepared(VoiceAgentOptions(instructions="hi", model="gpt-realtime-2.1", api_key="sk-test")),
            livekit_service_url=SERVICE_URL,
            start_is_allowed=lambda: True,
            clock_ms=lambda: clock[0],
            monotonic_ms=lambda: (clock if monotonic is None else monotonic)[0],
        ),
    )


@pytest.mark.asyncio
async def test_failed_start_cancelled_as_it_turns_to_its_preparation_still_waits_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancellation landing right after the media left still waits for the draining agent build."""
    session = _session(_client(), FakeBridge(), FakeKeyTransport(), [0])
    release = asyncio.Event()

    async def draining_build() -> CallVoiceAgentOptions:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            raise
        raise AssertionError

    async def left_at_once() -> None:
        return None

    monkeypatch.setattr(session, "stop", left_at_once)
    preparing = asyncio.create_task(draining_build())
    await asyncio.sleep(0)
    ending = asyncio.create_task(session._end_failed_start(CallJoinError("SFU connect failed"), preparing))
    await asyncio.sleep(0)
    ending.cancel()
    try:
        for _ in range(20):
            await asyncio.sleep(0)
        assert not ending.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(ending, timeout=1)
    assert preparing.cancelled()


@pytest.mark.asyncio
async def test_key_distribution_bookkeeping_stays_linear_in_roster_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Planted call devices cost each key distribution a bounded number of comparisons per roster entry."""
    comparisons = 0

    def count_equality(cls: type) -> None:
        original = cls.__eq__

        def counting_eq(self: object, other: object) -> bool:
            nonlocal comparisons
            comparisons += 1
            return original(self, other)

        monkeypatch.setattr(cls, "__eq__", counting_eq)

    count_equality(_SharedWith)
    count_equality(CallMember)
    roster = [_member("@alice:example.org", f"PLANTED{index}") for index in range(300)]
    clock = [1_000]
    transport = FakeKeyTransport()
    session = _session(_client(), FakeBridge(), transport, clock)

    await session.start(roster)
    clock[0] += 1
    await session.on_members_changed([*roster, _member("@alice:example.org", "JOINER")])

    assert [len(sent["targets"]) for sent in transport.sent] == [len(roster), 1]
    assert comparisons < 10 * len(roster)
    await session.stop()


@pytest.mark.asyncio
async def test_session_distributes_and_applies_first_key_on_start() -> None:
    """Session distributes and applies first key on start."""
    client = _client()
    bridge = FakeBridge()
    transport = FakeKeyTransport()
    clock = [1_000]
    session = _session(client, bridge, transport, clock)
    alice = _member("@alice:example.org", "ALICEDEV")

    await session.start([alice])

    assert transport.sent
    assert transport.sent[0]["key_index"] == 0
    assert transport.sent[0]["targets"] == [alice]
    own_identity = f"{BOT_USER}:{BOT_DEVICE}"
    assert bridge.frame_keys
    assert bridge.frame_keys[0][0] == own_identity
    assert bridge.frame_keys[0][2] == 0
    await session.stop()


@pytest.mark.asyncio
async def test_session_rechecks_start_authorization_before_publishing_membership() -> None:
    """A grant revoked during SFU connect must not publish or start the agent."""

    class RevokingBridge(FakeBridge):
        async def connect(self, grant: SfuGrant) -> None:
            start_allowed[0] = False
            await super().connect(grant)

    start_allowed = [True]
    client = _client()
    bridge = RevokingBridge()
    session = _session(client, bridge, FakeKeyTransport(), [1_000])
    session.deps.start_is_allowed = lambda: start_allowed[0]

    with pytest.raises(CallStartRevokedError):
        await session.start([_member("@alice:example.org", "ALICEDEV")])

    published_contents = [call.args[2] for call in client.room_put_state.await_args_list]
    assert published_contents == [{}]
    assert bridge.agent_options is None
    assert bridge.closed


@pytest.mark.asyncio
async def test_session_reports_when_agents_encryption_key_cannot_be_delivered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller who cannot decrypt the agent receives a directional diagnosis."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_session._KEY_DISTRIBUTION_RETRY_DELAYS_S", (0.0,))
    notices: list[str] = []
    transport = RecoveringKeyTransport()
    session = _session(_client(), FakeBridge(), transport, [1_000])
    session.deps.on_failure = notices.append
    await session.start([_member("@alice:example.org", "ALICEDEV")])
    for _ in range(40):
        if notices:
            break
        await asyncio.sleep(0)

    assert len(notices) == 1
    assert "you will not hear its audio" in notices[0]
    assert "ALICEDEV" in notices[0]
    assert "one-time-key" in notices[0]
    await session.stop()


@pytest.mark.asyncio
async def test_session_reports_only_device_with_undelivered_outbound_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outbound failure notice excludes devices that received the key."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_session._KEY_DISTRIBUTION_RETRY_DELAYS_S", (0.0,))
    notices: list[str] = []

    class PhoneOnlyKeyTransport(FakeKeyTransport):
        async def send_key(self, **kwargs: object) -> list[CallMember]:
            await super().send_key(**kwargs)  # type: ignore[arg-type]
            targets = cast("list[CallMember]", kwargs["targets"])
            return [target for target in targets if target.device_id == "ALICEPHONE"]

    alice_phone = _member("@alice:example.org", "ALICEPHONE")
    alice_tablet = _member("@alice:example.org", "ALICETABLET")
    session = _session(_client(), FakeBridge(), PhoneOnlyKeyTransport(), [1_000])
    session.deps.on_failure = notices.append
    await session.start([alice_phone, alice_tablet])
    for _ in range(40):
        if notices:
            break
        await asyncio.sleep(0)

    assert len(notices) == 1
    assert "ALICETABLET" in notices[0]
    assert "ALICEPHONE" not in notices[0]
    await session.stop()


@pytest.mark.asyncio
async def test_session_publishes_membership_before_peer_receives_first_key() -> None:
    """A peer can admit the sender's first E2EE key from authoritative membership."""
    sender_client = _client()
    receiver_client = _client()
    receiver_client.user_id = "@alice:example.org"
    receiver_client.device_id = "ALICEDEV"
    receiver_bridge = FakeBridge()
    receiver_session = _session(receiver_client, receiver_bridge, FakeKeyTransport(), [1_000])
    sender_member = _member(BOT_USER, BOT_DEVICE)
    receiver_member = _member(receiver_client.user_id, receiver_client.device_id)
    sender_published = False

    async def record_sender_membership(
        _room_id: str,
        _event_type: str,
        content: dict,
        *,
        state_key: str,
    ) -> MagicMock:
        nonlocal sender_published
        assert state_key == membership_state_key(BOT_USER, BOT_DEVICE)
        if content:
            sender_published = True
        return MagicMock()

    sender_client.room_put_state.side_effect = record_sender_membership

    class PeerTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            assert sender_published
            receiver_session._members = [sender_member]
            admitted = receiver_session.on_key_received(
                ReceivedFrameKey(
                    user_id=BOT_USER,
                    claimed_device_id=BOT_DEVICE,
                    key_base64=key_base64,
                    key_index=key_index,
                    received_at_ms=1_000,
                ),
            )
            assert admitted
            return await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )

    sender_session = _session(sender_client, FakeBridge(), PeerTransport(), [1_000])

    await sender_session.start([receiver_member])

    assert len(receiver_bridge.frame_keys) == 1
    participant_identity, received_key, key_index = receiver_bridge.frame_keys[0]
    assert participant_identity == f"{BOT_USER}:{BOT_DEVICE}"
    assert len(received_key) == 16
    assert key_index == 0
    await sender_session.stop()
    await receiver_session.stop()


@pytest.mark.asyncio
async def test_session_installs_inbound_keys_on_bridge() -> None:
    """Session derives the media identity from its trusted call roster."""
    client = _client()
    bridge = FakeBridge()
    transport = FakeKeyTransport()
    clock = [1_000]
    session = _session(client, bridge, transport, clock)
    await session.start([_member("@alice:example.org", "ALICEDEV")])
    bridge.frame_keys.clear()

    accepted = session.on_key_received(
        ReceivedFrameKey(
            user_id="@alice:example.org",
            claimed_device_id="ALICEDEV",
            key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
            key_index=2,
            received_at_ms=1_500,
        ),
    )

    assert accepted is True
    assert bridge.frame_keys == [("@alice:example.org:ALICEDEV", b"A" * 16, 2)]
    await session.stop()


@pytest.mark.asyncio
async def test_inbound_key_immediately_retries_undelivered_outbound_key() -> None:
    """Inbound Olm traffic wakes outbound sharing after its retry budget ended."""
    transport = RecoveringKeyTransport()
    session = _session(_client(), FakeBridge(), transport, [1_000])
    alice = _member("@alice:example.org", "ALICEDEV")
    # Model a call whose bounded retry budget was already exhausted before the
    # peer's first Olm-encrypted key established the bidirectional session.
    session._key_retry_attempt = 3
    await session.start([alice])
    assert len(transport.sent) == 1

    transport.available = True
    accepted = session.on_key_received(
        ReceivedFrameKey(
            user_id=alice.user_id,
            claimed_device_id=alice.device_id,
            key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
            key_index=2,
            received_at_ms=1_500,
        ),
    )
    await asyncio.wait_for(transport.delivered.wait(), timeout=1)

    assert accepted is True
    assert len(transport.sent) == 2
    assert transport.sent[1]["targets"] == [alice]
    await session.stop()


@pytest.mark.asyncio
async def test_session_rejects_inbound_key_from_device_outside_roster() -> None:
    """An authorized user cannot inject a key for a device outside the active call."""
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), [1_000])
    await session.start([_member("@alice:example.org", "ALICEDEV")])
    bridge.frame_keys.clear()

    accepted = session.on_key_received(
        ReceivedFrameKey(
            user_id="@alice:example.org",
            claimed_device_id="OTHERDEV",
            key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
            key_index=2,
            received_at_ms=1_500,
        ),
    )

    assert accepted is False
    assert bridge.frame_keys == []
    await session.stop()


@pytest.mark.asyncio
async def test_unencrypted_session_keeps_group_media_roster_current() -> None:
    """Roster enforcement is independent of frame encryption and tracks every device."""
    bridge = FakeBridge()
    session = _plain_session(_client(), bridge)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    await session.start([alice, bob])
    await session.on_members_changed([bob])

    assert bridge.participant_rosters == [
        frozenset({"@alice:example.org:ALICEDEV", "@bob:example.org:BOBDEV"}),
        frozenset({"@bob:example.org:BOBDEV"}),
    ]
    await session.stop()


@pytest.mark.asyncio
async def test_manager_passes_same_agent_tools_and_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The realtime session gets chat tools, prompt, and transcript hooks."""
    sentinel_tool = object()
    tool_kwargs: dict[str, object] = {}

    async def fake_build_call_tools(**kwargs: object) -> CallAgentTooling:
        tool_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(sentinel_tool,),
            instructions="CHAT PROMPT",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_build_call_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, tool_support=object())

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    options = bridge.agent_options
    assert options is not None
    assert options.tools == (sentinel_tool,)
    assert options.instructions.startswith("CHAT PROMPT")
    assert options.on_conversation_turn is not None
    assert options.on_tools_executed is not None
    assert tool_kwargs["requester_id"] == "@alice:example.org"


@pytest.mark.asyncio
async def test_manager_skips_call_when_same_agent_materialization_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A broken same-agent surface cannot become a generic or tool-less voice bot."""

    async def fail_tools(**_kwargs: object) -> CallAgentTooling:
        msg = "prompt failed"
        raise ValueError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fail_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.agent_options is None
    # The media join that ran while the agent was being prepared is torn down.
    assert bridge.closed
    assert client.room_put_state.await_args_list[-1].args[2] == {}
    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_replays_a_key_received_before_startup_reconciliation(tmp_path: Path) -> None:
    """A to-device key preceding full-state call discovery remains available."""
    client = _client()
    client.rooms = {ROOM_ID: _room(encrypted=True)}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))
    await manager.reconcile_joined_rooms()

    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_edge", ["handoff", "replay"])
async def test_fatal_media_failure_before_promotion_retries_with_buffered_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_edge: str,
) -> None:
    """Do not publish the stopped attempt or consume an event needed by its replacement."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    payload = b"buffered"
    monkeypatch.setattr(CallSession, "_distribute_keys", AsyncMock())
    monkeypatch.setattr(
        FrameKeyManager,
        "receive",
        lambda _self, received, *, participant_identity: SimpleNamespace(
            participant_identity=participant_identity,
            key=payload,
            key_index=received.key_index,
        ),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.authenticated_sender_is_current", lambda *_: True)

    class FailingBridge(FakeBridge):
        async def start_agent(self, options: CallVoiceAgentOptions) -> None:
            await super().start_agent(options)
            if failure_edge == "handoff":
                asyncio.get_running_loop().call_soon(self.fail_after_start, asyncio.current_task())

        def fail_after_start(self, task: asyncio.Task[None] | None) -> None:
            assert task is not None
            assert task.done()
            assert room_call.starting_call is not None
            assert room_call.starting_call.task is task
            self.fail()

        def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
            assert failure_edge == "replay"
            assert (participant_identity, key, key_index) == ("@alice:example.org:ALICEDEV", payload, 2)
            self.fail()

        def fail(self) -> None:
            assert self.on_own_key_failure is not None
            self.on_own_key_failure()

    failed, fresh = FailingBridge(), FakeBridge()
    bridges = iter((failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges), clock_ms=lambda: 1_000)
    room_call = manager._observe(room)
    received = ReceivedFrameKey("@alice:example.org", "ALICEDEV", "unused", 2, 1_000)
    event = cast("AuthenticatedToDeviceEvent", SimpleNamespace(authenticated_sender=object()))
    _queue_pending_key(room_call.pending_keys, received, event)
    start_clock = Mock(wraps=manager._start_call_clock)
    monkeypatch.setattr(manager, "_start_call_clock", start_clock)
    retry_delays: list[float] = []
    release_retry = asyncio.Event()
    retry = manager._retry_reconcile

    async def hold_retry(room: nio.MatrixRoom, delay: float) -> None:
        retry_delays.append(delay)
        await release_retry.wait()
        await retry(room, 0)

    monkeypatch.setattr(manager, "_retry_reconcile", hold_retry)
    try:
        await _reconcile_roster(manager, client, room, _remote_member_event())
        await _wait_until(lambda: failed.closed and bool(retry_delays) and not manager._stopping_sessions)
        start_clock.assert_not_called()
        assert room_call.session is None
        assert [queued.event for queued in room_call.pending_keys.values()] == [event]

        release_retry.set()
        await _settle_call_recovery(manager)
        assert room_call.session is not None
        assert room_call.session.deps.bridge is fresh
        assert fresh.frame_keys == [("@alice:example.org:ALICEDEV", payload, 2)]
        assert not room_call.pending_keys
        assert failed.close_count == 1
        assert retry_delays == [1.0]
        assert client.room_send.await_count == 1
        start_clock.assert_called_once()
    finally:
        release_retry.set()
        await manager.shutdown()


@pytest.mark.asyncio
async def test_raising_replay_on_scheduled_retry_does_not_block_next_reconcile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep teardown owned and let normal reconciliation recover after a retry raises during replay."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    unavailable, failed, fresh = FakeBridge(), FakeBridge(), FakeBridge()
    monkeypatch.setattr(unavailable, "start_agent", AsyncMock(side_effect=CallJoinError("synthetic transient failure")))
    bridges = iter((unavailable, failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges), clock_ms=lambda: 1_000)
    room_call = manager._observe(room)
    received = ReceivedFrameKey("@alice:example.org", "ALICEDEV", "unused", 2, 1_000)
    event = cast("AuthenticatedToDeviceEvent", SimpleNamespace(authenticated_sender=object()))
    _queue_pending_key(room_call.pending_keys, received, event)
    monkeypatch.setattr(CallSession, "_distribute_keys", AsyncMock())
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.authenticated_sender_is_current", lambda *_: True)
    failure = RuntimeError("synthetic replay failure")
    receive = Mock(side_effect=[failure, True])

    release_close = asyncio.Event()
    close = failed.aclose

    async def hold_close() -> None:
        await release_close.wait()
        await close()

    monkeypatch.setattr(CallSession, "on_key_received", receive)
    monkeypatch.setattr(failed, "aclose", hold_close)
    try:
        client.room_get_state.return_value = _state_response(_remote_member_event())
        await manager._reconcile(room)
        retry = room_call.retry_task
        assert retry is not None
        assert room_call.retry_attempts == 1
        with pytest.raises(RuntimeError, match="synthetic replay failure") as raised:
            await retry
        assert raised.value is failure
        assert (room_call.session, room_call.starting_call) == (None, None)
        assert list(manager._stopping_sessions.values()) == [ROOM_ID]
        assert ROOM_ID not in manager._live_transcripts
        assert [queued.event for queued in room_call.pending_keys.values()] == [event]

        release_close.set()
        await asyncio.gather(*manager._stopping_sessions)
        await _reconcile_roster(manager, client, room, _remote_member_event())
        assert fresh.agent_options is not None
        assert receive.call_args_list == [call(received, sender=event.authenticated_sender)] * 2
        assert (room_call.retry_task, room_call.retry_attempts) == (None, None)
        assert not room_call.pending_keys
        assert ROOM_ID in manager._live_transcripts
    finally:
        release_close.set()
        await manager.shutdown()
    assert (failed.close_count, fresh.close_count) == (1, 1)


@pytest.mark.asyncio
async def test_fatal_media_callback_buffers_events_during_delivery_and_teardown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both the triggering event and a later arrival during fatal cleanup reach the replacement."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    received = ReceivedFrameKey("@alice:example.org", "ALICEDEV", "unused", 2, 1_000)
    event = cast("AuthenticatedToDeviceEvent", SimpleNamespace(authenticated_sender=object()))
    later = cast("AuthenticatedToDeviceEvent", SimpleNamespace(authenticated_sender=object()))
    payload = b"buffered"
    monkeypatch.setattr(CallSession, "_distribute_keys", AsyncMock())
    monkeypatch.setattr(
        FrameKeyManager,
        "receive",
        lambda _self, incoming, *, participant_identity: SimpleNamespace(
            participant_identity=participant_identity,
            key=payload,
            key_index=incoming.key_index,
        ),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.authenticated_sender_is_current", lambda *_: True)
    closing, release_close = asyncio.Event(), asyncio.Event()

    class FailingBridge(FakeBridge):
        def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
            assert (participant_identity, key, key_index) == ("@alice:example.org:ALICEDEV", payload, 2)
            assert self.on_own_key_failure is not None
            self.on_own_key_failure()

        async def aclose(self) -> None:
            closing.set()
            await release_close.wait()
            await super().aclose()

    failed, fresh = FailingBridge(), FakeBridge()
    bridges = iter((failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges), clock_ms=lambda: 1_000)
    parse = Mock(side_effect=[(ROOM_ID, received), (ROOM_ID, replace(received, key_index=3))])
    monkeypatch.setattr(manager, "_key_transport", Mock(parse_incoming=parse))
    delays = _record_retry_delays(manager)
    try:
        await _reconcile_roster(manager, client, room, _remote_member_event())
        room_call = _call_state(manager)
        session = room_call.session
        assert session is not None
        manager._on_frame_key(event)
        assert session.stopped

        await asyncio.wait_for(closing.wait(), 2)
        assert room_call.session is session
        manager._on_frame_key(later)
        assert [queued.event for queued in room_call.pending_keys.values()] == [event, later]

        release_close.set()
        await _settle_call_recovery(manager)
        assert room_call.session is not None
        assert room_call.session.deps.bridge is fresh
        assert fresh.frame_keys == [("@alice:example.org:ALICEDEV", payload, index) for index in (2, 3)]
        assert not room_call.pending_keys
        assert failed.close_count == 1
        assert delays == [1.0]
        assert client.room_send.await_count == 1
    finally:
        release_close.set()
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_replays_key_after_transient_admission_fetch_failure(tmp_path: Path) -> None:
    """A one-shot to-device key survives a transient roster-fetch failure."""
    client = _client()
    client.rooms = {ROOM_ID: _room(encrypted=True)}
    message = "offline"
    client.room_get_state.side_effect = [
        aiohttp.ClientError(message),
        _state_response(_remote_member_event()),
    ]
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))
    assert _call_state(manager).pending_keys
    await manager.reconcile_joined_rooms()

    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys
    assert not _call_state(manager).pending_keys
    await manager.shutdown()


@pytest.mark.asyncio
async def test_manager_ignores_plaintext_custom_key_event(tmp_path: Path) -> None:
    """Only custom events carrying authenticated Olm provenance reach key intake."""
    authenticated = _frame_key_event()
    raw = nio.UnknownToDeviceEvent.from_dict(authenticated.source)
    assert isinstance(raw, nio.UnknownToDeviceEvent)
    client = _client()
    client.rooms = {ROOM_ID: _room(encrypted=True)}
    manager = _manager(client, FakeBridge(), tmp_path)

    await manager.on_to_device_event(raw)

    assert not _call_state(manager).pending_keys
    client.room_get_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_replays_a_key_received_before_active_roster_update(tmp_path: Path) -> None:
    """An unmatched key survives stale federation state until its device appears."""
    client = _client()
    room = _room(encrypted=True)
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    await _deliver(
        manager,
        manager.on_to_device_event(_frame_key_event(user_id="@alice:example.org", device_id="ALICESECOND")),
    )

    assert _call_state(manager).pending_keys
    assert ("@alice:example.org:ALICESECOND", b"A" * 16, 2) not in bridge.frame_keys

    client.room_get_state.return_value = _state_response(
        _remote_member_event(),
        _remote_member_event(user="@alice:example.org", device="ALICESECOND"),
    )
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    assert ("@alice:example.org:ALICESECOND", b"A" * 16, 2) in bridge.frame_keys
    assert not _call_state(manager).pending_keys


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_accepts_key_for_alias_only_configured_room(tmp_path: Path) -> None:
    """To-device admission uses the cached room alias just like room events."""
    config = Config(
        agents={
            "helper": AgentConfig(
                display_name="Helper",
                rooms=["#voice:example.org"],
                access=ResponderAccessConfig(users=["@alice:example.org"]),
            ),
        },
        models={},
        calls=_realtime_calls(),
    )
    room = _room(encrypted=True)
    room.canonical_alias = "#voice:example.org"
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config)

    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))

    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys
    assert not _call_state(manager).pending_keys
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_expires_pending_key_from_device_outside_roster(tmp_path: Path) -> None:
    """An unmatched key stays bounded briefly, then expires without a retry loop."""
    client = _client()
    client.rooms = {ROOM_ID: _room(encrypted=True)}
    client.room_get_state.return_value = _state_response(_remote_member_event(device="DIFFERENTDEV"))
    bridge = FakeBridge()
    clock = [1_000]
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: clock[0])

    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))

    assert _call_state(manager).pending_keys
    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) not in bridge.frame_keys
    assert _call_state(manager).retry_task is None

    clock[0] += _PENDING_KEY_TTL_MS + 1
    await _deliver(manager, manager.on_room_event(_room(encrypted=True), _member_unknown_event()))

    assert not _call_state(manager).pending_keys
    await manager.shutdown()


def test_manager_bounds_and_deduplicates_pending_keys() -> None:
    """A stalled join cannot accumulate an unbounded to-device key backlog."""
    pending: dict[tuple[str, str, int], _PendingFrameKey] = {}
    for index in range(_MAX_PENDING_KEYS_PER_ROOM + 1):
        _queue_pending_key(
            pending,
            ReceivedFrameKey(
                user_id="@alice:example.org",
                claimed_device_id="ALICEDEV",
                key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
                key_index=index,
                received_at_ms=index,
            ),
            _frame_key_event(),
        )

    assert len(pending) == _MAX_PENDING_KEYS_PER_ROOM
    assert ("@alice:example.org", "ALICEDEV", 0) not in pending

    replacement = ReceivedFrameKey(
        user_id="@alice:example.org",
        claimed_device_id="ALICEDEV",
        key_base64="QkJCQkJCQkJCQkJCQkJCQg==",
        key_index=1,
        received_at_ms=999,
    )
    _queue_pending_key(pending, replacement, _frame_key_event())
    assert len(pending) == _MAX_PENDING_KEYS_PER_ROOM
    assert pending[("@alice:example.org", "ALICEDEV", 1)].received is replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("revoked", [False, True])
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_replays_a_key_received_while_starting(
    tmp_path: Path,
    revoked: bool,
) -> None:
    """A key received after call membership publication is applied once the bridge is ready."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    agent_starting = asyncio.Event()
    release_agent = asyncio.Event()

    async def blocked_start_agent(options: VoiceAgentOptions) -> None:
        bridge.agent_options = options
        agent_starting.set()
        await release_agent.wait()

    bridge.start_agent = blocked_start_agent  # type: ignore[method-assign]
    join_task = asyncio.create_task(
        _deliver(manager, manager.on_room_event(_room(encrypted=True), _member_unknown_event())),
    )
    await asyncio.wait_for(agent_starting.wait(), timeout=1)

    key_task = asyncio.create_task(_deliver(manager, manager.on_to_device_event(_frame_key_event())))
    for _ in range(20):
        if _call_state(manager).pending_keys:
            break
        await asyncio.sleep(0)
    assert _call_state(manager).pending_keys
    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) not in bridge.frame_keys

    if revoked:
        client.olm.device_store["@alice:example.org"]["ALICEDEV"].deleted = True
    release_agent.set()
    await asyncio.gather(join_task, key_task)

    assert (("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys) is (not revoked)
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_manager_key_admission_uses_one_authoritative_state_fetch(tmp_path: Path) -> None:
    """Key admission reuses normal reconciliation instead of fetching state twice."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    client.room_get_state.return_value = _state_response(_remote_member_event())

    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))

    client.room_get_state.assert_awaited_once_with(ROOM_ID)
    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys
    assert not _call_state(manager).pending_keys
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_frame_key_floods_share_background_state_reads(tmp_path: Path) -> None:
    """Frame keys arriving before a session settle at once and coalesce their state reads."""
    client = _client()
    client.rooms = {ROOM_ID: _room(encrypted=True)}
    release_state = asyncio.Event()

    async def slow_state(_room_id: str) -> nio.RoomGetStateResponse:
        await release_state.wait()
        return _state_response(_remote_member_event())

    client.room_get_state.side_effect = slow_state
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    async with asyncio.timeout(1):
        for _ in range(20):
            await manager.on_to_device_event(_frame_key_event())
            await asyncio.sleep(0)
    assert client.room_get_state.await_count == 1

    release_state.set()
    await _deliver(manager, asyncio.sleep(0))

    # The flood shares the in-flight read and one follow-up read.
    assert client.room_get_state.await_count == 2
    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys
    assert not _call_state(manager).pending_keys
    await manager.shutdown()


@pytest.mark.asyncio
async def test_livekit_service_rejects_participant_selected_remote_focus() -> None:
    """A server-hosted agent never dials a participant-selected remote focus."""
    members = [
        _member(
            "@oldest:remote.example",
            "OLD",
            created_ts=1,
            livekit_service_url="https://rtc.remote.example/",
        ),
        _member("@newer:example.org", "NEW", created_ts=2),
    ]

    service = await resolve_livekit_service(
        members,
        user_id=BOT_USER,
        configured_url=SERVICE_URL,
        ssl_verify=True,
    )

    assert service is None


@pytest.mark.asyncio
async def test_livekit_service_rejects_unconfigured_same_server_focus() -> None:
    """A local participant cannot redirect the server-hosted agent to another focus."""
    member = _member(
        "@alice:example.org",
        "ALICEDEV",
        livekit_service_url="https://rtc.founder.example",
    )

    service = await resolve_livekit_service(
        [member],
        user_id=BOT_USER,
        configured_url=SERVICE_URL,
        ssl_verify=True,
    )

    assert service is None


@pytest.mark.asyncio
async def test_manager_does_not_poll_untrusted_focus(tmp_path: Path) -> None:
    """An untrusted advertisement waits for a new room event instead of polling forever."""
    client = _client()
    client.room_get_state.return_value = _state_response(
        _remote_member_event(livekit_service_url="https://rtc.attacker.example"),
    )
    manager = _manager(client, FakeBridge(), tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
async def test_manager_retries_transient_focus_discovery_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A temporary well-known outage retains the bounded reconciliation retry."""

    async def fail_discovery(*_args: object, **_kwargs: object) -> None:
        message = "offline"
        raise httpx.ConnectError(message)

    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.discover_livekit_service_url", fail_discovery)
    config = _config()
    config.calls.livekit_service_url = None
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    manager = _manager(client, FakeBridge(), tmp_path, config)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_discovered_livekit_service_is_reused_for_joins_shortly_after(monkeypatch: pytest.MonkeyPatch) -> None:
    """Joins within the discovery's maximum age skip the well-known read; an older discovery is read again."""
    discovered: dict[tuple[str, bool, bool], tuple[str, float]] = {}
    monkeypatch.setattr("mindroom.matrix_rtc.focus._discovered_service_urls", discovered)
    reads: list[str] = []

    async def read_well_known(server_name: str, **_kwargs: object) -> str:
        reads.append(server_name)
        return SERVICE_URL

    monkeypatch.setattr("mindroom.matrix_rtc.focus._read_livekit_service_url", read_well_known)
    members = [_member("@alice:example.org", "ALICEDEV")]

    async def resolve() -> str | None:
        return await resolve_livekit_service(members, user_id=BOT_USER, configured_url=None, ssl_verify=True)

    assert await resolve() == SERVICE_URL
    assert await resolve() == SERVICE_URL
    assert reads == ["example.org"]

    [(key, (url, _read_at))] = discovered.items()
    discovered[key] = (url, time.monotonic() - 601)
    assert await resolve() == SERVICE_URL
    assert reads == ["example.org", "example.org"]


@pytest.mark.asyncio
async def test_remembered_livekit_service_is_reread_when_a_caller_follows_a_changed_well_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A remembered discovery that differs from the caller's focus is read again before the call is refused."""
    well_known = [SERVICE_URL]
    reads: list[str] = []

    async def read_well_known(server_name: str, **_kwargs: object) -> str:
        reads.append(server_name)
        return well_known[-1]

    monkeypatch.setattr("mindroom.matrix_rtc.focus._read_livekit_service_url", read_well_known)

    async def resolve(advertised_url: str) -> str | None:
        return await resolve_livekit_service(
            [_member("@alice:example.org", "ALICEDEV", livekit_service_url=advertised_url)],
            user_id=BOT_USER,
            configured_url=None,
            ssl_verify=True,
        )

    assert await resolve(SERVICE_URL) == SERVICE_URL
    well_known.append("https://rtc2.example.org")
    assert await resolve("https://rtc2.example.org") == "https://rtc2.example.org"
    assert len(reads) == 2
    # The old focus is refused once a fresh read confirms the well-known no longer names it.
    assert await resolve(SERVICE_URL) is None
    assert len(reads) == 3


@pytest.mark.asyncio
async def test_manager_does_not_retry_invalid_sfu_grant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Malformed authorization-service output waits for new state instead of polling."""

    async def invalid_grant(*_args: object, **_kwargs: object) -> SfuGrant:
        message = "invalid grant"
        raise ValueError(message)

    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", invalid_grant)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    manager = _manager(client, FakeBridge(), tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is None
    assert _call_state(manager).retry_attempts is None


@pytest.mark.asyncio
async def test_livekit_service_recovers_inherited_focus_after_founder_leaves() -> None:
    """A remote follower may inherit and advertise the trusted local focus."""
    follower = _member(
        "@follower:follower.example",
        "FOLLOWER",
        livekit_service_url=SERVICE_URL,
    )

    service = await resolve_livekit_service(
        [follower],
        user_id=BOT_USER,
        configured_url=SERVICE_URL,
        ssl_verify=True,
    )

    assert service == SERVICE_URL


@pytest.mark.asyncio
async def test_active_session_keeps_pinned_focus_after_founder_leaves(tmp_path: Path) -> None:
    """A follower's advertisement cannot tear down an already trusted session."""
    now_ms = int(time.time() * 1000)
    founder = _remote_member_event(device="FOUNDER", created_ts=now_ms)
    follower = _remote_member_event(device="FOLLOWER", created_ts=now_ms + 1)
    client = _client()
    client.room_get_state.return_value = _state_response(founder, follower)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    room = _room()

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    client.room_get_state.return_value = _state_response(
        _remote_member_event(
            device="FOLLOWER",
            created_ts=now_ms + 1,
            livekit_service_url="https://rtc.remote.example",
        ),
    )
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))

    assert _call_state(manager).session is not None
    assert not bridge.closed
    assert bridge.participant_rosters[-1] == frozenset({"@alice:example.org:FOLLOWER"})
    await manager.shutdown()


@pytest.mark.asyncio
async def test_sfu_grant_fetch_uses_local_network_trust(monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator-selected authorization service may resolve to local infrastructure."""
    seen: dict[str, object] = {}

    async def capture_grant(service_url: str, **kwargs: object) -> SfuGrant:
        seen["service_url"] = service_url
        seen.update(kwargs)
        return GRANT

    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", capture_grant)

    assert await fetch_sfu_grant(_client(), ROOM_ID, SERVICE_URL, ssl_verify=True) == GRANT
    assert seen["service_url"] == SERVICE_URL
    assert seen["allow_private_networks"] is True


@pytest.mark.asyncio
async def test_livekit_service_rejects_insecure_remote_focus() -> None:
    """A remote plaintext focus cannot receive the bot's OpenID token."""
    member = _member(
        "@alice:remote.example",
        "ALICEDEV",
        livekit_service_url="http://rtc.remote.example",
    )

    service = await resolve_livekit_service(
        [member],
        user_id=BOT_USER,
        configured_url=None,
        ssl_verify=True,
    )

    assert service is None


@pytest.mark.asyncio
async def test_transient_state_fetch_error_keeps_active_session(tmp_path: Path) -> None:
    """A homeserver error on state fetch must not tear down a live call."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.connected_grant is GRANT

    client.room_get_state.return_value = nio.RoomGetStateError("503 upstream sad")
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert not bridge.closed

    # A genuinely empty call still ends the session.
    client.room_get_state.return_value = nio.RoomGetStateResponse([], ROOM_ID)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("first_failure", [nio.RoomGetStateError("503 upstream sad"), aiohttp.ClientError("offline")])
async def test_state_fetch_failure_retries_without_another_call_event(
    first_failure: object,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Startup reconciliation recovers after response and transport failures."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_RETRY_DELAYS_S", (0.0,))
    client = _client()
    client.room_get_state.side_effect = [first_failure, _state_response(_remote_member_event())]
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    for _ in range(20):
        if bridge.connected_grant is not None:
            break
        await asyncio.sleep(0)

    assert bridge.connected_grant is GRANT
    await manager.shutdown()


@pytest.mark.asyncio
async def test_shutdown_drains_retry_during_reconciliation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A retry remains tracked while its homeserver reconciliation is in flight."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_RETRY_DELAYS_S", (0.0,))
    entered_retry = asyncio.Event()
    retry_cancelled = asyncio.Event()
    calls = 0

    async def fetch_state(_room_id: str) -> nio.RoomGetStateResponse | nio.RoomGetStateError:
        nonlocal calls
        calls += 1
        if calls == 1:
            return nio.RoomGetStateError("503 upstream sad")
        entered_retry.set()
        try:
            await asyncio.Event().wait()
        finally:
            retry_cancelled.set()
        return _state_response()

    client = _client()
    client.room_get_state.side_effect = fetch_state
    manager = _manager(client, FakeBridge(), tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    await entered_retry.wait()
    assert _call_state(manager).retry_task is None
    assert manager._background_tasks

    await manager.shutdown()

    assert retry_cancelled.is_set()
    assert _call_state(manager).retry_task is None
    assert manager._background_tasks == set()


@pytest.mark.asyncio
async def test_call_member_expiry_reconciles_without_a_new_event(tmp_path: Path) -> None:
    """An expired membership cannot keep a media session alive once the caller's media is gone too."""
    now_ms = [1_000]
    call_event = _remote_member_event(created_ts=1_000, expires_ms=1)
    client = _client()
    client.room_get_state.return_value = _state_response(call_event)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: now_ms[0])

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    now_ms[0] = 1_001
    for _ in range(20):
        if bridge.roster_vacated:
            break
        await asyncio.sleep(0.001)

    # The caller is still in the room, so the session waits for the bridge's SFU verdict.
    assert bridge.roster_vacated
    assert not bridge.closed
    await _caller_leaves_sfu(manager, bridge)
    assert bridge.closed
    await manager.shutdown()


def _lapsed_membership_state(*, created_ts: int) -> nio.RoomGetStateResponse:
    """Alice is still in the room, but her call membership is empty: her delayed leave event fired."""
    lapsed = {**_remote_member_event(created_ts=created_ts), "content": {}}
    return nio.RoomGetStateResponse([lapsed, _room_member_event()], ROOM_ID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_lapsed_caller_membership_keeps_the_call_and_its_frame_keys(tmp_path: Path) -> None:
    """A caller whose membership lapsed while their media stayed in the SFU keeps talking to the same session.

    Leaving would start a new session that misses the frame key the caller rotated meanwhile.
    """
    joined_ts = int(time.time() * 1000)
    room = _room(encrypted=True)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts))
    bridges: list[FakeBridge] = []

    def bridge_factory(_identity: str, _e2ee: bool) -> FakeBridge:
        bridges.append(FakeBridge())
        return bridges[-1]

    manager = _manager(client, FakeBridge(), tmp_path, bridge_factory=bridge_factory)
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    [bridge] = bridges
    session = _call_state(manager).session
    assert session is not None

    client.room_get_state.return_value = _lapsed_membership_state(created_ts=joined_ts)
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert bridge.roster_vacated
    assert not bridge.closed
    assert _call_state(manager).session is session

    # The caller rotates its key when its own membership lapses; the held roster still admits it.
    await _deliver(manager, manager.on_to_device_event(_frame_key_event()))
    assert ("@alice:example.org:ALICEDEV", b"A" * 16, 2) in bridge.frame_keys

    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts + 8_000))
    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert not bridge.roster_vacated
    assert bridge.participant_rosters[-1] == frozenset({"@alice:example.org:ALICEDEV"})
    assert _call_state(manager).session is session
    assert len(bridges) == 1
    await manager.shutdown()


@pytest.mark.asyncio
async def test_roster_gap_ends_the_call_after_its_grace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A caller whose membership never returns cannot hold the agent in the call."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._ROSTER_GAP_GRACE_MS", 5)
    joined_ts = int(time.time() * 1000)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts))
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    client.room_get_state.return_value = _lapsed_membership_state(created_ts=joined_ts)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.roster_vacated
    assert not bridge.closed

    for _ in range(200):
        if bridge.closed:
            break
        await asyncio.sleep(0.005)
        while tasks := tuple(manager._reconcile_tasks.values()):
            await asyncio.gather(*tasks)
    assert bridge.closed
    assert _call_state(manager).logical_call is None
    await manager.shutdown()


async def _never_answers(_room_id: str) -> nio.RoomGetStateResponse:
    """Hang like a state read whose connection nio keeps retrying."""
    await asyncio.Event().wait()
    raise AssertionError


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "hang"])
async def test_roster_gap_deadline_ends_the_call_when_room_state_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: str,
) -> None:
    """An unreachable homeserver cannot keep a call whose roster already emptied past its grace."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._STATE_FETCH_TIMEOUT_S", 0.01)
    now_ms = [int(time.time() * 1000)]
    joined_ts = now_ms[0]
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts))
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: now_ms[0])
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    client.room_get_state.return_value = _lapsed_membership_state(created_ts=joined_ts)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.roster_vacated

    if failure == "error":
        client.room_get_state.return_value = nio.RoomGetStateError("503 upstream unavailable")
    else:
        client.room_get_state.side_effect = _never_answers
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert not bridge.closed

    now_ms[0] += 60_000
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.closed
    assert _call_state(manager).logical_call is None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_caller_who_leaves_the_room_during_a_roster_gap_ends_the_call(tmp_path: Path) -> None:
    """Only a caller still in the room holds a lapsed call; leaving the room ends it at once."""
    joined_ts = int(time.time() * 1000)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts))
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    client.room_get_state.return_value = _lapsed_membership_state(created_ts=joined_ts)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert not bridge.closed

    lapsed = {**_remote_member_event(created_ts=joined_ts), "content": {}}
    client.room_get_state.return_value = nio.RoomGetStateResponse(
        [lapsed, _room_member_event(membership="leave")],
        ROOM_ID,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.closed
    await manager.shutdown()


@pytest.mark.asyncio
async def test_hang_up_ends_a_held_call_when_the_caller_leaves_the_sfu(tmp_path: Path) -> None:
    """A caller who hangs up leaves the SFU right after their membership, which ends the held session."""
    joined_ts = int(time.time() * 1000)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=joined_ts))
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    client.room_get_state.return_value = _lapsed_membership_state(created_ts=joined_ts)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    await _caller_leaves_sfu(manager, bridge)

    assert bridge.closed
    assert _call_state(manager).session is None
    # The bot cleared its own membership state event on leave.
    final_args, final_kwargs = client.room_put_state.await_args_list[-1]
    assert final_args[2] == {}
    assert final_kwargs["state_key"] == membership_state_key(BOT_USER, BOT_DEVICE)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_staggered_call_member_expiries_share_the_reconcile_interval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Planted call entries expiring one after another cannot replay back-to-back state reads."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_MIN_INTERVAL_S", 60)
    now_ms = int(time.time() * 1000)
    planted = [
        _remote_member_event("@mallory:example.org", f"PLANTED{index}", created_ts=now_ms, expires_ms=50 + index)
        for index in range(40)
    ]
    client = _client()
    client.room_get_state.return_value = _state_response(*planted)
    manager = _manager(client, FakeBridge(), tmp_path)

    await manager.on_room_event(_room(), _member_unknown_event())
    await asyncio.sleep(max(0, now_ms + 100 - time.time() * 1000) / 1000)

    # Every planted entry has expired, and the expiry waits for the coalescer's next interval.
    assert client.room_get_state.await_count == 1
    assert ROOM_ID in manager._reconcile_requests
    await manager.shutdown()


@pytest.mark.asyncio
async def test_shutdown_during_join_stops_the_new_session(tmp_path: Path) -> None:
    """The terminal fence cancels startup without clearing membership over an in-flight publish."""
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    client.room_get_state.return_value = _state_response(_remote_member_event())

    publishing, cancelled = asyncio.Event(), asyncio.Event()
    release = asyncio.Event()

    async def publish(_room_id: str, _event_type: str, content: dict, **_kwargs: object) -> None:
        if content:
            publishing.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                await release.wait()
                raise

    client.room_put_state.side_effect = publish
    join = asyncio.create_task(_deliver(manager, manager.on_room_event(_room(), _member_unknown_event())))
    try:
        await asyncio.wait_for(publishing.wait(), 2)
        manager.begin_shutdown()
        await _wait_until(cancelled.is_set)
        assert not bridge.closed
        assert client.room_put_state.await_count == 1
    finally:
        release.set()
        try:
            await asyncio.wait_for(join, 2)
        finally:
            await asyncio.wait_for(manager.shutdown(), 2)

    assert bridge.close_count == 1
    assert bridge.agent_options is None
    joined, cleared = client.room_put_state.await_args_list
    assert joined.args[2]
    assert cleared.args[2] == {}


@pytest.mark.asyncio
async def test_bridge_connect_failure_is_a_clean_join_failure(tmp_path: Path) -> None:
    """livekit-native connect errors become an ordinary failed join, not a crash."""
    client = _client()
    bridge = FakeBridge()

    async def exploding_connect(_grant: SfuGrant) -> None:
        bridge.connected_grant = GRANT
        msg = "sdk boom"
        raise RuntimeError(msg)

    bridge.connect = exploding_connect  # type: ignore[method-assign]
    manager = _manager(client, bridge, tmp_path)
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.agent_options is None
    assert bridge.closed
    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_call_events_cannot_bypass_pending_join_backoff(tmp_path: Path) -> None:
    """Sync echoes and membership refreshes must not bypass join backoff."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    manager = _manager(client, FakeBridge(), tmp_path)
    join = AsyncMock(return_value="retry")
    manager._join = join  # type: ignore[method-assign]

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert join.await_count == 1
    assert _call_state(manager).retry_task is not None

    room_call = _call_state(manager)
    retry_task = room_call.retry_task
    assert retry_task is not None
    room_call.retry_task = None
    retry_task.cancel()
    await asyncio.gather(retry_task, return_exceptions=True)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert join.await_count == 1
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["realtime", "cascaded", "live"])
async def test_call_retries_reuse_per_call_session_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
) -> None:
    """Media reconnects retain chat history until the remote call empties."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._RECONCILE_RETRY_DELAYS_S", (0.0,))
    session_ids: list[str] = []

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        session_ids.append(cast("str", kwargs["session_id"]))
        return CallAgentTooling(
            tools=(),
            instructions="",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    config = {"realtime": _config, "cascaded": _cascaded_config, "live": _live_config}[backend]()
    manager = _manager(client, FakeBridge(), tmp_path, config)
    results = iter(("retry", "joined", "joined"))

    async def fake_join(
        room: nio.MatrixRoom,
        _room_call: _RoomCall,
        logical_call: _LogicalCallState,
        members: list[CallMember],
        *,
        agent_call_events: tuple[dict, ...],
    ) -> str:
        assert agent_call_events == ()
        await manager._build_tooling(
            room.room_id,
            requester_id=members[0].user_id,
            session_id=logical_call.agent_session_id,
            call_config=manager._call_config,
        )
        return next(results)

    manager._join = fake_join  # type: ignore[method-assign]

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    for _ in range(20):
        if len(session_ids) == 2:
            break
        await asyncio.sleep(0)

    assert len(session_ids) == 2
    assert session_ids[0] == session_ids[1]
    assert session_ids[0].startswith(f"{ROOM_ID}:call:")

    client.room_get_state.return_value = _state_response()
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert session_ids[2] != session_ids[0]
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [True, False])
async def test_terminal_voice_close_stops_session_and_retries_only_when_allowed(
    tmp_path: Path,
    retryable: bool,
) -> None:
    """A terminal voice close cannot leave live Matrix membership behind."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_terminated is not None

    bridge.agent_options.on_session_terminated(retryable)
    await asyncio.gather(*list(manager._background_tasks))

    assert bridge.closed
    assert _call_state(manager).session is None
    assert (_call_state(manager).retry_task is not None) is retryable
    await manager.shutdown()


def _record_retry_delays(manager: CallManager) -> list[float]:
    """Record each scheduled reconcile retry delay, then run the retry without waiting."""
    delays: list[float] = []
    retry_reconcile = manager._retry_reconcile

    async def record_retry(room: nio.MatrixRoom, delay_s: float) -> None:
        delays.append(delay_s)
        await retry_reconcile(room, 0)

    manager._retry_reconcile = record_retry  # type: ignore[method-assign]
    return delays


async def _fail_active_session(manager: CallManager, bridge: FakeBridge, notice: str) -> None:
    """Fail the joined voice session retryably, then settle its teardown and rejoin."""
    assert _call_state(manager).session is not None
    options = bridge.agent_options
    assert options is not None
    assert options.on_session_error is not None
    assert options.on_session_terminated is not None
    options.on_session_error(notice)
    options.on_session_terminated(True)
    await _settle_call_recovery(manager)


async def _settle_call_recovery(manager: CallManager) -> None:
    """Wait for failure reporting, termination and any scheduled rejoin."""
    while tasks := [task for task in (*manager._background_tasks, _call_state(manager).retry_task) if task is not None]:
        await asyncio.gather(*tasks)


@pytest.mark.asyncio
async def test_repeated_session_failures_back_off_and_notify_once_per_call(tmp_path: Path) -> None:
    """A provider that fails every session cannot make the agent rejoin and post notices every second."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    delays = _record_retry_delays(manager)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    for _ in range(5):
        await _fail_active_session(manager, bridge, "Voice call error: connection failed.")

    assert delays == [1.0, 5.0, 5.0, 5.0, 5.0]
    assert client.room_send.await_count == 1

    client.room_get_state.return_value = _state_response()
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    await _fail_active_session(manager, bridge, "Voice call error: connection failed.")

    assert delays[-1] == 1.0
    assert client.room_send.await_count == 2
    await manager.shutdown()


@pytest.mark.asyncio
async def test_session_failure_after_stable_session_retries_quickly(tmp_path: Path) -> None:
    """A one-off failure after the call has worked for a while still rejoins after the first delay."""
    now_ms = [int(time.time() * 1000)]
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: now_ms[0])
    delays = _record_retry_delays(manager)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    await _fail_active_session(manager, bridge, "Voice call error: connection failed.")
    await _fail_active_session(manager, bridge, "Voice call error: connection failed.")
    now_ms[0] += 60_000
    await _fail_active_session(manager, bridge, "Voice call error: connection failed.")

    assert delays == [1.0, 5.0, 1.0]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_slow_teardown_does_not_count_as_a_stable_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Time spent stopping a failed session is not time the call worked."""
    now_ms = [int(time.time() * 1000)]
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, clock_ms=lambda: now_ms[0])
    delays = _record_retry_delays(manager)

    async def slow_stop(session: CallSession, **kwargs: str) -> None:
        now_ms[0] += 60_000
        await _stop_session(session, **kwargs)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager._stop_session", slow_stop)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    for _ in range(3):
        await _fail_active_session(manager, bridge, "Voice call error: connection failed.")

    assert delays == [1.0, 5.0, 5.0]
    await manager.shutdown()


@pytest.mark.asyncio
async def test_undelivered_failure_notice_is_posted_on_the_next_failure(tmp_path: Path) -> None:
    """A notice that Matrix rejected is not counted as reported for the call."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.side_effect = [
        nio.RoomSendError("M_UNKNOWN: temporarily unavailable"),
        nio.RoomSendResponse("$notice", ROOM_ID),
    ]
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    _record_retry_delays(manager)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    for _ in range(3):
        await _fail_active_session(manager, bridge, "Voice call error: connection failed.")

    assert client.room_send.await_count == 2
    await manager.shutdown()


@pytest.mark.asyncio
async def test_identical_error_during_a_pending_notice_posts_nothing_more(tmp_path: Path) -> None:
    """A provider retrying within one session repeats its error while the first notice is still sending."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    release = asyncio.Event()

    async def slow_send(**_kwargs: object) -> nio.RoomSendResponse:
        await release.wait()
        return nio.RoomSendResponse("$notice", ROOM_ID)

    client.room_send.side_effect = slow_send
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    options = bridge.agent_options
    assert options is not None
    assert options.on_session_error is not None

    options.on_session_error("Voice call error: connection failed.")
    await asyncio.sleep(0)
    options.on_session_error("Voice call error: connection failed.")
    release.set()
    await asyncio.gather(*list(manager._background_tasks))

    assert client.room_send.await_count == 1
    await manager.shutdown()


@pytest.mark.asyncio
async def test_voice_runtime_error_is_posted_as_actionable_room_notice(tmp_path: Path) -> None:
    """A connected-but-broken voice provider cannot fail as silent audio."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_error is not None

    notice = (
        "Voice call error: OpenAI Realtime rejected the configured credential. "
        "Update it, restart MindRoom, and rejoin the call."
    )
    bridge.agent_options.on_session_error(notice)
    await asyncio.gather(*list(manager._background_tasks))

    client.room_send.assert_awaited_once_with(
        room_id=ROOM_ID,
        message_type="m.room.message",
        content={
            "msgtype": "m.notice",
            "body": notice,
            "chat.mindroom.call_failure": {"version": 1},
        },
        ignore_unverified_devices=True,
    )
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_voice_runtime_error_waits_for_reload_and_rechecks_authorization(tmp_path: Path) -> None:
    """A queued call failure notice must not publish after its requester is revoked."""
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridge = FakeBridge()
    config = _config()
    gate = ResponseAdmissionGate()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        response_admission_gate=gate,
    )
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_error is not None
    assert gate.close_if_idle()

    bridge.agent_options.on_session_error("Voice call failed.")
    _set_helper_access(config)
    gate.reopen()
    await asyncio.gather(*list(manager._background_tasks))

    client.room_send.assert_not_awaited()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_voice_runtime_error_does_not_report_success_without_delivery(tmp_path: Path) -> None:
    """A normalized delivery failure remains visible in call diagnostics."""
    manager = _manager(_client(), FakeBridge(), tmp_path)

    with (
        patch("mindroom.matrix_rtc.call_manager.send_room_event_result", new=AsyncMock(return_value=None)),
        patch("mindroom.matrix_rtc.call_manager.logger.warning") as warning,
    ):
        await manager._send_call_failure_notice(
            ROOM_ID,
            _RoomCall(_room()).start_logical_call("@alice:example.org"),
            "Voice call failed.",
        )

    warning.assert_called_once_with(
        "call_failure_notice_send_failed",
        room_id=ROOM_ID,
        error="no Matrix response",
    )
    await manager.shutdown()


@pytest.mark.asyncio
async def test_nonretryable_terminal_close_stays_quarantined_until_next_call(tmp_path: Path) -> None:
    """The bot's own membership clear echo cannot reopen a terminal call."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_terminated is not None

    bridge.agent_options.on_session_terminated(False)
    await asyncio.gather(*list(manager._background_tasks))
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).session is None
    logical_call = _call_state(manager).logical_call
    assert logical_call is not None
    assert logical_call.join_block is not None

    client.room_get_state.return_value = _state_response()
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    client.room_get_state.return_value = _state_response(_remote_member_event())
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).session is not None
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("upgrade", [False, True])
async def test_nonretryable_terminal_close_reopens_when_the_caller_rejoins(tmp_path: Path, upgrade: bool) -> None:
    """A rejoin replaces the membership a closed client left behind, so the agent joins without the call emptying first."""
    created_ts = int(time.time() * 1000)
    client = _client()
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _reconcile_roster(manager, client, _room(), _remote_member_event(created_ts=created_ts))
    abandoned_call = _call_state(manager).logical_call
    assert abandoned_call is not None
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_terminated is not None

    if upgrade:
        abandoned_call.screen_device_id = "ALICEDEV"
    bridge.agent_options.on_session_terminated(False)
    await asyncio.gather(*list(manager._background_tasks))
    room = _room(encrypted=upgrade)
    if upgrade:
        await _reconcile_roster(manager, client, room, _remote_member_event(device="ALICESECOND"))
        assert _call_state(manager).logical_call is abandoned_call
        assert _call_state(manager).session is None

    # The left-behind membership refreshed with a later expiry is the same membership.
    refresh = _remote_member_event(created_ts=created_ts, expires_ms=20_000_000)
    await _reconcile_roster(manager, client, room, refresh)

    assert _call_state(manager).session is None
    assert _call_state(manager).logical_call is abandoned_call

    await _reconcile_roster(manager, client, room, _remote_member_event(created_ts=created_ts + 1_000))

    assert _call_state(manager).session is not None
    rejoined_call = _call_state(manager).logical_call
    assert rejoined_call is not None
    assert rejoined_call is not abandoned_call
    assert rejoined_call.join_block is None
    assert rejoined_call.screen_device_id is None
    assert rejoined_call.media_e2ee is upgrade
    await manager.shutdown()


@pytest.mark.asyncio
async def test_rejoin_reaching_an_ended_session_before_its_cleanup_starts_a_fresh_call(tmp_path: Path) -> None:
    """Cleanup that waited for the room lock blocks only the memberships the ended session had, then reconciles."""
    created_ts = int(time.time() * 1000)
    rejoin = _remote_member_event(created_ts=created_ts + 1_000)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event(created_ts=created_ts))
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)
    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    ended_session = _call_state(manager).session
    abandoned_call = _call_state(manager).logical_call
    assert ended_session is not None
    assert bridge.agent_options is not None
    assert bridge.agent_options.on_session_terminated is not None
    rejoined_member = parse_membership_event(rejoin)
    assert rejoined_member is not None

    bridge.agent_options.on_session_terminated(False)
    # A reconcile that held the room lock applies the rejoin to the ended session before its cleanup runs.
    await ended_session.on_members_changed([rejoined_member])
    client.room_get_state.return_value = _state_response(rejoin)
    await asyncio.gather(*list(manager._background_tasks))
    while tasks := tuple(manager._reconcile_tasks.values()):
        await asyncio.gather(*tasks)

    assert _call_state(manager).session is not None
    assert _call_state(manager).session is not ended_session
    assert _call_state(manager).logical_call is not abandoned_call
    await manager.shutdown()


@pytest.mark.asyncio
async def test_terminal_close_during_agent_start_cannot_leave_ghost_session(tmp_path: Path) -> None:
    """A close callback racing with join registration still removes the new session."""

    class ClosingBridge(FakeBridge):
        async def start_agent(self, options: CallVoiceAgentOptions) -> None:
            await super().start_agent(options)
            assert options.on_session_terminated is not None
            options.on_session_terminated(True)

    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = ClosingBridge()
    manager = _manager(client, bridge, tmp_path)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    await asyncio.gather(*list(manager._background_tasks))

    assert bridge.closed
    assert _call_state(manager).session is None
    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


def _plain_session(
    client: AsyncMock,
    bridge: FakeBridge,
    *,
    on_stopped: object = None,
) -> CallSession:
    async def fetch_grant() -> SfuGrant:
        return GRANT

    return CallSession(
        room_id=ROOM_ID,
        requester_id="@alice:example.org",
        e2ee_enabled=False,
        deps=CallSessionDeps(
            client=client,
            bridge=bridge,
            key_transport=FakeKeyTransport(),
            fetch_grant=fetch_grant,
            prepare_agent=_prepared(VoiceAgentOptions(instructions="x", model="m", api_key="k")),
            livekit_service_url=SERVICE_URL,
            start_is_allowed=lambda: True,
            on_stopped=on_stopped,  # type: ignore[arg-type]
        ),
    )


@pytest.mark.asyncio
async def test_grant_failure_closes_bridge_and_finalizes() -> None:
    """A pre-connect grant failure still runs the full session cleanup."""
    client = _client()
    bridge = FakeBridge()
    finalized: list[bool] = []

    async def fetch_grant() -> SfuGrant:
        message = "grant unavailable"
        raise aiohttp.ClientError(message)

    async def on_stopped() -> None:
        finalized.append(True)

    session = _plain_session(client, bridge, on_stopped=on_stopped)
    session.deps.fetch_grant = fetch_grant

    with pytest.raises(aiohttp.ClientError, match="grant unavailable"):
        await session.start([_member("@alice:example.org", "ALICEDEV")])

    assert bridge.closed
    assert finalized == [True]


@pytest.mark.asyncio
async def test_stop_closes_bridge_and_finalizes_when_clear_membership_fails() -> None:
    """Transport failures while clearing membership must not skip media teardown."""
    client = _client()
    client.room_put_state.side_effect = aiohttp.ClientError("network down")
    bridge = FakeBridge()
    finalized: list[bool] = []

    async def on_stopped() -> None:
        finalized.append(True)

    session = _plain_session(client, bridge, on_stopped=on_stopped)
    await session.stop()
    assert bridge.closed
    assert finalized == [True]


@pytest.mark.asyncio
async def test_stop_still_tears_down_on_unexpected_clear_error() -> None:
    """Even unexpected errors propagate only after aclose and finalization ran."""
    client = _client()
    client.room_put_state.side_effect = RuntimeError("bug")
    bridge = FakeBridge()
    finalized: list[bool] = []

    async def on_stopped() -> None:
        finalized.append(True)

    session = _plain_session(client, bridge, on_stopped=on_stopped)
    with pytest.raises(RuntimeError, match="bug"):
        await session.stop()
    assert bridge.closed
    assert finalized == [True]


@pytest.mark.asyncio
async def test_stop_drains_cancelled_background_tasks() -> None:
    """Session shutdown waits until cancelled background work has unwound."""
    session = _plain_session(_client(), FakeBridge())
    started = asyncio.Event()
    order: list[str] = []
    session.deps.begin_bridge_close = lambda: order.append("fence")

    async def background() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            order.append("background_cancelled")

    session._spawn(background())
    await started.wait()

    await session.stop()
    await session.stop()

    assert order == ["fence", "background_cancelled"]
    assert session._tasks == set()


@pytest.mark.asyncio
async def test_stop_cleanup_survives_caller_cancellation() -> None:
    """Cancelling one stop waiter cannot strand partially closed call state."""
    client = _client()
    bridge = FakeBridge()
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    finalized: list[bool] = []

    async def blocking_close() -> None:
        close_started.set()
        await release_close.wait()
        bridge.closed = True

    async def on_stopped() -> None:
        finalized.append(True)

    bridge.aclose = blocking_close  # type: ignore[method-assign]
    session = _plain_session(client, bridge, on_stopped=on_stopped)
    first_waiter = asyncio.create_task(session.stop())
    await close_started.wait()

    first_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_waiter

    release_close.set()
    await session.stop()

    assert bridge.closed
    assert finalized == [True]
    assert session._stop_task is not None
    assert session._stop_task.done()


@pytest.mark.asyncio
async def test_membership_refresh_retries_the_same_window_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed refresh retries the same iteration instead of skipping a window."""
    client = _client()
    error = MagicMock(spec=nio.RoomPutStateError)
    error.message = "boom"
    client.room_put_state.side_effect = [error, MagicMock()]
    session = _plain_session(client, FakeBridge())
    session._created_ts = 0

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) >= 4:
            session._stopped = True
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", fake_sleep)
    await session._membership_refresh_loop()

    assert client.room_put_state.await_count == 2
    assert session._refresh_iteration == 2
    # The second sleep is the short retry delay, not a full refresh window.
    assert sleeps[1] == pytest.approx(60.0)
    assert [call.args[2]["expires"] for call in client.room_put_state.await_args_list] == [
        2 * DEFAULT_MEMBERSHIP_EXPIRES_MS,
        2 * DEFAULT_MEMBERSHIP_EXPIRES_MS,
    ]


@pytest.mark.asyncio
async def test_session_retries_members_that_did_not_receive_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A skipped to-device send remains eligible until delivery succeeds."""

    class RetryTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )
            return [] if len(self.sent) == 1 else targets

    real_sleep = asyncio.sleep

    async def immediate_sleep(_seconds: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", immediate_sleep)
    bridge = FakeBridge()
    transport = RetryTransport()
    session = _session(_client(), bridge, transport, [1_000])
    alice = _member("@alice:example.org", "ALICEDEV")

    session._members = [alice]
    await session._distribute_keys()
    for _ in range(10):
        if len(transport.sent) == 2:
            break
        await real_sleep(0)

    assert len(transport.sent) == 2
    await session.stop()


@pytest.mark.asyncio
async def test_key_distribution_retry_survives_transport_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient homeserver failure cannot terminate the bounded retry chain."""

    class FlakyTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )
            if len(self.sent) == 1:
                return []
            if len(self.sent) == 2:
                message = "offline"
                raise aiohttp.ClientError(message)
            return targets

    real_sleep = asyncio.sleep

    async def immediate_sleep(_seconds: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", immediate_sleep)
    transport = FlakyTransport()
    session = _session(_client(), FakeBridge(), transport, [1_000])
    session._members = [_member("@alice:example.org", "ALICEDEV")]

    await session._distribute_keys()
    for _ in range(20):
        if len(transport.sent) == 3:
            break
        await real_sleep(0)

    assert len(transport.sent) == 3
    await session.stop()


@pytest.mark.asyncio
async def test_partial_key_send_failure_still_rotates_after_exposed_member_leaves() -> None:
    """A transport error cannot hide an earlier recipient from leave rotation."""

    class PartialFailureTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )
            if len(self.sent) == 1:
                message = "failed after first recipient"
                raise aiohttp.ClientError(message)
            return targets

    transport = PartialFailureTransport()
    session = _session(_client(), FakeBridge(), transport, [1_000])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    session._members = [alice, bob]

    with pytest.raises(aiohttp.ClientError):
        await session._distribute_keys()
    await session.on_members_changed([bob])

    assert [send["key_index"] for send in transport.sent] == [0, 1]
    assert transport.sent[1]["targets"] == [bob]
    await session.stop()


@pytest.mark.asyncio
async def test_key_distribution_serializes_roster_change_after_inflight_send() -> None:
    """A leaver during key delivery is followed by a rotation for the latest roster."""

    class BlockingTransport(FakeKeyTransport):
        def __init__(self) -> None:
            super().__init__()
            self.sending = asyncio.Event()
            self.release = asyncio.Event()

        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )
            if len(self.sent) == 1:
                self.sending.set()
                await self.release.wait()
            return targets

    transport = BlockingTransport()
    session = _session(_client(), FakeBridge(), transport, [1_000])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    session._members = [alice, bob]
    initial = asyncio.create_task(session._distribute_keys())
    await asyncio.wait_for(transport.sending.wait(), timeout=1)

    changed = asyncio.create_task(session.on_members_changed([bob]))
    await asyncio.sleep(0)
    transport.release.set()
    await initial
    await changed

    assert [send["key_index"] for send in transport.sent] == [0, 1]
    assert transport.sent[1]["targets"] == [bob]
    assert session._key_manager.update_memberships([bob], now_ms=1_001) is None
    await session.stop()


@pytest.mark.asyncio
async def test_rapid_roster_changes_preserve_key_activation_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending key keeps its own deadline; a newer rotation neither cancels nor delays it."""
    release_delays = asyncio.Event()
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def controlled_sleep(seconds: float) -> None:
        delays.append(seconds)
        await release_delays.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", controlled_sleep)
    bridge = FakeBridge()
    clock = [0]
    session = _session(_client(), bridge, FakeKeyTransport(), clock)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")

    session._members = [alice]
    await session._distribute_keys()
    clock[0] = 10_001
    session._members = [alice, bob]
    await session._distribute_keys()
    await real_sleep(0)
    clock[0] = 10_501
    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    await real_sleep(0)
    clock[0] = 10_502
    session._members = [alice, charlie]
    await session._distribute_keys()
    await real_sleep(0)

    assert [key_index for _, _, key_index in bridge.frame_keys] == [0]
    assert delays == [1.0, 1.0]
    release_delays.set()
    for _ in range(5):
        await real_sleep(0)

    assert [key_index for _, _, key_index in bridge.frame_keys] == [0, 1, 2]
    await session.stop()


@pytest.mark.asyncio
async def test_retry_during_slow_partial_leave_rotation_keeps_that_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A device the leave rotation missed gets the same key again; the rotation still activates."""
    release_delays = asyncio.Event()
    real_sleep = asyncio.sleep

    async def controlled_sleep(_seconds: float) -> None:
        await release_delays.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", controlled_sleep)
    clock = [0]
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")

    class SlowPartialRotationTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            await super().send_key(room_id=room_id, key_base64=key_base64, key_index=key_index, targets=targets)
            if key_index == 1 and bob in targets and len(targets) > 1:
                clock[0] += 10_500
                return [member for member in targets if member != bob]
            return targets

    transport = SlowPartialRotationTransport()
    bridge = FakeBridge()
    session = _session(_client(), bridge, transport, clock)

    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    clock[0] = 1_000
    session._members = [alice, bob]
    await session._distribute_keys()
    # The delivery retry (or an inbound-key wakeup) runs before the rotation activates.
    await session._distribute_keys()

    assert [sent["key_index"] for sent in transport.sent] == [0, 1, 1]
    assert transport.sent[2]["targets"] == [bob]
    release_delays.set()
    for _ in range(5):
        await real_sleep(0)
    assert {key_index for _, _, key_index in bridge.frame_keys} == {0, 1}
    await session.stop()


@pytest.mark.asyncio
async def test_wall_clock_jump_cannot_shorten_the_rotation_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """The activation deadline runs on monotonic time, so a forward clock correction changes nothing."""
    release_delays = asyncio.Event()
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def controlled_sleep(seconds: float) -> None:
        delays.append(seconds)
        await release_delays.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", controlled_sleep)
    wall = [0]
    monotonic = [0]
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), wall, monotonic)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")

    session._members = [alice]
    await session._distribute_keys()
    wall[0] = monotonic[0] = 10_001
    session._members = [alice, bob]
    await session._distribute_keys()
    wall[0] += 2_000
    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    await real_sleep(0)

    assert [key_index for _, _, key_index in bridge.frame_keys] == [0]
    assert delays == [1.0]
    await session.stop()


@pytest.mark.asyncio
async def test_reshare_after_slow_rotation_send_keeps_the_rotation_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rotated key activates one delay after its own send returns, even if a re-share follows at once."""
    release_delays = asyncio.Event()
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def controlled_sleep(seconds: float) -> None:
        delays.append(seconds)
        await release_delays.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", controlled_sleep)
    clock = [0]

    class SlowRotationTransport(FakeKeyTransport):
        async def send_key(
            self,
            *,
            room_id: str,
            key_base64: str,
            key_index: int,
            targets: list[CallMember],
        ) -> list[CallMember]:
            if key_index == 1 and len(targets) > 1:  # only the rotation's own send is slow
                clock[0] += 1_200
            return await super().send_key(
                room_id=room_id,
                key_base64=key_base64,
                key_index=key_index,
                targets=targets,
            )

    bridge = FakeBridge()
    session = _session(_client(), bridge, SlowRotationTransport(), clock)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")

    session._members = [alice]
    await session._distribute_keys()
    clock[0] = 10_001
    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    await real_sleep(0)

    assert [key_index for _, _, key_index in bridge.frame_keys] == [0]
    assert delays == [1.0]
    release_delays.set()
    for _ in range(5):
        await real_sleep(0)

    assert {key_index for _, _, key_index in bridge.frame_keys} == {0, 1}
    await session.stop()


def _own_indices(bridge: FakeBridge) -> list[int]:
    return [key_index for identity, _, key_index in bridge.frame_keys if identity == f"{BOT_USER}:{BOT_DEVICE}"]


class _HeldKeyTransport(FakeKeyTransport):
    """Holds the send of one key index open until released, or raises for it."""

    def __init__(self, *, hold: int | None = None, fail: int | None = None) -> None:
        super().__init__()
        self.hold, self.fail = hold, fail
        self.release = asyncio.Event()

    async def send_key(
        self,
        *,
        room_id: str,
        key_base64: str,
        key_index: int,
        targets: list[CallMember],
    ) -> list[CallMember]:
        if key_index == self.fail:
            msg = "send failed"
            raise OSError(msg)
        if key_index == self.hold:
            await self.release.wait()
        return await super().send_key(room_id=room_id, key_base64=key_base64, key_index=key_index, targets=targets)


@pytest.mark.asyncio
async def test_newer_rotation_cannot_postpone_an_older_keys_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A leave rotation switches at its own deadline even while a later joiner's rotation is still sending."""
    real_sleep = asyncio.sleep

    async def elapsed_sleep(_seconds: float) -> None:
        for _ in range(3):
            await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", elapsed_sleep)
    clock = [0]
    transport = _HeldKeyTransport(hold=2)
    bridge = FakeBridge()
    session = _session(_client(), bridge, transport, clock)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")
    dave = _member("@dave:example.org", "DAVEDEV")

    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    clock[0] = 1_000
    session._members = [alice, bob]  # charlie left: rotate to K1, whose send took past the grace
    await session._distribute_keys()
    clock[0] = 11_500
    session._members = [alice, bob, dave]  # a genuine late joiner: rotate to K2, whose send stays open
    k2 = asyncio.create_task(session._distribute_keys())
    for _ in range(10):
        await real_sleep(0)

    assert [sent["key_index"] for sent in transport.sent] == [0, 1]
    assert _own_indices(bridge) == [0, 1]
    transport.release.set()
    await k2
    for _ in range(10):
        await real_sleep(0)
    assert _own_indices(bridge) == [0, 1, 2]
    await session.stop()


@pytest.mark.asyncio
async def test_older_keys_timer_after_a_newer_key_applied_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late timer for an older key never overwrites the agent's slot 0 or moves its senders back."""
    timers: list[asyncio.Event] = []
    real_sleep = asyncio.sleep

    async def held_sleep(_seconds: float) -> None:
        timer = asyncio.Event()
        timers.append(timer)
        await timer.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", held_sleep)
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), [0])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    await session._distribute_keys()
    session._members = []
    await session._distribute_keys()
    await real_sleep(0)
    assert len(timers) == 2
    timers[1].set()
    for _ in range(5):
        await real_sleep(0)
    timers[0].set()
    for _ in range(5):
        await real_sleep(0)

    assert _own_indices(bridge) == [0, 2]
    await session.stop()


@pytest.mark.asyncio
async def test_raised_leave_rotation_send_still_retires_the_old_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rotation whose send raised still activates after the delay: callers hear silence, never the old key."""
    real_sleep = asyncio.sleep

    async def elapsed_sleep(_seconds: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", elapsed_sleep)
    bridge = FakeBridge()
    session = _session(_client(), bridge, _HeldKeyTransport(fail=1), [0])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    with pytest.raises(OSError, match="send failed"):
        await session._distribute_keys()
    for _ in range(5):
        await real_sleep(0)

    assert _own_indices(bridge) == [0, 1]
    await session.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("late_ms", "expected_sleep"),
    [(1_200, 0.0), (300, 0.7)],
)
async def test_timer_dispatched_late_waits_only_the_rest_of_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    late_ms: int,
    expected_sleep: float,
) -> None:
    """The deadline is fixed when the send ends, not when the timer task first runs."""
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def recorded_sleep(seconds: float) -> None:
        delays.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", recorded_sleep)
    clock = [0]
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), clock)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    await session._distribute_keys()
    clock[0] += late_ms  # the loop was busy before the timer task first ran
    for _ in range(5):
        await real_sleep(0)

    assert delays == [pytest.approx(expected_sleep)]
    assert _own_indices(bridge) == [0, 1]
    await session.stop()


@pytest.mark.asyncio
async def test_timer_woken_late_applies_once_without_sleeping_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timer that started on time but woke late applies the key at once."""
    wake = asyncio.Event()
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def late_sleep(seconds: float) -> None:
        delays.append(seconds)
        await wake.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", late_sleep)
    clock = [0]
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), clock)
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    await session._distribute_keys()
    await real_sleep(0)
    clock[0] += 5_000
    wake.set()
    for _ in range(5):
        await real_sleep(0)

    assert delays == [1.0]
    assert _own_indices(bridge) == [0, 1]
    await session.stop()


@pytest.mark.asyncio
async def test_inbound_key_aliasing_the_agents_identity_is_dropped() -> None:
    """An admitted device whose ``user_id:device_id`` string equals ours cannot install a key as us."""
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), [1_000])
    user, _, server = BOT_USER.partition(":")
    alias = _member(user, f"{server}:{BOT_DEVICE}")
    assert f"{alias.user_id}:{alias.device_id}" == f"{BOT_USER}:{BOT_DEVICE}"
    await session.start([_member("@alice:example.org", "ALICEDEV"), alias])
    bridge.frame_keys.clear()

    accepted = session.on_key_received(
        ReceivedFrameKey(
            user_id=alias.user_id,
            claimed_device_id=alias.device_id,
            key_base64="QUFBQUFBQUFBQUFBQUFBQQ==",
            key_index=2,
            received_at_ms=1_500,
        ),
    )

    assert accepted is True
    assert bridge.frame_keys == []
    await session.stop()


@pytest.mark.asyncio
async def test_own_key_install_failure_ends_the_session_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the bridge cannot install our new key, the call ends instead of sending on a retired key."""
    timers: list[asyncio.Event] = []
    real_sleep = asyncio.sleep

    async def held_sleep(_seconds: float) -> None:
        timer = asyncio.Event()
        timers.append(timer)
        await timer.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", held_sleep)

    bridge = _FailingOwnKeyBridge(2)
    session = _session(_client(), bridge, FakeKeyTransport(), [0])
    bridge.set_own_key_failure_handler(session._fail_own_key)
    errors: list[str] = []
    terminated: list[bool] = []
    session.deps.on_failure = errors.append
    session._agent_options = VoiceAgentOptions(
        instructions="hi",
        model="gpt-realtime-2.1",
        api_key="sk-test",
        on_session_terminated=terminated.append,
    )
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")
    charlie = _member("@charlie:example.org", "CHARLIEDEV")

    session._members = [alice, bob, charlie]
    await session._distribute_keys()
    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    await session._distribute_keys()
    await real_sleep(0)
    timers[1].set()  # generation 2 is due first; its install fails
    for _ in range(5):
        await real_sleep(0)
    timers[0].set()  # the older generation 1 must not install afterwards
    for _ in range(5):
        await real_sleep(0)
    await session.on_members_changed([alice, charlie])

    assert _own_indices(bridge) == [0]
    assert len(errors) == 1
    assert terminated == [True]
    await session.stop()


class _FailingOwnKeyBridge(FakeBridge):
    def __init__(self, failing_index: int) -> None:
        super().__init__()
        self.failing_index = failing_index

    def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
        if key_index == self.failing_index:
            assert self.on_own_key_failure is not None
            self.on_own_key_failure()
        else:
            super().set_frame_key(participant_identity, key, key_index)


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("disconnect_fails", [False, True], ids=["clean-stop", "failed-disconnect"])
async def test_first_own_key_failure_notifies_and_rejoins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disconnect_fails: bool,
) -> None:
    """A failed first key install must retry even when disconnect fails during cleanup."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    media = _FakeE2EERoom()
    install = Mock(side_effect=RuntimeError("synthetic first key install failure"))
    monkeypatch.setattr(media.e2ee_manager.key_provider, "set_key", install)
    if disconnect_fails:
        media.disconnect.side_effect = RuntimeError("synthetic SDK disconnect failure")
    monkeypatch.setattr("livekit.rtc.Room", lambda: media)
    failed = RealtimeVoiceBridge(local_identity=f"{BOT_USER}:{BOT_DEVICE}", e2ee_enabled=True)
    start_agent = AsyncMock()
    monkeypatch.setattr(failed, "start_agent", start_agent)
    fresh = FakeBridge()
    bridges = iter((failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges))
    delays = _record_retry_delays(manager)

    try:
        with capture_logs() as logs:
            await _reconcile_roster(manager, client, room, _remote_member_event())
            await _settle_call_recovery(manager)

        media.disconnect.assert_awaited_once()
        start_agent.assert_not_called()
        cleanup_errors = [log["error"] for log in logs if log["event"] == "call_session_cleanup_failed"]
        assert cleanup_errors == (["synthetic SDK disconnect failure"] if disconnect_fails else [])
        assert fresh.agent_options is not None
        assert _own_indices(fresh) == [0]
        assert delays == [1.0]
        assert client.room_send.await_count == 1
        assert "could not switch keys" in client.room_send.await_args.kwargs["content"]["body"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_audio_child_own_key_failure_retries_while_agent_preparation_is_pending(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The audio child may fail its first install before the parent has any agent options."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    original_install = FakeLiveBridge.set_frame_key
    identity = f"{BOT_USER}:{BOT_DEVICE}"

    def fail_own_install(bridge: FakeLiveBridge, participant: str, key: bytes, index: int) -> None:
        if participant == identity:
            assert bridge.on_own_key_failure is not None
            bridge.on_own_key_failure()
        else:
            original_install(bridge, participant, key, index)

    monkeypatch.setattr(FakeLiveBridge, "set_frame_key", fail_own_install)
    async with proxy_bridge(local_identity=identity) as (failed, media, _children):
        fresh = FakeBridge()
        bridges: Iterator[VoiceBridgeLike] = iter((failed, fresh))
        manager = _manager(client, failed, tmp_path, _live_config(), bridge_factory=lambda *_: next(bridges))
        delays = _record_retry_delays(manager)
        resolve_origin = manager._resolve_origin_context
        preparation_cancelled = asyncio.Event()

        async def hold_first_origin(
            room_id: str,
            requester_id: str,
            agent_call_events: tuple[dict[str, Any], ...],
        ) -> CallOriginContext | None:
            if not preparation_cancelled.is_set():
                try:
                    await asyncio.Future()
                finally:
                    preparation_cancelled.set()
            return await resolve_origin(room_id, requester_id, agent_call_events)

        monkeypatch.setattr(manager, "_resolve_origin_context", hold_first_origin)
        try:
            await asyncio.wait_for(_reconcile_roster(manager, client, room, _remote_member_event()), 5)
            await _settle_call_recovery(manager)

            assert preparation_cancelled.is_set()
            assert media[0].closed
            assert media[0].options is None
            assert fresh.agent_options is not None
            assert delays == [1.0]
            assert client.room_send.await_count == 1
            assert "could not switch keys" in client.room_send.await_args.kwargs["content"]["body"]
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_own_key_rotation_failure_stops_media_before_remote_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The existing stop runs even before the manager can take the room lock or clear membership."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_session.USE_KEY_DELAY_MS", 0)
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    release = asyncio.Event()
    clearing = asyncio.Event()

    async def write_membership(_room_id: str, _event_type: str, content: dict, **_kwargs: object) -> None:
        if not content:
            clearing.set()
            await release.wait()

    client.room_put_state.side_effect = write_membership
    failed, fresh = _FailingOwnKeyBridge(1), FakeBridge()
    bridges = iter((failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges))
    delays = _record_retry_delays(manager)
    try:
        alice = _remote_member_event()
        await _reconcile_roster(manager, client, room, alice, _remote_member_event(device="ALICESECOND"))
        session = _call_state(manager).session
        assert session is not None
        member = parse_membership_event(alice)
        assert member is not None
        client.room_get_state.return_value = _state_response(
            alice,
            {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": "m.megolm.v1.aes-sha2"}},
        )
        async with manager._locks.setdefault(ROOM_ID, asyncio.Lock()):
            await session.on_members_changed([member])
            await _wait_until(lambda: clearing.is_set() and failed.closed)
            assert fresh.agent_options is None
            assert failed.on_own_key_failure is not None
            failed.on_own_key_failure()  # A late media callback cannot schedule a second retry or notice.

        release.set()
        await _settle_call_recovery(manager)
        assert failed.close_count == 1
        assert fresh.agent_options is not None
        assert _own_indices(fresh) == [0]
        assert fresh.frame_keys[0][1] != failed.frame_keys[0][1]
        assert delays == [1.0]
        assert client.room_send.await_count == 1
        assert "could not switch keys" in client.room_send.await_args.kwargs["content"]["body"]
    finally:
        release.set()
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_inbound_key_update_with_failed_own_restore_stops_media_and_rejoins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A caller's successful key update can still fail when LiveKit restores the agent's data key."""
    client = _client()
    room = _room(encrypted=True)
    client.rooms = {ROOM_ID: room}
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    media = _FakeE2EERoom()
    monkeypatch.setattr("livekit.rtc.Room", lambda: media)
    identity = f"{BOT_USER}:{BOT_DEVICE}"
    failed = RealtimeVoiceBridge(local_identity=identity, e2ee_enabled=True)
    monkeypatch.setattr(failed, "start_agent", AsyncMock())
    fresh = FakeBridge()
    bridges = iter((failed, fresh))
    manager = _manager(client, failed, tmp_path, bridge_factory=lambda *_: next(bridges))
    delays = _record_retry_delays(manager)
    try:
        await _reconcile_roster(manager, client, room, _remote_member_event())
        first_local_key = media.slots[identity, 0]
        await _deliver(manager, manager.on_to_device_event(_sdk_45_frame_key_event("ALICEDEV", b"A" * 16, 1)))
        track = media.publish_local_track("TR_AUDIO")
        provider = media.e2ee_manager.key_provider
        install = provider.set_key

        def fail_own_restore(participant: str, key: bytes, index: int) -> None:
            if participant == identity:
                msg = "synthetic own data key restore failure"
                raise RuntimeError(msg)
            install(participant, key, index)

        monkeypatch.setattr(provider, "set_key", fail_own_restore)
        async with manager._locks.setdefault(ROOM_ID, asyncio.Lock()):
            await manager.on_to_device_event(_sdk_45_frame_key_event("ALICEDEV", b"B" * 16, 2))
            assert media.slots["@alice:example.org:ALICEDEV", 2] == b"B" * 16
            assert track.muted  # Synchronous, before the room lock releases or cleanup runs.
            await _wait_until(lambda: media.disconnect.await_count == 1)
            assert fresh.agent_options is None

        await _settle_call_recovery(manager)
        media.disconnect.assert_awaited_once()
        assert fresh.agent_options is not None
        assert _own_indices(fresh) == [0]
        assert fresh.frame_keys[0][1] != first_local_key
        assert delays == [1.0]
        assert client.room_send.await_count == 1
        assert "could not switch keys" in client.room_send.await_args.kwargs["content"]["body"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_raised_send_schedules_the_delivery_retry_and_re_raises() -> None:
    """A raised send counts as undelivered, schedules the retry, and its exception propagates unchanged."""
    session = _session(_client(), FakeBridge(), _HeldKeyTransport(fail=1), [0])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    with pytest.raises(OSError, match="send failed"):
        await session._distribute_keys()

    assert session._key_distribution_retry_scheduled
    await session.stop()


@pytest.mark.asyncio
async def test_send_finishing_after_stop_arms_nothing() -> None:
    """A rotation send that returns after stop() spawns no timer and installs nothing."""
    transport = _HeldKeyTransport(hold=1)
    bridge = FakeBridge()
    session = _session(_client(), bridge, transport, [0])
    alice = _member("@alice:example.org", "ALICEDEV")
    bob = _member("@bob:example.org", "BOBDEV")

    session._members = [alice, bob]
    await session._distribute_keys()
    session._members = [alice]
    rotation = asyncio.create_task(session._distribute_keys())
    await asyncio.sleep(0)
    await session.stop()
    transport.release.set()
    await rotation

    assert session._tasks == set()
    assert _own_indices(bridge) == [0]


@pytest.mark.asyncio
async def test_key_generation_orders_activation_across_index_wrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """After 256 rotations index 0 is the newest key, and the old index-255 key cannot come back."""
    timers: list[asyncio.Event] = []
    real_sleep = asyncio.sleep

    async def held_sleep(_seconds: float) -> None:
        timer = asyncio.Event()
        timers.append(timer)
        await timer.wait()

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", held_sleep)
    bridge = FakeBridge()
    session = _session(_client(), bridge, FakeKeyTransport(), [0])
    for created_ts in range(257):
        session._members = [_member("@alice:example.org", "ALICEDEV", created_ts=created_ts)]
        await session._distribute_keys()
    await real_sleep(0)
    assert len(timers) == 256
    timers[255].set()  # generation 256, wire index 0
    for _ in range(5):
        await real_sleep(0)
    timers[254].set()  # generation 255, wire index 255: older
    for _ in range(5):
        await real_sleep(0)

    assert _own_indices(bridge) == [0, 0]
    await session.stop()


def test_calls_config_rejects_unknown_agents() -> None:
    """Call configuration may reference only declared agents."""
    with pytest.raises(ValueError, match=r"calls\.agents references unknown agent"):
        Config(
            models={},
            calls=CallsConfig(
                enabled=True,
                profiles={
                    "voice": RealtimeCallProfile(
                        backend="realtime",
                        model="gpt-realtime",
                        credentials_service="openai",
                        voice="marin",
                    ),
                },
                agents={"missing": "voice"},
            ),
        )


def test_calls_config_rejects_unknown_profiles() -> None:
    """Every calls-enabled agent must select a defined profile."""
    with pytest.raises(ValueError, match=r"calls\.agents references unknown profile.*missing"):
        CallsConfig(agents={"helper": "missing"})


def test_calls_config_validates_credentials_service() -> None:
    """Call credential bindings use safe normalized service names."""
    assert (
        RealtimeCallProfile(
            backend="realtime",
            model="gpt-realtime",
            credentials_service=" openai-realtime ",
            voice="marin",
        ).credentials_service
        == "openai-realtime"
    )
    with pytest.raises(ValueError, match="Service name can only include"):
        RealtimeCallProfile(
            backend="realtime",
            model="gpt-realtime",
            credentials_service="../openai",
            voice="marin",
        )


def test_speech_config_validates_credentials_service() -> None:
    """Speech credential bindings use safe normalized service names."""
    assert (
        SpeechServiceConfig(model="gpt-4o-mini-tts", credentials_service=" openai-speech ").credentials_service
        == "openai-speech"
    )
    with pytest.raises(ValueError, match="Service name can only include"):
        SpeechServiceConfig(model="gpt-4o-mini-tts", credentials_service="../openai")


@pytest.mark.parametrize("private_scope", ["user", "user_agent"])
def test_calls_config_accepts_requester_private_agents(private_scope: Literal["user", "user_agent"]) -> None:
    """Both requester-private partition modes may opt into voice calls."""
    config = Config(
        models={},
        agents={
            "private": AgentConfig(
                display_name="Private",
                private=AgentPrivateConfig(per=private_scope),
            ),
        },
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"private": "voice"},
        ),
    )

    assert set(config.calls.agents) == {"private"}


def test_calls_config_allows_agents_sharing_a_room_and_runtime_fails_closed(tmp_path: Path) -> None:
    """Two call agents may share a configured room, and neither claims direct room calls at runtime."""
    config = Config(
        models={},
        agents={
            "one": AgentConfig(display_name="One", rooms=["voice"]),
            "two": AgentConfig(display_name="Two", rooms=["voice"]),
        },
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"one": "voice", "two": "voice"},
        ),
    )
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("voice", ROOM_ID, "#voice:localhost", "Voice")
    save_matrix_state(state, runtime_paths)
    room = _room()

    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="one")._is_configured_call_room(room)
    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="two")._is_configured_call_room(room)


def test_cascaded_calls_require_both_speech_services() -> None:
    """The discriminated cascaded profile requires both speech legs."""
    stt = SpeechServiceConfig(model="gpt-transcribe", credentials_service="openai")
    tts = SpeechServiceConfig(model="tts-1", credentials_service="openai")

    config = CallsConfig(
        profiles={"voice": CascadedCallProfile(backend="cascaded", stt=stt, tts=tts)},
        agents={"helper": "voice"},
    )

    resolved = config.resolve_agent_config("helper")
    assert resolved.backend == "cascaded"
    assert resolved.stt == stt
    assert resolved.tts == tts

    with pytest.raises(ValueError, match=r"profiles\.voice\.cascaded\.tts|Field required"):
        CallsConfig(
            profiles={"voice": {"backend": "cascaded", "stt": stt}},  # type: ignore[dict-item]
            agents={"helper": "voice"},
        )
    with pytest.raises(ValueError, match=r"profiles\.voice\.cascaded\.stt|Field required"):
        CallsConfig(
            profiles={"voice": {"backend": "cascaded", "tts": tts}},  # type: ignore[dict-item]
            agents={"helper": "voice"},
        )


def test_cascaded_calls_accept_optional_model_override() -> None:
    """A cascaded profile can select a configured model for its agent turns."""
    stt = SpeechServiceConfig(model="gpt-transcribe", credentials_service="openai")
    tts = SpeechServiceConfig(model="tts-1", credentials_service="openai")
    config = Config(
        models={"call_fast": ModelConfig(provider="anthropic", id="claude-haiku-4-5")},
        agents={"helper": AgentConfig(display_name="Helper")},
        calls=CallsConfig(
            profiles={
                "voice": CascadedCallProfile(
                    backend="cascaded",
                    model="call_fast",
                    stt=stt,
                    tts=tts,
                ),
            },
            agents={"helper": "voice"},
        ),
    )

    resolved = config.calls.resolve_agent_config("helper")
    assert isinstance(resolved, CascadedCallProfile)
    assert resolved.model == "call_fast"


def test_calls_config_rejects_unknown_cascaded_model() -> None:
    """Call model aliases must exist in the top-level model catalog."""
    stt = SpeechServiceConfig(model="gpt-transcribe", credentials_service="openai")
    tts = SpeechServiceConfig(model="tts-1", credentials_service="openai")

    with pytest.raises(ValueError, match=r"voice -> missing"):
        Config(
            models={},
            agents={"helper": AgentConfig(display_name="Helper")},
            calls=CallsConfig(
                profiles={
                    "voice": CascadedCallProfile(
                        backend="cascaded",
                        model="missing",
                        stt=stt,
                        tts=tts,
                    ),
                },
                agents={"helper": "voice"},
            ),
        )


def test_live_calls_validate_delegate_model_separately_from_voice_model() -> None:
    """Live accepts a provider model while its delegate must name a configured alias."""
    calls = {
        "profiles": {
            "voice": {
                "backend": "live",
                "model": "gpt-live-1",
                "credentials_service": "openai_live",
                "voice": "marin",
                "agent_model": "delegate",
            },
        },
        "agents": {"helper": "voice"},
    }
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper"}},
            "models": {"delegate": {"provider": "anthropic", "id": "claude-sonnet-5"}},
            "calls": calls,
        },
    )
    assert config.calls.model_dump(exclude_defaults=True) == calls

    calls["profiles"]["voice"]["agent_model"] = "missing"
    with pytest.raises(ValueError, match=r"voice -> missing"):
        Config.model_validate(
            {"agents": {"helper": {"display_name": "Helper"}}, "models": {}, "calls": calls},
        )


@pytest.mark.parametrize("missing_field", ["credentials_service", "voice"])
def test_live_calls_require_explicit_credentials_and_voice(missing_field: str) -> None:
    """Live cannot select credentials or a voice implicitly."""
    profile = {
        "backend": "live",
        "model": "gpt-live-1",
        "credentials_service": "openai_live",
        "voice": "marin",
    }
    profile.pop(missing_field)
    with pytest.raises(ValidationError) as error:
        CallsConfig.model_validate({"profiles": {"voice": profile}})
    assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
        (("profiles", "voice", "live", missing_field), "missing"),
    ]


@pytest.mark.parametrize("service", ["", "../openai", "openai/live"])
def test_live_calls_reject_invalid_credential_service(service: str) -> None:
    """Live credential bindings use the same strict service names as realtime."""
    with pytest.raises(ValidationError) as error:
        CallsConfig.model_validate(
            {
                "profiles": {
                    "voice": {
                        "backend": "live",
                        "model": "gpt-live-1",
                        "credentials_service": service,
                        "voice": "marin",
                    },
                },
            },
        )
    assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
        (("profiles", "voice", "live", "credentials_service"), "value_error"),
    ]


def test_openai_compatible_speech_config_requires_endpoint() -> None:
    """A compatible provider cannot silently fall through to OpenAI cloud."""
    with pytest.raises(ValueError, match="require host"):
        SpeechServiceConfig(provider="openai_compatible", model="whisper-large-v3")


@pytest.mark.parametrize("host", ["localhost:9000", "ftp://stt.example.test"])
def test_speech_config_rejects_unsafe_endpoint(host: str) -> None:
    """Non-HTTP endpoints cannot turn a local config into a cloud call."""
    with pytest.raises(ValueError, match=r"HTTP\(S\) URL"):
        SpeechServiceConfig(provider="openai_compatible", model="whisper-large-v3", host=host)


def test_speech_config_normalizes_blank_optional_fields() -> None:
    """Blank form values use the same fallback behavior as omitted fields."""
    service = SpeechServiceConfig(
        provider="openai",
        model="gpt-transcribe",
        credentials_service="openai",
        host=" ",
        api_key="",
    )

    assert service.host is None
    assert service.api_key is None


def test_compatible_speech_blank_key_uses_local_placeholder(tmp_path: Path) -> None:
    """A blank local key cannot suppress the non-secret compatibility placeholder."""
    runtime_paths = test_runtime_paths(tmp_path)

    service = _resolve_speech_service(
        SpeechServiceConfig(
            provider="openai_compatible",
            model="whisper-large-v3",
            host="http://127.0.0.1:9000",
            api_key=" ",
        ),
        runtime_paths,
        agent_name="helper",
        component="stt",
        room_id=ROOM_ID,
        warn_if_unavailable=True,
    )

    assert service is not None
    assert service.api_key == LOCAL_OPENAI_API_KEY_DEFAULT


def test_speech_config_rejects_connection_fields_in_extra_kwargs() -> None:
    """Typed connection fields cannot be ambiguously overridden by provider options."""
    with pytest.raises(ValueError, match="must not redefine: api_key, base_url, client"):
        SpeechServiceConfig(
            model="gpt-transcribe",
            extra_kwargs={"api_key": "wrong", "base_url": "https://wrong.example", "client": "wrong"},
        )


@pytest.mark.asyncio
async def test_key_distribution_retry_backs_off_and_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undeliverable frame keys retry on a bounded backoff, not a 1s poll forever."""
    client = _client()
    transport = RecoveringKeyTransport()
    clock = [1_000]
    session = _session(client, FakeBridge(), transport, clock)

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("mindroom.matrix_rtc.call_session.asyncio.sleep", fake_sleep)

    session._members = [_member("@alice:example.org", "ALICEDEV")]
    await session._distribute_keys()
    for _ in range(50):
        await real_sleep(0)

    # One initial attempt plus one per backoff delay, then it stops.
    assert len(transport.sent) == 4
    assert sleeps == [1.0, 5.0, 30.0]

    # A membership change restarts the budget.
    await session.on_members_changed(
        [_member("@alice:example.org", "ALICEDEV"), _member("@bob:example.org", "BOBDEV")],
    )
    for _ in range(50):
        await real_sleep(0)
    assert len(transport.sent) > 4


def test_calls_config_allows_agents_sharing_a_resolved_room_and_runtime_fails_closed(tmp_path: Path) -> None:
    """Room-key and room-ID spellings validate cleanly, and neither call agent claims the room at runtime."""
    runtime_paths = test_runtime_paths(tmp_path)
    state = MatrixState.load(runtime_paths=runtime_paths)
    state.add_room("voice", ROOM_ID, "#voice:example.org", "Voice")
    save_matrix_state(state, runtime_paths)

    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-4o"}},
            "agents": {
                "one": {"display_name": "One", "rooms": ["voice"]},
                "two": {"display_name": "Two", "rooms": [ROOM_ID]},
            },
            "calls": {
                "enabled": True,
                "profiles": {
                    "voice": {
                        "backend": "realtime",
                        "model": "gpt-realtime",
                        "credentials_service": "openai",
                        "voice": "marin",
                    },
                },
                "agents": {"one": "voice", "two": "voice"},
            },
        },
        runtime_paths,
    )
    room = _room()

    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="one")._is_configured_call_room(room)
    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="two")._is_configured_call_room(room)


def test_calls_config_allows_equivalent_room_refs_and_runtime_fails_closed(tmp_path: Path) -> None:
    """Managed room keys and full aliases validate cleanly, and neither call agent claims the live room."""
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-4o"}},
            "agents": {
                "one": {"display_name": "One", "rooms": ["voice"]},
                "two": {"display_name": "Two", "rooms": ["#voice:localhost"]},
            },
            "calls": {
                "enabled": True,
                "profiles": {
                    "voice": {
                        "backend": "realtime",
                        "model": "gpt-realtime",
                        "credentials_service": "openai",
                        "voice": "marin",
                    },
                },
                "agents": {"one": "voice", "two": "voice"},
            },
        },
        test_runtime_paths(tmp_path),
    )
    room = _room()
    room.canonical_alias = "#voice:localhost"

    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="one")._is_configured_call_room(room)
    assert not _manager(_client(), FakeBridge(), tmp_path, config, agent_name="two")._is_configured_call_room(room)


def test_manager_fails_closed_when_live_room_resolves_multiple_call_agents(tmp_path: Path) -> None:
    """Unexpected live alias ambiguity keeps every configured call agent out."""
    config = Config(
        models={},
        agents={
            "helper": AgentConfig(display_name="Helper", rooms=[ROOM_ID]),
            "other": AgentConfig(display_name="Other", rooms=["#voice:example.org"]),
        },
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"helper": "voice", "other": "voice"},
        ),
    )
    manager = _manager(_client(), FakeBridge(), tmp_path, config)
    room = _room()
    room.canonical_alias = "#voice:example.org"

    assert not manager._is_configured_call_room(room)


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["sync", "active", "cached", "expired", "left_call", "invited", "departed", "self"])
async def test_manager_ownership_warning_requires_live_call_signal(tmp_path: Path, signal: str) -> None:
    """Idle ambiguity stays diagnostic without new I/O; a live caller still warns."""
    config = _config()
    config.agents["helper"].rooms = []
    config.agents["helper"].accept_invites = True
    config.agents["other"] = AgentConfig(display_name="Other", accept_invites=True)
    config.calls.agents["other"] = "realtime"
    client = _client()
    room = _room()
    client.rooms = {ROOM_ID: room}
    caller = BOT_USER if signal == "self" else "@alice:example.org"
    if signal not in {"departed", "cached"}:
        room.add_member(caller, "Caller", None, invited=signal == "invited")
    if signal == "cached":
        client.joined_members.return_value = nio.JoinedMembersResponse(
            [nio.RoomMember(caller, "Caller", None)],
            ROOM_ID,
        )
        assert await ensure_room_membership_synced(client, room, sender_id=caller)
        assert caller not in room.users
        client.joined_members.reset_mock()
    source = _remote_member_event(user=caller, created_ts=0 if signal == "expired" else None)
    source["event_id"] = "$call-member"
    if signal == "left_call":
        source["content"] = {}
    event = nio.UnknownEvent(source, CALL_MEMBER_EVENT_TYPE)
    bridge = FakeBridge()
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        invited_rooms_by_agent={"helper": {ROOM_ID}, "other": {ROOM_ID}},
    )

    with capture_logs() as logs:
        if signal == "sync":
            await manager.reconcile_joined_rooms()
        else:
            await _deliver(manager, manager.on_room_event(room, event))

    diagnostics = [row for row in logs if row["event"] == "call_room_ownership_ambiguous"]
    assert len(diagnostics) == 1
    assert diagnostics[0]["log_level"] == ("warning" if signal in {"active", "cached"} else "debug")
    assert _call_state(manager).session is None
    assert bridge.connected_grant is None
    client.room_get_state.assert_not_awaited()
    client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_join_closes_bridge_when_the_session_cannot_be_built(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A bridge is closed when the call fails before a session owns it, so no audio process is left behind."""

    def fail_session(**_kwargs: object) -> None:
        msg = "session rejected"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.CallSession", fail_session)
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path)

    with pytest.raises(RuntimeError, match="session rejected"):
        await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert bridge.closed
    await manager.shutdown()


@pytest.mark.asyncio
async def test_join_retries_when_the_audio_process_cannot_start(tmp_path: Path) -> None:
    """A bridge that cannot start its audio process makes the join retry instead of failing silently."""
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())

    def fail_spawn(_identity: str, _e2ee: bool) -> FakeBridge:
        msg = "fork failed"
        raise BlockingIOError(msg)

    manager = _manager(client, FakeBridge(), tmp_path, bridge_factory=fail_spawn)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert _call_state(manager).retry_task is not None
    await manager.shutdown()


def test_manager_joins_calls_in_its_own_personal_room(tmp_path: Path) -> None:
    """An agent creates its owner's personal room itself, so that room is its call room without configured rooms."""
    config = Config(
        models={},
        agents={"helper": AgentConfig(display_name="Helper")},
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"helper": "voice"},
        ),
    )
    manager = _manager(_client(), FakeBridge(), tmp_path, config)
    assert not manager._is_configured_call_room(_room())
    write_personal_room(
        personal_room_record_path(test_runtime_paths(tmp_path), "helper", "@alice:example.org"),
        PersonalRoomRecord(
            user_id="@alice:example.org",
            alias="#personal_alice:example.org",
            source_room_id="!lobby:example.org",
            room_id=ROOM_ID,
        ),
    )
    assert manager._is_configured_call_room(_room())


def test_manager_keeps_its_configured_room_when_another_call_agents_record_is_damaged(tmp_path: Path) -> None:
    """A damaged record of another call agent leaves out only that record's room."""
    config = Config(
        models={},
        agents={
            "helper": AgentConfig(display_name="Helper", rooms=[ROOM_ID]),
            "other": AgentConfig(display_name="Other"),
        },
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"helper": "voice", "other": "voice"},
        ),
    )
    record = personal_room_record_path(test_runtime_paths(tmp_path), "other", "@bob:example.org")
    record.parent.mkdir(parents=True)
    record.write_text('{"user_id": "@bob:example.org", "field_from_a_newer_release": true}')
    manager = _manager(_client(), FakeBridge(), tmp_path, config)
    assert manager._is_configured_call_room(_room())


def _two_call_agents(**helper: object) -> Config:
    return Config(
        models={},
        agents={"helper": AgentConfig(display_name="Helper", **helper), "other": AgentConfig(display_name="Other")},
        calls=CallsConfig(
            enabled=True,
            profiles={
                "voice": RealtimeCallProfile(
                    backend="realtime",
                    model="gpt-realtime",
                    credentials_service="openai",
                    voice="marin",
                ),
            },
            agents={"helper": "voice", "other": "voice"},
        ),
    )


def _write_personal_room(tmp_path: Path, agent_name: str, user_id: str, room_id: str) -> None:
    write_personal_room(
        personal_room_record_path(test_runtime_paths(tmp_path), agent_name, user_id),
        PersonalRoomRecord(
            user_id=user_id,
            alias=f"#personal_{agent_name}:example.org",
            source_room_id="!lobby:example.org",
            room_id=room_id,
        ),
    )


def test_invited_call_agent_does_not_answer_in_another_agents_personal_room(tmp_path: Path) -> None:
    """A personal room's own agent and an invited call agent leave the room to neither, as for two invited agents.

    The room's members are not consulted: lazy-loaded membership may not list the personal room's agent yet.
    """
    _write_personal_room(tmp_path, "other", "@alice:example.org", ROOM_ID)
    manager = _manager(
        _client(),
        FakeBridge(),
        tmp_path,
        _two_call_agents(accept_invites=True),
        invited_rooms_by_agent={"helper": {ROOM_ID}},
    )
    assert not manager._is_configured_call_room(_room())


def test_manager_keeps_its_configured_room_when_one_of_its_records_is_damaged(tmp_path: Path) -> None:
    """A damaged personal-room record leaves out only its own room."""
    record = personal_room_record_path(test_runtime_paths(tmp_path), "helper", "@bob:example.org")
    record.parent.mkdir(parents=True)
    record.write_text('{"user_id": "@bob:example.org", "field_from_a_newer_release": true}')
    manager = _manager(_client(), FakeBridge(), tmp_path, _two_call_agents(rooms=[ROOM_ID]))
    assert manager._is_configured_call_room(_room())


def test_manager_sees_a_personal_room_written_after_its_last_check(tmp_path: Path) -> None:
    """Writing a record makes its room a call room at the next check, whatever the directory's mtime resolution."""
    _write_personal_room(tmp_path, "helper", "@alice:example.org", "!earlier:example.org")
    manager = _manager(_client(), FakeBridge(), tmp_path, _two_call_agents())
    assert not manager._is_configured_call_room(_room())
    directory = personal_room_record_path(test_runtime_paths(tmp_path), "helper", "").parent
    version = directory.stat().st_mtime_ns
    _write_personal_room(tmp_path, "helper", "@bob:example.org", ROOM_ID)
    # A coarse clock can leave the directory's mtime where the last check saw it.
    os.utime(directory, ns=(version, version))
    assert manager._is_configured_call_room(_room())


@pytest.mark.asyncio
async def test_config_reload_adding_second_call_agent_evicts_watched_room_and_ends_active_call(
    tmp_path: Path,
) -> None:
    """Reloading from one to two call agents in a room stops watching it, ends its call, and clears coordinator lookup."""
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    initial_config = _config()
    manager = _manager(client, bridge, tmp_path, initial_config)
    coordinator = CallTranscriptsRuntimeCoordinator(
        runtime_paths=test_runtime_paths(tmp_path),
        config_provider=lambda: manager._config,
        bots=lambda: cast(
            "Any",
            {"helper": SimpleNamespace(call_manager=manager, running=True, first_sync_complete=True, client=client)},
        ),
    )

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert manager.watches(ROOM_ID)
    assert bridge.connected_grant == GRANT
    assert coordinator.agent_call_room(ROOM_ID) is not None

    reloaded = _config()
    reloaded.agents["other"] = AgentConfig(display_name="Other", rooms=[ROOM_ID])
    reloaded.calls.agents["other"] = "realtime"
    manager.update_config(reloaded)
    await asyncio.gather(*list(manager._background_tasks))

    assert not manager.watches(ROOM_ID)
    assert bridge.closed
    assert manager.live_call(ROOM_ID) is None
    assert coordinator.agent_call_room(ROOM_ID) is None
    await manager.shutdown()


@pytest.mark.asyncio
async def test_config_reload_adding_second_call_agent_cancels_starting_call(tmp_path: Path) -> None:
    """Losing sole room ownership during a call join cancels startup and evicts the watched room."""
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = _BlockingConnectBridge()
    manager = _manager(client, bridge, tmp_path, _config())

    join = asyncio.create_task(_deliver(manager, manager.on_room_event(room, _member_unknown_event())))
    await asyncio.wait_for(bridge.connect_started.wait(), timeout=1)
    assert manager.watches(ROOM_ID)
    assert manager.active_call_requesters == ("@alice:example.org",)

    reloaded = _config()
    reloaded.agents["other"] = AgentConfig(display_name="Other", rooms=[ROOM_ID])
    reloaded.calls.agents["other"] = "realtime"
    manager.update_config(reloaded)
    await asyncio.wait_for(asyncio.gather(join, *list(manager._background_tasks)), timeout=1)

    assert not manager.watches(ROOM_ID)
    assert bridge.closed
    assert manager.active_call_requesters == ()
    await manager.shutdown()


@pytest.mark.asyncio
async def test_config_reload_removing_second_call_agent_discovers_and_joins_room(tmp_path: Path) -> None:
    """Reloading from two call agents down to one lets the remaining sole agent watch and join the call."""
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    shared_config = _config()
    shared_config.agents["other"] = AgentConfig(display_name="Other", rooms=[ROOM_ID])
    shared_config.calls.agents["other"] = "realtime"
    manager = _manager(client, bridge, tmp_path, shared_config)

    await manager.reconcile_joined_rooms()
    assert not manager.watches(ROOM_ID)
    assert bridge.connected_grant is None

    manager.update_config(_config())
    await asyncio.gather(*list(manager._background_tasks))

    assert manager.watches(ROOM_ID)
    assert bridge.connected_grant == GRANT
    await manager.shutdown()


@pytest.mark.asyncio
async def test_runtime_ownership_loss_from_second_invited_call_agent_evicts_watched_room(tmp_path: Path) -> None:
    """Inviting a second calls-enabled agent into an ad-hoc room evicts the first agent's watch and ends its call."""
    room = _room()
    client = _client()
    client.rooms = {ROOM_ID: room}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    config = _config()
    config.agents["helper"].rooms = []
    config.agents["helper"].accept_invites = True
    config.agents["other"] = AgentConfig(display_name="Other", accept_invites=True)
    config.calls.agents["other"] = "realtime"
    invited = {"helper": {ROOM_ID}}
    manager = _manager(
        client,
        bridge,
        tmp_path,
        config,
        get_invited_rooms_by_agent=lambda: {agent: set(rooms) for agent, rooms in invited.items()},
    )

    await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
    assert manager.watches(ROOM_ID)
    assert bridge.connected_grant == GRANT

    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def blocked_close() -> None:
        close_started.set()
        await release_close.wait()
        bridge.closed = True

    bridge.aclose = blocked_close  # type: ignore[method-assign]

    invited["other"] = {ROOM_ID}
    second_agent_join = nio.RoomMemberEvent.from_dict(
        {
            "event_id": "$other-join",
            "sender": "@other:example.org",
            "origin_server_ts": 2_000,
            "type": "m.room.member",
            "state_key": "@other:example.org",
            "content": {"membership": "join"},
            "unsigned": {"prev_content": {"membership": "invite"}},
        },
    )
    assert isinstance(second_agent_join, nio.RoomMemberEvent)
    # The sync callback returns without waiting for bridge teardown.
    await manager.on_room_membership_event(room, second_agent_join)
    await asyncio.wait_for(close_started.wait(), timeout=1.0)
    assert not bridge.closed

    release_close.set()
    await asyncio.gather(*list(manager._background_tasks))

    assert not manager.watches(ROOM_ID)
    assert bridge.closed
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "profile", "expected_speed", "expected_initial_rate", "expected_bounds", "expected_voice"),
    [
        (
            "realtime",
            RealtimeCallProfile(
                backend="realtime",
                model="gpt-realtime-2.1",
                credentials_service="openai",
                voice="marin",
                speed=1.2,
            ),
            1.2,
            1.2,
            (0.25, 1.5),
            "marin",
        ),
        (
            "live",
            LiveCallProfile(
                backend="live",
                model="gpt-live-1.1",
                credentials_service="openai_live",
                voice=LiveCustomVoice(id="voice_custom_1"),
                speed=0.85,
            ),
            0.85,
            0.85,
            (0.25, 1.5),
            {"id": "voice_custom_1"},
        ),
        (
            "cascaded",
            CascadedCallProfile(
                backend="cascaded",
                stt=SpeechServiceConfig(provider="openai", model="gpt-transcribe", credentials_service="openai"),
                tts=SpeechServiceConfig(provider="openai", model="tts-1", credentials_service="openai"),
                speed=1.8,
            ),
            1.8,
            1.8,
            (0.25, 4.0),
            None,
        ),
        (
            "cascaded",
            CascadedCallProfile(
                backend="cascaded",
                stt=SpeechServiceConfig(provider="openai", model="gpt-transcribe", credentials_service="openai"),
                tts=SpeechServiceConfig(
                    provider="openai",
                    model="gpt-realtime-2.1-mini",
                    credentials_service="openai",
                    extra_kwargs={"voice": "ash", "speed": 1.3},
                ),
            ),
            None,
            1.3,
            (0.25, 1.5),
            None,
        ),
    ],
)
async def test_manager_wires_profile_speed_custom_voice_and_speaking_rate_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
    profile: RealtimeCallProfile | LiveCallProfile | CascadedCallProfile,
    expected_speed: float | None,
    expected_initial_rate: float,
    expected_bounds: tuple[float, float],
    expected_voice: str | dict[str, str] | None,
) -> None:
    """CallManager wires profile speed, starting rate, custom Live voice, bounds, and callback into every backend."""
    captured_kwargs: dict[str, object] = {}

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        captured_kwargs.update(kwargs)
        return CallAgentTooling(
            tools=(),
            instructions="Agent prompt.",
            get_system_prompt=AsyncMock(return_value="Agent prompt.") if kwargs["enable_responder"] else None,
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("Done.")) if kwargs["enable_responder"] else None,
            close=AsyncMock(),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda _service, _runtime_paths: "sk-test",
    )
    config = _config()
    config.calls = CallsConfig(
        enabled=True,
        profiles={"active": profile},
        agents={"helper": "active"},
        livekit_service_url=SERVICE_URL,
    )
    client = _client()
    client.room_get_state.return_value = _state_response(_remote_member_event())
    bridge = FakeBridge()
    manager = _manager(client, bridge, tmp_path, config)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))

    assert captured_kwargs["speaking_rate_bounds"] == expected_bounds
    assert captured_kwargs["initial_speaking_rate"] == expected_initial_rate
    callback = captured_kwargs["set_speaking_rate"]
    assert callable(callback)
    callback(1.1)
    assert bridge.speaking_rates == [1.1]

    options = bridge.agent_options
    assert options is not None
    assert options.speed == expected_speed
    if backend == "realtime":
        assert isinstance(options, VoiceAgentOptions)
        assert options.voice == expected_voice
    elif backend == "live":
        assert isinstance(options, LiveVoiceAgentOptions)
        assert options.voice == expected_voice
        live_instructions = await options.get_instructions()
        assert "delegate the speed change so it persists" in live_instructions
    else:
        assert isinstance(options, CascadedVoiceAgentOptions)
    await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile", "expected_first_speed", "expected_first_initial_rate"),
    [
        (
            LiveCallProfile(
                backend="live",
                model="gpt-live-1.1",
                credentials_service="openai_live",
                voice="marin",
                speed=1.2,
            ),
            1.2,
            1.2,
        ),
        (
            CascadedCallProfile(
                backend="cascaded",
                stt=SpeechServiceConfig(provider="openai", model="gpt-transcribe", credentials_service="openai"),
                tts=SpeechServiceConfig(
                    provider="openai",
                    model="gpt-realtime-2.1-mini",
                    credentials_service="openai",
                    extra_kwargs={"voice": "ash", "speed": 1.3},
                ),
            ),
            None,
            1.3,
        ),
    ],
)
async def test_manager_reconnect_preserves_mid_call_speaking_rate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: LiveCallProfile | CascadedCallProfile,
    expected_first_speed: float | None,
    expected_first_initial_rate: float,
) -> None:
    """A CallManager-driven reconnect for the same logical call keeps a mid-call speaking-rate override."""
    tool_calls: list[dict[str, object]] = []

    async def fake_tools(**kwargs: object) -> CallAgentTooling:
        tool_calls.append(dict(kwargs))
        return CallAgentTooling(
            tools=(),
            instructions="Agent prompt.",
            get_system_prompt=AsyncMock(return_value="Agent prompt.") if kwargs["enable_responder"] else None,
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=AsyncMock(return_value=CallAgentResponse("Done.")) if kwargs["enable_responder"] else None,
            close=AsyncMock(),
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", fake_tools)
    monkeypatch.setattr(
        "mindroom.credentials.sync.get_api_key_for_service",
        lambda _service, _runtime_paths: "sk-test",
    )
    config = _config()
    config.calls = CallsConfig(
        enabled=True,
        profiles={"active": profile},
        agents={"helper": "active"},
        livekit_service_url=SERVICE_URL,
    )
    client = _client()
    client.rooms = {ROOM_ID: _room()}
    client.room_get_state.return_value = _state_response(_remote_member_event())
    client.room_send.return_value = nio.RoomSendResponse("$notice", ROOM_ID)
    bridges: list[FakeBridge] = []

    def bridge_factory(_identity: str, _e2ee: bool) -> FakeBridge:
        bridge = FakeBridge()
        bridges.append(bridge)
        return bridge

    manager = _manager(client, FakeBridge(), tmp_path, config)
    manager._bridge_factory = bridge_factory
    _record_retry_delays(manager)

    await _deliver(manager, manager.on_room_event(_room(), _member_unknown_event()))
    assert len(bridges) == 1
    assert bridges[0].agent_options is not None
    assert bridges[0].agent_options.speed == expected_first_speed
    assert tool_calls[0]["initial_speaking_rate"] == expected_first_initial_rate
    logical = _call_state(manager).logical_call
    assert logical
    logical.screen_call.set()

    # Mid-call change updates both the active bridge and the logical call state.
    callback = tool_calls[0]["set_speaking_rate"]
    assert callable(callback)
    callback(0.8)
    assert bridges[0].speaking_rates == [0.8]

    # Retryable disconnect rejoins the same logical call with the overridden speed.
    await _fail_active_session(manager, bridges[0], "temporary drop")
    assert len(bridges) == 2
    assert bridges[1].agent_options is not None
    assert bridges[1].agent_options.speed == 0.8
    assert tool_calls[1]["initial_speaking_rate"] == 0.8
    # Both guards keep the original call's fence, even after a different call takes the room.
    replacement = _call_state(manager).start_logical_call(logical.requester_id)
    for kwargs in tool_calls:
        guard = cast("_CallAuthorizationGuard", kwargs["authorize_operation"])
        async with guard():
            assert screen_call.get() is logical.screen_call
        assert screen_call.get() is None
    assert not replacement.screen_call.is_set()
    await manager.shutdown()


@pytest.fixture
def direct_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[CallManager, nio.MatrixRoom, AsyncMock]:
    """Reuse real call admission, transcript and options against the fake Matrix transport."""
    caller = "@alice:example.org"
    room = _room()
    room.add_member(caller, "Alice", None)
    client = _client()
    client.rooms[room.room_id] = room
    client.joined_members.return_value = joined_members_response(room.room_id, caller, BOT_USER)
    conversation = SimpleNamespace(
        client=client,
        conversation_reader=SimpleNamespace(latest_thread_event_id=AsyncMock(return_value="$root")),
        turn_restrictions=TurnRestrictions(),
    )

    async def snapshot(origin: CallOrigin, *, context: object) -> CallOriginContext:
        assert context is conversation
        return CallOriginContext(origin, caller, "Lobby", None, ())

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_direct_call_origin_context", snapshot)
    support = SimpleNamespace(build_context=MagicMock(return_value=conversation))
    return _manager(client, FakeBridge(), tmp_path, tool_support=support), room, client


def _record_contact_room(paths: RuntimePaths, room_id: str, owner: str) -> None:
    record = ContactRecord(
        id="contact-room",
        status="active",
        requester=ContactParty(kind="agent", id="mind_alice", owner=owner),
        target=ContactParty(kind="person", id="@bob:example.org", owner="@bob:example.org"),
        reason="Plan the trip",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id="!personal:example.org",
        origin_thread_id=None,
        room_id=room_id,
    )
    update_contacts(paths, lambda book: book.contacts.append(record))


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["leave", "policy", "reload", "shutdown"])
async def test_direct_call_reserves_slot_and_releases_it_on_revocation(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    revoke: str,
) -> None:
    """Room departure, policy loss, profile reload and shutdown share one teardown."""
    manager, room, _ = direct_call
    caller = "@alice:example.org"
    bridge = AsyncMock(spec=WebSocketVoiceBridge)
    end = WsCallEnd()
    call = partial(
        manager.open_ws_call,
        room_id=room.room_id,
        requester_id=caller,
        thread_id=None,
        bridge=bridge,
        end=end,
    )
    async with call() as active:
        assert manager.active_call_requesters == (caller,)
        live = manager.live_call(room.room_id)
        assert live is not None
        assert live.id == active.call_id
        with pytest.raises(CallBusyError):
            async with call():
                pytest.fail("A second call started")
        if revoke == "leave":
            await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={room.room_id})
        elif revoke == "policy":
            _set_helper_access(manager._config, users=["@other:example.org"])
            await manager.revoke_reply_authorization()
        elif revoke == "reload":
            manager.update_config(_live_config())
            await _drain_background_tasks(manager)
        else:
            await manager.shutdown()
        assert end.reason == ("shutdown" if revoke == "shutdown" else "revoked")
        assert manager.live_call(room.room_id) is None
        assert not manager.active_call_requesters
    bridge.aclose.assert_awaited_once()


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize("departure", ["leave", "ban", "bot_leave"])
async def test_departure_ends_direct_call_during_early_shutdown(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    departure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A membership loss revokes a direct call even when the requester still passes the reply policy."""
    manager, room, client = direct_call
    caller = "@alice:example.org"
    bridge, end = AsyncMock(spec=WebSocketVoiceBridge), WsCallEnd()
    send = AsyncMock(return_value=delivered_matrix_event("$posted"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_writeback.send_message_result", send)
    call = partial(manager.open_ws_call, room_id=room.room_id, requester_id=caller, thread_id="$root", bridge=bridge)

    async with call(end=end) as active:
        active.transcript._started_monotonic -= 11
        active.transcript.record("user", "Book the train", active.transcript.started_at.timestamp())
        manager.begin_shutdown()
        bridge.aclose.assert_not_awaited()
        if departure == "bot_leave":
            await manager.on_sync_room_membership(joined_room_ids=set(), left_room_ids={room.room_id})
        else:
            event = nio.RoomMemberEvent.from_dict(
                {
                    "type": "m.room.member",
                    "event_id": "$departure",
                    "origin_server_ts": 1,
                    "sender": caller,
                    "state_key": caller,
                    "content": {"membership": departure},
                    "unsigned": {"prev_content": {"membership": "join"}},
                },
            )
            assert isinstance(event, nio.RoomMemberEvent)
            room.remove_member(caller)
            assert manager.is_authorized_call_member(caller, room.room_id)
            await manager.on_room_membership_event(room, event)
        assert end.reason == "revoked"
        bridge.aclose.assert_awaited_once()
        assert not manager.active_call_requesters
        assert not active.will_writeback

    with pytest.raises(CallUnavailableError):
        async with call(end=WsCallEnd()):
            pytest.fail("A new direct call started after the shutdown fence")
    await _drain_background_tasks(manager)
    await manager.shutdown()
    bridge.aclose.assert_awaited_once()
    bridge.start_agent.assert_awaited_once()
    client.room_get_state.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
async def test_direct_and_rtc_conflicts_span_agent_managers(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    tmp_path: Path,
) -> None:
    """A room or requester reserved on one transport cannot start on the other, even on a peer bot."""
    manager, room, _ = direct_call
    caller = "@alice:example.org"
    rtc_client = _client()
    rtc_room = _room(room_id="!rtc:example.org")
    rtc_config = _config()
    rtc_config.agents["helper"].rooms = [rtc_room.room_id]
    rtc = _manager(
        rtc_client,
        FakeBridge(),
        tmp_path,
        rtc_config,
        response_admission_gate=manager._response_admission_gate,
    )
    rtc_client.room_get_state.return_value = _state_response(_remote_member_event())
    call = partial(
        manager.open_ws_call,
        room_id=room.room_id,
        requester_id=caller,
        thread_id=None,
        bridge=AsyncMock(spec=WebSocketVoiceBridge),
        end=WsCallEnd(),
    )
    async with call():
        await rtc._reconcile(rtc_room)
        assert not rtc.active_call_requesters
        assert rtc.is_busy_for("@other:example.org", room.room_id)
        assert rtc.is_busy_for(caller, rtc_room.room_id)
    await rtc._reconcile(rtc_room, retrying=True)
    assert rtc.active_call_requesters == (caller,)
    with pytest.raises(CallBusyError):
        async with call():
            pytest.fail("Direct call displaced an RTC call")
    await rtc.shutdown()


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    ["gate", "shutdown", "paused", "authorization", "bot_account", "departed", "contact", "backend"],
)
async def test_direct_admission_does_not_start_a_rejected_provider(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    refusal: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recheck runtime and agent policy before materializing or opening the voice provider."""
    manager, room, matrix = direct_call
    caller = "@alice:example.org"
    bridge = AsyncMock(spec=WebSocketVoiceBridge)
    if refusal == "gate":
        manager._response_admission_gate.close()
    elif refusal == "shutdown":
        await manager.shutdown()
    elif refusal == "paused":
        manager._is_accepting_work = lambda: False
    elif refusal == "authorization":
        _set_helper_access(manager._config, users=["@other:example.org"])
    elif refusal == "bot_account":
        manager._config.bot_accounts = [caller]
        assert is_sender_allowed_for_agent_reply_in_room(
            caller,
            "helper",
            manager._config,
            room.room_id,
            manager._runtime_paths,
            manager._agent_reply_memberships,
        )
    elif refusal == "departed":
        # The caller was admitted at the handshake but left before sending start; the bot's sync still has them.
        matrix.joined_members.return_value = joined_members_response(room.room_id, BOT_USER)
    elif refusal == "contact":
        _record_contact_room(manager._runtime_paths, room.room_id, caller)
    else:
        monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_voice_backend", lambda *_, **__: None)
    denied = {"authorization", "bot_account", "departed", "contact"}
    with pytest.raises(CallUnauthorizedError if refusal in denied else CallUnavailableError):
        async with manager.open_ws_call(
            room_id=room.room_id,
            requester_id=caller,
            thread_id=None,
            bridge=bridge,
            end=WsCallEnd(),
        ):
            pytest.fail("An unavailable call started")
    bridge.start_agent.assert_not_awaited()
    assert not manager.active_call_requesters


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["none", "left_roster", "policy_changed", "became_contact", "signed_out"])
async def test_direct_thread_writeback_checks_same_room_membership_at_send(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    change: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalize locally, but recheck access and the terminal reason before publishing."""
    manager, room, matrix = direct_call
    caller = "@alice:example.org"
    end = WsCallEnd()
    send = AsyncMock(return_value=delivered_matrix_event("$posted"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_writeback.send_message_result", send)

    async def record_contact(_: str) -> nio.JoinedMembersResponse:
        _record_contact_room(manager._runtime_paths, room.room_id, caller)
        return joined_members_response(room.room_id, caller, BOT_USER)

    async def revoke_session(_: str) -> nio.JoinedMembersResponse:
        end.finish("revoked")
        return joined_members_response(room.room_id, caller, BOT_USER)

    async with manager.open_ws_call(
        room_id=room.room_id,
        requester_id=caller,
        thread_id="$root",
        bridge=AsyncMock(spec=WebSocketVoiceBridge),
        end=end,
    ) as active:
        active.transcript._started_monotonic -= 11
        active.transcript.record("user", "Book the train", active.transcript.started_at.timestamp())
        if change == "left_roster":
            # Local sync is stale, but the authoritative membership read no longer has the caller.
            matrix.joined_members.return_value = joined_members_response(room.room_id, BOT_USER)
        elif change == "policy_changed":
            _set_helper_access(manager._config, users=["@other:example.org"])
        elif change == "became_contact":
            # The change arrives after teardown scheduled the write and during the last membership lookup.
            matrix.joined_members.side_effect = record_contact
        elif change == "signed_out":
            # The terminal reason must still veto the send after a write was already scheduled.
            matrix.joined_members.side_effect = revoke_session
    await _drain_background_tasks(manager)
    assert "Book the train" in active.transcript.path.read_text()
    if change == "none":
        assert active.will_writeback
        send.assert_awaited_once()
        assert send.await_args is not None
        _, posted_room, content = send.await_args.args
        assert posted_room == room.room_id
        assert content["body"].startswith("📞 Voice call · 1 min")
        assert content["m.relates_to"]["event_id"] == "$root"
    else:
        if change in {"became_contact", "signed_out"}:
            assert active.will_writeback
        send.assert_not_awaited()


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
async def test_direct_call_uses_joined_roster_instead_of_lazy_sliding_sync_members(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller absent from the bot's projection can still start, read context, and write back."""
    manager, room, matrix = direct_call
    retitle_thread = MagicMock()
    monkeypatch.setattr(manager, "_retitle_thread", retitle_thread)
    caller = "@alice:example.org"
    room.remove_member(caller)
    assert caller not in room.users
    entity_ids(manager._config, manager._runtime_paths)
    history = AsyncMock(return_value=ConversationPage(messages=(), refresh_pending=(), next_cursor=None))
    reader = SimpleNamespace(read_strict=history, latest_thread_event_id=AsyncMock(return_value=None))
    matrix.room_get_state.return_value = _state_response({"type": "m.room.create", "state_key": "", "content": {}})
    context = SimpleNamespace(
        client=matrix,
        room_id=room.room_id,
        requester_id=caller,
        config=manager._config,
        runtime_paths=manager._runtime_paths,
        conversation_reader=reader,
        turn_restrictions=TurnRestrictions(),
    )
    monkeypatch.setattr(manager._tool_support, "build_context", MagicMock(return_value=context))
    monkeypatch.setattr(
        "mindroom.matrix_rtc.call_manager.resolve_direct_call_origin_context",
        resolve_direct_call_origin_context,
    )
    send = AsyncMock(return_value=delivered_matrix_event("$posted"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_writeback.send_message_result", send)
    async with manager.open_ws_call(
        room_id=room.room_id,
        requester_id=caller,
        thread_id=None,
        bridge=AsyncMock(spec=WebSocketVoiceBridge),
        end=WsCallEnd(),
    ) as active:
        history.assert_awaited_once()
        active.transcript._started_monotonic -= 11
        active.transcript.record("user", "Book the train", active.transcript.started_at.timestamp())
    await _drain_background_tasks(manager)
    send.assert_awaited_once()
    assert send.await_args is not None
    _, room_id, content = send.await_args.args
    assert room_id == room.room_id
    assert "m.relates_to" not in content
    retitle_thread.assert_called_once_with(room.room_id, "$posted", "$posted", content["body"])
    assert caller not in room.users


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize("close_code", [1000, 1012, 4401])
async def test_direct_call_only_writes_back_on_normal_disconnect(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    close_code: int,
) -> None:
    """Sign-out and Uvicorn restarting must close media without writing the transcript back."""
    manager, room, matrix = direct_call
    caller = "@alice:example.org"
    config, paths = manager._config, manager._runtime_paths
    agent_user_id = entity_ids(config, paths)["helper"].full_id
    app = FastAPI()
    state = ensure_app_state(app)
    state.api_state = config_lifecycle.ApiState(
        threading.Lock(),
        config_lifecycle.ApiSnapshot(1, paths, runtime_config=config),
    )
    read_roster = AsyncMock(return_value={caller: "Alice", agent_user_id: "Helper"})
    state.room_members = read_roster
    monkeypatch.setattr(
        state,
        "room_bots",
        {"helper": SimpleNamespace(running=True, config=config, call_manager=manager)},
    )
    monkeypatch.setattr(
        state,
        "embedded",
        SimpleNamespace(
            agent_reply_memberships=manager._agent_reply_memberships,
            refresh_agent_reply_memberships_when_needed=AsyncMock(),
        ),
    )
    sessions = client_sessions.client_session_store(app)
    token = sessions.create(caller).token
    bridge = AsyncMock(spec=WebSocketVoiceBridge)
    monkeypatch.setattr(voice_calls, "WebSocketVoiceBridge", lambda **_: bridge)
    writeback = AsyncMock(return_value=delivered_matrix_event("$posted"))
    monkeypatch.setattr("mindroom.matrix_rtc.call_writeback.send_message_result", writeback)
    frames: asyncio.Queue[Message] = asyncio.Queue()
    frames.put_nowait({"type": "websocket.connect"})
    start = {"type": "start", "version": 1, "sample_rate": 16_000, "channels": 1, "frame_ms": 20}
    frames.put_nowait({"type": "websocket.receive", "text": json.dumps(start)})
    transcripts: list[CallTranscript] = []
    server_closes: list[int] = []

    async def send(message: Message) -> None:
        if message["type"] == "websocket.send" and json.loads(message["text"])["type"] == "ready":
            _, transcript = manager._live_transcripts[room.room_id]
            transcript._started_monotonic -= 11
            transcript.record("user", "Book the train", transcript.started_at.timestamp())
            transcripts.append(transcript)
            if close_code == 4401:
                sessions.revoke(token)
            else:
                frames.put_nowait({"type": "websocket.disconnect", "code": close_code})
        elif message["type"] == "websocket.close":
            server_closes.append(message["code"])

    socket = WebSocket(
        {
            "type": "websocket",
            "app": app,
            "headers": [(b"authorization", f"Bearer {token}".encode())],
            "query_string": b"",
        },
        frames.get,
        send,
    )
    async with asyncio.timeout(5):
        await voice_calls.stream_voice_call(socket, room.room_id, agent_user_id)
        await _drain_background_tasks(manager)
    assert server_closes == ([4401] if close_code == 4401 else [])
    bridge.aclose.assert_awaited_once()
    assert not manager.active_call_requesters
    assert len(transcripts) == 1
    assert "Book the train" in transcripts[0].path.read_text()
    assert writeback.await_count == (close_code == 1000)
    read_roster.assert_awaited_once_with(room.room_id)
    # The handshake roster does not replace the checks immediately before history and writeback.
    assert matrix.joined_members.await_count == (2 if close_code == 1000 else 1)


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["shutdown", "revocation"])
async def test_direct_teardown_failure_does_not_abort_rtc_cleanup(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """Shared lifecycle operations still drain RTC calls when a direct call cannot finish its transcript."""
    manager, room, matrix = direct_call
    rtc_bridge = FakeBridge()
    session = _plain_session(matrix, rtc_bridge)
    session.room_id = "!other:example.org"
    session.requester_id = "@bob:example.org"
    manager._rooms[session.room_id] = _RoomCall(_room(room_id=session.room_id), session=session)
    monkeypatch.setattr(manager, "_finish_call", AsyncMock(side_effect=OSError("disk full")))

    async def stop_calls() -> None:
        async with manager.open_ws_call(
            room_id=room.room_id,
            requester_id="@alice:example.org",
            thread_id=None,
            bridge=AsyncMock(spec=WebSocketVoiceBridge),
            end=WsCallEnd(),
        ):
            if stop == "shutdown":
                await manager.shutdown()
            else:
                _set_helper_access(manager._config, users=["@other:example.org"])
                await manager.revoke_reply_authorization()
            assert rtc_bridge.closed
            assert not manager._ws_calls

    with capture_logs() as logs, pytest.raises(OSError, match="disk full"):
        await stop_calls()  # The owning context also observes the direct call teardown failure.
    event = "call_ws_shutdown_failed" if stop == "shutdown" else "call_reply_revocation_failed"
    assert any(log["event"] == event for log in logs)


@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.asyncio
async def test_direct_startup_is_cancelled_before_the_slot_is_released(
    direct_call: tuple[CallManager, nio.MatrixRoom, AsyncMock],
) -> None:
    """Revoking a call during provider startup can't publish a live call or leave work running."""
    manager, room, _ = direct_call
    bridge = AsyncMock(spec=WebSocketVoiceBridge)
    starting, released = asyncio.Event(), asyncio.Event()
    end = WsCallEnd()

    async def start(_: CallVoiceAgentOptions) -> None:
        starting.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    async def call() -> None:
        async with manager.open_ws_call(
            room_id=room.room_id,
            requester_id="@alice:example.org",
            thread_id=None,
            bridge=bridge,
            end=end,
        ):
            pytest.fail("A revoked call started")

    bridge.start_agent.side_effect = start
    opening = asyncio.create_task(call())
    await starting.wait()
    assert manager.is_busy_for("@alice:example.org", room.room_id)
    await manager.shutdown()
    with pytest.raises(CallUnavailableError):
        await opening
    assert released.is_set()
    assert end.reason == "shutdown"
    assert manager.live_call(room.room_id) is None
    assert not manager.active_call_requesters
    bridge.aclose.assert_awaited_once()


async def _admit_private_turn(child: FakeLiveBridge, share: str, stamp: int) -> None:
    options = child.options
    assert options is not None
    assert options.on_conversation_turn is not None
    assert options.speech_responder is not None
    options.on_conversation_turn("user", "Question while sharing", time.time())
    child.latest = LatestScreenFrame(
        b"\xff\xd8\xffsynthetic\xff\xd9",
        32,
        24,
        stamp,
        "@alice:example.org:ALICEDEV",
        0,
        share,
        "TR_test",
    )
    respond = options.speech_responder()
    assert respond is not None
    await respond("What do you see?", None)
    options.on_conversation_turn("assistant", "Private screen detail", time.time())


def _join_rule_event(rule: str = "invite") -> dict:
    return {
        "type": "m.room.join_rules",
        "state_key": "",
        "sender": "@alice:example.org",
        "event_id": "$joinrule",
        "origin_server_ts": int(time.time() * 1000),
        "content": {"join_rule": rule},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rules",
    [
        (),
        (_join_rule_event("public"),),
        (_join_rule_event("knock"),),
        ({**_join_rule_event(), "state_key": "other"},),
        ({**_join_rule_event(), "content": {}},),
        ({**_join_rule_event(), "content": None},),
        (_join_rule_event(), _join_rule_event("public")),
    ],
)
async def test_screen_only_requires_positive_invite_rule(tmp_path: Path, rules: tuple[dict, ...]) -> None:
    """A private-looking roster without an invite-only policy is still an ordinary voice roster."""
    client = _client()
    manager = _manager(client, FakeBridge(), tmp_path)
    caller = _remote_member_event()
    client.room_get_state.return_value = _state_response(
        {"type": "m.room.create", "state_key": "", "content": {}},
        caller,
        _remote_member_event(BOT_USER, BOT_DEVICE),
        _agent_call_state_event(),
        *rules,
    )
    state = await manager._fetch_room_call_state(_room())
    assert state is not None
    assert [member.user_id for member in state.members] == [caller["sender"]]
    assert state.screen_pair is None


def _screen_event(
    share: str,
    *,
    active: bool = True,
    encrypted: bool = True,
    device: str = "ALICEDEV",
    authenticated: str = "ALICEDEV",
    native: bool = False,
) -> AuthenticatedToDeviceEvent:
    user = "@alice:example.org"
    kind = NATIVE_SCREEN_SHARE_EVENT if native else SCREEN_SHARE_EVENT
    content = {
        "v": 2 if native else 1,
        **({"mode": "openai_live_video"} if native else {}),
        "room_id": ROOM_ID,
        "device_id": device,
        "active": active,
        "share_id": share,
        "track_sid": "TR_test",
        **({} if encrypted else {"media_e2ee": False}),
    }
    return AuthenticatedToDeviceEvent(
        source={"type": kind, "sender": user, "content": content},
        sender=user,
        type=kind,
        authenticated_sender=AuthenticatedDevice(user, authenticated, "curve", "signing"),
    )


async def _screen_tools(**kwargs: object) -> CallAgentTooling:
    async def respond(_prompt: str, on_tools_executed: Callable[[list[str]], None] | None) -> CallAgentResponse:
        if on_tools_executed is not None:
            on_tools_executed(["lookup"])
        return CallAgentResponse("Private screen detail")

    return CallAgentTooling(
        tools=(),
        instructions="",
        get_system_prompt=AsyncMock(return_value="Hello"),
        execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
        responder=respond,
        screen_available=lambda: True,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("encrypted", [True, False])
async def test_screen_consent_requires_agreement_with_room_state_and_original_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encrypted: bool,
) -> None:
    """A missing snapshot, stale sync or encryption change cannot authorize screen media."""
    client, room = _client(), _room(encrypted=encrypted)
    roster = (
        _remote_member_event(),
        _remote_member_event(BOT_USER, BOT_DEVICE),
        _agent_call_state_event(),
        _join_rule_event(),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", AsyncMock())
    async with proxy_bridge(encrypted=encrypted) as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config())
        try:
            client.room_get_state.return_value = _state_response(*roster)
            await _deliver(manager, manager.on_room_event(room, _member_unknown_event()))
            call = _call_state(manager)
            assert call.session
            assert call.screen_pair is None
            malformed = {"type": "m.room.encryption", "state_key": "", "content": {}}
            await _reconcile_roster(manager, client, room, *roster, malformed)
            assert call.screen_pair is None
            await _reconcile_roster(manager, client, room, *roster)
            assert _call_state(manager).screen_pair
            room.encrypted = not encrypted
            for mode in (True, False):
                await manager.on_to_device_event(_screen_event(str(uuid4()), encrypted=mode))
            await bridge.connect(GRANT)
            assert not any(call[0] == "screen" for call in media[0].calls)
            room.encrypted = encrypted
            nonce = str(uuid4())
            await manager.on_to_device_event(_screen_event(nonce, encrypted=encrypted))
            await _until(lambda: media[0].matched is not None)
            assert media[0].matched
            media[0].matched(nonce, time.monotonic_ns() // 1_000_000)
            await _until(lambda: bridge.current_screen_share() is not None)
            room.encrypted = not encrypted
            assert bridge.current_screen_share() is None
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("encrypted", [True, False])
@pytest.mark.parametrize("revocation", ["marker", "join_rule"])
async def test_olm_consent_binds_the_full_call_roster_and_pinned_device(  # noqa: PLR0915 - one publication lifecycle
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    revocation: str,
    encrypted: bool,
) -> None:
    """Run a real call manager and both sides of the socket, using only fake media and Matrix."""
    client = _client()
    room = _room(encrypted=encrypted)
    own = _remote_member_event(BOT_USER, BOT_DEVICE)
    remote = _remote_member_event()

    nonce = str(uuid4())

    event = partial(_screen_event, share=nonce, encrypted=encrypted)
    send = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send, raising=False)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    monkeypatch.setattr("mindroom.credentials.sync.get_api_key_for_service", lambda *_: "synthetic")
    async with proxy_bridge(encrypted=encrypted) as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config())
        try:
            rule = _join_rule_event()
            marker = _agent_call_state_event()
            del marker["content"]["origin"]  # A private agent call need not have an originating thread.
            # Start can precede the agent publishing its own membership. Only a later retry may bind.
            await _reconcile_roster(manager, client, room, remote, marker, rule)
            child = media[0]
            await manager.on_to_device_event(event())
            for extra in ((), (_agent_call_state_event(sender="@other:x"),), (marker, _room_member_event("@other:x"))):
                await _reconcile_roster(manager, client, room, remote, own, rule, *extra)
                await manager.on_to_device_event(event())
                await bridge.connect(GRANT)
                assert child.matched is None
            await _reconcile_roster(
                manager,
                client,
                room,
                remote,
                own,
                marker,
                rule,
                _room_member_event("@invited:x", "invite"),
            )
            await manager.on_to_device_event(nio.UnknownToDeviceEvent.from_dict(event().source))
            await manager.on_to_device_event(event(device="ALICESECOND"))
            # A different real pinned device is not the caller. Its Stop cannot poison this share.
            other = {"device": "ALICESECOND", "authenticated": "ALICESECOND"}
            await manager.on_to_device_event(event(active=False, **other))
            logical = _call_state(manager).logical_call
            assert logical
            await manager.on_to_device_event(event(encrypted=not encrypted))
            assert not logical.screen_call.is_set()
            await manager.on_to_device_event(event())
            await _until(lambda: child.matched is not None)
            assert len([c for c in child.calls if c[0] == "screen"]) == 1
            assert child.matched is not None
            assert not send.called
            await manager.on_to_device_event(event(share=str(uuid4()), **other))
            await manager.on_to_device_event(event())
            stamp = time.monotonic_ns() // 1_000_000
            child.matched(nonce, stamp)
            await _until(lambda: bridge.current_screen_share() is not None)
            await _until(lambda: send.await_count == 1)
            target = send.await_args.args[1]
            assert (target.user_id, target.device_id, target.ed25519) == (remote["sender"], "ALICEDEV", "signing")
            ack = send.await_args.kwargs
            assert ack["event_type"] == "io.mindroom.screen_share_ack.v1"
            assert ack["content"] == {**_screen_event(nonce).source["content"], "device_id": BOT_DEVICE}
            assert ack["authorize"]()
            await manager.on_to_device_event(event(active=False, encrypted=not encrypted))
            assert ack["authorize"]()
            await _admit_private_turn(child, nonce, stamp)
            assert logical.screen_device_id == "ALICEDEV"
            await manager.on_to_device_event(event(active=False))
            await manager.on_to_device_event(event())
            assert bridge.current_screen_share() is None
            assert not ack["authorize"]()
            assert child.options is not None
            assert child.options.on_conversation_turn is not None
            child.options.on_conversation_turn("assistant", "Screen detail after Stop", time.time())
            await child.options.respond("Look it up", None)
            live = manager.live_call(ROOM_ID)
            assert live is not None
            assert [text for _, text, _ in live.spoken] == [
                "Question while sharing",
                "Private screen detail",
                "Screen detail after Stop",
            ]
            _, transcript = manager._live_transcripts[ROOM_ID]
            await transcript._flush()
            markdown = transcript.path.read_text(encoding="utf-8")
            assert markdown.count("_tools used: lookup_") == 2
            assert "synthetic" not in markdown
            assert "image/jpeg" not in markdown
            assert "/9j/" not in markdown  # A JPEG's first bytes in base64.
            await _until(lambda: send.await_count == 2)
            assert send.await_args.kwargs["content"] == {**ack["content"], "active": False}
            await manager.on_to_device_event(event(share=str(uuid4())))
            await _until(lambda: len([c for c in child.calls if c[0] == "screen"]) == 2)
            changed = nio.Event.parse_event(
                _join_rule_event("public")
                if revocation == "join_rule"
                else {**marker, "event_id": "$marker", "content": {}},
            )
            assert isinstance(changed, nio.UnknownEvent | nio.RoomJoinRulesEvent)
            await manager.on_room_event(room, changed)
            assert manager._rooms[ROOM_ID].screen_pair is None
            assert send.await_count == 2  # The negative acknowledgement runs off the sync callback.
            await _until(lambda: send.await_count == 3)
            assert send.await_args.kwargs["content"]["active"] is False
            await _reconcile_roster(manager, client, room, own, _room_member_event(remote["sender"]))
            assert bridge.current_screen_share() is None
            assert not child.closed
            await manager.on_to_device_event(event(share=str(uuid4())))
            other_agent = _remote_member_event(BOT_USER, "OTHER")
            await _reconcile_roster(manager, client, room, remote, own, marker, rule, other_agent)
            await manager.on_to_device_event(event(share=str(uuid4())))
            await bridge.connect(GRANT)  # flush prior IPC before checking admission
            assert len([c for c in child.calls if c[0] == "screen"]) == 2
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [True, False])
@pytest.mark.parametrize("delegate", [True, False], ids=["private", "pending"])
async def test_screen_answers_never_widen_their_voice_or_key_audience(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sent_frame_keys: list[tuple[str, bytes]],
    delegate: bool,
    encrypted: bool,
) -> None:
    """A second device can join ordinary voice, but not an admitted image's answer or history."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", AsyncMock())
    client, room = _client(), _room(encrypted=encrypted)
    remote, second = _remote_member_event(), _remote_member_event(device="ALICESECOND")
    own = _remote_member_event(BOT_USER, BOT_DEVICE)
    share = ScreenShare(ROOM_ID, remote["sender"], "ALICEDEV", str(uuid4()), "TR_test")
    async with proxy_bridge(encrypted=encrypted) as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config())
        try:
            await _reconcile_roster(manager, client, room, remote, own, _agent_call_state_event(), _join_rule_event())
            child = media[0]
            await manager.on_to_device_event(_screen_event(share.share_id, encrypted=encrypted))
            await _until(lambda: child.matched is not None)
            assert child.matched
            stamp = time.monotonic_ns() // 1_000_000
            child.matched(share.share_id, stamp)
            await _until(lambda: bridge.current_screen_share() == share)
            if delegate:
                await _admit_private_turn(child, share.share_id, stamp)
                await manager.on_to_device_event(_screen_event(share.share_id, active=False, encrypted=encrypted))
            await _reconcile_roster(manager, client, room, second, remote, own)
            await bridge.connect(GRANT)  # Flush the real IPC permission updates.
            rosters = [call[1] for call in child.calls if call[0] == "roster"]
            if not delegate:
                assert rosters[-1] == {share.identity, f"{share.user_id}:ALICESECOND"}
                expected_devices = {share.device_id, "ALICESECOND"} if encrypted else set()
                assert {device for device, _ in sent_frame_keys} == expected_devices
                return
            assert not child.closed
            assert all(roster == {share.identity} for roster in rosters)
            await _check_private_reconnect(manager, client, room, child, remote, second)
            assert {device for device, _ in sent_frame_keys} == ({share.device_id} if encrypted else set())
        finally:
            await manager.shutdown()


async def _check_private_reconnect(
    manager: CallManager,
    client: AsyncMock,
    room: nio.MatrixRoom,
    child: FakeLiveBridge,
    remote: dict,
    second: dict,
) -> None:
    logical = _call_state(manager).logical_call
    rejoins: list[FakeBridge] = []
    manager._bridge_factory = _bridge_per_session(rejoins)
    _record_retry_delays(manager)
    assert child.options is not None
    assert child.options.on_session_terminated is not None
    child.options.on_session_terminated(True)
    await _until(lambda: bool(rejoins and rejoins[0].agent_options))
    assert rejoins[0].participant_rosters == [{"@alice:example.org:ALICEDEV"}]
    # Neither a second state read nor a new membership on B may inherit this private call.
    await _reconcile_roster(manager, client, room, second)
    assert rejoins[0].closed
    await _reconcile_roster(manager, client, room, _remote_member_event(device="ALICESECOND"))
    assert len(rejoins) == 1
    # A reconnect is not a fresh call: even the pinned device cannot change modes.
    await _reconcile_roster(manager, client, _room(encrypted=not room.encrypted), _remote_member_event())
    assert len(rejoins) == 1
    assert _call_state(manager).logical_call is logical
    await _reconcile_roster(manager, client, room, remote, second)
    assert rejoins[1].participant_rosters == [{"@alice:example.org:ALICEDEV"}]
    assert _call_state(manager).logical_call is logical
    options = rejoins[1].agent_options
    assert options is not None
    assert options.on_conversation_turn is not None
    options.on_conversation_turn("user", "After reconnect", time.time())
    live = manager.live_call(ROOM_ID)
    assert live is not None
    assert [text for _, text, _ in live.spoken] == ["After reconnect"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
async def test_private_screen_waits_for_the_exclusive_sender_key_to_be_active(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Once a second device leaves, state alone cannot retire the voice key it already knows."""
    send = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    rotate = asyncio.Event()

    async def hold_rotation(session: CallSession, _deadline: int, key: bytes, index: int, generation: int) -> None:
        await rotate.wait()
        session._apply_own_key(key, index, generation)

    monkeypatch.setattr(CallSession, "_apply_own_key_at", hold_rotation)
    client, room = _client(), _room(encrypted=True)
    remote, second = _remote_member_event(), _remote_member_event(device="ALICESECOND")
    own = _remote_member_event(BOT_USER, BOT_DEVICE)
    nonce = str(uuid4())
    offer = _screen_event(nonce)
    stopped = str(uuid4())
    async with proxy_bridge() as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config())
        try:
            await _reconcile_roster(manager, client, room, remote, second, own)
            await _reconcile_roster(manager, client, room, remote, own, _agent_call_state_event(), _join_rule_event())
            await manager.on_to_device_event(offer)
            await manager.on_to_device_event(_screen_event(stopped, active=False))
            await bridge.connect(GRANT)
            child = media[0]
            assert not any(c[0] == "screen" for c in child.calls)
            logical = _call_state(manager).logical_call
            assert logical
            assert logical.screen_call.is_set()
            assert not send.called
            rotate.set()
            await _until(lambda: any(c[0] == "key" and c[-1] == 1 for c in child.calls))
            await manager.on_to_device_event(_screen_event(stopped))  # Stop still won during rotation.
            await manager.on_to_device_event(offer)
            await _until(lambda: child.matched is not None)
            assert [c[2] for c in child.calls if c[0] == "screen"] == [nonce]
            assert child.matched
            child.matched(nonce, time.monotonic_ns() // 1_000_000)
            await _until(lambda: send.await_count == 1)
            assert send.await_args.kwargs["content"]["active"] is True
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("native", [False, True])
async def test_only_current_private_intent_fences_desktop_even_on_unsupported_voice_delegate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    native: bool,
) -> None:
    """An authenticated but unserviceable Start ends ordinary Desktop, not public voice."""
    send = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send)
    client, room = _client(), _room(encrypted=True)
    own, remote = _remote_member_event(BOT_USER, BOT_DEVICE), _remote_member_event()
    nonce, stopped = str(uuid4()), str(uuid4())
    share_event = partial(_screen_event, native=native)
    offer = share_event(nonce)
    async with proxy_bridge() as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config())
        try:
            await _reconcile_roster(manager, client, room, remote, own, _agent_call_state_event(), _join_rule_event())
            logical = _call_state(manager).logical_call
            assert logical is not None
            fence = logical.screen_call
            wrong_room = share_event(nonce)
            wrong_room.source["content"]["room_id"] = "!other:example.org"
            stale = replace(offer, authenticated_sender=AuthenticatedDevice(remote["sender"], "ALICEDEV", "old", "old"))
            for event in (
                wrong_room,
                stale,
                share_event("bad"),
                share_event(nonce, device="ALICESECOND", authenticated="ALICESECOND"),
                share_event(stopped, active=False),
            ):
                await manager.on_to_device_event(event)
            await bridge.connect(GRANT)
            assert not fence.is_set()
            send.assert_not_called()
            await manager.on_to_device_event(offer)
            assert fence.is_set()
            await _until(lambda: send.await_count == 1)
            assert send.await_args.args[1].device_id == "ALICEDEV"
            expected = {**offer.source["content"], "active": False, "device_id": BOT_DEVICE}
            assert send.await_args.kwargs["content"] == expected
            assert send.await_args.kwargs["event_type"] == f"io.mindroom.screen_share_ack.v{2 if native else 1}"
            await manager.on_to_device_event(share_event(stopped))
            await manager.on_to_device_event(offer)
            await manager.on_to_device_event(share_event(nonce, active=False))
            await bridge.connect(GRANT)
            assert media[0].matched is None
            assert logical.screen_device_id is None
            assert fence.is_set()
            send.assert_awaited_once()
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("backend", ["realtime", "cascaded"])
async def test_unsupported_call_denies_only_authenticated_private_share_at_startup(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A screen intent cannot grant media, poison a future share or escape a reconnect."""
    send = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send)
    client, room, bridge = _client(), _room(encrypted=True), _BlockingConnectBridge()
    client.rooms[ROOM_ID] = room
    config = _config() if backend == "realtime" else _cascaded_config()
    manager = _manager(client, bridge, tmp_path, config)
    remote, own = _remote_member_event(), _remote_member_event(BOT_USER, BOT_DEVICE)
    roster = remote, own, _agent_call_state_event(), _join_rule_event()
    starting = asyncio.create_task(_reconcile_roster(manager, client, room, *roster))
    nonce, stopped = str(uuid4()), str(uuid4())
    try:
        await asyncio.wait_for(bridge.connect_started.wait(), 2)
        logical = _call_state(manager).logical_call
        assert logical is not None
        await manager.on_to_device_event(_screen_event(stopped, active=False))
        await manager.on_to_device_event(_screen_event(nonce, authenticated="ALICESECOND"))
        await manager.on_to_device_event(_screen_event(nonce, device="ALICESECOND", authenticated="ALICESECOND"))
        await manager.on_to_device_event(nio.UnknownToDeviceEvent.from_dict(_screen_event(nonce).source))
        assert not logical.screen_call.is_set()
        send.assert_not_called()
        offer = _screen_event(nonce)
        await manager.on_to_device_event(offer)
        assert logical.screen_call.is_set()
        await _wait_until(lambda: send.await_count == 1)
        assert send.await_args.args[1].device_id == "ALICEDEV"
        expected = {**offer.source["content"], "active": False, "device_id": BOT_DEVICE}
        assert send.await_args.kwargs["content"] == expected
        await manager.on_to_device_event(_screen_event(stopped))
        bridge.release_connect.set()
        await starting
        await manager.on_to_device_event(_screen_event(nonce, active=False))
        manager._bridge_factory = _bridge_per_session([])
        _record_retry_delays(manager)
        await _fail_active_session(manager, bridge, "test")
        assert _call_state(manager).session
        assert _call_state(manager).logical_call is logical
        await manager.on_to_device_event(offer)
        assert logical.screen_call.is_set()
        assert logical.screen_device_id is None
        send.assert_awaited_once()
    finally:
        bridge.release_connect.set()
        await starting
        await manager.shutdown()


@asynccontextmanager
async def _receive_failure_while_cleanup_waits(bot: AgentBot) -> AsyncIterator[None]:
    pumping, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def receive() -> None:
        await pumping.wait()
        msg = "recoverable receive failure"
        raise ConnectionError(msg)

    async def next_batch() -> None:
        pumping.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            await release.wait()

    source = SimpleNamespace(run=receive, next_batch=next_batch, wait_for_work=AsyncMock())
    with patch.object(bot, "_ingestion_session", source):
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await _wait_until(cleaning.is_set)
            assert not sync.done()
            yield
        finally:
            release.set()
            with pytest.raises(ConnectionError, match="recoverable receive failure"):
                await asyncio.wait_for(sync, timeout=2)


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("read_during_gap", [False, True], ids=["before-loss", "during-loss"])
async def test_receive_loss_revokes_native_view_until_a_fresh_roster(  # noqa: PLR0915 - one recovery lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    read_during_gap: bool,
) -> None:
    """Explicitly allowed voice survives, but neither a stale read nor a replayed grant restores video."""
    config = _live_config(native_video=True)
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    bot = _install_call_bot(runtime)
    client, room = _client(), _room()
    bot.client = client
    monkeypatch.setattr(runtime, "handle_bot_ready", AsyncMock())
    send = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    stale_started, stale_release = asyncio.Event(), asyncio.Event()
    fresh_started, fresh_release = asyncio.Event(), asyncio.Event()
    stale: asyncio.Task[None] | None = None
    event = partial(_screen_event, native=True, encrypted=False)
    old_id, new_id = str(uuid4()), str(uuid4())
    async with proxy_bridge(encrypted=False) as (bridge, media, _):
        monkeypatch.setattr("mindroom.matrix_rtc.call_manager._default_live_bridge_factory", lambda *_: bridge)
        await bot._register_call_manager_callbacks(client)
        manager = bot.call_manager
        assert manager is not None
        deliver = client.add_to_device_callback.call_args.args[0]
        try:
            bot.mark_sync_loop_started()
            await bot._on_ingestion_frame_completion(True)
            assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
            client.rooms[ROOM_ID] = room
            await _reconcile_roster(
                manager,
                client,
                room,
                _remote_member_event(),
                _remote_member_event(BOT_USER, BOT_DEVICE),
                _agent_call_state_event(),
                _join_rule_event(),
            )
            child = media[0]
            watched = _call_state(manager)
            logical, session = watched.logical_call, watched.session
            assert logical is not None
            assert session is not None
            assert manager.is_authorized_call_member(logical.requester_id, ROOM_ID)

            async def approve(share_id: str) -> None:
                await deliver(event(share_id))
                assert await wait_for_background_tasks(timeout=2, owner=bot._runtime_view)
                await _until(lambda: any(call[0] == "native_screen" and call[2] == share_id for call in child.calls))
                assert child.native_ready is not None
                assert child.matched is not None
                sent = send.await_count
                admitted = sum(call[0] == "admit_native" for call in child.calls)
                child.native_ready()
                await _until(lambda: send.await_count > sent)
                child.matched(share_id, time.monotonic_ns() // 1_000_000)
                await _until(
                    lambda: (share := bridge.current_screen_share()) is not None and share.share_id == share_id,
                )
                await _until(lambda: sum(call[0] == "admit_native" for call in child.calls) > admitted)

            await approve(old_id)
            clear = MagicMock(wraps=child.clear_screen)
            monkeypatch.setattr(child, "clear_screen", clear)

            async def read_roster(*_args: object, **_kwargs: object) -> nio.RoomGetStateResponse:
                entered, release = (
                    (fresh_started, fresh_release) if stale_started.is_set() else (stale_started, stale_release)
                )
                entered.set()
                await release.wait()
                return client.room_get_state.return_value

            client.room_get_state.side_effect = read_roster
            if not read_during_gap:
                stale = asyncio.create_task(manager.reconcile_joined_rooms())
                await _wait_until(stale_started.is_set)
            async with _receive_failure_while_cleanup_waits(bot):
                assert not bot.observes_room_members
                assert watched.screen_pair is None
                assert bridge._screen._share is None
                await _until(lambda: clear.call_count == 1)
                assert not child.closed
                assert watched.session is session
                assert child.options is not None
                assert child.options.respond is not None
                assert (await child.options.respond("Keep talking", None)).text == "Private screen detail"
                assert manager.is_authorized_call_member(logical.requester_id, ROOM_ID)
                await deliver(event(str(uuid4())))  # A callback during the gap cannot grant capture.
                if read_during_gap:
                    stale = asyncio.create_task(manager.reconcile_joined_rooms())
                    await _wait_until(stale_started.is_set)
            bot.mark_sync_loop_started()
            frame_task = asyncio.current_task()
            reconcile_joined_rooms = manager.reconcile_joined_rooms
            frame_reconciliations: list[AbstractSet[str] | None] = []

            def reconcile(room_ids: AbstractSet[str] | None = None) -> Coroutine[Any, Any, None]:
                # The frame schedules its coroutine directly; grant refresh can also reconcile from another task.
                if asyncio.current_task() is frame_task:
                    frame_reconciliations.append(room_ids)
                return reconcile_joined_rooms(room_ids)

            with patch.object(manager, "reconcile_joined_rooms", new=reconcile):
                await bot._on_ingestion_frame_completion(False)
                assert not bot.observes_room_members
                assert watched.screen_pair is None
                assert not frame_reconciliations
                await bot._on_ingestion_frame_completion(True)
                assert bot.observes_room_members
                assert frame_reconciliations == [None]
            stale_release.set()
            assert stale is not None
            await asyncio.wait_for(stale, timeout=2)
            await _wait_until(fresh_started.is_set)
            assert watched.screen_pair is None  # Even a successful older read is not new authority.
            fresh_release.set()
            await _wait_until(lambda: watched.screen_pair is not None)
            await deliver(event(old_id))
            assert bridge._screen._share is None
            assert watched.logical_call is logical
            assert watched.session is session
            assert logical.screen_device_id == "ALICEDEV"
            assert logical.screen_call.is_set()
            await approve(new_id)
            assert not child.closed
        finally:
            stale_release.set()
            fresh_release.set()
            if stale is not None:
                await asyncio.gather(stale, return_exceptions=True)
            await manager.shutdown()


def _recovery_frame(sliding: bool, cursor: str, rooms: dict, to_device: list | None = None) -> bytes:
    """Encode the same timeline boundaries using the two public sync protocols."""
    if sliding:
        return json.dumps(
            {
                "pos": cursor,
                "rooms": rooms,
                "extensions": {"to_device": {"next_batch": cursor, "events": to_device or []}},
            },
        ).encode()
    joined, left = {}, {}
    for room_id, change in rooms.items():
        section = left if change.get("membership") == "leave" else joined
        section[room_id] = {
            "state": {"events": change.get("required_state", [])},
            "timeline": {
                "events": change.get("timeline", []),
                "limited": change.get("limited", False),
                "prev_batch": change.get("prev_batch", "prior"),
            },
        }
    return json.dumps(
        {
            "next_batch": cursor,
            "rooms": {"join": joined, "leave": left},
            "to_device": {"events": to_device or []},
        },
    ).encode()


def _encrypt_screen_starts(
    sender: nio.AsyncClient,
    client: nio.AsyncClient,
    *ids: str,
) -> list[dict[str, object]]:
    """Prepare real Olm envelopes so recovery must authenticate and durably dispatch a Start."""
    alice = "@alice:example.org"
    assert sender.olm is not None
    assert client.olm is not None
    assert client.store is not None
    client.olm.account.generate_one_time_keys(1)
    client.olm.save_account()
    alice_device = OlmDevice(alice, "ALICEDEV", sender.olm.account.identity_keys)
    client.olm.device_store.add(alice_device)
    client.store.save_device_keys({alice: {"ALICEDEV": alice_device}})
    recipient = OlmDevice(BOT_USER, BOT_DEVICE, client.olm.account.identity_keys)
    key = next(iter(client.olm.account.one_time_keys["curve25519"].values()))
    session = sender.olm.create_session(key, recipient.curve25519)
    return [
        {
            "type": "m.room.encrypted",
            "sender": alice,
            "content": sender.olm._olm_encrypt(
                session,
                recipient,
                NATIVE_SCREEN_SHARE_EVENT,
                _screen_event(share, native=True, encrypted=False).source["content"],
            ),
        }
        for share in ids
    ]


def _held_room_change(scenario: str, *, sliding: bool, leave: dict, caller_rtc: dict) -> dict:
    join = {
        **_room_member_event("@charlie:example.org"),
        "event_id": "$third",
        "unsigned": {"prev_content": {"membership": "join"}},
    }
    old_join = {
        **_room_member_event(),
        "event_id": "$old-invited-join",
        "origin_server_ts": 1,
        "unsigned": {"prev_content": {"membership": "invite"}},
    }
    if scenario == "healthy-snapshot":
        return {"required_state": [old_join]}
    if scenario == "healthy-expanded":
        return {"unstable_expanded_timeline": True, "timeline": [join]}
    if scenario != "healthy":
        return {
            "leave": {"membership": "leave", "timeline": [leave]},
            "required-leave": {"required_state": [leave]},
            "live-ban": {"timeline": [{**leave, "content": {"membership": "ban"}}], "num_live": 1},
            "join": {"timeline": [join], "num_live": 1} if sliding else {"required_state": [join]},
            "live-transition": {"timeline": [old_join]},
            "rtc": {"timeline": [{**_remote_member_event(expires_ms=9_000_000), "event_id": "$changed-rtc"}]},
            "deleted-marker": {"required_state": [{"type": AGENT_CALL_STATE_EVENT_TYPE, "state_key": ""}]},
            "policy": {
                "timeline": [
                    {
                        **_join_rule_event(),
                        "sender": BOT_USER,
                        "event_id": "$changed-policy",
                        "origin_server_ts": 2,
                        "content": {"join_rule": "public"},
                    },
                ],
            },
        }[scenario]
    message = {
        "type": "m.room.message",
        "event_id": "$ordinary",
        "sender": BOT_USER,
        "origin_server_ts": 2,
        "content": {"msgtype": "m.text", "body": "still healthy"},
    }
    profile = {
        **_room_member_event(),
        "event_id": "$profile",
        "unsigned": {"prev_content": {"membership": "join"}},
        "content": {"membership": "join", "displayname": "Alice"},
    }
    live = [message, profile, {**caller_rtc, "event_id": "$rtc-echo"}]
    return {"timeline": [join, *live], "num_live": len(live)} if sliding else {"timeline": live}


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize(
    ("sliding", "scenario"),
    [
        (False, "active"),
        (True, "active"),
        (False, "start"),
        (True, "start"),
        (False, "leave"),
        (True, "leave"),
        (False, "join"),
        (True, "join"),
        (True, "required-leave"),
        (True, "live-ban"),
        (False, "rtc"),
        (True, "deleted-marker"),
        (False, "policy"),
        (False, "healthy"),
        (True, "healthy"),
        (False, "healthy-snapshot"),
        (True, "healthy-snapshot"),
        (True, "healthy-expanded"),
        (False, "live-transition"),
    ],
)
async def test_limited_sync_fences_screen_before_history_page(  # noqa: C901, PLR0915 - one real recovery lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    *,
    sliding: bool,
) -> None:
    """Only affected rooms lose screen authority while Nio holds a mixed response for recovery."""
    config = _live_config(native_video=True)
    runtime = _MultiAgentOrchestrator(test_runtime_paths(tmp_path), config=config)
    bot = _install_call_bot(runtime)
    monkeypatch.setattr(runtime, "handle_bot_ready", AsyncMock())
    monkeypatch.setattr(bot.steward_duties, "publish_joined_room_state", Mock())
    monkeypatch.setattr("mindroom.bot.revoke_orphaned_sends", AsyncMock())
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", AsyncMock())
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    opened = await open_owned_matrix_session(
        "https://localhost",
        MatrixCredentials(BOT_USER, BOT_DEVICE, "test"),
        bot.runtime_paths,
        consumer_store=bot.journal_principal(),
        new_consumer_generation=uuid4(),
        config=DurableSyncConfig(sliding=SlidingSyncConfig() if sliding else None),
    )
    monkeypatch.setattr(opened.client, "send", AsyncMock(side_effect=AssertionError("unexpected Matrix HTTP")))
    monkeypatch.setattr(opened.client, "get_openid_token", _client().get_openid_token)
    bot.client, durable = opened.client, opened.session
    bot._ingestion_session = durable
    skip_crypto_maintenance(durable)
    sender = nio.AsyncClient("https://localhost", "@alice:example.org", device_id="ALICEDEV", store_path=str(tmp_path))
    sender.restore_login("@alice:example.org", "ALICEDEV", "test")
    own_join = {**_room_member_event(BOT_USER), "event_id": "$join", "origin_server_ts": 1}
    leave = {**own_join, "event_id": "$left", "origin_server_ts": 3, "content": {"membership": "leave"}}
    tail = {
        "type": "m.room.message",
        "event_id": "$tail",
        "sender": BOT_USER,
        "origin_server_ts": 2,
        "content": {"msgtype": "m.text", "body": "hello"},
    }
    gap_room = ROOM_ID if scenario in {"active", "start"} else "!other:example.org"
    caller_rtc = _remote_member_event()
    frames: asyncio.Queue[bytes] = asyncio.Queue()
    paging, release = asyncio.Event(), asyncio.Event()
    original_id, new_id = str(uuid4()), str(uuid4())
    starts = _encrypt_screen_starts(sender, opened.client, original_id, new_id)
    alice_join = {**_room_member_event(), "event_id": "$alice", "origin_server_ts": 1}
    marker = {**_agent_call_state_event(), "event_id": "$call", "origin_server_ts": 1}
    joined = {
        "membership": "join",
        "initial": True,
        "prev_batch": "room-start",
        "required_state": [own_join, alice_join, marker],
    }
    baselines = {ROOM_ID: joined}
    if gap_room != ROOM_ID:
        baselines[gap_room] = {**joined, "required_state": [{**own_join, "event_id": "$other-join"}]}
    frames.put_nowait(_recovery_frame(sliding, "base", baselines))

    async def request(_method: str, path: str, *_args: object, **_kwargs: object) -> bytes:
        if "/messages" in path:
            paging.set()
            await release.wait()
            start = parse_qs(urlparse(path).query)["from"][0]
            return json.dumps({"start": start, "end": None, "chunk": [tail]}).encode()
        assert "/sync" in path, path
        return await frames.get()

    durable._transport.request = request
    roster = AsyncMock(
        return_value=_state_response(
            {"type": "m.room.create", "state_key": "", "content": {}},
            caller_rtc,
            _remote_member_event(BOT_USER, BOT_DEVICE),
            _agent_call_state_event(),
            _join_rule_event(),
        ),
    )
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.read_filtered_room_state", roster)
    monkeypatch.setattr(
        opened.client,
        "room_put_state",
        AsyncMock(return_value=nio.RoomPutStateResponse("$put", ROOM_ID)),
    )
    async with proxy_bridge(encrypted=False) as (bridge, media, _):
        monkeypatch.setattr("mindroom.matrix_rtc.call_manager._default_live_bridge_factory", lambda *_: bridge)
        await bot._register_call_manager_callbacks(opened.client)
        manager = bot.call_manager
        assert manager is not None
        bot.mark_sync_loop_started()
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await _until(lambda: sync.done() or bot.observes_room_members)
            if sync.done():
                await sync
            assert ROOM_ID in opened.client.rooms
            await _until(lambda: sync.done() or (manager.watches(ROOM_ID) and _call_state(manager).session is not None))
            if sync.done():
                await sync
            watched = _call_state(manager)
            assert watched.screen_pair is not None
            child = media[0]
            if scenario != "start":
                frames.put_nowait(_recovery_frame(sliding, "ordinary", {ROOM_ID: {"membership": "join"}}, starts[:1]))
                await _until(lambda: child.native_ready is not None)
                assert child.native_ready is not None
                assert child.matched is not None
                child.native_ready()
                child.matched(original_id, time.monotonic_ns() // 1_000_000)
                await _until(lambda: bridge.current_screen_share() is not None)

            changes = {gap_room: {"membership": "join", "limited": True, "prev_batch": "boundary", "timeline": [tail]}}
            if gap_room != ROOM_ID:
                changes[ROOM_ID] = _held_room_change(scenario, sliding=sliding, leave=leave, caller_rtc=caller_rtc)
            frames.put_nowait(_recovery_frame(sliding, "recovered", changes, starts[:1] if scenario == "start" else []))
            await _until(paging.is_set)
            if scenario.startswith("healthy"):
                assert bridge.current_screen_share() is not None
                assert watched.screen_pair is not None
                assert not bot._call_rooms_reconcile_pending
                return
            assert bridge._screen._share is None
            assert watched.screen_pair is None
            assert bot._call_rooms_reconcile_pending == {ROOM_ID}
            assert not child.closed
            if scenario == "start":
                assert child.native_ready is None
            release.set()
            if scenario in {"leave", "required-leave", "live-ban"}:
                await _until(lambda: not manager.watches(ROOM_ID) or not bot._call_rooms_reconcile_pending)
                assert bridge._screen._share is None
            else:
                await _until(lambda: watched.screen_pair is not None)
                assert bridge._screen._share is None
                assert not child.closed
                assert watched.logical_call is not None
                assert watched.logical_call.screen_seen == (set() if scenario == "start" else {original_id})
                frames.put_nowait(_recovery_frame(sliding, "next", {}, starts[1:]))
                await _until(lambda: any(call[0] == "native_screen" and call[2] == new_id for call in child.calls))
        finally:
            release.set()
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)
            await manager.shutdown()
            await durable.close()
            await opened.client.close()
            await sender.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("deliver_frame_keys")
@pytest.mark.parametrize("encrypted", [True, False])
@pytest.mark.parametrize("source", ["screen", "camera"])
async def test_native_share_pins_device_without_interrupting_transcript(  # noqa: PLR0915 - one consent lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encrypted: bool,
    source: str,
) -> None:
    """Drive authenticated Matrix Start/Stop through both IPC endpoints without calling the provider."""
    send = AsyncMock()
    turns, tools = MagicMock(), MagicMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.send_encrypted_to_device", send)
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", _screen_tools)
    monkeypatch.setattr(CallTranscript, "record", turns)
    monkeypatch.setattr(CallTranscript, "record_tool_use", tools)
    client, room = _client(), _room(encrypted=encrypted)
    fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("matrix_rtc_visual_share_v2.json").read_text())
    wire = fixture["cases"][f"{source}_{'encrypted' if encrypted else 'plain'}"]
    share = wire["start"]["share_id"]

    def consent(phase: str, **overrides: str) -> AuthenticatedToDeviceEvent:
        content = {**wire[phase], **overrides}
        user, device = fixture["caller_user_id"], content["device_id"]
        kind = fixture["event_types"][phase]
        return AuthenticatedToDeviceEvent(
            source={"type": kind, "sender": user, "content": content},
            sender=user,
            type=kind,
            authenticated_sender=AuthenticatedDevice(user, device, "curve", "signing"),
        )

    async with proxy_bridge(encrypted=encrypted) as (bridge, media, _):
        manager = _manager(client, bridge, tmp_path, _live_config(native_video=True))
        try:
            await _reconcile_roster(
                manager,
                client,
                room,
                _remote_member_event(),
                _remote_member_event(BOT_USER, BOT_DEVICE),
                _agent_call_state_event(),
                _join_rule_event(),
            )
            logical = _call_state(manager).logical_call
            child = media[0]
            assert logical is not None
            assert child.options is not None
            assert child.options.native_video
            assert child.options.on_conversation_turn is not None
            child.options.on_conversation_turn("user", "Before screen", time.time())
            await _until(lambda: turns.call_count == 1)
            stopped = str(uuid4())
            await manager.on_to_device_event(consent("stop", share_id=stopped))
            await manager.on_to_device_event(consent("start", share_id=str(uuid4()), device_id="ALICESECOND"))
            assert not logical.screen_call.is_set()  # Stop and a non-caller Start do not fence Desktop.
            await manager.on_to_device_event(consent("start", share_id=stopped))
            assert logical.screen_call.is_set()  # Authenticated intent fences Desktop even if Stop won.
            await bridge.connect(GRANT)
            assert child.native_ready is None
            assert bridge.current_screen_share() is None
            assert logical.screen_device_id is None
            send.assert_not_called()
            await manager.on_to_device_event(consent("start"))
            await _until(lambda: child.native_ready is not None)
            assert child.native_ready is not None
            assert child.matched is not None
            ipc = next(call for call in child.calls if call[0] == "native_screen")
            identity = f"{fixture['caller_user_id']}:{wire['start']['device_id']}"
            assert ipc[1:4] == (identity, share, wire["start"]["track_sid"])
            assert ipc[-1] == source
            assert logical.screen_call.is_set()
            assert bridge.current_screen_share() is None
            assert send.await_count == 0
            child.native_ready()
            await _until(lambda: send.await_count == 1)
            assert send.await_args.kwargs["event_type"] == fixture["event_types"]["ready"]
            assert send.await_args.kwargs["content"] == wire["ready"]
            assert send.await_args.kwargs["authorize"]()
            assert logical.screen_device_id is None  # READY alone is not exposure.
            stop = consent("stop")
            wrong_source = {k: v for k, v in wire["stop"].items() if k != "source"}
            if source == "screen":
                await manager.on_to_device_event(_screen_event(share, active=False, encrypted=encrypted))
                wrong_source["source"] = "camera"
            await manager.on_to_device_event(replace(stop, source={**stop.source, "content": wrong_source}))
            child.matched(share, time.monotonic_ns() // 1_000_000)
            await _until(lambda: send.await_count == 2)
            assert send.await_args.kwargs["event_type"] == fixture["event_types"]["ack"]
            assert send.await_args.kwargs["content"] == wire["ack"]
            assert logical.screen_device_id == "ALICEDEV"
            if source == "camera":
                with pytest.raises(RuntimeError, match="Live desktop transport unavailable"):
                    bridge.bind_desktop(Mock(), identity=identity, share_id=share)
            child.options.on_conversation_turn("assistant", "A shared value", time.time())
            await child.options.respond("Look it up", None)
            await manager.on_to_device_event(stop)
            child.matched(share, time.monotonic_ns() // 1_000_000)
            child.options.on_conversation_turn("assistant", "The same value after Stop", time.time())
            await bridge.connect(GRANT)  # Flush prior IPC before checking the recorded turns.
            await _until(lambda: send.await_count == 3)
            assert send.await_args.kwargs["content"] == wire["nack"]
            assert bridge.current_screen_share() is None
            assert logical.screen_device_id == "ALICEDEV"
            assert logical.screen_call.is_set()
            assert not child.closed
            assert turns.call_args_list == [
                call("user", "Before screen", ANY),
                call("assistant", "A shared value", ANY),
                call("assistant", "The same value after Stop", ANY),
            ]
            tools.assert_called_once_with(["lookup"])
        finally:
            await manager.shutdown()
