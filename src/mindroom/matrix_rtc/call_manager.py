"""Per-bot MatrixRTC call lifecycle: watch rooms, join and leave calls.

The manager consumes the bot's sync callbacks (custom state events and
decrypted to-device events), reconciles the room's call membership state,
and starts or stops one ``CallSession`` per room. Reconciliation always
re-reads the room state from the homeserver, both on call events and after
each sync-loop start, so a bot recovers calls already active at startup.
Call, membership, and frame-key events and membership expiries only request a
background reconcile, coalesced per room, so floods of them neither hold the
room's event lane nor multiply full state reads.
"""

from __future__ import annotations

import asyncio
import math
import time
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4
from weakref import WeakValueDictionary

import aiohttp
import httpx
import nio
from nio import AuthenticatedToDeviceEvent

from mindroom.authorization import is_sender_allowed_for_agent_reply_in_room
from mindroom.config.calls import LiveCustomVoice
from mindroom.custom_tools.attachment_helpers import room_access_allowed
from mindroom.entity_resolution import configured_call_agent_name_for_room
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import send_room_event_result
from mindroom.matrix.olm_to_device import authenticated_sender_is_current
from mindroom.matrix.personal_room_store import personal_room_ids
from mindroom.matrix.room_membership import cached_joined_member_ids
from mindroom.matrix_rtc.audio_process import ProcessLiveVoiceBridge, prewarm_call_audio_process
from mindroom.matrix_rtc.call_backends import fetch_sfu_grant, resolve_livekit_service, resolve_voice_backend
from mindroom.matrix_rtc.call_origin import (
    AGENT_CALL_STATE_EVENT_TYPE,
    CALL_BRIEF_TOKEN_BUDGET,
    CallOriginContext,
    build_call_brief,
    build_call_handoff_note,
    member_label,
    parse_call_origin,
    resolve_call_origin_context,
)
from mindroom.matrix_rtc.call_session import (
    CallJoinError,
    CallSession,
    CallSessionDeps,
    CallStartRevokedError,
    required_device_id,
)
from mindroom.matrix_rtc.call_tools import (
    CallAgentTooling,
    build_call_tools,
    call_helper_usage,
    matrix_message_available_during_call,
    record_call_token_usage,
    record_call_voice_usage,
)
from mindroom.matrix_rtc.call_writeback import format_call_writeback, post_call_writeback
from mindroom.matrix_rtc.events import (
    CALL_ENCRYPTION_KEYS_EVENT_TYPE,
    CALL_MEMBER_EVENT_TYPE,
    RTC_NOTIFICATION_EVENT_TYPE,
    CallMember,
    ReceivedFrameKey,
    parse_membership_event,
)
from mindroom.matrix_rtc.key_transport import ToDeviceFrameKeyTransport
from mindroom.matrix_rtc.transcript import CallTranscript
from mindroom.matrix_rtc.voice_agent import (
    MATRIX_CALLS_MODULES,
    CallAgentResponse,
    CascadedVoiceAgentOptions,
    CascadedVoiceBridge,
    LiveVoiceAgentOptions,
    RealtimeVoiceBridge,
    VoiceAgentOptions,
    matrix_calls_dependencies_available,
)
from mindroom.message_target import MessageTarget
from mindroom.response_admission import (
    ResponseAdmissionGate,
    ResponseAdmissionRefusedError,
)
from mindroom.room_model_policy import (
    active_lock_policy,
    effective_room_policy,
    intersect_policies,
    policy_allows_speech_service,
    policy_is_subset_of,
    redirect_model_for_policy,
    refresh_joined_room_model_lock,
    resolve_room_model_policy,
    room_model_policy_scope,
)
from mindroom.room_settings import read_room_state_with_model_lock
from mindroom.session_ids import create_session_id
from mindroom.timing import elapsed_ms_between
from mindroom.token_counting.counts import count
from mindroom.token_counting.families import load_o200k, openai_model_counter
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
    from collections.abc import Set as AbstractSet

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.calls import CallProfile
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import TokenCounter
    from mindroom.matrix_rtc.call_backends import ResolvedVoiceBackend
    from mindroom.matrix_rtc.call_origin import CallOrigin
    from mindroom.matrix_rtc.call_session import VoiceBridgeLike
    from mindroom.matrix_rtc.voice_agent import CallVoiceAgentOptions
    from mindroom.room_model_policy import RoomModelPolicy
    from mindroom.tool_system.runtime_context import ToolRuntimeContext, ToolRuntimeSupport
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)


def _default_bridge_factory(local_identity: str, e2ee_enabled: bool) -> RealtimeVoiceBridge:
    return RealtimeVoiceBridge(local_identity=local_identity, e2ee_enabled=e2ee_enabled)


def _default_cascaded_bridge_factory(local_identity: str, e2ee_enabled: bool) -> CascadedVoiceBridge:
    return CascadedVoiceBridge(local_identity=local_identity, e2ee_enabled=e2ee_enabled)


def _default_live_bridge_factory(local_identity: str, e2ee_enabled: bool) -> ProcessLiveVoiceBridge:
    # GPT-Live media runs in its own process, so stalls on this event loop cannot interrupt call audio.
    return ProcessLiveVoiceBridge(local_identity=local_identity, e2ee_enabled=e2ee_enabled)


_CALL_EVENT_TYPES = frozenset({CALL_MEMBER_EVENT_TYPE, RTC_NOTIFICATION_EVENT_TYPE})
_MAX_PENDING_KEYS_PER_ROOM = 64
_PENDING_KEY_TTL_MS = 120_000
# A caller is waiting in the call, so retries never pause longer than a few seconds.
_RECONCILE_RETRY_DELAYS_S = (1.0, 5.0)
# A voice session that stays up this long proves the call works, so its failure retries from the first delay.
_STABLE_CALL_SESSION_MS = 60_000
# How long an active call outlasts an empty Matrix call roster while the caller's media stays in the SFU.
# A client that stops refreshing its delayed leave event (MSC4140) for a while, as an app in the background
# does, loses its membership and publishes a new one when it runs again; leaving would drop its frame keys.
_ROSTER_GAP_GRACE_MS = 60_000
_RECONCILE_MIN_INTERVAL_S = 1.0
# A room-state read holds the room's call lock, and nio retries a lost connection without limit; giving up
# lets the reconcile retry, and lets a call held through an empty roster reach its deadline.
_STATE_FETCH_TIMEOUT_S = 10.0
# Origin context is optional enrichment; never let a slow homeserver delay call pick-up beyond this.
_ORIGIN_RESOLUTION_TIMEOUT_S = 5.0
_CALL_WRITEBACK_TIMEOUT_S = 30.0
_MATRIX_NETWORK_ERRORS = (nio.exceptions.ProtocolError, OSError, aiohttp.ClientError)
_CALL_NETWORK_ERRORS = (httpx.HTTPError, *_MATRIX_NETWORK_ERRORS)


_VOICE_STYLE_ADDENDUM = (
    "You are participating in a live voice call. Everything you say is spoken aloud: give the answer first "
    "in at most three short sentences, about 60 words, unless the caller asks for detail or a longer answer. "
    "Speak conversationally in plain sentences, without markdown, lists, links, file paths, code, "
    "interactive questions, or other written formatting."
)

_LIVE_VOICE_INSTRUCTIONS = (
    "You are speaking as this agent in a live voice call. Use the identity, instructions, "
    "and context above. Speak briefly and naturally, without markdown. "
    "Answer directly when the answer is already in the supplied context or conversation. "
    "Delegate requests needing tools, research, additional memory, or actions to the agent; "
    "it executes the tool workflows described above. Relay its answer conversationally. Never claim to have "
    "checked information or completed work until the agent returns the result. "
    "When the caller asks you to speak faster, slower, or at a specific speed, adjust your pace immediately "
    "and delegate the speed change so it persists."
)
_LIVE_INSTRUCTION_TOKEN_LIMIT = 16_000
_LIVE_MIN_BRIEF_TOKENS = 300
_LIVE_OVERSIZED_INSTRUCTIONS = (
    "The agent's full caller-bound instructions and context are intentionally held by the delegated agent, "
    "not this voice model. Delegate every substantive user request to the agent, including questions, requests "
    "about identity or preferences, research, memory, tools, and actions. Do not answer substantive requests from "
    "your own knowledge or infer omitted instructions. Relay only the agent's returned answer, briefly and naturally, "
    "without markdown. Never claim to have checked information or completed work until the agent returns the result. "
    "When the caller asks you to speak faster, slower, or at a specific speed, adjust your pace immediately "
    "and delegate the speed change so it persists."
)


def _build_live_instructions(
    agent_system_prompt: str,
    *,
    agent_display_name: str,
    counter: TokenCounter,
    origin_context: CallOriginContext | None = None,
) -> str:
    """Use full context when it fits the voice model, which counts with ``counter``, else require full delegation."""
    suffix = f"\n\n{_LIVE_VOICE_INSTRUCTIONS}"
    complete = f"{agent_system_prompt}{suffix}"
    complete_tokens = count(counter, complete)
    if complete_tokens <= _LIVE_INSTRUCTION_TOKEN_LIMIT:
        # The 8 tokens cover the newlines joining the brief to the prompt.
        remaining = min(CALL_BRIEF_TOKEN_BUDGET, _LIVE_INSTRUCTION_TOKEN_LIMIT - complete_tokens - 8)
        if origin_context is not None and remaining >= _LIVE_MIN_BRIEF_TOKENS:
            brief = build_call_brief(origin_context, token_budget=remaining, counter=counter)
            if brief:
                return f"{agent_system_prompt}\n\n{brief}{suffix}"
        return complete

    bounded = (
        f"You are speaking as {agent_display_name}, the configured agent in a live voice call. "
        f"{_LIVE_OVERSIZED_INSTRUCTIONS}"
    )
    if count(counter, bounded) <= _LIVE_INSTRUCTION_TOKEN_LIMIT:
        return bounded
    return f"You are the configured agent in a live voice call. {_LIVE_OVERSIZED_INSTRUCTIONS}"


@dataclass(frozen=True)
class _PendingFrameKey:
    received: ReceivedFrameKey
    event: AuthenticatedToDeviceEvent


_JoinResult = Literal["joined", "retry", "skip", "config_skip"]
#: ``(user_id, device_id, created_ts)`` of each membership in one call roster.
type _MembershipIdentities = frozenset[tuple[str, str, int]]


@dataclass
class _LogicalCallState:
    """State that survives media-session reconnects for one logical call."""

    requester_id: str
    agent_session_id: str
    #: Why joins are blocked for this logical call; only ``"config"`` clears on reload.
    join_block: Literal["config", "terminal"] | None = None
    #: Sessions that failed since the call last had a stable one; keeps rejoins backing off.
    failed_sessions: int = 0
    session_started_ms: int = 0
    reported_failures: set[str] = field(default_factory=set)
    #: Memberships of the roster a non-retryable session end blocked; only a membership outside them rejoins.
    blocked_memberships: _MembershipIdentities | None = None
    #: When the active session stops waiting for an emptied Matrix roster to return.
    roster_gap_deadline_ms: int | None = None
    #: Mid-call speaking rate override preserved across media-session reconnects.
    speaking_rate: float | None = None
    call_profile: CallProfile | None = None
    #: A reconnect keeps the previous turns, so unlocking must not widen their policy mid-call.
    model_policy: RoomModelPolicy | None = None
    origin_room_id: str | None = None


def _profile_allowed(profile: CallProfile, policy: RoomModelPolicy | None) -> bool:
    return policy is None or (
        profile.backend == "cascaded"
        and policy_allows_speech_service(profile.stt, policy)
        and policy_allows_speech_service(profile.tts, policy)
    )


def _effective_starting_speaking_rate(
    call_config: CallProfile,
    logical_call: _LogicalCallState | None = None,
) -> float:
    """Return the call's effective starting speaking rate."""
    if logical_call is not None and logical_call.speaking_rate is not None:
        return logical_call.speaking_rate
    if call_config.speed is not None:
        return call_config.speed
    if call_config.backend == "cascaded":
        extra_speed = call_config.tts.extra_kwargs.get("speed")
        if isinstance(extra_speed, (int, float)) and not isinstance(extra_speed, bool) and math.isfinite(extra_speed):
            return float(extra_speed)
    return 1.0


def _membership_identities(members: Iterable[CallMember]) -> _MembershipIdentities:
    """Identify each call membership; a client refresh keeps its identity and a rejoin replaces it.

    A join carries no ``created_ts`` and is timestamped by the server; refreshes repeat
    that timestamp as ``created_ts``, so both parse to the same creation time.
    """
    return frozenset((member.user_id, member.device_id, member.created_ts) for member in members)


def _rejoined_since_block(logical_call: _LogicalCallState, members: Iterable[CallMember]) -> bool:
    """Return whether the roster has a membership published after a non-retryable session end."""
    blocked = logical_call.blocked_memberships
    return blocked is not None and not _membership_identities(members) <= blocked


@dataclass(frozen=True)
class _RoomCallState:
    """One room-state read: current remote call members, joined room members, and the agent-call state events."""

    members: list[CallMember]
    agent_call_events: tuple[dict[str, Any], ...]
    joined_user_ids: frozenset[str]


@dataclass(frozen=True)
class _CallRoomOwners:
    """One storage read of the rooms each calls-enabled agent holds by accepted invite or as a personal room."""

    invited: Mapping[str, AbstractSet[str]]
    personal: Mapping[str, AbstractSet[str]]


@dataclass(frozen=True)
class _PreparedCallAgent:
    """One join attempt's voice agent, prepared while its session joins the call's media."""

    options: CallVoiceAgentOptions
    transcript: CallTranscript
    execution_identity: ToolExecutionIdentity
    origin_context: CallOriginContext | None


@dataclass(frozen=True)
class _LiveAgentCall:
    """An agent call in progress in one room, as MindRoom Chat reads its live transcript."""

    id: str
    started_at: float
    caller_id: str
    agent_id: str
    agent_display_name: str
    spoken: tuple[tuple[str, str, float], ...]
    """Each finalized item in arrival order: its speaker's user ID, its text, and the Unix time it started."""


class _CallAgentUnavailableError(Exception):
    """The call's agent could not be materialized; the join is skipped, not retried."""


@dataclass(frozen=True)
class _StartingCall:
    """One session start that revocation may cancel before publication."""

    session: CallSession
    task: asyncio.Task[None]


@dataclass
class _RoomCall:
    """Call state for one watched room, discarded whole when the bot leaves the room or shuts down."""

    #: Latest snapshot of the room.
    room: nio.MatrixRoom
    session: CallSession | None = None
    starting_call: _StartingCall | None = None
    joining_requester: str | None = None
    pending_keys: dict[tuple[str, str, int], _PendingFrameKey] = field(default_factory=dict)
    logical_call: _LogicalCallState | None = None
    retry_task: asyncio.Task[None] | None = None
    #: Set while the reconcile retry backoff is in force, including at zero attempts.
    retry_attempts: int | None = None
    expiry_handle: asyncio.TimerHandle | None = None

    @property
    def requester_id(self) -> str | None:
        """Return the requester of the call this room has joined or is joining."""
        if self.session is not None:
            return self.session.requester_id
        if self.starting_call is not None:
            return self.starting_call.session.requester_id
        return self.joining_requester

    def start_logical_call(self, requester_id: str) -> _LogicalCallState:
        """Create the state shared by every media attempt for one caller presence."""
        session_id = f"{create_session_id(self.room.room_id, None)}:call:{uuid4().hex}"
        self.logical_call = _LogicalCallState(requester_id=requester_id, agent_session_id=session_id)
        return self.logical_call

    def clear_logical_call(self) -> None:
        """Forget retry and conversation state after the remote call ends."""
        self.logical_call = None
        self.clear_reconcile_retry()

    def clear_reconcile_retry(self) -> None:
        self.retry_attempts = None
        task, self.retry_task = self.retry_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def cancel_expiry(self) -> None:
        if self.expiry_handle is not None:
            self.expiry_handle.cancel()
            self.expiry_handle = None

    async def stop_session(self, *, event: str = "call_session_stop_failed") -> None:
        """Detach and stop the room's active session, if any."""
        session, self.session = self.session, None
        if session is not None:
            await _stop_session(session, event=event)

    async def end_call(self, *, event: str = "call_session_stop_failed") -> None:
        """Forget the room's call: cancel its retry and expiry timer, drop its queued keys, and stop its session."""
        self.clear_logical_call()
        self.pending_keys.clear()
        self.cancel_expiry()
        await self.stop_session(event=event)


async def _stop_session(session: CallSession, *, event: str = "call_session_stop_failed") -> None:
    """Stop one call without letting teardown failures escape sync callbacks."""
    try:
        await session.stop()
    except Exception as error:
        logger.warning(event, room_id=session.room_id, error=str(error))


def _queue_pending_key(
    pending: dict[tuple[str, str, int], _PendingFrameKey],
    received: ReceivedFrameKey,
    event: AuthenticatedToDeviceEvent,
) -> None:
    """Retain a bounded, deduplicated key set while a session is starting."""
    cutoff = received.received_at_ms - _PENDING_KEY_TTL_MS
    for identity, queued in list(pending.items()):
        if queued.received.received_at_ms < cutoff:
            pending.pop(identity)
    identity = (received.user_id, received.claimed_device_id, received.key_index)
    pending.pop(identity, None)
    if len(pending) >= _MAX_PENDING_KEYS_PER_ROOM:
        pending.pop(next(iter(pending)))
    pending[identity] = _PendingFrameKey(received, event)


def _build_call_instructions(chat_system_prompt: str, origin_brief: str = "") -> str:
    """Append the origin brief and voice delivery guidance to the chat system prompt."""
    parts = [chat_system_prompt, origin_brief, _VOICE_STYLE_ADDENDUM]
    return "\n\n".join(part for part in parts if part)


async def preload_matrix_call_dependencies(config: Config) -> None:
    """Load optional call SDKs and the call token encoder before bots start syncing."""
    if not config.calls.enabled or not matrix_calls_dependencies_available():
        return
    backends = {config.calls.resolve_agent_config(agent).backend for agent in config.calls.agents}
    try:
        if backends - {"live"}:
            # Realtime and cascaded calls run LiveKit in this process; it registers plugins on the main thread.
            with optional_dependency_environment():
                from livekit.plugins import openai  # noqa: F401, PLC0415

        # Call setup counts tokens; building the encoder on the event loop would stall it for about 300 ms.
        await asyncio.to_thread(load_o200k)
        if "live" in backends:
            # The first GPT-Live call would otherwise wait for its audio process to import the LiveKit Agents SDK.
            prewarm_call_audio_process()
    except Exception:
        logger.warning("calls_dependency_preload_failed", exc_info=True)


async def maybe_build_call_manager(
    *,
    agent_name: str,
    config: Config,
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    ssl_verify: bool,
    tool_support: ToolRuntimeSupport,
    get_invited_rooms_by_agent: Callable[[], Mapping[str, AbstractSet[str]]],
    agent_reply_memberships: AgentReplyMembershipIndex,
    response_admission_gate: ResponseAdmissionGate,
    admission_fence: Callable[[], AbstractAsyncContextManager[None]],
) -> CallManager | None:
    """Build a call manager when this agent is configured for voice calls, installing the call extra if needed."""
    if not config.calls.enabled or agent_name not in config.calls.agents:
        return None
    if agent_name not in config.agents:
        return None
    try:
        # Installing the extra can take minutes; a worker thread keeps the event loop serving other bots.
        installed = await asyncio.to_thread(
            ensure_optional_deps,
            MATRIX_CALLS_MODULES,
            "matrix_calls",
            runtime_paths,
            missing_message="install mindroom with the [matrix_calls] extra",
        )
    except ImportError as exc:
        logger.warning("calls_enabled_but_dependencies_missing", agent=agent_name, hint=str(exc))
        return None
    if installed:
        logger.info("calls_optional_dependencies_auto_installed", agent=agent_name)
    return CallManager(
        agent_name=agent_name,
        config=config,
        client=client,
        runtime_paths=runtime_paths,
        ssl_verify=ssl_verify,
        tool_support=tool_support,
        get_invited_rooms_by_agent=get_invited_rooms_by_agent,
        agent_reply_memberships=agent_reply_memberships,
        response_admission_gate=response_admission_gate,
        admission_fence=admission_fence,
    )


class CallManager:
    """Watches call events for one agent bot and manages its call sessions."""

    def __init__(
        self,
        *,
        agent_name: str,
        config: Config,
        client: nio.AsyncClient,
        runtime_paths: RuntimePaths,
        ssl_verify: bool,
        bridge_factory: Callable[[str, bool], VoiceBridgeLike] | None = None,
        tool_support: ToolRuntimeSupport,
        get_invited_rooms_by_agent: Callable[[], Mapping[str, AbstractSet[str]]],
        agent_reply_memberships: AgentReplyMembershipIndex,
        response_admission_gate: ResponseAdmissionGate,
        admission_fence: Callable[[], AbstractAsyncContextManager[None]],
        clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    ) -> None:
        self._agent_name = agent_name
        self._config = config
        self._call_config: CallProfile = config.calls.resolve_agent_config(agent_name)
        self._client = client
        self._runtime_paths = runtime_paths
        self._ssl_verify = ssl_verify
        self._bridge_factory = (
            bridge_factory
            or {
                "realtime": _default_bridge_factory,
                "cascaded": _default_cascaded_bridge_factory,
                "live": _default_live_bridge_factory,
            }[self._call_config.backend]
        )
        self._tool_support = tool_support
        self._get_invited_rooms_by_agent = get_invited_rooms_by_agent
        self._clock_ms = clock_ms
        self._agent_reply_memberships = agent_reply_memberships
        self._response_admission_gate = response_admission_gate
        self._admission_fence = admission_fence
        self._key_transport = ToDeviceFrameKeyTransport(client)
        self._rooms: dict[str, _RoomCall] = {}
        # Rooms the bot left, which fence late events until it rejoins.
        self._departed_rooms: set[str] = set()
        # Locks outlive records: a leave discards a room's record while holding the room's lock.
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        # A leave does not stop a running coalescer, so it must not live in the record a rejoin recreates.
        self._reconcile_requests: dict[str, nio.MatrixRoom] = {}
        self._reconcile_tasks: dict[str, asyncio.Task[None]] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()
        # Each room's call in progress, from when its session started until it stopped: its caller and transcript.
        self._live_transcripts: dict[str, tuple[str, CallTranscript]] = {}
        self._shutting_down = False

    @property
    def active_call_requesters(self) -> tuple[str, ...]:
        """Return the requester of each call this agent has joined or is joining."""
        return tuple(
            requester_id for room_call in self._rooms.values() if (requester_id := room_call.requester_id) is not None
        )

    def watches(self, room_id: str) -> bool:
        """Return whether this agent watches the room for calls, as it does every room it answers calls in."""
        return room_id in self._rooms

    def live_call(self, room_id: str) -> _LiveAgentCall | None:
        """Return this agent's call in progress in the room, None while it is in none there."""
        live = self._live_transcripts.get(room_id)
        if live is None:
            return None
        caller_id, transcript = live
        agent_id = self._client.user_id
        speakers = {"user": caller_id, "assistant": agent_id}
        return _LiveAgentCall(
            id=transcript.id,
            started_at=transcript.started_at.timestamp(),
            caller_id=caller_id,
            agent_id=agent_id,
            agent_display_name=self._config.agents[self._agent_name].display_name,
            spoken=tuple(
                (speakers[speaker], text, spoken_at)
                for speaker, text, spoken_at in transcript.spoken_items()
                if speaker in speakers
            ),
        )

    def update_config(self, config: Config) -> None:
        """Adopt a reloaded config for authorization checks and for calls started after this point."""
        self._config = config
        self._call_config = config.calls.resolve_agent_config(self._agent_name)
        if self._shutting_down:
            return
        task = asyncio.create_task(self._reconcile_after_config_update())
        self._track_background_task(
            task,
            event="call_config_authorization_reconcile_failed",
            room_id="*",
        )

    def _room_policy(self, room_id: str) -> RoomModelPolicy | None:
        return resolve_room_model_policy(self._config, self._runtime_paths, room_id)

    def _call_policy(self, room_id: str, logical: _LogicalCallState) -> RoomModelPolicy | None:
        return effective_room_policy(self._config, self._runtime_paths, room_id, current_policy=logical.model_policy)

    async def on_room_model_lock_changed(self, room_id: str) -> None:
        """Revoke disallowed calls once the call room or its origin's new policy is cached."""
        for call_room_id, room_call in list(self._rooms.items()):
            logical = room_call.logical_call
            if call_room_id != room_id and (logical is None or logical.origin_room_id != room_id):
                continue
            await self._apply_room_model_lock(call_room_id, room_call)

    async def _apply_room_model_lock(self, room_id: str, room_call: _RoomCall) -> None:
        logical = room_call.logical_call
        if logical is None or logical.call_profile is None:
            return
        policy = self._room_policy(room_id)
        if room_call.session is not None or room_call.starting_call is not None:
            logical.model_policy = intersect_policies(logical.model_policy, policy)
        policy = logical.model_policy or policy
        if policy is not None and (live := self._live_transcripts.get(room_id)) is not None:
            live[1].stop_persisting()
        if (
            _profile_allowed(logical.call_profile, policy)
            and (policy is None or logical.call_profile == self._call_config)
            and (
                logical.origin_room_id is None or policy_is_subset_of(policy, self._room_policy(logical.origin_room_id))
            )
        ):
            return
        logical.join_block = "config"
        room_call.clear_reconcile_retry()
        # Stop admitting audio before any Matrix cleanup; do not wait for the reconcile lock.
        if room_call.session is not None:
            room_call.session.deps.bridge.set_participant_identities(frozenset())
        if (starting := room_call.starting_call) is not None:
            starting.session.deps.bridge.set_participant_identities(frozenset())
            starting.task.cancel()
            await asyncio.gather(starting.task, return_exceptions=True)
        await room_call.stop_session()

    async def _evict_unowned_room(
        self,
        room_id: str,
        room: nio.MatrixRoom | None = None,
    ) -> None:
        """Stop watching a room that no longer resolves to this call agent and end any call in it."""
        if self._shutting_down:
            return
        room_call = self._rooms.get(room_id)
        if room_call is None:
            return
        starting_call = room_call.starting_call
        if starting_call is not None:
            starting_call.task.cancel()
            await asyncio.gather(starting_call.task, return_exceptions=True)
            await _stop_session(starting_call.session)

        lock = self._locks.setdefault(room_id, asyncio.Lock())
        async with lock:
            if self._shutting_down:
                return
            room_call = self._rooms.get(room_id)
            if room_call is None:
                return
            candidate = room or self._client.rooms.get(room_id) or room_call.room
            if self._is_configured_call_room(candidate):
                return
            self._rooms.pop(room_id, None)
            self._reconcile_requests.pop(room_id, None)
            await room_call.end_call()

    async def _reconcile_after_config_update(self) -> None:
        """Re-check reply authorization and retry calls blocked only by an earlier call-config failure."""
        unblocked_rooms: list[nio.MatrixRoom] = []
        for room_id in list(self._rooms):
            room_call = self._rooms.get(room_id)
            if room_call is None:
                continue
            await self._apply_room_model_lock(room_id, room_call)
            if room_call.logical_call is None or room_call.logical_call.join_block != "config":
                continue
            lock = self._locks.setdefault(room_id, asyncio.Lock())
            async with lock:
                if self._shutting_down:
                    return
                room_call = self._rooms.get(room_id)
                if (
                    room_call is not None
                    and room_call.logical_call is not None
                    and room_call.logical_call.join_block == "config"
                ):
                    room_call.logical_call.join_block = None
                    unblocked_rooms.append(room_call.room)
        await self.reconcile_reply_authorization()
        for room in unblocked_rooms:
            # Joined rooms are already retried by reconcile_joined_rooms above.
            if (
                room.room_id in self._rooms
                and room.room_id not in self._client.rooms
                and room.room_id not in self._departed_rooms
            ):
                self._request_reconcile(room)

    def _schedule_unowned_eviction(self, room: nio.MatrixRoom) -> None:
        """Evict a watched room in the background so sync callbacks never wait for call teardown."""
        task = asyncio.create_task(
            self._evict_unowned_room(room.room_id, room=room),
            name=f"matrix_rtc_evict_{room.room_id}",
        )
        self._track_background_task(task, event="call_evict_failed", room_id=room.room_id)

    async def on_room_event(self, room: nio.MatrixRoom, event: nio.UnknownEvent) -> None:
        """Sync callback for custom room events (call membership, ring)."""
        if event.type not in _CALL_EVENT_TYPES or self._shutting_down:
            return
        if not self._is_configured_call_room(room, call_event=event):
            if room.room_id in self._rooms:
                self._schedule_unowned_eviction(room)
            return
        self._request_reconcile(room)

    async def on_room_membership_event(self, room: nio.MatrixRoom, event: nio.RoomMemberEvent) -> None:
        """Reconcile calls when another user's underlying room membership changes.

        The bot's own membership arrives only through ``on_sync_room_membership``, from durably admitted sync sections.
        """
        if (
            self._shutting_down
            or event.state_key == self._client.user_id
            # Display name and avatar edits keep the membership, so the call roster cannot change.
            or event.membership == event.prev_membership
        ):
            return
        if not self._is_configured_call_room(room):
            if room.room_id in self._rooms:
                self._schedule_unowned_eviction(room)
            return
        self._request_reconcile(room)

    async def on_sync_room_membership(
        self,
        *,
        joined_room_ids: AbstractSet[str],
        left_room_ids: AbstractSet[str],
    ) -> None:
        """Apply the bot's authoritative joined/left room sections from sync; leaving a room ends its call at once."""
        if self._shutting_down:
            return
        self._departed_rooms.difference_update(joined_room_ids)
        for room_id in left_room_ids:
            room = self._known_room(room_id)
            if room is not None and self._is_configured_call_room(room):
                self._departed_rooms.add(room_id)
            if room_id in self._rooms:
                lock = self._locks.setdefault(room_id, asyncio.Lock())
                async with lock:
                    room_call = self._rooms.pop(room_id, None)
                    if room_call is not None:
                        await room_call.end_call()

    async def on_to_device_event(self, event: nio.ToDeviceEvent) -> None:
        """Sync callback for decrypted call frame-key to-device events."""
        if (
            not isinstance(event, AuthenticatedToDeviceEvent)
            or event.type != CALL_ENCRYPTION_KEYS_EVENT_TYPE
            or self._shutting_down
        ):
            return
        received_at_ms = self._clock_ms()
        parsed = self._key_transport.parse_incoming(event, received_at_ms=received_at_ms)
        if parsed is None:
            logger.warning(
                "call_frame_key_rejected",
                sender=event.sender,
                authenticated_device_id=event.authenticated_sender.device_id,
                reason="invalid_matrixrtc_payload",
            )
            return
        room_id, received = parsed
        if room_id in self._departed_rooms:
            logger.warning(
                "call_frame_key_rejected",
                room_id=room_id,
                sender=received.user_id,
                device_id=received.claimed_device_id,
                reason="departed_call_room",
            )
            return
        room = self._known_room(room_id)
        if room is None or not self._is_configured_call_room(room):
            logger.warning(
                "call_frame_key_rejected",
                room_id=room_id,
                sender=received.user_id,
                device_id=received.claimed_device_id,
                reason="unknown_call_room",
            )
            return
        if not self._is_authorized_call_member(received.user_id, room_id):
            logger.warning(
                "call_frame_key_rejected",
                room_id=room_id,
                sender=received.user_id,
                device_id=received.claimed_device_id,
                reason="unauthorized_call_member",
            )
            return
        logger.info(
            "call_frame_key_received",
            room_id=room_id,
            sender=received.user_id,
            device_id=received.claimed_device_id,
            key_index=received.key_index,
        )
        room_call = self._observe(room)
        session = room_call.session
        if session is not None and session.on_key_received(received):
            return
        _queue_pending_key(room_call.pending_keys, received, event)
        self._request_reconcile(room)

    async def reconcile_joined_rooms(self, room_ids: AbstractSet[str] | None = None) -> None:
        """Reconcile all configured calls, or only the requested joined rooms."""
        if self._shutting_down:
            return
        # Room ownership is read from storage, so one read serves the whole pass instead of several per room.
        owners = self._call_room_owners()
        scope = set(self._client.rooms) | set(self._rooms) if room_ids is None else room_ids
        rooms: list[nio.MatrixRoom] = []
        unowned_room_ids: list[str] = []
        for room_id in scope:
            joined = self._client.rooms.get(room_id)
            room = joined or (room_call.room if (room_call := self._rooms.get(room_id)) is not None else None)
            if room is None:
                continue
            if self._is_configured_call_room(room, owners=owners):
                if joined is not None:
                    rooms.append(joined)
            elif room_id in self._rooms:
                unowned_room_ids.append(room_id)
        for room in rooms:
            self._observe(room)
        await asyncio.gather(
            *(self._evict_unowned_room(room_id) for room_id in unowned_room_ids),
            *(self._reconcile(room, owners=owners) for room in rooms),
        )

    async def reconcile_reply_authorization(self) -> None:
        """Revoke denied calls, then start joined calls that became authorized."""
        await self.revoke_reply_authorization()
        await self.reconcile_joined_rooms()

    async def revoke_reply_authorization(self) -> None:
        """End tracked calls whose requester no longer passes current reply access."""
        if self._shutting_down:
            return
        await asyncio.gather(*(self._reconcile_room_reply_authorization(room_id) for room_id in list(self._rooms)))

    async def _reconcile_room_reply_authorization(self, room_id: str) -> None:
        """Recheck one tracked call against the current shared reply policy."""
        room_call = self._rooms.get(room_id)
        if room_call is None:
            return
        logical_call = room_call.logical_call
        session = room_call.session
        starting_call = room_call.starting_call
        requester_ids = {
            requester_id
            for requester_id in (
                logical_call.requester_id if logical_call is not None else None,
                session.requester_id if session is not None else None,
                starting_call.session.requester_id if starting_call is not None else None,
            )
            if requester_id is not None
        }
        if all(self._is_authorized_call_member(requester_id, room_id) for requester_id in requester_ids):
            return

        if logical_call is not None:
            logical_call.join_block = "terminal"
        if starting_call is not None:
            starting_call.task.cancel()
            await asyncio.gather(starting_call.task, return_exceptions=True)
            await _stop_session(starting_call.session)

        lock = self._locks.setdefault(room_id, asyncio.Lock())
        async with lock:
            # A leave while this recheck waited discards the record, and a rejoin may have created a new one.
            room_call = self._rooms.get(room_id)
            if room_call is not None:
                await room_call.end_call()
            logger.info(
                "call_reply_authorization_revoked",
                room_id=room_id,
                agent=self._agent_name,
                requester_ids=sorted(requester_ids),
            )

    async def shutdown(self) -> None:
        """Leave every active call."""
        self._shutting_down = True
        room_calls = list(self._rooms.values())
        self._rooms.clear()
        starting_calls = [room_call.starting_call for room_call in room_calls if room_call.starting_call is not None]
        background_tasks = [
            *(room_call.retry_task for room_call in room_calls if room_call.retry_task is not None),
            *self._background_tasks,
        ]
        self._reconcile_requests.clear()
        self._reconcile_tasks.clear()
        self._background_tasks.clear()
        self._departed_rooms.clear()
        self._locks.clear()
        for room_call in room_calls:
            room_call.cancel_expiry()
        for task in background_tasks:
            task.cancel()
        for starting_call in starting_calls:
            starting_call.task.cancel()
        cancelled_tasks = [*background_tasks, *(starting_call.task for starting_call in starting_calls)]
        if cancelled_tasks:
            await asyncio.gather(*cancelled_tasks, return_exceptions=True)
        for starting_call in starting_calls:
            await _stop_session(starting_call.session, event="call_start_shutdown_failed")
        for room_call in room_calls:
            await room_call.end_call(event="call_session_shutdown_failed")

    def _request_reconcile(self, room: nio.MatrixRoom) -> None:
        """Run at most one background reconcile per room, with the latest requested room snapshot.

        The event that requests it settles at once, and requests arriving while a reconcile runs or
        within the minimum interval after it share one more state read.
        """
        room_id = room.room_id
        self._observe(room)
        self._reconcile_requests[room_id] = room
        if room_id in self._reconcile_tasks:
            return
        task = asyncio.create_task(self._run_reconcile_requests(room_id), name=f"matrix_rtc_reconcile_{room_id}")
        self._reconcile_tasks[room_id] = task
        self._track_background_task(task, event="call_reconcile_failed", room_id=room_id)

    async def _run_reconcile_requests(self, room_id: str) -> None:
        try:
            while (room := self._reconcile_requests.pop(room_id, None)) is not None:
                await self._reconcile(room)
                if self._shutting_down:
                    return
                await asyncio.sleep(_RECONCILE_MIN_INTERVAL_S)
        finally:
            self._reconcile_tasks.pop(room_id, None)

    async def _reconcile(
        self,
        room: nio.MatrixRoom,
        *,
        retrying: bool = False,
        owners: _CallRoomOwners | None = None,
    ) -> None:
        room_id = room.room_id
        if room_id in self._departed_rooms:
            return
        if not self._is_configured_call_room(room, owners=owners):
            if room_id in self._rooms:
                await self._evict_unowned_room(room_id, room=room)
            return
        try:
            async with self._admission_fence():
                lock = self._locks.setdefault(room_id, asyncio.Lock())
                async with lock:
                    if self._shutting_down or room_id in self._departed_rooms:
                        return
                    # Read ownership again: another agent may have taken the room while this waited for admission.
                    if not self._is_configured_call_room(room):
                        room_call = self._rooms.pop(room_id, None)
                        self._reconcile_requests.pop(room_id, None)
                        if room_call is not None:
                            await room_call.end_call()
                        return
                    room_call = self._observe(room)
                    state = await self._fetch_room_call_state(room_id)
                    if state is None:
                        if self._roster_gap_expired(room, room_call):
                            # The roster was already empty: an unreachable homeserver cannot extend its grace.
                            await room_call.end_call()
                            return
                        # Transient state-fetch failure: keep any active session alive
                        # and retry even if no further call event arrives.
                        self._schedule_reconcile_retry(room, room_call)
                        return
                    members = state.members
                    self._schedule_expiry_reconcile(room, room_call, members)
                    await self._apply_reconciled_members(
                        room,
                        room_call,
                        members,
                        retrying=retrying,
                        agent_call_events=state.agent_call_events,
                        joined_user_ids=state.joined_user_ids,
                    )
        except ResponseAdmissionRefusedError:
            logger.info(
                "call_reconcile_refused_after_runtime_replacement",
                room_id=room_id,
                agent=self._agent_name,
            )

    async def _apply_reconciled_members(
        self,
        room: nio.MatrixRoom,
        room_call: _RoomCall,
        members: list[CallMember],
        *,
        retrying: bool = False,
        agent_call_events: tuple[dict[str, Any], ...],
        joined_user_ids: AbstractSet[str],
    ) -> None:
        """Apply one authoritative room/call roster to the active session."""
        await self._apply_room_model_lock(room.room_id, room_call)
        if not members and self._hold_through_roster_gap(room, room_call, joined_user_ids):
            return
        if not members or not self._members_are_authorized(members, room.room_id):
            room_call.clear_logical_call()
            room_call.pending_keys.clear()
            await room_call.stop_session()
            return
        logical_call = room_call.logical_call
        requester_id = members[0].user_id
        if (
            logical_call is None
            or logical_call.requester_id != requester_id
            or _rejoined_since_block(logical_call, members)
        ):
            room_call.clear_logical_call()
            logical_call = room_call.start_logical_call(requester_id)
        elif logical_call.roster_gap_deadline_ms is not None:
            logical_call.roster_gap_deadline_ms = None
            logger.info("call_roster_gap_closed", room_id=room.room_id, agent=self._agent_name)
        session = room_call.session
        if session is not None and session.requester_id == requester_id:
            await self._update_session_members(room, room_call, session, members)
            return
        await room_call.stop_session()
        await self._join_populated(
            room,
            room_call,
            logical_call,
            members,
            retrying=retrying,
            agent_call_events=agent_call_events,
        )

    async def _join_populated(
        self,
        room: nio.MatrixRoom,
        room_call: _RoomCall,
        logical_call: _LogicalCallState,
        members: list[CallMember],
        *,
        retrying: bool = False,
        agent_call_events: tuple[dict[str, Any], ...],
    ) -> None:
        """Join a populated call unless it is blocked or backing off."""
        if logical_call.join_block is not None or (room_call.retry_attempts is not None and not retrying):
            return
        if self._response_admission_gate.closed:
            # A forced replacement may have planned this agent as idle; join once it publishes its config.
            self._schedule_reconcile_retry(room, room_call)
            return
        profile = self._call_config
        logical_call.call_profile = profile
        logical_call.origin_room_id = None
        if profile is not None and not _profile_allowed(profile, self._call_policy(room.room_id, logical_call)):
            logger.info("call_join_refused_by_room_model_lock", room_id=room.room_id, agent=self._agent_name)
            logical_call.join_block = "config"
            return
        # Count the call as active before tool materialization captures the current config.
        room_call.joining_requester = members[0].user_id
        try:
            result = await self._join(room, room_call, logical_call, members, agent_call_events=agent_call_events)
        finally:
            room_call.joining_requester = None
        if result == "joined":
            room_call.clear_reconcile_retry()
        elif result == "retry":
            self._schedule_reconcile_retry(room, room_call)
        else:
            room_call.clear_reconcile_retry()
            room_call.pending_keys.clear()
            logical_call.join_block = "config" if result == "config_skip" else "terminal"

    async def _update_session_members(
        self,
        room: nio.MatrixRoom,
        room_call: _RoomCall,
        session: CallSession,
        members: list[CallMember],
    ) -> None:
        """Update one live session, retrying transient key-delivery failures."""
        try:
            await session.on_members_changed(members)
        except _MATRIX_NETWORK_ERRORS as error:
            logger.warning("call_membership_update_failed", room_id=room.room_id, error=str(error))
            self._schedule_reconcile_retry(room, room_call)
        else:
            self._replay_pending_keys(room_call, session)
            room_call.clear_reconcile_retry()

    def _hold_through_roster_gap(
        self,
        room: nio.MatrixRoom,
        room_call: _RoomCall,
        joined_user_ids: AbstractSet[str],
    ) -> bool:
        """Keep an active call whose Matrix roster emptied, and return whether it is held.

        Only an authorized caller still in the room keeps the call: their membership lapsed.
        The session keeps its roster, so frame keys the caller rotates meanwhile still install,
        and its bridge ends it once that roster's devices leave the SFU, as when the caller hung
        up. A roster that stays empty past the grace ends the call at the next reconcile.
        """
        session, logical_call = room_call.session, room_call.logical_call
        if (
            session is None
            or logical_call is None
            or session.requester_id not in joined_user_ids
            or not self._is_authorized_call_member(session.requester_id, room.room_id)
            or self._roster_gap_expired(room, room_call)
        ):
            return False
        now_ms = self._clock_ms()
        deadline_ms = logical_call.roster_gap_deadline_ms
        if deadline_ms is None:
            deadline_ms = logical_call.roster_gap_deadline_ms = now_ms + _ROSTER_GAP_GRACE_MS
            session.vacate_roster()
            logger.info("call_roster_gap_held", room_id=room.room_id, agent=self._agent_name)
        room_call.cancel_expiry()
        room_call.expiry_handle = asyncio.get_running_loop().call_later(
            (deadline_ms - now_ms) / 1000,
            self._start_expiry_reconcile,
            room,
        )
        return True

    def _roster_gap_expired(self, room: nio.MatrixRoom, room_call: _RoomCall) -> bool:
        """Return whether the call's empty roster has outlasted its grace."""
        logical_call = room_call.logical_call
        deadline_ms = logical_call.roster_gap_deadline_ms if logical_call is not None else None
        if deadline_ms is None or self._clock_ms() < deadline_ms:
            return False
        logger.info("call_roster_gap_expired", room_id=room.room_id, agent=self._agent_name)
        return True

    def _call_room_owners(self) -> _CallRoomOwners:
        return _CallRoomOwners(
            invited=self._get_invited_rooms_by_agent(),
            personal={
                agent_name: personal_room_ids(self._runtime_paths, agent_name)
                for agent_name in self._config.calls.agents
            },
        )

    def _is_configured_call_room(
        self,
        room: nio.MatrixRoom,
        *,
        call_event: nio.UnknownEvent | None = None,
        owners: _CallRoomOwners | None = None,
    ) -> bool:
        """Return whether this agent is configured to join calls in ``room``, reading room ownership unless given."""
        room_alias = room.canonical_alias
        room_aliases = (room_alias,) if isinstance(room_alias, str) and room_alias else ()
        try:
            if owners is None:
                owners = self._call_room_owners()
            configured_agent = configured_call_agent_name_for_room(
                self._config,
                room.room_id,
                self._runtime_paths,
                room_aliases=room_aliases,
                invited_rooms_by_agent=owners.invited,
                personal_rooms_by_agent=owners.personal,
            )
        except ValueError as error:
            log = logger.warning if self._has_live_remote_call_signal(room, call_event) else logger.debug
            log("call_room_ownership_ambiguous", room_id=room.room_id, error=str(error))
            return False
        return configured_agent == self._agent_name

    def _has_live_remote_call_signal(self, room: nio.MatrixRoom, event: nio.UnknownEvent | None) -> bool:
        """Check delivered call state without fetching idle rooms just for diagnostics."""
        member = parse_membership_event(event.source) if event is not None else None
        if member is None or member.is_expired(self._clock_ms()) or member.user_id == self._client.user_id:
            return False
        return member.user_id in cached_joined_member_ids(room)

    def _known_room(self, room_id: str) -> nio.MatrixRoom | None:
        """Return the latest watched snapshot of a room, or the client's copy."""
        room_call = self._rooms.get(room_id)
        return room_call.room if room_call is not None else self._client.rooms.get(room_id)

    def _observe(self, room: nio.MatrixRoom) -> _RoomCall:
        """Watch a configured call room's latest snapshot and return its call state."""
        room_call = self._rooms.setdefault(room.room_id, _RoomCall(room))
        room_call.room = room
        return room_call

    def _replay_pending_keys(self, room_call: _RoomCall, session: CallSession) -> None:
        """Replay bounded keys after the session receives an authoritative roster."""
        pending = room_call.pending_keys
        if not pending:
            return
        retained: dict[tuple[str, str, int], _PendingFrameKey] = {}
        cutoff = self._clock_ms() - _PENDING_KEY_TTL_MS
        for identity, queued in pending.items():
            received = queued.received
            if (
                received.received_at_ms < cutoff
                or not authenticated_sender_is_current(self._client, queued.event)
                or session.on_key_received(received)
            ):
                continue
            retained[identity] = queued
            logger.warning(
                "call_frame_key_waiting_for_membership",
                room_id=session.room_id,
                user_id=received.user_id,
                device_id=received.claimed_device_id,
            )
        room_call.pending_keys = retained

    def _is_authorized_call_member(self, user_id: str, room_id: str) -> bool:
        """Return whether a participant may hear and invoke this voice agent."""
        return is_sender_allowed_for_agent_reply_in_room(
            user_id,
            self._agent_name,
            self._config,
            room_id,
            self._runtime_paths,
            self._agent_reply_memberships,
        )

    def _members_are_authorized(self, members: list[CallMember], room_id: str) -> bool:
        """Require one authorized human identity across all call devices."""
        for member in members:
            if self._is_authorized_call_member(member.user_id, room_id):
                continue
            logger.warning(
                "call_join_skipped_unauthorized_member",
                room_id=room_id,
                agent=self._agent_name,
                user_id=member.user_id,
            )
            return False
        user_ids = {member.user_id for member in members}
        if len(user_ids) > 1:
            logger.warning(
                "call_join_skipped_multiple_users",
                room_id=room_id,
                agent=self._agent_name,
                user_ids=sorted(user_ids),
            )
            return False
        return True

    async def _fetch_room_call_state(self, room_id: str) -> _RoomCallState | None:
        """Current, unexpired call members in the room, excluding ourselves, and its agent-call state.

        Returns ``None`` when the room state could not be read, so callers can
        distinguish "the call is empty" from a transient homeserver error.
        """
        if room_id not in self._client.rooms:
            return None
        try:
            async with asyncio.timeout(_STATE_FETCH_TIMEOUT_S):
                response = await read_room_state_with_model_lock(self._client, self._runtime_paths, room_id)
        except _MATRIX_NETWORK_ERRORS as error:  # Includes the timeout's TimeoutError.
            logger.warning("call_state_fetch_failed", room_id=room_id, error=str(error) or type(error).__name__)
            return None
        if isinstance(response, nio.RoomGetStateError):
            logger.warning("call_state_fetch_failed", room_id=room_id, error=response.message)
            return None
        joined_user_ids = frozenset(
            raw_event["state_key"]
            for raw_event in response.events
            if raw_event.get("type") == "m.room.member"
            and isinstance(raw_event.get("state_key"), str)
            and isinstance(raw_event.get("content"), dict)
            and raw_event["content"].get("membership") == "join"
        )
        now_ms = self._clock_ms()
        members = []
        for raw_event in response.events:
            member = parse_membership_event(raw_event)
            if member is None or member.is_expired(now_ms):
                continue
            if member.user_id not in joined_user_ids:
                continue
            if member.user_id == self._client.user_id:
                continue
            members.append(member)
        agent_call_events = tuple(
            event for event in response.events if event.get("type") == AGENT_CALL_STATE_EVENT_TYPE
        )
        return _RoomCallState(members=members, agent_call_events=agent_call_events, joined_user_ids=joined_user_ids)

    async def _join(  # noqa: C901, PLR0911
        self,
        room: nio.MatrixRoom,
        room_call: _RoomCall,
        logical_call: _LogicalCallState,
        members: list[CallMember],
        *,
        agent_call_events: tuple[dict[str, Any], ...],
    ) -> _JoinResult:
        join_started = time.monotonic()
        call_config = self._call_config
        room_id, requester_id = room.room_id, members[0].user_id
        backend = resolve_voice_backend(
            call_config,
            self._runtime_paths,
            agent_name=self._agent_name,
            room_id=room_id,
        )
        if backend is None:
            return "config_skip"
        try:
            service = await resolve_livekit_service(
                members,
                user_id=self._client.user_id,
                configured_url=self._config.calls.livekit_service_url,
                ssl_verify=self._ssl_verify,
            )
        except _CALL_NETWORK_ERRORS as error:
            logger.warning("call_service_discovery_failed", room_id=room_id, agent=self._agent_name, error=str(error))
            return "retry"
        except ValueError as error:
            logger.warning("call_service_discovery_failed", room_id=room_id, agent=self._agent_name, error=str(error))
            return "config_skip"
        if service is None:
            logger.warning("call_join_skipped_no_livekit_service", room_id=room_id, agent=self._agent_name)
            return "config_skip"
        service_resolved = time.monotonic()
        try:
            device_id = required_device_id(self._client)
        except CallJoinError as error:
            logger.warning(
                "call_join_skipped_invalid_client",
                room_id=room_id,
                agent=self._agent_name,
                error=str(error),
            )
            return "skip"
        try:
            bridge = self._bridge_factory(
                f"{self._client.user_id}:{device_id}",
                room.encrypted,
            )
        except OSError as error:
            # The live backend starts its audio process here, which fails while the host is short on processes.
            logger.warning("call_bridge_start_failed", room_id=room_id, agent=self._agent_name, error=str(error))
            return "retry"
        prepared: _PreparedCallAgent | None = None

        async def prepare_agent() -> CallVoiceAgentOptions:
            nonlocal prepared
            prepared = await self._prepare_call_agent(
                room,
                logical_call,
                requester_id,
                bridge=bridge,
                backend=backend,
                call_config=call_config,
                agent_call_events=agent_call_events,
            )
            return prepared.options

        async def finish_call() -> None:
            # A join that failed before its agent was prepared has no transcript to finish.
            if prepared is not None:
                await self._finish_call(
                    prepared,
                    room_id=room_id,
                    requester_id=requester_id,
                    source_policy=logical_call.model_policy,
                )

        try:
            session = CallSession(
                room_id=room_id,
                requester_id=requester_id,
                e2ee_enabled=room.encrypted,
                deps=CallSessionDeps(
                    client=self._client,
                    bridge=bridge,
                    key_transport=self._key_transport,
                    fetch_grant=lambda: fetch_sfu_grant(self._client, room_id, service, ssl_verify=self._ssl_verify),
                    prepare_agent=prepare_agent,
                    livekit_service_url=service,
                    start_is_allowed=lambda: self._call_start_is_allowed(room_id, requester_id, logical_call),
                    on_stopped=finish_call,
                    on_failure=lambda message: self._send_call_failure_notice(
                        room_id,
                        logical_call,
                        message,
                    ),
                ),
            )
        except BaseException:
            # Only a started session closes the bridge, and the live backend's bridge holds an audio process.
            await bridge.aclose()
            raise
        try:
            if not await self._start_call_session(room_call, session, members, logical_call):
                return "skip"
        except _CallAgentUnavailableError:
            return "config_skip"
        except ValueError as error:
            logger.warning("call_join_rejected", room_id=room_id, agent=self._agent_name, error=str(error))
            return "config_skip"
        except (CallJoinError, *_CALL_NETWORK_ERRORS) as error:
            logger.warning("call_join_failed", room_id=room_id, agent=self._agent_name, error=str(error))
            return "retry"
        # A started session awaited its agent's preparation.
        assert prepared is not None
        room_call.session = session
        logical_call.session_started_ms = self._clock_ms()
        self._start_call_clock(room_id, requester_id, prepared.transcript)
        self._replay_pending_keys(room_call, session)
        logger.info(
            "call_join_timing",
            room_id=room_id,
            agent=self._agent_name,
            service_resolved_ms=elapsed_ms_between(join_started, service_resolved),
            **{f"{stage}_ms": elapsed_ms_between(join_started, at) for stage, at in session.start_stages.items()},
        )
        logger.info("call_session_started", room_id=room_id, agent=self._agent_name)
        return "joined"

    def _start_call_clock(self, room_id: str, requester_id: str, transcript: CallTranscript) -> None:
        """Start the call's clock now that its agent can hear the caller, and read its transcript live until it stops."""
        transcript.mark_call_active()
        self._live_transcripts[room_id] = (requester_id, transcript)

    async def _prepare_call_agent(
        self,
        room: nio.MatrixRoom,
        logical_call: _LogicalCallState,
        requester_id: str,
        *,
        bridge: VoiceBridgeLike,
        backend: ResolvedVoiceBackend,
        call_config: CallProfile,
        agent_call_events: tuple[dict[str, Any], ...],
    ) -> _PreparedCallAgent:
        """Resolve the call's origin and materialize its voice agent, while its session joins the call's media."""
        room_id = room.room_id
        # The origin only enriches the call; a slow or broken one must never block it.
        origin_context = None
        try:
            async with asyncio.timeout(_ORIGIN_RESOLUTION_TIMEOUT_S):
                with room_model_policy_scope(logical_call.model_policy):
                    origin_context = await self._resolve_origin_context(room_id, requester_id, agent_call_events)
        except TimeoutError:
            logger.warning(
                "call_origin_resolution_timed_out",
                room_id=room_id,
                agent=self._agent_name,
                timeout_s=_ORIGIN_RESOLUTION_TIMEOUT_S,
            )
        except Exception:
            logger.warning("call_origin_resolution_failed", room_id=room_id, agent=self._agent_name, exc_info=True)

        def set_speaking_rate(rate: float) -> None:
            logical_call.speaking_rate = rate
            bridge.set_speaking_rate(rate)

        policy = self._call_policy(room_id, logical_call)
        if not _profile_allowed(call_config, policy):
            raise _CallAgentUnavailableError
        try:
            with room_model_policy_scope(policy):
                policy = active_lock_policy()
                logical_call.model_policy = policy
                if origin_context is not None:
                    origin_room_id = origin_context.origin.room_id
                    if policy_is_subset_of(policy, self._room_policy(origin_room_id)):
                        logical_call.origin_room_id = origin_room_id
                    else:
                        origin_context = None
                tooling = await self._build_tooling(
                    room_id,
                    requester_id=requester_id,
                    session_id=logical_call.agent_session_id,
                    call_config=call_config,
                    origin_context=origin_context,
                    set_speaking_rate=set_speaking_rate,
                    initial_speaking_rate=_effective_starting_speaking_rate(call_config, logical_call),
                )
                transcript = CallTranscript.start(
                    agent_name=self._agent_name,
                    config=self._config,
                    runtime_paths=self._runtime_paths,
                    execution_identity=tooling.execution_identity,
                    room_id=room_id,
                    room_display_name=room.display_name or room_id,
                    persist=policy is None,
                )
                options = await self._build_voice_agent_options(
                    tooling=tooling,
                    transcript=transcript,
                    room=room,
                    bridge=bridge,
                    backend=backend,
                    call_config=call_config,
                    logical_call=logical_call,
                    origin_context=origin_context,
                )
        except Exception as error:
            logger.warning(
                "call_join_skipped_agent_materialization_failed",
                room_id=room_id,
                agent=self._agent_name,
                error=str(error),
            )
            raise _CallAgentUnavailableError from error
        return _PreparedCallAgent(
            options=options,
            transcript=transcript,
            execution_identity=tooling.execution_identity,
            origin_context=origin_context,
        )

    async def _start_call_session(
        self,
        room_call: _RoomCall,
        session: CallSession,
        members: list[CallMember],
        logical_call: _LogicalCallState,
    ) -> bool:
        """Start one tracked session so revocation can cancel it without the room lock."""
        room_id = session.room_id
        start_task = asyncio.create_task(session.start(members), name=f"matrix_rtc_start_{room_id}")
        starting_call = _StartingCall(session=session, task=start_task)
        room_call.starting_call = starting_call
        try:
            await start_task
        except CallStartRevokedError:
            logger.info("call_join_aborted_authorization_revoked", room_id=room_id, agent=self._agent_name)
            return False
        except asyncio.CancelledError:
            if self._call_start_is_allowed(room_id, session.requester_id, logical_call):
                raise
            logger.info("call_join_cancelled_authorization_revoked", room_id=room_id, agent=self._agent_name)
            return False
        finally:
            if room_call.starting_call is starting_call:
                room_call.starting_call = None
        if not self._call_start_is_allowed(room_id, session.requester_id, logical_call):
            await _stop_session(session)
            return False
        return True

    def _call_start_is_allowed(
        self,
        room_id: str,
        requester_id: str,
        logical_call: _LogicalCallState,
    ) -> bool:
        """Return whether one exact logical call still owns startup authority."""
        room_call = self._rooms.get(room_id)
        return (
            not self._shutting_down
            and room_id not in self._departed_rooms
            and room_call is not None
            and room_call.logical_call is logical_call
            and logical_call.join_block is None
            and logical_call.call_profile is not None
            and _profile_allowed(logical_call.call_profile, self._call_policy(room_id, logical_call))
            and self._is_authorized_call_member(requester_id, room_id)
            and self._is_configured_call_room(self._client.rooms.get(room_id) or room_call.room)
        )

    def _schedule_reconcile_retry(self, room: nio.MatrixRoom, room_call: _RoomCall) -> None:
        """Retry transient reconciliation failures with a bounded backoff."""
        room_id = room.room_id
        if self._shutting_down or room_call.retry_task is not None:
            return
        attempt = room_call.retry_attempts or 0
        delay_s = _RECONCILE_RETRY_DELAYS_S[min(attempt, len(_RECONCILE_RETRY_DELAYS_S) - 1)]
        room_call.retry_attempts = attempt + 1
        task = asyncio.create_task(self._retry_reconcile(room, delay_s))
        room_call.retry_task = task
        task.add_done_callback(lambda done: self._observe_background_task("call_reconcile_retry_failed", room_id, done))

    async def _retry_reconcile(self, room: nio.MatrixRoom, delay_s: float) -> None:
        await asyncio.sleep(delay_s)
        room_call = self._rooms.get(room.room_id)
        if room_call is None or room_call.retry_task is None:
            return
        task, room_call.retry_task = room_call.retry_task, None
        self._background_tasks.add(task)
        try:
            if not self._shutting_down:
                await self._reconcile(room, retrying=True)
        finally:
            self._background_tasks.discard(task)

    def _schedule_expiry_reconcile(self, room: nio.MatrixRoom, room_call: _RoomCall, members: list[CallMember]) -> None:
        """Re-read call state when the earliest current membership expires."""
        room_call.cancel_expiry()
        if self._shutting_down or not members:
            return
        expires_at_ms = min(member.created_ts + member.expires_ms for member in members)
        delay_s = max(0, expires_at_ms - self._clock_ms()) / 1000
        room_call.expiry_handle = asyncio.get_running_loop().call_later(
            delay_s,
            self._start_expiry_reconcile,
            room,
        )

    def _start_expiry_reconcile(self, room: nio.MatrixRoom) -> None:
        room_call = self._rooms.get(room.room_id)
        if room_call is not None:
            room_call.expiry_handle = None
        if self._shutting_down:
            return
        # Staggered sender-chosen expiries share the coalescer's minimum interval.
        self._request_reconcile(room)

    def _track_background_task(self, task: asyncio.Task[None], *, event: str, room_id: str) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(lambda done: self._observe_tracked_task(event, room_id, done))

    def _observe_tracked_task(self, event: str, room_id: str, task: asyncio.Task[None]) -> None:
        self._background_tasks.discard(task)
        self._observe_background_task(event, room_id, task)

    def _schedule_session_termination(
        self,
        room: nio.MatrixRoom,
        bridge: VoiceBridgeLike,
        *,
        retryable: bool,
    ) -> None:
        """Schedule cleanup after an unexpected terminal voice-session close."""
        if self._shutting_down:
            return
        # Read the roster now: cleanup waits for the room lock, and a reconcile holding it may add the caller's rejoin.
        ended_memberships = self._session_memberships(room.room_id, bridge)
        task = asyncio.create_task(
            self._handle_session_termination(room, bridge, retryable=retryable, ended_memberships=ended_memberships),
        )
        self._track_background_task(task, event="call_session_termination_failed", room_id=room.room_id)

    def _session_memberships(self, room_id: str, bridge: VoiceBridgeLike) -> _MembershipIdentities:
        """Return the membership identities of the active or starting session that drives ``bridge``."""
        room_call = self._rooms.get(room_id)
        if room_call is None:
            return frozenset()
        starting_session = room_call.starting_call.session if room_call.starting_call is not None else None
        for session in (room_call.session, starting_session):
            if session is not None and session.deps.bridge is bridge:
                return _membership_identities(session.members)
        return frozenset()

    def _schedule_call_failure_notice(self, room_id: str, logical_call: _LogicalCallState, message: str) -> None:
        """Publish an asynchronous diagnostic without blocking SDK callbacks."""
        if self._shutting_down:
            return
        task = asyncio.create_task(self._send_call_failure_notice(room_id, logical_call, message))
        self._track_background_task(task, event="call_failure_notice_failed", room_id=room_id)

    async def _send_call_failure_notice(self, room_id: str, logical_call: _LogicalCallState, message: str) -> None:
        """Post a cross-client Matrix notice explaining a silent call failure, once per logical call."""
        if message in logical_call.reported_failures:
            return
        # Claim before awaiting, so identical errors raised while this notice is sending post nothing more.
        logical_call.reported_failures.add(message)
        delivered = False
        try:
            delivered = await self._post_call_failure_notice(room_id, logical_call.requester_id, message)
        finally:
            if not delivered:
                logical_call.reported_failures.discard(message)

    async def _post_call_failure_notice(self, room_id: str, requester_id: str, message: str) -> bool:
        """Send one call failure notice and return whether Matrix accepted it."""
        try:
            async with self._admission_fence():
                if not self._is_authorized_call_member(requester_id, room_id):
                    return False
                try:
                    response = await send_room_event_result(
                        self._client,
                        room_id,
                        "m.room.message",
                        {
                            "msgtype": "m.notice",
                            "body": message,
                            "chat.mindroom.call_failure": {"version": 1},
                        },
                        operation="send_call_failure_notice",
                    )
                except _MATRIX_NETWORK_ERRORS as error:
                    logger.warning("call_failure_notice_send_failed", room_id=room_id, error=str(error))
                    return False
        except ResponseAdmissionRefusedError:
            return False
        if not isinstance(response, nio.RoomSendResponse):
            error = response.message if isinstance(response, nio.RoomSendError) else "no Matrix response"
            logger.warning("call_failure_notice_send_failed", room_id=room_id, error=error)
            return False
        logger.info("call_failure_notice_sent", room_id=room_id)
        return True

    async def _handle_session_termination(
        self,
        room: nio.MatrixRoom,
        bridge: VoiceBridgeLike,
        *,
        retryable: bool,
        ended_memberships: _MembershipIdentities,
    ) -> None:
        lock = self._locks.setdefault(room.room_id, asyncio.Lock())
        async with lock:
            room_call = self._rooms.get(room.room_id)
            if room_call is None or room_call.session is None or room_call.session.deps.bridge is not bridge:
                return
            session = room_call.session
            room_call.clear_reconcile_retry()
            logical_call = room_call.logical_call
            stable = False
            if logical_call is not None:
                logical_call.join_block = "terminal"
                stable = self._clock_ms() - logical_call.session_started_ms >= _STABLE_CALL_SESSION_MS
                if not retryable:
                    # The memberships stay in room state when the caller's client left without
                    # removing them, so they cannot reopen the call; the caller's rejoin replaces them.
                    logical_call.blocked_memberships = ended_memberships
            await _stop_session(session, event="call_failed_session_stop_failed")
            if room_call.session is session:
                room_call.session = None
            if not retryable and logical_call is not None and _rejoined_since_block(logical_call, session.members):
                # The caller's rejoin reached the ended session first, so no later event may reconcile it.
                self._request_reconcile(room_call.room)
            if retryable and not self._shutting_down:
                if logical_call is not None:
                    logical_call.join_block = None
                    if stable:
                        logical_call.failed_sessions = 0
                    # Resume this call's backoff, so a provider that fails every session cannot rejoin every second.
                    room_call.retry_attempts = logical_call.failed_sessions
                    logical_call.failed_sessions += 1
                self._schedule_reconcile_retry(room, room_call)

    def _observe_background_task(self, event: str, room_id: str, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.warning(event, room_id=room_id, error=str(task.exception()))

    async def _resolve_origin_context(
        self,
        room_id: str,
        requester_id: str,
        agent_call_events: tuple[dict[str, Any], ...],
    ) -> CallOriginContext | None:
        """Return the validated conversation this call was started from, if any."""
        origin: CallOrigin | None = parse_call_origin(
            agent_call_events,
            requester_id=requester_id,
            agent_user_id=self._client.user_id,
        )
        if origin is None:
            return None
        context = self._call_room_context(room_id, requester_id)
        if context is None:
            return None
        # The origin reader checks membership before reading history. Only a joined observer can refresh its lock.
        if origin.room_id != room_id:
            verified = await refresh_joined_room_model_lock(self._runtime_paths, origin.room_id, self._client)
            if verified is False:
                return None
        call_policy = effective_room_policy(
            self._config,
            self._runtime_paths,
            room_id,
            current_policy=active_lock_policy(),
        )
        if (call_policy is not None and call_policy.is_fail_closed) or not policy_is_subset_of(
            call_policy,
            self._room_policy(origin.room_id),
        ):
            logger.info("call_origin_refused_by_room_model_lock", room_id=room_id, origin_room_id=origin.room_id)
            return None
        return await resolve_call_origin_context(origin, context=context)

    def _call_room_context(self, room_id: str, requester_id: str) -> ToolRuntimeContext | None:
        """Build the caller's tool context, anchored in the call room rather than the origin."""
        return self._tool_support.build_context(
            MessageTarget(
                room_id=room_id,
                source_thread_id=None,
                resolved_thread_id=None,
                reply_to_event_id=None,
                session_id=create_session_id(room_id, None),
            ),
            user_id=requester_id,
            agent_name=self._agent_name,
        )

    async def _finish_call(
        self,
        agent: _PreparedCallAgent,
        *,
        room_id: str,
        requester_id: str,
        source_policy: RoomModelPolicy | None,
    ) -> None:
        """Finalize the transcript, then hand posting it to the origin to a background task.

        Teardown runs under the room lock, sometimes while a config reload keeps
        response admission closed, so it must never wait for the post.
        """
        transcript, origin_context = agent.transcript, agent.origin_context
        if (live := self._live_transcripts.get(room_id)) is not None and live[1] is transcript:
            del self._live_transcripts[room_id]
        duration_seconds = transcript.elapsed_seconds()
        source_policy = effective_room_policy(self._config, self._runtime_paths, room_id, current_policy=source_policy)
        with (
            room_model_policy_scope(source_policy),
            call_helper_usage(agent.execution_identity, config=self._config, runtime_paths=self._runtime_paths),
        ):
            await transcript.finalize(config=self._config, runtime_paths=self._runtime_paths)
        if origin_context is None or self._shutting_down:
            return
        task = asyncio.create_task(
            self._post_call_transcript(
                transcript.spoken_turns,
                duration_seconds=duration_seconds,
                room_id=room_id,
                requester_id=requester_id,
                origin=origin_context.origin,
                source_policy=source_policy,
            ),
        )
        self._track_background_task(task, event="call_writeback_failed", room_id=room_id)

    async def _post_call_transcript(
        self,
        turns: tuple[tuple[str, str, int], ...],
        *,
        duration_seconds: float,
        room_id: str,
        requester_id: str,
        origin: CallOrigin,
        source_policy: RoomModelPolicy | None,
    ) -> None:
        """Post one finished call's transcript once admitted, if the caller can still access the origin."""
        try:
            origin_room = self._client.rooms.get(origin.room_id)
            writeback = format_call_writeback(
                turns=turns,
                duration_seconds=duration_seconds,
                caller_id=requester_id,
                caller_label=member_label(origin_room, requester_id),
                agent_id=self._client.user_id,
                agent_label=self._config.agents[self._agent_name].display_name,
            )
            if writeback is None:
                return
            # The timeout starts once admitted: a long config apply holds admission closed and must not eat it.
            async with (
                self._admission_fence(),
                asyncio.timeout(_CALL_WRITEBACK_TIMEOUT_S),
            ):
                context = self._call_room_context(room_id, requester_id)
                if context is None:
                    return
                if not await room_access_allowed(context, origin.room_id):
                    logger.info(
                        "call_writeback_skipped_access_revoked",
                        room_id=origin.room_id,
                        agent=self._agent_name,
                    )
                    return
                source = effective_room_policy(self._config, self._runtime_paths, room_id, current_policy=source_policy)
                if source is not None:
                    if source.is_fail_closed or not await refresh_joined_room_model_lock(
                        self._runtime_paths,
                        origin.room_id,
                        self._client,
                    ):
                        return
                    destination = self._room_policy(origin.room_id)
                    source = effective_room_policy(self._config, self._runtime_paths, room_id, current_policy=source)
                    if (
                        destination is None
                        or destination.is_fail_closed
                        or not policy_is_subset_of(destination, source)
                    ):
                        return
                await post_call_writeback(context=context, origin=origin, writeback=writeback)
        except ResponseAdmissionRefusedError:
            return
        except TimeoutError:
            logger.warning(
                "call_writeback_timed_out",
                room_id=origin.room_id,
                agent=self._agent_name,
                timeout_s=_CALL_WRITEBACK_TIMEOUT_S,
            )
        except Exception as error:
            logger.warning("call_writeback_failed", room_id=origin.room_id, agent=self._agent_name, error=str(error))

    async def _build_tooling(
        self,
        room_id: str,
        *,
        requester_id: str,
        session_id: str,
        call_config: CallProfile,
        origin_context: CallOriginContext | None = None,
        set_speaking_rate: Callable[[float], None] | None = None,
        initial_speaking_rate: float | None = None,
    ) -> CallAgentTooling:
        """Build agent tools with the sole caller as the Matrix requester."""
        enable_responder = call_config.backend in {"cascaded", "live"}
        active_model_name = None
        if call_config.backend == "live":
            active_model_name = call_config.agent_model
        elif call_config.backend == "cascaded":
            active_model_name = call_config.model
            policy = active_lock_policy()
            if policy is not None and active_model_name is not None and not policy.allows_model(active_model_name):
                active_model_name = redirect_model_for_policy(self._config, self._runtime_paths, room_id, policy)
        starting_rate = (
            initial_speaking_rate
            if initial_speaking_rate is not None
            else _effective_starting_speaking_rate(call_config)
        )
        return await build_call_tools(
            agent_name=self._agent_name,
            config=self._config,
            runtime_paths=self._runtime_paths,
            tool_support=self._tool_support,
            room_id=room_id,
            requester_id=requester_id,
            authorize_operation=lambda: self._admitted_call_requester_operation(
                room_id,
                requester_id,
            ),
            session_id=session_id,
            enable_responder=enable_responder,
            voice_instructions=_VOICE_STYLE_ADDENDUM if enable_responder else None,
            active_model_name=active_model_name,
            reconcile_spoken_response=call_config.backend != "live",
            origin_brief=partial(self._call_context_text, origin_context) if enable_responder else None,
            instructions_room_id=origin_context.origin.room_id if origin_context is not None else None,
            set_speaking_rate=set_speaking_rate,
            speaking_rate_bounds=call_config.speaking_rate_bounds,
            initial_speaking_rate=starting_rate,
        )

    def _call_context_text(self, origin_context: CallOriginContext | None, counter: TokenCounter) -> str:
        """Return the origin brief, sized for the model that counts with ``counter``, plus where to start longer work.

        The note on where to start longer work comes only when the agent can message.
        """
        parts = [
            build_call_brief(origin_context, token_budget=CALL_BRIEF_TOKEN_BUDGET, counter=counter)
            if origin_context
            else "",
        ]
        if matrix_message_available_during_call(self._config, self._agent_name):
            origin = origin_context.origin if origin_context else None
            parts.append(build_call_handoff_note(origin, agent_name=self._agent_name))
        return "\n\n".join(part for part in parts if part)

    @asynccontextmanager
    async def _admitted_call_requester_operation(
        self,
        room_id: str,
        requester_id: str,
    ) -> AsyncIterator[bool]:
        """Reserve replacement admission and publish current call authorization."""
        admission = self._admission_fence()
        try:
            await admission.__aenter__()
        except ResponseAdmissionRefusedError:
            yield False
            return
        try:
            with room_model_policy_scope(self._room_policy(room_id)):
                yield self._is_authorized_call_member(requester_id, room_id)
        finally:
            await admission.__aexit__(None, None, None)

    @property
    def voice_backend_available(self) -> bool:
        """Return whether the configured voice backend has its runtime credentials."""
        return (
            resolve_voice_backend(
                self._call_config,
                self._runtime_paths,
                agent_name=self._agent_name,
                room_id=None,
                warn_if_unavailable=False,
            )
            is not None
        )

    async def _build_voice_agent_options(
        self,
        *,
        tooling: CallAgentTooling,
        transcript: CallTranscript,
        room: nio.MatrixRoom,
        bridge: VoiceBridgeLike,
        backend: ResolvedVoiceBackend,
        call_config: CallProfile,
        logical_call: _LogicalCallState,
        origin_context: CallOriginContext | None = None,
    ) -> CallVoiceAgentOptions:
        """Build selected-backend options with shared transcript hooks."""

        def on_session_terminated(retryable: bool) -> None:
            self._schedule_session_termination(room, bridge, retryable=retryable)

        def on_session_error(message: str) -> None:
            self._schedule_call_failure_notice(room.room_id, logical_call, message)

        effective_speed = logical_call.speaking_rate if logical_call.speaking_rate is not None else call_config.speed

        if call_config.backend == "realtime":
            realtime_config = call_config
            if backend.realtime_api_key is None:
                msg = "Realtime call API key was not resolved"
                raise RuntimeError(msg)
            return VoiceAgentOptions(
                instructions=_build_call_instructions(
                    tooling.instructions,
                    self._call_context_text(origin_context, openai_model_counter(realtime_config.model)),
                ),
                model=realtime_config.model,
                api_key=backend.realtime_api_key,
                voice=realtime_config.voice,
                speed=effective_speed,
                greeting_instructions="Briefly greet the caller and let them know you joined the call.",
                tools=tooling.tools,
                close_tools=tooling.close,
                on_conversation_turn=transcript.record,
                on_tools_executed=transcript.record_tool_use,
                on_session_terminated=on_session_terminated,
                on_session_error=on_session_error,
                record_usage=partial(
                    record_call_token_usage,
                    config=self._config,
                    runtime_paths=self._runtime_paths,
                    execution_identity=tooling.execution_identity,
                ),
            )
        if call_config.backend == "live":
            live_config = call_config
            get_system_prompt = tooling.get_system_prompt
            if backend.realtime_api_key is None or tooling.responder is None or get_system_prompt is None:
                msg = "Live call agent was not fully materialized"
                raise RuntimeError(msg)

            # Built now, while the session joins the call's media, rather than when the agent starts.
            # Counting the system prompt stays off the event loop.
            instructions = await asyncio.to_thread(
                _build_live_instructions,
                await get_system_prompt(),
                agent_display_name=self._config.agents[self._agent_name].display_name,
                counter=openai_model_counter(live_config.model),
                origin_context=origin_context,
            )

            async def get_live_instructions() -> str:
                return instructions

            return LiveVoiceAgentOptions(
                get_instructions=get_live_instructions,
                model=live_config.model,
                api_key=backend.realtime_api_key,
                voice=live_config.voice.model_dump()
                if isinstance(live_config.voice, LiveCustomVoice)
                else live_config.voice,
                speed=effective_speed,
                respond=tooling.responder,
                record_usage=partial(
                    record_call_voice_usage,
                    config=self._config,
                    runtime_paths=self._runtime_paths,
                    execution_identity=tooling.execution_identity,
                ),
                close_responder=tooling.close,
                greeting_instructions="Briefly greet the caller and let them know you joined the call.",
                on_conversation_turn=transcript.record,
                on_tools_executed=transcript.record_tool_use,
                on_session_terminated=on_session_terminated,
                on_session_error=on_session_error,
            )
        responder = tooling.responder
        if backend.stt is None or backend.tts is None or responder is None:
            msg = "Cascaded call agent was not fully materialized"
            raise RuntimeError(msg)

        return CascadedVoiceAgentOptions(
            stt=backend.stt,
            tts=backend.tts,
            speed=effective_speed,
            respond=partial(
                self._respond_cascaded,
                room_id=room.room_id,
                profile=call_config,
                logical_call=logical_call,
                responder=responder,
                origin_room_id=origin_context.origin.room_id if origin_context is not None else None,
            ),
            finalize_spoken_response=tooling.finalize_spoken_response,
            close_responder=tooling.close,
            greeting_text="Hello, I joined the call.",
            on_conversation_turn=transcript.record,
            on_tools_executed=transcript.record_tool_use,
            on_session_terminated=on_session_terminated,
            on_session_error=on_session_error,
        )

    async def _respond_cascaded(
        self,
        text: str,
        on_tools_executed: Callable[[list[str]], None] | None,
        *,
        room_id: str,
        profile: CallProfile,
        logical_call: _LogicalCallState,
        responder: Callable[[str, Callable[[list[str]], None] | None], Awaitable[CallAgentResponse]],
        origin_room_id: str | None,
    ) -> CallAgentResponse:
        with room_model_policy_scope(self._call_policy(room_id, logical_call)):
            policy = active_lock_policy()
            if not _profile_allowed(profile, policy) or (
                origin_room_id is not None and not policy_is_subset_of(policy, self._room_policy(origin_room_id))
            ):
                return CallAgentResponse(text="")
            return await responder(text, on_tools_executed)
