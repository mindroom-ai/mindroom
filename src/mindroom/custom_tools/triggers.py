"""Local-only unified `triggers` toolkit for reactive triggers and direct signed webhooks."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import nio
from pydantic import StrictInt, ValidationError

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import (
    ReplyMembershipPendingError,
    is_sender_allowed_for_agent_reply_in_room,
)
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.judgment_resolution import resolve_judgment
from mindroom.config.resolution import agent_policy
from mindroom.config.triggers import (
    Ed25519EventSourceConfig,
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
)
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.custom_tools.attachment_helpers import explicit_thread_root
from mindroom.custom_tools.external_trigger_context import (
    ExternalTriggerContextError,
    require_external_trigger_owner_context,
)
from mindroom.custom_tools.tool_payloads import custom_tool_payload
from mindroom.dispatch_source import is_automation_source_kind
from mindroom.entity_resolution import configured_routable_entity_names_for_room, names_room
from mindroom.entity_rooms import get_rooms_for_entity
from mindroom.event_sources import (
    EventSourceContext,
    delivery_pause_reason,
    safe_describe_event_source,
)
from mindroom.external_triggers.policy import is_external_trigger_administrator, is_source_subscriber_allowed
from mindroom.external_triggers.store import (
    MAX_HEARTBEAT_INTERVAL_SECONDS,
    MIN_HEARTBEAT_INTERVAL_SECONDS,
    ExternalTriggerRecord,
    ExternalTriggerStore,
    ExternalTriggerStoreError,
    ExternalTriggerTarget,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.matrix.state import resolve_room_id
from mindroom.oauth.providers import OAuthConnectionRequired, oauth_connection_required_payload
from mindroom.reactive_triggers import github_pr as ghpr
from mindroom.reactive_triggers.authoring import has_script_source, is_script_check_write
from mindroom.reactive_triggers.external_sources import (
    check_external_event_source_access,
    validate_subscription_against_source,
)
from mindroom.reactive_triggers.management import (
    EXPIRED_TRIGGER_REENABLE_ERROR,
    can_view_reactive_trigger,
    delete_trigger_sync,
    effective_trigger_state,
    get_trigger_record,
    is_trigger_owner,
    read_thread_tag_present,
    set_trigger_enabled_sync,
)
from mindroom.reactive_triggers.matching import (
    is_human_room_trigger_actor,
    matches_external_event,
    matches_room_message,
)
from mindroom.reactive_triggers.models import (
    TRIGGER_ID_PATTERN,
    ExternalEventSourceSpec,
    FiringRecord,
    GitHubPRCheckpoint,
    GitHubPREventType,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    RoomCursor,
    RoomMessageSourceSpec,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    ThreadCheckpoint,
    ThreadTagSourceSpec,
    TriageSpec,
    TriggerEvent,
    TriggerSourceSpec,
    TriggerTargetSpec,
    generate_trigger_id,
)
from mindroom.reactive_triggers.monty_check import resolve_script_check_source
from mindroom.reactive_triggers.script_check import (
    build_script_check_dry_run_event,
    check_script_check_access,
    clamp_script_check_poll_interval,
)
from mindroom.reactive_triggers.script_check_health import script_check_health_summary
from mindroom.reactive_triggers.store import (
    ReactiveTriggerDuplicateError,
    ReactiveTriggerLimitError,
    ReactiveTriggerStore,
    ReactiveTriggerStoreError,
    trigger_id_creation_lock,
)
from mindroom.reactive_triggers.triage import evaluate_triage
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_persisted_managed_entity_id,
    managed_entity_user_ids,
    mindroom_user_id,
)
from mindroom.thread_tags import ThreadTagsError, normalize_tag_name
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import current_tool_call
from mindroom.tool_system.invocation import DETACHED_SESSION_ID
from mindroom.tool_system.runtime_context import require_tool_runtime_context
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity
from mindroom.tools.native_helpers import validate_action_params
from mindroom.turn_origin import TurnIntent
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    default_capability_denial_message,
    github_allowed_repos_digest,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.config.triggers import ExternalEventSourceConfig, TriggersConfig
    from mindroom.constants import RuntimePaths
    from mindroom.event_sources import EventSource, EventSourceDescriptor, EventSourceRegistry
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.management import TriggerRecord
    from mindroom.script_runs.manager import ScriptRunManager
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_restrictions import GitHubPRScope, TurnRestrictions

__all__ = ["TriggersTools"]

logger = get_logger(__name__)

_MAX_EXPIRES_IN_HOURS = 8760.0
_MAX_COOLDOWN_SECONDS = 86400
_DEFAULT_HISTORY_LIMIT = 20
_MAX_HISTORY_LIMIT = 100
_HISTORY_TEXT_PREVIEW_CHARS = 240
_TOOL_ERRORS = (
    ExternalTriggerContextError,
    ExternalTriggerStoreError,
    ReactiveTriggerStoreError,
    ThreadTagsError,
    TypeError,
    ValueError,
)


_UPDATABLE_FIELDS: tuple[str, ...] = (
    "prompt",
    "description",
    "pattern",
    "senders",
    "include_bots",
    "match",
    "poll_interval_seconds",
    "source",
    "path",
    "triage_instructions",
    "triage_judgment",
    "triage_threshold",
    "cooldown_seconds",
    "max_fires_per_hour",
    "expires_in_hours",
    "reopen_on_fire",
    "silent",
    "draft_only",
    "once",
    "enabled",
    "heartbeat_interval_seconds",
)
_COMMON_REACTIVE_PARAMS: frozenset[str] = frozenset(
    {
        "trigger_id",
        "prompt",
        "description",
        "target_agent",
        "target_room_id",
        "target_thread_id",
        "new_thread",
        "thread_key",
        "reopen_on_fire",
        "silent",
        "draft_only",
        "once",
        "max_fires_per_hour",
        "cooldown_seconds",
        "expires_in_hours",
    },
)
_TRIAGE_PARAMS: frozenset[str] = frozenset(
    {
        "triage_instructions",
        "triage_judgment",
        "triage_threshold",
    },
)
_READ_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "list": frozenset({"include_disabled"}),
    "history": frozenset({"trigger_id", "limit"}),
    "test": frozenset({"trigger_id", "text", "actor", "kind", "sample_data"}),
}
_WRITE_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "watch_room": _COMMON_REACTIVE_PARAMS
    | _TRIAGE_PARAMS
    | frozenset({"room_id", "thread_id", "senders", "pattern", "include_bots"}),
    "watch_thread": _COMMON_REACTIVE_PARAMS | frozenset({"room_id", "thread_id", "tag", "transition"}),
    "watch_pr": frozenset(
        {
            "trigger_id",
            "repo",
            "number",
            "events",
            "prompt",
            "description",
            "ignore_actors",
            "include_bots",
            "auto_disable_on_close",
            "reopen_on_fire",
            "silent",
            "draft_only",
            "poll_interval_seconds",
            "target_agent",
            "target_room_id",
            "target_thread_id",
            "new_thread",
            "once",
            "expires_in_hours",
        },
    ),
    "watch_script": _COMMON_REACTIVE_PARAMS | _TRIAGE_PARAMS | frozenset({"source", "path", "poll_interval_seconds"}),
    "subscribe_event": _COMMON_REACTIVE_PARAMS | _TRIAGE_PARAMS | frozenset({"source_id", "kind", "match"}),
    "create": frozenset(
        {
            "trigger_id",
            "public_key",
            "key_id",
            "description",
            "target_agent",
            "target_room_id",
            "target_thread_id",
            "new_thread",
            "reopen_on_fire",
            "silent",
            "draft_only",
            "allowed_kinds",
            "replay_window_seconds",
            "max_body_bytes",
            "heartbeat_interval_seconds",
        },
    ),
    "update": frozenset({"trigger_id", *_UPDATABLE_FIELDS}),
    "set_enabled": frozenset({"trigger_id", "enabled"}),
    "delete": frozenset({"trigger_id"}),
    "rotate_key": frozenset({"trigger_id", "public_key", "key_id"}),
}
_DEFAULT_MAX_FIRES_PER_HOUR = 10
_WATCH_TURN_MUTATION_ERROR = "Ask me in a new message to change your triggers."
_WATCH_PR_THREAD_ERROR = "A watch turn can only watch a PR in the current thread."
_DEFAULT_PR_WATCH_HOURS = 720.0


type _TriggerParams = Mapping[str, Any]
type _RoomStateCache = dict[str, RoomStateSnapshot | None]


@dataclass(frozen=True)
class _TriggerCall:
    context: ToolRuntimeContext
    room_state_cache: _RoomStateCache
    in_scope: Callable[[TriggerRecord], bool] | None
    source_descriptors: dict[tuple[str, str], tuple[EventSource, EventSourceDescriptor | None]] = field(
        default_factory=dict,
    )

    @property
    def scoped(self) -> bool:
        return self.in_scope is not None

    @property
    def store_authorizer(self) -> Callable[[TriggerRecord], None] | None:
        return self.authorize if self.scoped else None

    async def allows(self, record: TriggerRecord) -> bool:
        if self.in_scope is None:
            return True
        if not self.in_scope(record):
            return False
        if isinstance(record, ReactiveTriggerRecord) and (
            registered := _registered_source_for_rule(self.context, record)
        ):
            key = (record.owner_user_id, registered.source_id)
            cached = self.source_descriptors.get(key)
            if cached is None or cached[0] is not registered:
                ctx = await _build_event_source_context(
                    self.context,
                    owner_user_id=record.owner_user_id,
                    target_room_id=record.target.room_id,
                    target_agent=record.target.agent,
                    read_calling_state=True,
                    room_state_cache=self.room_state_cache,
                )
                descriptor = await _describe_subscription_source(
                    registered,
                    ctx,
                    room_scoped=True,
                )
                self.source_descriptors[key] = (registered, descriptor)
        return self._allows_checked(record)

    def _allows_checked(self, record: TriggerRecord) -> bool:
        # Containment has already been checked. The cached descriptor must still match the current registration.
        if (
            isinstance(record, ReactiveTriggerRecord)
            and isinstance(record.source, ExternalEventSourceSpec)
            and record.source.is_registered
        ):
            registered = _registered_source_for_rule(self.context, record)
            return (
                registered is not None and self.cached_source_descriptor(record.owner_user_id, registered) is not None
            )
        return True

    def cached_source_descriptor(self, owner_user_id: str, registered: EventSource) -> EventSourceDescriptor | None:
        cached = self.source_descriptors.get((owner_user_id, registered.source_id))
        if cached is None or cached[0] is not registered or _private_room_only(registered=registered):
            return None
        return cached[1]

    async def load(self, trigger_id: str, *, reactive_lookup: bool = False) -> TriggerRecord | None:
        record = await run_blocking_until_complete(get_trigger_record, self.context.runtime_paths, trigger_id)
        if self.scoped and (record is None or not await self.allows(record)):
            raise _trigger_not_found(trigger_id, reactive_lookup=reactive_lookup)
        return record

    def authorize(self, record: TriggerRecord, *, reactive_lookup: bool = False) -> None:
        if self.in_scope is not None and (not self.in_scope(record) or not self._allows_checked(record)):
            raise _trigger_not_found(record.trigger_id, reactive_lookup=reactive_lookup)


def _trigger_not_found(trigger_id: str, *, reactive_lookup: bool) -> ExternalTriggerStoreError:
    label = "Reactive trigger" if reactive_lookup else "external trigger"
    return ExternalTriggerStoreError(f"{label} not found: {trigger_id}")


async def _cached_room_state(
    client: nio.AsyncClient | None,
    room_id: str,
    cache: _RoomStateCache,
) -> RoomStateSnapshot | None:
    if room_id not in cache:
        cache[room_id] = (
            await read_room_state(client, room_id) if client is not None and hasattr(client, "room_get_state") else None
        )
    return cache[room_id]


async def _is_room_scoped(context: ToolRuntimeContext, *, room_state_cache: _RoomStateCache) -> bool:
    config, paths = context.config, context.runtime_paths
    # A shared worker is always scoped, regardless of the room's current membership.
    if (
        context.agent_name in config.agents
        and agent_policy(config, context.agent_name).effective_execution_scope == "shared"
    ):
        return True
    if not context.room_id:
        return True
    room_id = resolve_room_id(context.room_id, paths)
    client = _client_for_room(context, room_id, preferred_agent=context.agent_name)
    state = await _cached_room_state(client, room_id, room_state_cache)
    if state is None:
        return True
    owner_ids = equivalent_requester_ids(context.requester_id, config, paths)
    if (
        not _owner_joined(state, owner_ids)
        or state.events.get(("m.room.history_visibility", ""), {}).get("history_visibility") == "world_readable"
        or state.events.get(("m.room.join_rules", ""), {}).get("join_rule") not in (None, "invite", "knock", "private")
    ):
        return True
    other_users = state.present_user_ids() - owner_ids
    if not other_users:
        return False
    internal_id = mindroom_user_id(config, paths)
    return any(
        uid in config.bot_accounts or (uid != internal_id and not is_persisted_managed_entity_id(uid, config, paths))
        for uid in other_users
    )


def _owner_joined(state: RoomStateSnapshot, owner_ids: set[str]) -> bool:
    return any(state.events.get(("m.room.member", uid), {}).get("membership") == "join" for uid in owner_ids)


def _trigger_in_room_scope(
    context: ToolRuntimeContext,
    current_room_id: str,
    owner_ids: set[str],
    record: TriggerRecord,
) -> bool:
    if (
        not current_room_id.startswith("!")
        or record.owner_user_id not in owner_ids
        or record.target.agent != context.agent_name
        or resolve_room_id(record.target.room_id, context.runtime_paths) != current_room_id
    ):
        return False
    if isinstance(record, ExternalTriggerRecord):
        return True
    source = record.source
    if isinstance(source, (RoomMessageSourceSpec, ThreadTagSourceSpec, ScriptCheckSourceSpec)):
        return (
            bool(source.room_id)
            and resolve_room_id(source.room_id, context.runtime_paths) == current_room_id
            and (not isinstance(source, ScriptCheckSourceSpec) or source.agent == context.agent_name)
        )
    if isinstance(source, ExternalEventSourceSpec):
        registered = _registered_source_for_rule(context, record)
        return not _private_room_only(saved=source, registered=registered) and (
            registered is not None
            if source.is_registered
            else source.source_id in context.config.triggers.event_sources
        )
    return isinstance(source, GitHubPRSourceSpec)


def _verify_watch_pr_restriction(
    context: ToolRuntimeContext,
    args: _TriggerParams,
    restrictions: TurnRestrictions,
    *,
    target: TriggerTargetSpec | None = None,
) -> str | None:
    """Verify a direct GitHub delivery's bound PR watch exception against live policy."""
    if (
        args.get("action") != "watch_pr"
        or (scope := restrictions.github_pr_scope) is None
        or context.is_delegated_child
        or context.parent_turn_id is not None
        or scope.thread_id is None
        or context.resolved_thread_id != scope.thread_id
        or context.requester_id != scope.requester_id
        or context.agent_name != scope.agent_name
        or resolve_room_id(context.room_id, context.runtime_paths) != scope.room_id
    ):
        return _WATCH_TURN_MUTATION_ERROR
    config = (
        context.orchestrator.config
        if context.config_provider is None and context.orchestrator is not None
        else context.current_config
    )
    source = config.triggers.event_sources.get(scope.source_id)
    registry = _event_sources_registry(context)
    if (
        not config.triggers.is_reactive_active
        or not isinstance(source, GitHubEventSourceConfig)
        or (registry is not None and registry.get(scope.source_id) is not None)
        or github_allowed_repos_digest(source.allowed_repos) != scope.allowed_repos_digest
        or not is_source_subscriber_allowed(source, scope.requester_id, config, context.runtime_paths)
    ):
        return _WATCH_TURN_MUTATION_ERROR
    if target is not None and (
        target.new_thread
        or (target.agent, target.room_id, target.thread_id) != (scope.agent_name, scope.room_id, scope.thread_id)
    ):
        return _WATCH_PR_THREAD_ERROR
    return _watch_pr_arguments_error(args, scope, source.allowed_repos, config, context.runtime_paths)


def _watch_pr_arguments_error(
    args: _TriggerParams,
    scope: GitHubPRScope,
    allowed_repos: list[str],
    config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    repo = args.get("repo")
    if repo is not None and (
        not isinstance(repo, str)
        or _normalize_watch_pr_repo(repo).lower() not in {allowed.lower() for allowed in allowed_repos}
    ):
        return "This watch turn's GitHub source does not allow that repository."
    auto_disable = args.get("auto_disable_on_close")
    expires = args.get("expires_in_hours")
    if (auto_disable is not None and auto_disable is not True) or (
        expires is not None and (not isinstance(expires, (int, float)) or not 0 < expires <= _DEFAULT_PR_WATCH_HOURS)
    ):
        return (
            "A PR watch created by a watch turn requires auto_disable_on_close=True and expires within "
            f"{_DEFAULT_PR_WATCH_HOURS:g} hours."
        )
    new_thread = args.get("new_thread")
    if (new_thread is not None and new_thread is not False) or args.get("target_thread_id") not in (
        None,
        scope.thread_id,
    ):
        return _WATCH_PR_THREAD_ERROR
    if args.get("target_agent") not in (None, scope.agent_name):
        return "A watch turn can only watch a PR for the current agent."
    if (room := args.get("target_room_id")) is not None and (
        not isinstance(room, str)
        or not names_room(config, room, runtime_paths)
        or resolve_room_id(room, runtime_paths) != scope.room_id
    ):
        return "A watch turn can only watch a PR in the current room."
    return None


def _require_watch_pr_commit_scope(
    args: _TriggerParams,
    target: TriggerTargetSpec,
) -> None:
    # The owner-check helper freezes config for tool execution. Re-read the original, live runtime instead.
    context = require_tool_runtime_context()
    if error := _verify_watch_pr_restriction(context, args, context.turn_restrictions, target=target):
        raise ReactiveTriggerStoreError(error)


class TriggersTools(Toolkit):
    """Manage reactive triggers and signed direct external triggers in the primary runtime."""

    _TOOL_NAME: ClassVar[str] = "triggers"
    _CONTEXT_LABEL: ClassVar[str] = "Triggers"

    def __init__(self) -> None:
        super().__init__(name=self._TOOL_NAME)

    @classmethod
    def _payload(cls, status: str, **fields: object) -> str:
        return custom_tool_payload(cls._TOOL_NAME, status, **fields)

    @staticmethod
    def _is_admin(context: ToolRuntimeContext) -> bool:
        return is_external_trigger_administrator(
            context.config,
            context.runtime_paths,
            context.requester_id,
        )

    @staticmethod
    def _memberships(context: ToolRuntimeContext) -> AgentReplyMembershipIndex:
        if context.agent_reply_memberships is not None:
            return context.agent_reply_memberships
        if context.orchestrator is not None:
            return context.orchestrator.agent_reply_memberships
        return AgentReplyMembershipIndex()

    @staticmethod
    def _require_reactive_policy(context: ToolRuntimeContext) -> TriggersConfig:
        policy = context.config.triggers
        if not policy.enabled:
            msg = "External triggers are disabled by configuration."
            raise ReactiveTriggerStoreError(msg)
        if not policy.reactive_enabled:
            msg = "Reactive triggers are disabled by configuration."
            raise ReactiveTriggerStoreError(msg)
        return policy

    @staticmethod
    def _validate_reactive_common(
        context: ToolRuntimeContext,
        args: _TriggerParams,
        *,
        policy: TriggersConfig,
        now: float,
        allow_triage: bool = True,
        default_max_fires_per_hour: int = _DEFAULT_MAX_FIRES_PER_HOUR,
    ) -> tuple[str | None, TriageSpec | None, float | None, int, int]:
        max_fires = default_max_fires_per_hour if args["max_fires_per_hour"] is None else args["max_fires_per_hour"]
        cooldown = 0 if args["cooldown_seconds"] is None else args["cooldown_seconds"]
        validated_trigger_id = _validate_optional_trigger_id(args["trigger_id"])
        _validate_max_fires_per_hour(max_fires, policy=policy)
        _validate_cooldown_seconds(cooldown)
        expires_at = _validate_expires_in_hours(args["expires_in_hours"], now=now)
        triage = (
            _build_triage_spec(
                context,
                triage_instructions=args["triage_instructions"],
                triage_judgment=args["triage_judgment"],
                triage_threshold=args["triage_threshold"],
            )
            if allow_triage
            else None
        )
        return validated_trigger_id, triage, expires_at, max_fires, cooldown

    @classmethod
    async def _direct_target(cls, context: ToolRuntimeContext, args: _TriggerParams) -> ExternalTriggerTarget:
        target_agent = args["target_agent"]
        target_room_id = args["target_room_id"]
        target_thread_id = args["target_thread_id"]
        new_thread = False if args["new_thread"] is None else args["new_thread"]
        draft_only = bool(args["draft_only"])
        reopen_on_fire = draft_only if args["reopen_on_fire"] is None else args["reopen_on_fire"]
        is_admin = cls._is_admin(context)
        if not is_admin and target_agent not in (None, context.agent_name):
            msg = "Only external trigger admins can target a different agent or team."
            raise ExternalTriggerStoreError(msg)
        if new_thread and target_thread_id is not None:
            msg = "target_thread_id and new_thread are mutually exclusive"
            raise ValueError(msg)
        raw_room_id = target_room_id or context.room_id
        resolved_room_id = resolve_room_id(raw_room_id, context.runtime_paths)
        current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
        if not is_admin and resolved_room_id != current_room_id:
            msg = "Only external trigger admins can target a different room."
            raise ExternalTriggerStoreError(msg)
        resolved_thread_id: str | None
        if new_thread or target_thread_id == "room":
            resolved_thread_id = None
        elif target_thread_id is None:
            resolved_thread_id = (
                (context.resolved_thread_id or context.thread_id) if resolved_room_id == current_room_id else None
            )
        else:
            if not target_thread_id.strip():
                msg = "thread_id must not be empty"
                raise ValueError(msg)
            resolved_thread_id = await explicit_thread_root(
                context,
                room_id=resolved_room_id,
                thread_id=target_thread_id,
            )
        return ExternalTriggerTarget(
            room_id=raw_room_id,
            thread_id=resolved_thread_id,
            agent=target_agent or context.agent_name,
            new_thread=new_thread,
            reopen_on_fire=reopen_on_fire,
            silent=bool(args["silent"]),
            draft_only=draft_only,
        )

    @classmethod
    async def _resolve_reactive_target(
        cls,
        context: ToolRuntimeContext,
        args: _TriggerParams,
        *,
        prompt: str,
        room_state_cache: _RoomStateCache,
        default_thread_id: Callable[[str], str | None] | None = None,
        allow_origin: bool = False,
        defaults: EventSourceDescriptor | None = None,
    ) -> TriggerTargetSpec:
        target_agent, target_room_id, target_thread_id, thread_key = (
            args["target_agent"],
            args["target_room_id"],
            args["target_thread_id"],
            args["thread_key"],
        )
        default_new = defaults.default_new_thread if defaults is not None else False
        new_thread = (
            (default_new if target_thread_id is None else False) if args["new_thread"] is None else args["new_thread"]
        )
        if new_thread and target_thread_id is not None:
            msg = "target_thread_id and new_thread are mutually exclusive"
            raise ValueError(msg)
        if target_thread_id == "origin" and not allow_origin:
            msg = "target_thread_id='origin' is only allowed for watch_room triggers"
            raise ValueError(msg)
        thread_key_from_event = bool(
            defaults and defaults.default_thread_key_from_event and new_thread and thread_key is None,
        )
        draft_only = bool(args["draft_only"])
        reopen_on_fire = (
            (draft_only or (defaults is not None and defaults.default_reopen_on_fire))
            if args["reopen_on_fire"] is None
            else args["reopen_on_fire"]
        )

        resolved_agent = (target_agent if target_agent is not None else context.agent_name).strip()
        if not resolved_agent or (
            resolved_agent not in context.config.agents and resolved_agent not in context.config.teams
        ):
            msg = f"Target references unknown agent or team: {resolved_agent or target_agent!r}"
            raise ReactiveTriggerStoreError(msg)

        raw_target_room = target_room_id or context.room_id
        if not names_room(context.config, raw_target_room, context.runtime_paths):
            msg = "Target room must be a room key MindRoom manages, that room's full alias, or a ! room ID."
            raise ReactiveTriggerStoreError(msg)
        resolved_target_room_id = resolve_room_id(raw_target_room, context.runtime_paths)
        current_room_id = resolve_room_id(context.room_id, context.runtime_paths)

        _require_target_room_configured_for_entity(
            context,
            agent_name=resolved_agent,
            raw_room_id=raw_target_room,
            resolved_room_id=resolved_target_room_id,
            current_room_id=current_room_id,
        )

        observed_room = _observed_room_for(context, resolved_target_room_id, preferred_agent=resolved_agent)
        memberships = cls._memberships(context)
        try:
            allowed = is_sender_allowed_for_agent_reply_in_room(
                context.requester_id,
                resolved_agent,
                context.config,
                resolved_target_room_id,
                context.runtime_paths,
                memberships,
                observed_room=observed_room,
            )
        except ReplyMembershipPendingError as exc:
            msg = f"Membership authorization for room {resolved_target_room_id} is still pending."
            raise ReactiveTriggerStoreError(msg) from exc
        if not allowed:
            msg = f"You are not authorized to target agent {resolved_agent!r} in room {resolved_target_room_id}."
            raise ReactiveTriggerStoreError(msg)

        await _verify_owner_joined_room(
            context,
            room_id=resolved_target_room_id,
            preferred_agent=resolved_agent,
            room_state_cache=room_state_cache,
        )

        resolved_thread_id: str | None
        if new_thread or target_thread_id == "room":
            resolved_thread_id = None
        elif target_thread_id is None:
            resolved_thread_id = (
                default_thread_id(resolved_target_room_id)
                if default_thread_id is not None
                else (
                    (context.resolved_thread_id or context.thread_id)
                    if resolved_target_room_id == current_room_id
                    else None
                )
            )
        elif target_thread_id == "origin":
            resolved_thread_id = "origin"
        else:
            resolved_thread_id = await explicit_thread_root(
                context,
                room_id=resolved_target_room_id,
                thread_id=target_thread_id,
            )

        return TriggerTargetSpec(
            agent=resolved_agent,
            room_id=resolved_target_room_id,
            thread_id=resolved_thread_id,
            new_thread=new_thread,
            thread_key=thread_key,
            thread_key_from_event=thread_key_from_event,
            reopen_on_fire=reopen_on_fire,
            silent=bool(args["silent"]),
            draft_only=draft_only,
            prompt=prompt,
        )

    @classmethod
    async def _verify_watched_room_access(
        cls,
        context: ToolRuntimeContext,
        *,
        raw_room_id: str,
        resolved_room_id: str,
        preferred_agent: str | None,
        room_state_cache: _RoomStateCache,
        require_live_membership: bool = False,
    ) -> None:
        if resolved_room_id == resolve_room_id(context.room_id, context.runtime_paths) and not require_live_membership:
            return
        await _verify_owner_joined_room(
            context,
            room_id=resolved_room_id,
            preferred_agent=preferred_agent,
            require_live=require_live_membership,
            room_state_cache=room_state_cache,
        )
        candidate_entities = _watch_room_candidate_entities(
            context,
            raw_room_id=raw_room_id,
            resolved_room_id=resolved_room_id,
        )
        if not candidate_entities:
            msg = f"No configured or running agent is available to watch room {resolved_room_id}."
            raise ReactiveTriggerStoreError(msg)

        observed_room = _observed_room_for(context, resolved_room_id, preferred_agent=preferred_agent)
        memberships = cls._memberships(context)
        for entity_name in candidate_entities:
            try:
                if is_sender_allowed_for_agent_reply_in_room(
                    context.requester_id,
                    entity_name,
                    context.config,
                    resolved_room_id,
                    context.runtime_paths,
                    memberships,
                    observed_room=observed_room,
                ):
                    return
            except ReplyMembershipPendingError:
                continue
        msg = f"You are not authorized to watch room {resolved_room_id}."
        raise ReactiveTriggerStoreError(msg)

    @classmethod
    async def _resolve_watched_room(
        cls,
        context: ToolRuntimeContext,
        *,
        room_id: str | None,
        preferred_agent: str | None,
        room_state_cache: _RoomStateCache,
    ) -> str:
        raw_watch_room = room_id or context.room_id
        if not names_room(context.config, raw_watch_room, context.runtime_paths):
            msg = "Watched room must be a room key MindRoom manages, that room's full alias, or a ! room ID."
            raise ReactiveTriggerStoreError(msg)
        resolved_watch_room_id = resolve_room_id(raw_watch_room, context.runtime_paths)
        await cls._verify_watched_room_access(
            context,
            raw_room_id=raw_watch_room,
            resolved_room_id=resolved_watch_room_id,
            preferred_agent=preferred_agent,
            room_state_cache=room_state_cache,
        )
        return resolved_watch_room_id

    @classmethod
    async def _has_source_access_for_history(
        cls,
        context: ToolRuntimeContext,
        rule: ReactiveTriggerRecord,
        *,
        room_access_cache: dict[str, bool],
        room_state_cache: _RoomStateCache,
    ) -> bool:
        if isinstance(rule.source, (RoomMessageSourceSpec, ThreadTagSourceSpec)):
            return await cls._has_room_source_access_for_history(
                context,
                rule,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
            )

        if isinstance(rule.source, GitHubPRSourceSpec):
            return _gh_pr_allowed(context, context.requester_id, rule.source)
        if isinstance(rule.source, ScriptCheckSourceSpec):
            return await cls._has_script_check_source_access_for_history(
                context,
                rule.source,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
            )
        if rule.source.is_registered:
            return await _check_registered_history_access(
                context,
                rule,
                event=None,
                room_state_cache=room_state_cache,
            )
        cfg = context.config.triggers.event_sources.get(rule.source.source_id)
        allowed = cfg is not None and is_source_subscriber_allowed(
            cfg,
            context.requester_id,
            context.config,
            context.runtime_paths,
        )
        if allowed and cfg is not None:
            try:
                validate_subscription_against_source(cfg, kind=rule.source.kind, match=rule.source.match)
            except ValueError:
                allowed = False
        return allowed

    @classmethod
    async def _has_room_source_access_for_history(
        cls,
        context: ToolRuntimeContext,
        rule: ReactiveTriggerRecord,
        *,
        room_access_cache: dict[str, bool],
        room_state_cache: _RoomStateCache,
    ) -> bool:
        assert isinstance(rule.source, (RoomMessageSourceSpec, ThreadTagSourceSpec))
        resolved_room_id = resolve_room_id(rule.source.room_id, context.runtime_paths)
        cached = room_access_cache.get(resolved_room_id)
        if cached is not None:
            return cached
        try:
            await cls._verify_watched_room_access(
                context,
                raw_room_id=rule.source.room_id,
                resolved_room_id=resolved_room_id,
                preferred_agent=rule.target.agent,
                require_live_membership=True,
                room_state_cache=room_state_cache,
            )
            allowed = True
        except ReactiveTriggerStoreError:
            allowed = False
        room_access_cache[resolved_room_id] = allowed
        return allowed

    @classmethod
    async def _has_script_check_source_access_for_history(
        cls,
        context: ToolRuntimeContext,
        source: ScriptCheckSourceSpec,
        *,
        room_access_cache: dict[str, bool],
        room_state_cache: _RoomStateCache,
    ) -> bool:
        if (
            check_script_check_access(
                context.config,
                context.runtime_paths,
                source.agent,
                owner_user_id=context.requester_id,
                require_placement=False,
            )
            is not None
        ):
            return False
        resolved_room_id = resolve_room_id(source.room_id, context.runtime_paths)
        cache_key = f"script_check:{source.agent}:{resolved_room_id}"
        cached = room_access_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            await _verify_owner_joined_room(
                context,
                room_id=resolved_room_id,
                preferred_agent=source.agent,
                require_live=True,
                room_state_cache=room_state_cache,
            )
            allowed = cls._script_check_reply_allowed_for_history(context, context.requester_id, source)
        except ReactiveTriggerStoreError:
            allowed = False
        room_access_cache[cache_key] = allowed
        return allowed

    @classmethod
    def _script_check_reply_allowed_for_history(
        cls,
        context: ToolRuntimeContext,
        user_id: str,
        source: ScriptCheckSourceSpec,
    ) -> bool:
        resolved_room_id = resolve_room_id(source.room_id, context.runtime_paths)
        observed_room = _observed_room_for(context, resolved_room_id, preferred_agent=source.agent)
        try:
            return is_sender_allowed_for_agent_reply_in_room(
                user_id,
                source.agent,
                context.config,
                resolved_room_id,
                context.runtime_paths,
                cls._memberships(context),
                require_resolved_membership=True,
                observed_room=observed_room,
            )
        except ReplyMembershipPendingError:
            return False

    @classmethod
    async def _firing_allowed_for_history(
        cls,
        context: ToolRuntimeContext,
        rule: ReactiveTriggerRecord,
        firing: FiringRecord,
        *,
        room_state_cache: _RoomStateCache,
    ) -> bool:
        if firing.rule_uid != rule.rule_uid:
            return False
        if isinstance(rule.source, GitHubPRSourceSpec):
            return _gh_pr_allowed(context, rule.owner_user_id, rule.source)
        if isinstance(rule.source, ScriptCheckSourceSpec):
            return check_script_check_access(
                context.config,
                context.runtime_paths,
                rule.source.agent,
                owner_user_id=rule.owner_user_id,
                require_placement=False,
            ) is None and cls._script_check_reply_allowed_for_history(
                context,
                rule.owner_user_id,
                rule.source,
            )
        if not isinstance(rule.source, ExternalEventSourceSpec):
            return True
        if rule.source.is_registered:
            return await _check_registered_history_access(
                context,
                rule,
                event=firing.event,
                room_state_cache=room_state_cache,
            )
        return (
            check_external_event_source_access(
                owner_user_id=rule.owner_user_id,
                source_spec=rule.source,
                event=firing.event,
                config=context.config,
                runtime_paths=context.runtime_paths,
            )
            is None
        )

    @staticmethod
    def _record_payload(record: ExternalTriggerRecord) -> dict[str, object]:
        return {
            "trigger_id": record.trigger_id,
            "trigger_kind": "direct",
            "enabled": record.enabled,
            "auth": record.auth,
            "delivery_mode": record.delivery_mode,
            "description": record.description,
            "owner_user_id": record.owner_user_id,
            "target": record.target.model_dump(mode="json"),
            "key_id": record.key_id,
            "public_key_fingerprint": record.public_key_fingerprint,
            "allowed_kinds": list(record.allowed_kinds),
            "replay_window_seconds": record.replay_window_seconds,
            "max_body_bytes": record.max_body_bytes,
            "version": record.version,
            "auth_epoch": record.auth_epoch,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "last_fired_at": record.last_fired_at,
            "expires_at": record.expires_at,
            "heartbeat_interval_seconds": record.heartbeat_interval_seconds,
            "last_heartbeat_at": record.last_heartbeat_at,
            "heartbeat_alerted_at": record.heartbeat_alerted_at,
        }

    @staticmethod
    def _reactive_record_payload(record: ReactiveTriggerRecord, *, now: float) -> dict[str, object]:
        enabled, disabled_reason = effective_trigger_state(record, now=now)
        return {
            "trigger_kind": "reactive",
            **record.model_dump(
                mode="json",
                exclude={"rule_uid": True, "source": {"binding", "source_origin", "private_room_only"}},
            ),
            "enabled": enabled,
            "disabled_reason": disabled_reason,
        }

    @staticmethod
    def _notify_reactive_service(context: ToolRuntimeContext) -> None:
        if context.orchestrator is not None:
            context.orchestrator.reactive_triggers.notify_work()

    @classmethod
    def _require_reactive_owner_or_admin(
        cls,
        context: ToolRuntimeContext,
        record: ReactiveTriggerRecord,
        *,
        verb: str = "changed",
        allow_admin: bool = True,
    ) -> None:
        owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
        if not can_view_reactive_trigger(record, owner_ids, event_sources=_event_sources_registry(context)):
            msg = f"external trigger not found: {record.trigger_id}"
            raise ReactiveTriggerStoreError(msg)
        if record.owner_user_id in owner_ids or (allow_admin and cls._is_admin(context)):
            return
        msg = (
            f"trigger can only be {verb} by its owner or an external trigger admin"
            if allow_admin
            else "Only the trigger owner can update a reactive trigger; administrators can use set_enabled or delete."
        )
        raise ReactiveTriggerStoreError(msg)

    async def _create_reactive_rule(
        self,
        context: ToolRuntimeContext,
        args: _TriggerParams,
        *,
        policy: TriggersConfig,
        common: tuple[str | None, TriageSpec | None, float | None, int, int],
        source: TriggerSourceSpec,
        target: TriggerTargetSpec,
        default_once: bool,
        now: float,
        initial_cursor: RoomCursor | None = None,
        initial_checkpoint: ThreadCheckpoint | None = None,
        initial_github_pr_checkpoint: GitHubPRCheckpoint | None = None,
        initial_script_check_checkpoint: ScriptCheckCheckpoint | None = None,
        max_github_pr_per_owner: int | None = None,
        max_script_check_per_owner: int | None = None,
        verify_before_create: Callable[[], None] | None = None,
    ) -> ReactiveTriggerRecord:
        validated_trigger_id, triage, expires_at, max_fires_per_hour, cooldown_seconds = common
        external_store = ExternalTriggerStore(context.runtime_paths)

        def _create() -> ReactiveTriggerRecord:
            reactive_store = ReactiveTriggerStore(context.runtime_paths)
            with trigger_id_creation_lock(context.runtime_paths):
                resolved_trigger_id = _resolve_unique_trigger_id(
                    validated_trigger_id,
                    external_store=external_store,
                    reactive_store=reactive_store,
                )
                record = ReactiveTriggerRecord(
                    trigger_id=resolved_trigger_id,
                    owner_user_id=context.requester_id,
                    description="" if args["description"] is None else args["description"],
                    source=source,
                    triage=triage,
                    target=target,
                    once=default_once if args["once"] is None else args["once"],
                    max_fires_per_hour=max_fires_per_hour,
                    cooldown_seconds=cooldown_seconds,
                    expires_at=expires_at,
                    created_at=now,
                    updated_at=now,
                )
                if verify_before_create is not None:
                    verify_before_create()
                return reactive_store.create_trigger(
                    record,
                    initial_cursor=initial_cursor,
                    initial_checkpoint=initial_checkpoint,
                    initial_github_pr_checkpoint=initial_github_pr_checkpoint,
                    initial_script_check_checkpoint=initial_script_check_checkpoint,
                    max_per_owner=policy.max_reactive_triggers_per_owner,
                    max_github_pr_per_owner=max_github_pr_per_owner,
                    max_script_check_per_owner=max_script_check_per_owner,
                )

        created = await run_blocking_until_complete(_create)
        self._notify_reactive_service(context)
        return created

    async def _dispatch(
        self,
        function_name: str,
        action: str,
        args: _TriggerParams,
        *,
        allowed_by_action: Mapping[str, frozenset[str]],
        handlers: Mapping[
            str,
            Callable[[TriggersTools, ToolRuntimeContext, _TriggerParams, _TriggerCall], Awaitable[str]],
        ],
        sibling: tuple[str, Mapping[str, frozenset[str]]],
    ) -> str:
        try:
            context = require_external_trigger_owner_context(self._CONTEXT_LABEL)
            if (
                error := validate_action_params(function_name, action, allowed_by_action, args, sibling=sibling)
            ) is not None:
                return self._payload("error", message=error)
            room_state_cache: _RoomStateCache = {}
            in_scope = None
            if await _is_room_scoped(context, room_state_cache=room_state_cache):
                current_room = resolve_room_id(context.room_id or "", context.runtime_paths)
                owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
                in_scope = partial(_trigger_in_room_scope, context, current_room, owner_ids)
                if action in {"watch_room", "watch_thread", "watch_pr", "watch_script", "subscribe_event", "create"}:
                    args = _scoped_creation_args(context, args, current_room)
            return await handlers[action](self, context, args, _TriggerCall(context, room_state_cache, in_scope))
        except OAuthConnectionRequired as exc:
            return self._payload("error", **oauth_connection_required_payload(exc))
        except _TOOL_ERRORS as exc:
            return self._payload("error", message=str(exc))

    @tool(offer_background_after=False, offer_output_path=True, read_only=True)
    async def triggers_read(
        self,
        action: Literal["list", "history", "test"],
        trigger_id: str | None = None,
        include_disabled: bool | None = None,
        limit: int | None = None,
        text: str | None = None,
        actor: str | None = None,
        kind: str | None = None,
        sample_data: dict[str, Any] | None = None,
    ) -> str:
        """Inspect triggers, recent firing history, or dry-run a trigger.

        In shared rooms, read only your own triggers for the current room and agent.
        Actions (pass only parameters for the chosen action):
        - `list`: list triggers (optional `include_disabled`, default true). Outside shared rooms, also list authorized
          `event_sources` and your own `unreadable_trigger_ids` (which can only be deleted).
        - `history`: recent firings (optional `trigger_id`, `limit` 1..100 default 20).
        - `test`: dry-run matching/triage for `trigger_id` with sample `text`, `actor`, `kind`, `sample_data`.
        """
        args: _TriggerParams = {key: value for key, value in locals().items() if key not in {"self", "action"}}
        return await self._dispatch(
            "triggers_read",
            action,
            args,
            allowed_by_action=_READ_ALLOWED_PARAMS,
            handlers=self._READ_HANDLERS,
            sibling=("triggers_write", _WRITE_ALLOWED_PARAMS),
        )

    @tool(
        offer_background_after=False,
        offer_output_path=False,
        required_capability=lambda args: (
            (AUTOMATION_WRITE_CAPABILITY, SCRIPT_CHECK_WRITE_CAPABILITY)
            if is_script_check_write(args)
            else AUTOMATION_WRITE_CAPABILITY
        ),
        capability_verifier=_verify_watch_pr_restriction,
        capability_error_formatter=lambda message: custom_tool_payload("triggers", "error", message=message),
    )
    async def triggers_write(
        self,
        action: Literal[
            "watch_room",
            "watch_thread",
            "watch_pr",
            "watch_script",
            "subscribe_event",
            "create",
            "update",
            "set_enabled",
            "delete",
            "rotate_key",
        ],
        trigger_id: str | None = None,
        prompt: str | None = None,
        description: str | None = None,
        room_id: str | None = None,
        thread_id: str | None = None,
        senders: list[str] | None = None,
        pattern: str | None = None,
        include_bots: bool | None = None,
        tag: str | None = None,
        transition: Literal["added", "removed"] | None = None,
        repo: str | None = None,
        number: int | None = None,
        events: list[GitHubPREventType] | None = None,
        ignore_actors: list[str] | None = None,
        auto_disable_on_close: bool | None = None,
        poll_interval_seconds: int | None = None,
        source: str | None = None,
        path: str | None = None,
        source_id: str | None = None,
        kind: str | None = None,
        match: dict[str, str | bool | int | list[str]] | None = None,
        triage_instructions: str | None = None,
        triage_judgment: str | None = None,
        triage_threshold: float | None = None,
        target_agent: str | None = None,
        target_room_id: str | None = None,
        target_thread_id: str | None = None,
        new_thread: bool | None = None,
        thread_key: str | None = None,
        reopen_on_fire: bool | None = None,
        silent: bool | None = None,
        draft_only: bool | None = None,
        once: bool | None = None,
        max_fires_per_hour: int | None = None,
        cooldown_seconds: int | None = None,
        expires_in_hours: float | None = None,
        enabled: bool | None = None,
        public_key: str | None = None,
        key_id: str | None = None,
        allowed_kinds: list[str] | None = None,
        replay_window_seconds: int | None = None,
        max_body_bytes: int | None = None,
        heartbeat_interval_seconds: StrictInt | None = None,
    ) -> str:
        """Manage reactive triggers and Ed25519 webhooks (`/api/triggers/{trigger_id}`).

        In shared rooms, manage only your own triggers for the current room and agent. Omit `trigger_id` on creation;
        the server generates it.
        Pass only parameters for the chosen action:
        - `watch_room` (`prompt`): messages (`room_id`, `thread_id`, `senders`, case-insensitive regex `pattern`, `include_bots`=False, never self; `once`=False).
        - `watch_thread` (`prompt`): tag transition (`room_id`, `thread_id`, `tag`='resolved', `transition`='added', `once`=True).
        - `watch_pr` (`repo` 'owner/repo' or GitHub repository URL, PR `number`): open GitHub PR and Check Runs (`events`, `ignore_actors`, `include_bots`=False, `auto_disable_on_close`=True, `reopen_on_fire`=True, `expires_in_hours`=720, `poll_interval_seconds`).
        - `watch_script` (`prompt`, Python `source` or workspace `.py` `path`): `def check():` uses `tool(toolkit, function, **kwargs)` or `tool('toolkit.function', **kwargs)` and dict-like `state` (`state[k] = v`; in Monty, use `state.keys()` for iteration, size, or emptiness, `state.copy()` instead of `dict(state)`, and `state.pop(...)` instead of `del`), returns `None` or a JSON dict to wake (`poll_interval_seconds`=300, `once`=False). All dicts reserve optional string/`None` keys `title`, `summary`, `text`, `actor`, `dedupe_key` (non-blank if set). Without extra keys, unwrap optional `data` (dict or `None` for empty data); otherwise keep `data` and extras in `event.data`. Tools may return JSON strings; `json` is pre-imported.
        - `subscribe_event` (`source_id`, listed by `triggers_read` outside shared rooms, `kind`, `prompt`): `match` exact `event.data` dot-paths; source defaults apply, `once=True` for one notification.
        - `create` (`public_key`, and `trigger_id` outside shared rooms): raw base64/OpenSSH/PEM; `key_id`='default', `allowed_kinds`, `replay_window_seconds`, `max_body_bytes`, `heartbeat_interval_seconds` (30-604800; send `trigger.heartbeat` once per interval, not per poll).
        For polling, prefer `watch_script`; use `create` only for senders that can't run inside MindRoom.
        Before reporting success, have the real watcher process send a test delivery, not your shell.
        - `update` (`trigger_id`, owner only): patch reactive rule (`enabled` supported; `''` clears `pattern`/`triage_instructions`, `[]` clears `senders`) or direct `heartbeat_interval_seconds` (`0` clears); either can update `silent`, `draft_only`, or `reopen_on_fire`. For `watch_script`, pass `source` or `path` to replace code in place from a human turn in the source room with the executing agent.
        - `set_enabled` (`trigger_id`, `enabled`=False), `delete` (`trigger_id`), `rotate_key` (`trigger_id`, `public_key`, optional `key_id`).

        Reactive IDs auto-generate; `room_id`, `target_room_id`, and `target_agent` default to current. `target_thread_id` defaults to current thread in current room (same-room `watch_room`: `'origin'`); `'room'` means main timeline. `new_thread=True` starts a thread (group via `thread_key`); `reopen_on_fire` clears `resolved`.
        `silent=True` wakes without a chat message; `NO_REPLY` suppresses visible output only in this mode. It cannot be combined with `new_thread=True`: use `target_thread_id="room"` or a fixed thread.
        `draft_only=True` disables all tools for the wake. It requires a visible wake and defaults `reopen_on_fire=True`. `watch_pr` defaults to draft-only when polling, not with a configured webhook. A silent polled PR watch requires explicit `draft_only=False`.
        Limits: `once`, `max_fires_per_hour` (10), `cooldown_seconds` (0), `expires_in_hours` (<=8760).
        Tool-less triage: `triage_instructions`, `triage_judgment` (alias in `judgments`; omit on create or pass `''` to use `judgments.default`), `triage_threshold` (0..1; default 0.8).
        """
        args: _TriggerParams = {key: value for key, value in locals().items() if key not in {"self", "action"}}
        return await self._dispatch(
            "triggers_write",
            action,
            args,
            allowed_by_action=_WRITE_ALLOWED_PARAMS,
            handlers=self._WRITE_HANDLERS,
            sibling=("triggers_read", _READ_ALLOWED_PARAMS),
        )

    async def _watch_room(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_prompt = _require_non_empty_arg(args["prompt"], "prompt", "watch_room")
        policy = self._require_reactive_policy(context)
        now = time.time()
        common = self._validate_reactive_common(context, args, policy=policy, now=now)
        resolved_watch_room_id = await self._resolve_watched_room(
            context,
            room_id=args["room_id"],
            preferred_agent=args["target_agent"] or context.agent_name,
            room_state_cache=call.room_state_cache,
        )
        resolved_watch_thread_id = (
            await explicit_thread_root(context, room_id=resolved_watch_room_id, thread_id=args["thread_id"])
            if args["thread_id"] is not None
            else None
        )
        target = await self._resolve_reactive_target(
            context,
            args,
            prompt=resolved_prompt,
            room_state_cache=call.room_state_cache,
            default_thread_id=lambda dest_room: "origin" if dest_room == resolved_watch_room_id else None,
            allow_origin=True,
        )
        source = RoomMessageSourceSpec(
            room_id=resolved_watch_room_id,
            thread_id=resolved_watch_thread_id,
            senders=list(args["senders"] or ()),
            pattern=args["pattern"],
            include_bots=False if args["include_bots"] is None else args["include_bots"],
        )
        initial_cursor = await _read_initial_room_cursor(
            context,
            room_id=resolved_watch_room_id,
            preferred_agent=target.agent,
            now=now,
        )
        created = await self._create_reactive_rule(
            context,
            args,
            policy=policy,
            common=common,
            source=source,
            target=target,
            default_once=False,
            now=now,
            initial_cursor=initial_cursor,
        )
        return self._payload("ok", action="watch_room", trigger=self._reactive_record_payload(created, now=now))

    async def _watch_thread(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_prompt = _require_non_empty_arg(args["prompt"], "prompt", "watch_thread")
        policy = self._require_reactive_policy(context)
        now = time.time()
        common = self._validate_reactive_common(context, args, policy=policy, now=now, allow_triage=False)
        normalized_tag = _normalize_watch_thread_tag("resolved" if args["tag"] is None else args["tag"])
        resolved_transition: Literal["added", "removed"] = "added" if args["transition"] is None else args["transition"]
        resolved_watch_room_id = await self._resolve_watched_room(
            context,
            room_id=args["room_id"],
            preferred_agent=args["target_agent"] or context.agent_name,
            room_state_cache=call.room_state_cache,
        )
        current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
        raw_watch_thread_id = args["thread_id"]
        if raw_watch_thread_id is None and resolved_watch_room_id == current_room_id:
            raw_watch_thread_id = context.resolved_thread_id or context.thread_id
        if raw_watch_thread_id is None or not raw_watch_thread_id.strip():
            msg = "thread_id is required for watch_thread when not called inside a thread in the watched room."
            raise ValueError(msg)
        resolved_watch_thread_id = await explicit_thread_root(
            context,
            room_id=resolved_watch_room_id,
            thread_id=raw_watch_thread_id,
        )
        target = await self._resolve_reactive_target(
            context,
            args,
            prompt=resolved_prompt,
            room_state_cache=call.room_state_cache,
        )
        source = ThreadTagSourceSpec(
            room_id=resolved_watch_room_id,
            thread_id=resolved_watch_thread_id,
            tag=normalized_tag,
            transition=resolved_transition,
        )
        tag_present = await _read_thread_tag_present(context, source, preferred_agent=target.agent)
        initial_checkpoint = ThreadCheckpoint(tag_present=tag_present, state_event_id=None, updated_at=now)
        already_in_state = (source.transition == "added" and tag_present) or (
            source.transition == "removed" and not tag_present
        )
        created = await self._create_reactive_rule(
            context,
            args,
            policy=policy,
            common=common,
            source=source,
            target=target,
            default_once=True,
            now=now,
            initial_checkpoint=initial_checkpoint,
        )
        extra: dict[str, object] = {"already_in_state": already_in_state}
        if already_in_state:
            extra["note"] = "Thread already has this state; trigger will fire only on a future transition."
        return self._payload(
            "ok",
            action="watch_thread",
            trigger=self._reactive_record_payload(created, now=now),
            **extra,
        )

    async def _watch_pr(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_repo = _require_non_empty_arg(args["repo"], "repo", "watch_pr")
        raw_number = args["number"]
        if raw_number is None:
            msg = "number is required for action='watch_pr'."
            raise ValueError(msg)
        if isinstance(raw_number, bool) or not isinstance(raw_number, int) or raw_number < 1:
            msg = "number must be a positive integer for action='watch_pr'."
            raise ValueError(msg)
        pol, now = self._require_reactive_policy(context), time.time()
        tid = _validate_optional_trigger_id(args["trigger_id"])
        raw_expires = _DEFAULT_PR_WATCH_HOURS if args["expires_in_hours"] is None else args["expires_in_hours"]
        exp = _validate_expires_in_hours(raw_expires, now=now)
        src = _build_github_pr_source_spec(args, repo=resolved_repo, number=raw_number, policy=pol)
        webhook_lookup = (context.requester_id, src.repo, src.events, context.config, context.runtime_paths)
        wh_id = ghpr.find_covering_github_webhook_source(*webhook_lookup)
        src = src.model_copy(update={"webhook_source_id": wh_id})
        draft_only = (wh_id is None) if args["draft_only"] is None else args["draft_only"]
        review = (
            "Draft recommended replies or next steps for human confirmation without taking external action."
            if draft_only
            else "Take action only if already explicitly authorized for that action; otherwise ask for confirmation first."
        )
        p_def = (
            f"GitHub PR {src.repo}#{src.number} had new activity. Summarize the update from the event data. {review}"
        )
        p_text = p_def if args["prompt"] is None else _require_non_empty_arg(args["prompt"], "prompt", "watch_pr")
        desc = f"Watch PR {src.repo}#{src.number}" if args["description"] is None else args["description"]
        ta: dict[str, Any] = {
            **args,
            "thread_key": None,
            "draft_only": draft_only,
            "reopen_on_fire": True if args["reopen_on_fire"] is None else args["reopen_on_fire"],
            "description": desc,
        }
        target = await self._resolve_reactive_target(context, ta, prompt=p_text, room_state_cache=call.room_state_cache)
        verify_before_create = None
        if context.turn_restrictions.denies(AUTOMATION_WRITE_CAPABILITY):
            verify_before_create = partial(_require_watch_pr_commit_scope, {"action": "watch_pr", **args}, target)
            verify_before_create()
        fallback_hint = None
        if wh_id is None:
            if not call.scoped:
                fallback_hint = ghpr.missing_github_webhook_coverage_hint(*webhook_lookup)
            if not pol.github_pr_polling_enabled:
                msg = f"GitHub PR polling is disabled and no webhook source covers {src.repo}."
                raise ReactiveTriggerStoreError(f"{msg} {fallback_hint}" if fallback_hint is not None else msg)
        seeded = await ghpr.seed_github_pr_watch(
            src.repo,
            src.number,
            src.events,
            owner_user_id=context.requester_id,
            config=context.config,
            runtime_paths=context.runtime_paths,
            poll_interval_seconds=src.poll_interval_seconds,
            webhook_source_id=wh_id,
            now=now,
        )
        created = await self._create_reactive_rule(
            context,
            ta,
            policy=pol,
            common=(tid, None, exp, min(10, pol.max_fires_per_hour), 0),
            source=src,
            target=target,
            default_once=False,
            now=now,
            initial_github_pr_checkpoint=seeded.checkpoint,
            max_github_pr_per_owner=pol.max_github_pr_watches_per_owner,
            verify_before_create=verify_before_create,
        )
        cp = seeded.checkpoint
        return self._payload(
            "ok",
            action="watch_pr",
            trigger=self._reactive_record_payload(created, now=now),
            delivery_mode="webhook" if wh_id is not None else "poll",
            webhook_source_id=wh_id,
            auth_mode=seeded.auth_mode,
            pr_state=cp.pr_state,
            head_sha=cp.head_sha,
            **({"webhook_fallback_hint": fallback_hint} if fallback_hint is not None else {}),
            **({"ci": seeded.ci} if seeded.ci is not None else {}),
            **({"note": seeded.note} if seeded.note is not None else {}),
        )

    async def _watch_script(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_prompt = _require_non_empty_arg(args["prompt"], "prompt", "watch_script")
        policy = self._require_reactive_policy(context)
        script_manager = _require_script_check_authoring(context)
        now = time.time()
        common = self._validate_reactive_common(context, args, policy=policy, now=now)
        poll_s = clamp_script_check_poll_interval(
            args["poll_interval_seconds"],
            min_seconds=policy.min_script_check_poll_interval_seconds,
        )
        source_text, digest, runtime = await resolve_script_check_source(
            context.config,
            context.runtime_paths,
            context.agent_name,
            partial(script_manager.resolve_source, context, source=args["source"], path=args["path"]),
        )
        current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
        current_thread_id = context.resolved_thread_id or context.thread_id
        target = await self._resolve_reactive_target(
            context,
            args,
            prompt=resolved_prompt,
            room_state_cache=call.room_state_cache,
            default_thread_id=lambda dest_room: current_thread_id if dest_room == current_room_id else None,
            allow_origin=False,
        )
        source_spec = ScriptCheckSourceSpec(
            agent=context.agent_name,
            room_id=current_room_id,
            source_digest=digest,
            runtime=runtime,
            poll_interval_seconds=poll_s,
        )
        identity_json = {**serialize_tool_execution_identity(context.execution_identity), "room_id": current_room_id}
        checkpoint = ScriptCheckCheckpoint(
            revision=1,
            source_utf8=source_text,
            identity_json=identity_json,
            state={},
            next_poll_at=now,
            updated_at=now,
        )
        created = await self._create_reactive_rule(
            context,
            args,
            policy=policy,
            common=common,
            source=source_spec,
            target=target,
            default_once=False,
            now=now,
            initial_script_check_checkpoint=checkpoint,
            max_script_check_per_owner=policy.max_script_checks_per_owner,
        )
        return self._payload("ok", action="watch_script", trigger=self._reactive_record_payload(created, now=now))

    async def _subscribe_event(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_source_id = _require_non_empty_arg(args["source_id"], "source_id", "subscribe_event")
        resolved_kind = _require_non_empty_arg(args["kind"], "kind", "subscribe_event")
        resolved_prompt = _require_non_empty_arg(args["prompt"], "prompt", "subscribe_event")
        policy = self._require_reactive_policy(context)
        now = time.time()
        current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
        match = dict(args["match"]) if args["match"] is not None else {}
        room_scoped = call.scoped
        source_config, registered = _resolve_event_source(context, resolved_source_id, room_scoped=room_scoped)
        descriptor = (
            await _describe_subscription_source(
                registered,
                await _build_event_source_context(
                    context,
                    owner_user_id=context.requester_id,
                    target_room_id=current_room_id if room_scoped else None,
                    target_agent=context.agent_name if room_scoped else None,
                    read_calling_state=room_scoped,
                    room_state_cache=call.room_state_cache,
                ),
                room_scoped=room_scoped,
            )
            if source_config is None and registered is not None
            else None
        )
        available = (
            is_source_subscriber_allowed(source_config, context.requester_id, context.config, context.runtime_paths)
            if source_config is not None
            else descriptor is not None
        )
        if not available:
            msg = (
                f"Event source {resolved_source_id!r} is unavailable."
                if room_scoped
                else await _unavailable_event_source_message(context, resolved_source_id)
            )
            raise ValueError(msg)

        default_max_fires = (
            min(descriptor.default_max_fires_per_hour, policy.max_fires_per_hour)
            if descriptor is not None and descriptor.default_max_fires_per_hour is not None
            else _DEFAULT_MAX_FIRES_PER_HOUR
        )
        common = self._validate_reactive_common(
            context,
            args,
            policy=policy,
            now=now,
            default_max_fires_per_hour=default_max_fires,
        )
        if source_config is not None:
            source_spec = ExternalEventSourceSpec(
                source_id=resolved_source_id,
                kind=resolved_kind,
                match=match,
                source_origin="yaml",
            )
            validate_subscription_against_source(source_config, kind=source_spec.kind, match=source_spec.match)
        target = await self._resolve_reactive_target(
            context,
            args,
            prompt=resolved_prompt,
            defaults=descriptor,
            room_state_cache=call.room_state_cache,
        )
        if source_config is None:
            assert registered is not None
            assert descriptor is not None
            validated = await registered.validate_subscription(
                await _build_event_source_context(
                    context,
                    owner_user_id=context.requester_id,
                    target_room_id=target.room_id,
                    target_agent=target.agent,
                    read_calling_state=target.room_id == current_room_id,
                    room_state_cache=call.room_state_cache,
                ),
                kind=resolved_kind,
                match=match,
                existing_binding=None,
            )
            try:
                source_spec = ExternalEventSourceSpec(
                    source_id=resolved_source_id,
                    kind=validated.kind,
                    match=validated.match,
                    binding=validated.binding,
                    source_origin="registered",
                    private_room_only=_private_room_only(registered=registered, descriptor=descriptor),
                )
            except ValidationError as exc:
                if any(err.get("loc", (None,))[0] == "binding" for err in exc.errors()):
                    logger.warning(
                        "Event source returned an invalid subscription binding",
                        source_id=resolved_source_id,
                        exc_info=True,
                    )
                    msg = f"Event source {resolved_source_id!r} returned an invalid subscription binding."
                    raise ValueError(msg) from None
                raise

        created = await self._create_reactive_rule(
            context,
            args,
            policy=policy,
            common=common,
            source=source_spec,
            target=target,
            default_once=True if descriptor is None else descriptor.default_once,
            now=now,
        )
        return self._payload("ok", action="subscribe_event", trigger=self._reactive_record_payload(created, now=now))

    async def _create_trigger(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        requested_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "create") if not call.scoped else None
        resolved_public_key = _require_non_empty_arg(args["public_key"], "public_key", "create")
        resolved_key_id = "default" if args["key_id"] is None else args["key_id"]
        interval = _validate_heartbeat_interval(args["heartbeat_interval_seconds"])
        external_store = ExternalTriggerStore(context.runtime_paths)
        target = await self._direct_target(context, args)

        def _create_direct() -> ExternalTriggerRecord:
            reactive_store = ReactiveTriggerStore(context.runtime_paths)
            with trigger_id_creation_lock(context.runtime_paths):
                if requested_id is not None and reactive_store.get_trigger_row_identity(requested_id) is not None:
                    msg = f"external trigger already exists: {requested_id}"
                    raise ExternalTriggerStoreError(msg)
                return external_store.create_record(
                    trigger_id=requested_id
                    or _resolve_unique_trigger_id(
                        None,
                        external_store=external_store,
                        reactive_store=reactive_store,
                    ),
                    owner_user_id=context.requester_id,
                    created_by_agent_name=context.agent_name,
                    created_in_room_id=context.room_id,
                    created_in_thread_id=context.resolved_thread_id or context.thread_id,
                    target=target,
                    public_key=resolved_public_key,
                    key_id=resolved_key_id,
                    description="" if args["description"] is None else args["description"],
                    allowed_kinds=args["allowed_kinds"] or (),
                    replay_window_seconds=args["replay_window_seconds"],
                    max_body_bytes=args["max_body_bytes"],
                    heartbeat_interval_seconds=interval,
                    config=context.config,
                )

        record = await run_blocking_until_complete(_create_direct)
        return self._payload(
            "ok",
            action="create",
            trigger=self._record_payload(record),
            endpoint_path=f"/api/triggers/{record.trigger_id}",
            public_key_fingerprint=record.public_key_fingerprint,
        )

    async def _list_triggers(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        now = time.time()
        include_disabled = True if args["include_disabled"] is None else args["include_disabled"]
        owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
        is_admin = not call.scoped and self._is_admin(context)
        visible = call.in_scope or (lambda record: is_admin or record.owner_user_id in owner_ids)

        def _load_records() -> tuple[
            list[ExternalTriggerRecord],
            list[ReactiveTriggerRecord],
            dict[str, ScriptCheckCheckpoint],
            list[str],
        ]:
            reactive_store = ReactiveTriggerStore(context.runtime_paths)
            ext = [
                r
                for r in ExternalTriggerStore(context.runtime_paths).list_records(now=int(now))
                if visible(r) and (include_disabled or r.enabled)
            ]
            reactive = [
                r
                for r in reactive_store.list_triggers(include_disabled=include_disabled)
                if visible(r) and (include_disabled or effective_trigger_state(r, now=now)[0])
            ]
            checkpoints: dict[str, ScriptCheckCheckpoint] = {}
            for r in reactive:
                if r.owner_user_id in owner_ids and isinstance(r.source, ScriptCheckSourceSpec):
                    cp = reactive_store.get_script_check_checkpoint(r.trigger_id, expected_rule_uid=r.rule_uid)
                    if cp is not None:
                        checkpoints[r.trigger_id] = cp
            unreadable_ids = (
                reactive_store.list_unreadable_trigger_ids(owner_user_ids=owner_ids) if not call.scoped else []
            )
            return ext, reactive, checkpoints, unreadable_ids

        external_records, reactive_records, checkpoints, unreadable_ids = await run_blocking_until_complete(
            _load_records,
        )
        external_payloads = [self._record_payload(record) for record in external_records]
        event_sources = _event_sources_registry(context)
        reactive_payloads: list[dict[str, object]] = []
        for record in reactive_records:
            in_scope = await call.allows(record)
            if not in_scope or not can_view_reactive_trigger(record, owner_ids, event_sources=event_sources):
                continue
            payload = self._reactive_record_payload(record, now=now)
            if record.owner_user_id in owner_ids and isinstance(record.source, ScriptCheckSourceSpec):
                health = script_check_health_summary(checkpoints.get(record.trigger_id))
                if health is not None:
                    payload["health"] = health
            if (
                record.owner_user_id in owner_ids
                and (registered := _registered_source_for_rule(context, record)) is not None
            ):
                ctx = await _build_event_source_context(
                    context,
                    owner_user_id=record.owner_user_id,
                    target_room_id=record.target.room_id,
                    target_agent=record.target.agent,
                    room_state_cache=call.room_state_cache,
                )
                payload["paused_reason"] = await delivery_pause_reason(registered, ctx, record)
            reactive_payloads.append(payload)

        return self._payload(
            "ok",
            action="list",
            triggers=[*external_payloads, *reactive_payloads],
            external_triggers=external_payloads,
            reactive_triggers=reactive_payloads,
            event_sources=[] if call.scoped else await _visible_event_sources_payload(context),
            **({"unreadable_trigger_ids": unreadable_ids} if unreadable_ids else {}),
        )

    async def _update_trigger(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_trigger_id = _validate_update_args(args)
        record = await call.load(resolved_trigger_id, reactive_lookup=True)
        interval = args["heartbeat_interval_seconds"]
        if isinstance(record, ExternalTriggerRecord):
            if any(
                args[name] is not None
                for name in _UPDATABLE_FIELDS
                if name not in {"heartbeat_interval_seconds", "silent", "draft_only", "reopen_on_fire"}
            ):
                msg = "Only heartbeat_interval_seconds, silent, draft_only, and reopen_on_fire can be updated on direct triggers."
                raise ValueError(msg)
            interval = _validate_heartbeat_interval(interval, allow_clear=True)
            updated_direct = await run_blocking_until_complete(
                partial(
                    ExternalTriggerStore(context.runtime_paths).update_settings,
                    resolved_trigger_id,
                    heartbeat_interval_seconds=... if interval is None else None if interval == 0 else interval,
                    silent=args["silent"],
                    draft_only=args["draft_only"],
                    reopen_on_fire=args["reopen_on_fire"],
                    actor_user_id=context.requester_id,
                    config=context.config,
                    authorize=call.store_authorizer,
                ),
            )
            return self._payload("ok", action="update", trigger=self._record_payload(updated_direct))

        existing = _require_visible_reactive_record(context, resolved_trigger_id, record)
        if interval is not None:
            msg = "heartbeat_interval_seconds is only supported for direct triggers."
            raise ValueError(msg)
        self._require_reactive_owner_or_admin(context, existing, allow_admin=False)

        now = time.time()
        validated = await _build_updated_reactive_record(context, existing=existing, args=args, now=now, call=call)
        source_text = None
        if has_script_source(args):
            source = validated.source
            assert isinstance(source, ScriptCheckSourceSpec)
            current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
            if context.agent_name != source.agent or current_room_id != source.room_id:
                msg = "Replace script_check code from a turn with the executing agent in its source room."
                raise ValueError(msg)
            script_manager = _require_script_check_authoring(context)
            source_text, digest, runtime = await resolve_script_check_source(
                context.config,
                context.runtime_paths,
                source.agent,
                partial(script_manager.resolve_source, context, source=args["source"], path=args["path"]),
            )
            source = source.model_copy(update={"source_digest": digest, "runtime": runtime})
            validated = validated.model_copy(update={"source": source})
        reenabling = (
            not effective_trigger_state(existing, now=now)[0] and effective_trigger_state(validated, now=now)[0]
        )
        if reenabling and isinstance(validated.source, ScriptCheckSourceSpec):
            _require_script_check_reenable(context, validated.source)
        refreshed_tag_present = await _read_reenable_tag_state(context, existing, enabling=reenabling)

        def _persist() -> ReactiveTriggerRecord:
            reactive_store = ReactiveTriggerStore(context.runtime_paths)
            pol = context.config.triggers
            updated = reactive_store.update_trigger(
                validated,
                expected_rule_uid=existing.rule_uid,
                authorize=(partial(call.authorize, reactive_lookup=True) if call.scoped else None),
                update_enabled=args["enabled"] is not None,
                script_check_source_utf8=source_text,
                refresh_state_on_reenable=True,
                refreshed_tag_present=refreshed_tag_present,
                max_per_owner=pol.max_reactive_triggers_per_owner,
                max_github_pr_per_owner=pol.max_github_pr_watches_per_owner,
                max_script_check_per_owner=pol.max_script_checks_per_owner,
            )
            if updated is None:
                msg = f"Reactive trigger not found: {resolved_trigger_id}"
                raise ReactiveTriggerStoreError(msg)
            return updated

        updated = await run_blocking_until_complete(_persist)
        self._notify_reactive_service(context)
        return self._payload("ok", action="update", trigger=self._reactive_record_payload(updated, now=now))

    async def _set_enabled(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_trigger_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "set_enabled")
        target_enabled = False if args["enabled"] is None else args["enabled"]
        refreshed_tag_present: bool | None = None
        if target_enabled or call.scoped:
            record = await call.load(resolved_trigger_id)
            if target_enabled and isinstance(record, ReactiveTriggerRecord):
                self._require_reactive_owner_or_admin(context, record)
                if record.expires_at is not None and time.time() >= record.expires_at:
                    raise ReactiveTriggerLimitError(EXPIRED_TRIGGER_REENABLE_ERROR)
                if not record.enabled:
                    if isinstance(record.source, ScriptCheckSourceSpec):
                        _require_script_check_reenable(context, record.source)
                    refreshed_tag_present = await _read_reenable_tag_state(context, record, enabling=True)
        updated = await run_blocking_until_complete(
            partial(
                set_trigger_enabled_sync,
                context.runtime_paths,
                context.config,
                resolved_trigger_id,
                enabled=target_enabled,
                actor_user_id=context.requester_id,
                refreshed_tag_present=refreshed_tag_present,
                authorize_reactive=call.store_authorizer or partial(self._require_reactive_owner_or_admin, context),
                authorize_external=call.store_authorizer,
            ),
        )
        if isinstance(updated, ExternalTriggerRecord):
            return self._payload("ok", action="set_enabled", trigger=self._record_payload(updated))
        if target_enabled:
            self._notify_reactive_service(context)
        return self._payload(
            "ok",
            action="set_enabled",
            trigger=self._reactive_record_payload(updated, now=time.time()),
        )

    async def _delete_trigger(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_trigger_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "delete")
        if call.scoped:
            await call.load(resolved_trigger_id)

        def _authorize_unreadable_owner(owner_user_id: str) -> None:
            # Without the spec, we cannot tell whether the trigger is private.
            if not is_trigger_owner(
                context.requester_id,
                owner_user_id,
                context.config,
                context.runtime_paths,
            ):
                msg = f"external trigger not found: {resolved_trigger_id}"
                raise ReactiveTriggerStoreError(msg)

        await run_blocking_until_complete(
            partial(
                delete_trigger_sync,
                context.runtime_paths,
                context.config,
                resolved_trigger_id,
                actor_user_id=context.requester_id,
                authorize_reactive=call.store_authorizer or partial(self._require_reactive_owner_or_admin, context),
                authorize_external=call.store_authorizer,
                authorize_unreadable_owner=_authorize_unreadable_owner if not call.scoped else None,
            ),
        )
        return self._payload("ok", action="delete", trigger_id=resolved_trigger_id)

    async def _rotate_key(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_trigger_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "rotate_key")
        resolved_public_key = _require_non_empty_arg(args["public_key"], "public_key", "rotate_key")
        resolved_key_id = "default" if args["key_id"] is None else args["key_id"]

        existing = await call.load(resolved_trigger_id)

        def _rotate() -> str:
            if isinstance(existing, ReactiveTriggerRecord) and can_view_reactive_trigger(
                existing,
                equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths),
                event_sources=_event_sources_registry(context),
            ):
                msg = "Key rotation applies only to direct signed external triggers."
                raise ExternalTriggerStoreError(msg)
            record = ExternalTriggerStore(context.runtime_paths).rotate_key(
                resolved_trigger_id,
                public_key=resolved_public_key,
                key_id=resolved_key_id,
                actor_user_id=context.requester_id,
                config=context.config,
                authorize=call.store_authorizer,
            )
            return self._payload(
                "ok",
                action="rotate_key",
                trigger=self._record_payload(record),
                public_key_fingerprint=record.public_key_fingerprint,
            )

        return await run_blocking_until_complete(_rotate)

    async def _history(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        raw_limit = args["limit"]
        if raw_limit is None:
            clamped_limit = _DEFAULT_HISTORY_LIMIT
        elif isinstance(raw_limit, bool):
            msg = "limit must be an integer."
            raise ValueError(msg)
        else:
            clamped_limit = max(1, min(raw_limit, _MAX_HISTORY_LIMIT))

        reactive_store = await run_blocking_until_complete(ReactiveTriggerStore, context.runtime_paths)
        owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
        is_admin = not call.scoped and self._is_admin(context)
        room_access_cache: dict[str, bool] = {}
        room_state_cache = call.room_state_cache

        record: ReactiveTriggerRecord | None = None
        if args["trigger_id"] is not None:
            stripped_id = args["trigger_id"].strip()
            if not stripped_id:
                msg = "trigger_id must be a non-empty string when provided."
                raise ValueError(msg)
            record = await _load_reactive_or_error(
                context,
                stripped_id,
                call,
                direct_error="Firing history is only available for reactive triggers.",
            )
            self._require_reactive_owner_or_admin(context, record, verb="viewed")
            if not is_admin and not await self._has_source_access_for_history(
                context,
                record,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
            ):
                msg = f"You no longer have access to the source for trigger {record.trigger_id}."
                raise ReactiveTriggerStoreError(msg)

        if is_admin:
            serialized = await self._list_admin_history(
                context,
                reactive_store,
                owner_ids=owner_ids,
                limit=clamped_limit,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
                trigger_record=record,
            )
        else:
            firings = await self._list_owner_history(
                context,
                reactive_store,
                call=call,
                owner_ids=owner_ids,
                limit=clamped_limit,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
                trigger_record=record,
            )
            serialized = [_firing_summary_payload(firing) for firing in firings]

        return self._payload("ok", action="history", firings=serialized, count=len(serialized))

    async def _list_admin_history(
        self,
        context: ToolRuntimeContext,
        reactive_store: ReactiveTriggerStore,
        *,
        owner_ids: set[str],
        limit: int,
        room_access_cache: dict[str, bool],
        room_state_cache: _RoomStateCache,
        trigger_record: ReactiveTriggerRecord | None = None,
    ) -> list[dict[str, object]]:
        if trigger_record is not None:
            visible_rules = {trigger_record.trigger_id: trigger_record}
        else:
            all_rules = await run_blocking_until_complete(partial(reactive_store.list_triggers, include_disabled=True))
            event_sources = _event_sources_registry(context)
            visible_rules = {
                rule.trigger_id: rule
                for rule in all_rules
                if can_view_reactive_trigger(rule, owner_ids, event_sources=event_sources)
            }
            if not visible_rules:
                return []
        firings = await run_blocking_until_complete(
            partial(reactive_store.list_firings, trigger_ids=visible_rules, limit=limit),
        )
        firings = [
            firing
            for firing in firings
            if (rule := visible_rules.get(firing.trigger_id)) is not None and firing.rule_uid == rule.rule_uid
        ]
        allowed_owned_rules = {
            rule.trigger_id: rule
            for trigger_id in {firing.trigger_id for firing in firings}
            if (rule := visible_rules[trigger_id]).owner_user_id in owner_ids
            and await self._has_source_access_for_history(
                context,
                rule,
                room_access_cache=room_access_cache,
                room_state_cache=room_state_cache,
            )
        }
        return [
            _firing_summary_payload(
                firing,
                include_event=(
                    (owned_rule := allowed_owned_rules.get(firing.trigger_id)) is not None
                    and await self._firing_allowed_for_history(
                        context,
                        owned_rule,
                        firing,
                        room_state_cache=room_state_cache,
                    )
                ),
            )
            for firing in firings
        ]

    async def _list_owner_history(
        self,
        context: ToolRuntimeContext,
        reactive_store: ReactiveTriggerStore,
        *,
        owner_ids: set[str],
        limit: int,
        room_access_cache: dict[str, bool],
        room_state_cache: _RoomStateCache,
        trigger_record: ReactiveTriggerRecord | None = None,
        call: _TriggerCall,
    ) -> list[FiringRecord]:
        query_owner_ids = None if trigger_record is not None else owner_ids
        if trigger_record is not None:
            allowed_rules = {trigger_record.trigger_id: trigger_record}
        else:
            candidate_rules = await run_blocking_until_complete(
                partial(reactive_store.list_triggers_with_firings, owner_user_ids=owner_ids),
            )
            allowed_rules = {
                candidate.trigger_id: candidate
                for candidate in candidate_rules
                if await call.allows(candidate)
                and await self._has_source_access_for_history(
                    context,
                    candidate,
                    room_access_cache=room_access_cache,
                    room_state_cache=room_state_cache,
                )
            }
            if not allowed_rules:
                return []

        batch_size = max(limit, 50)
        visible: list[FiringRecord] = []
        before_id: int | None = None
        while len(visible) < limit:
            batch = await run_blocking_until_complete(
                partial(
                    reactive_store.list_firings,
                    trigger_ids=allowed_rules,
                    owner_user_ids=query_owner_ids,
                    before_id=before_id,
                    limit=batch_size,
                ),
            )
            for firing in batch:
                rule = allowed_rules.get(firing.trigger_id)
                if rule is not None and await self._firing_allowed_for_history(
                    context,
                    rule,
                    firing,
                    room_state_cache=room_state_cache,
                ):
                    visible.append(firing)
                    if len(visible) >= limit:
                        break
            if len(batch) < batch_size:
                break
            before_id = batch[-1].id
        return visible

    async def _test_trigger(self, context: ToolRuntimeContext, args: _TriggerParams, call: _TriggerCall) -> str:
        resolved_trigger_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "test")
        if args["sample_data"] is not None and not isinstance(args["sample_data"], dict):
            msg = "sample_data must be a JSON object."
            raise ValueError(msg)

        rule = await _load_reactive_or_error(
            context,
            resolved_trigger_id,
            call,
            direct_error="Dry-run testing is only supported for reactive triggers.",
        )
        self._require_reactive_owner_or_admin(context, rule, verb="tested")

        now = time.time()
        event, matched, skip_note = _build_dry_run_event_and_match(context, rule=rule, args=args, now=now)

        triage_decision: bool | None = None
        triage_reason: str | None = None
        if matched and rule.triage is not None:
            outcome = await evaluate_triage(rule, event, config=context.config, runtime_paths=context.runtime_paths)
            triage_decision = outcome.act
            triage_reason = outcome.reason if outcome.act else (outcome.failure or outcome.reason)

        enabled, disabled_reason = effective_trigger_state(rule, now=now)
        if not enabled:
            would_fire = False
            state = "expired" if disabled_reason == "expired" else "disabled"
            note = f"Dry run only (no state changed or message sent); trigger is currently {state}."
        elif skip_note is not None:
            would_fire = False
            note = skip_note
        else:
            would_fire = matched and (triage_decision is not False)
            if would_fire:
                matched_what = "rule and triage" if rule.triage is not None else "rule"
                note = (
                    f"Dry run matched {matched_what} "
                    "(does not evaluate live policy, sender permissions, cooldown, or rate limits)."
                )
            else:
                note = "Dry run only: no state changed, no rate-limit/once quota consumed, and no Matrix message sent."

        health = None
        if isinstance(rule.source, ScriptCheckSourceSpec):
            note = f"Dry run evaluates triage on sample data without executing the script or mutating state. {note}"
            owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
            if rule.owner_user_id in owner_ids:
                checkpoint = await run_blocking_until_complete(
                    lambda: ReactiveTriggerStore(context.runtime_paths).get_script_check_checkpoint(
                        rule.trigger_id,
                        expected_rule_uid=rule.rule_uid,
                    ),
                )
                health = script_check_health_summary(checkpoint)
        return self._payload(
            "ok",
            action="test",
            trigger_id=rule.trigger_id,
            matched=matched,
            triage_decision=triage_decision,
            triage_reason=triage_reason,
            would_fire=would_fire,
            note=note,
            **({"health": health} if health is not None else {}),
        )

    _READ_HANDLERS: ClassVar[
        dict[str, Callable[[TriggersTools, ToolRuntimeContext, _TriggerParams, _TriggerCall], Awaitable[str]]]
    ] = {
        "list": _list_triggers,
        "history": _history,
        "test": _test_trigger,
    }
    _WRITE_HANDLERS: ClassVar[
        dict[str, Callable[[TriggersTools, ToolRuntimeContext, _TriggerParams, _TriggerCall], Awaitable[str]]]
    ] = {
        "watch_room": _watch_room,
        "watch_thread": _watch_thread,
        "watch_pr": _watch_pr,
        "watch_script": _watch_script,
        "subscribe_event": _subscribe_event,
        "create": _create_trigger,
        "update": _update_trigger,
        "set_enabled": _set_enabled,
        "delete": _delete_trigger,
        "rotate_key": _rotate_key,
    }


def _scoped_creation_args(context: ToolRuntimeContext, args: _TriggerParams, current_room_id: str) -> _TriggerParams:
    if (
        not current_room_id.startswith("!")
        or args["target_agent"] not in (None, context.agent_name)
        or any(
            room and resolve_room_id(room, context.runtime_paths) != current_room_id
            for room in (args["target_room_id"], args["room_id"])
        )
    ):
        msg = "In shared rooms, triggers must stay in the current room and agent."
        raise ExternalTriggerStoreError(msg)
    if args["trigger_id"] is not None:
        # A caller-selected ID in the global namespace could reveal a private trigger by collision.
        msg = "Omit trigger_id when creating a trigger in a shared room; an ID will be generated."
        raise ExternalTriggerStoreError(msg)
    return {**args, "target_room_id": current_room_id, "room_id": current_room_id}


async def _load_reactive_or_error(
    context: ToolRuntimeContext,
    trigger_id: str,
    call: _TriggerCall,
    *,
    direct_error: str,
) -> ReactiveTriggerRecord:
    record = await call.load(trigger_id, reactive_lookup=True)
    if isinstance(record, ExternalTriggerRecord):
        raise ReactiveTriggerStoreError(direct_error)
    return _require_visible_reactive_record(context, trigger_id, record)


def _require_visible_reactive_record(
    context: ToolRuntimeContext,
    trigger_id: str,
    record: ReactiveTriggerRecord | None,
) -> ReactiveTriggerRecord:
    if record is not None and can_view_reactive_trigger(
        record,
        equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths),
        event_sources=_event_sources_registry(context),
    ):
        return record
    msg = f"Reactive trigger not found: {trigger_id}"
    raise ReactiveTriggerStoreError(msg)


def _validate_heartbeat_interval(interval: object, *, allow_clear: bool = False) -> int | None:
    if interval is None:
        return None
    if (
        isinstance(interval, bool)
        or not isinstance(interval, int)
        or not (
            (allow_clear and interval == 0)
            or MIN_HEARTBEAT_INTERVAL_SECONDS <= interval <= MAX_HEARTBEAT_INTERVAL_SECONDS
        )
    ):
        msg = f"heartbeat_interval_seconds must be an integer from {MIN_HEARTBEAT_INTERVAL_SECONDS} to {MAX_HEARTBEAT_INTERVAL_SECONDS}."
        raise ValueError(msg)
    return interval


def _validate_update_args(args: _TriggerParams) -> str:
    resolved_trigger_id = _require_non_empty_arg(args["trigger_id"], "trigger_id", "update")
    if args["source"] is not None and args["path"] is not None:
        msg = "Provide exactly one of source or path."
        raise ValueError(msg)
    if all(args[name] is None for name in _UPDATABLE_FIELDS):
        msg = "Provide at least one field to update."
        raise ValueError(msg)
    return resolved_trigger_id


def _require_non_empty_arg(value: str | None, name: str, action: str) -> str:
    if value is None or not isinstance(value, str) or not value.strip():
        msg = f"{name} is required for action={action!r}."
        raise ValueError(msg)
    return value.strip()


def _normalize_watch_pr_repo(repo: str) -> str:
    """Accept a GitHub HTTPS repository URL as well as an owner/repo slug."""
    prefix = "https://github.com/"
    repo = repo.strip()
    return repo[len(prefix) :].removesuffix("/") if repo.lower().startswith(prefix) else repo


def _build_github_pr_source_spec(
    args: _TriggerParams,
    *,
    repo: str,
    number: int,
    policy: TriggersConfig,
) -> GitHubPRSourceSpec:
    raw_poll = args["poll_interval_seconds"]
    if raw_poll is not None and (isinstance(raw_poll, bool) or not isinstance(raw_poll, int)):
        msg = "poll_interval_seconds must be an integer."
        raise TypeError(msg)
    raw_include_bots = args["include_bots"]
    if raw_include_bots is not None and not isinstance(raw_include_bots, bool):
        msg = "include_bots must be a boolean."
        raise TypeError(msg)
    raw_auto_disable = args["auto_disable_on_close"]
    if raw_auto_disable is not None and not isinstance(raw_auto_disable, bool):
        msg = "auto_disable_on_close must be a boolean."
        raise TypeError(msg)
    raw_p = 300 if raw_poll is None else raw_poll
    poll_s = max(policy.min_github_pr_poll_interval_seconds, min(raw_p, 86400))
    evs: list[GitHubPREventType] = (
        ["activity", "ci", "merge", "close"] if args["events"] is None else list(args["events"])
    )
    return GitHubPRSourceSpec.model_validate(
        {
            "repo": _normalize_watch_pr_repo(repo),
            "number": number,
            "events": evs,
            "ignore_bots": not bool(raw_include_bots),
            "ignore_actors": list(args["ignore_actors"] or ()),
            "auto_disable_on_close": True if raw_auto_disable is None else raw_auto_disable,
            "poll_interval_seconds": poll_s,
        },
    )


def _validate_max_fires_per_hour(max_fires_per_hour: int, *, policy: TriggersConfig) -> None:
    if isinstance(max_fires_per_hour, bool) or max_fires_per_hour < 1:
        msg = "max_fires_per_hour must be an integer of at least 1."
        raise ValueError(msg)
    if max_fires_per_hour > policy.max_fires_per_hour:
        msg = f"max_fires_per_hour ({max_fires_per_hour}) exceeds configured policy cap ({policy.max_fires_per_hour})."
        raise ValueError(msg)


def _validate_cooldown_seconds(cooldown_seconds: int) -> None:
    if isinstance(cooldown_seconds, bool) or cooldown_seconds < 0 or cooldown_seconds > _MAX_COOLDOWN_SECONDS:
        msg = f"cooldown_seconds must be an integer between 0 and {_MAX_COOLDOWN_SECONDS}."
        raise ValueError(msg)


def _validate_expires_in_hours(expires_in_hours: float | None, *, now: float) -> float | None:
    if expires_in_hours is None:
        return None
    if (
        isinstance(expires_in_hours, bool)
        or not math.isfinite(expires_in_hours)
        or expires_in_hours <= 0
        or expires_in_hours > _MAX_EXPIRES_IN_HOURS
    ):
        msg = f"expires_in_hours must be positive, finite, and at most {int(_MAX_EXPIRES_IN_HOURS)}."
        raise ValueError(msg)
    return now + expires_in_hours * 3600.0


async def _check_registered_history_access(
    context: ToolRuntimeContext,
    rule: ReactiveTriggerRecord,
    *,
    event: TriggerEvent | None,
    room_state_cache: _RoomStateCache | None = None,
) -> bool:
    if (registered := _registered_source_for_rule(context, rule)) is None:
        return False
    ctx = await _build_event_source_context(
        context,
        owner_user_id=context.requester_id,
        target_room_id=rule.target.room_id,
        target_agent=rule.target.agent,
        read_calling_state=True,
        room_state_cache=room_state_cache,
    )
    return await registered.check_history_access(ctx, rule=rule, event=event)


def _event_sources_registry(context: ToolRuntimeContext) -> EventSourceRegistry | None:
    return None if context.orchestrator is None else context.orchestrator.reactive_triggers.event_sources


def _registered_source_for_rule(context: ToolRuntimeContext, rule: ReactiveTriggerRecord) -> EventSource | None:
    registry = _event_sources_registry(context)
    return None if registry is None else registry.for_rule(rule)


def _private_room_only(
    *,
    saved: ExternalEventSourceSpec | None = None,
    registered: EventSource | None = None,
    descriptor: EventSourceDescriptor | None = None,
) -> bool:
    return any(source is not None and source.private_room_only for source in (saved, registered, descriptor))


async def _describe_subscription_source(
    registered: EventSource,
    ctx: EventSourceContext,
    *,
    room_scoped: bool,
) -> EventSourceDescriptor | None:
    if room_scoped and _private_room_only(registered=registered):
        return None
    descriptor = await safe_describe_event_source(registered, ctx)
    return None if room_scoped and _private_room_only(descriptor=descriptor) else descriptor


def _resolve_event_source(
    context: ToolRuntimeContext,
    source_id: str,
    *,
    expect_registered: bool = False,
    room_scoped: bool = False,
) -> tuple[ExternalEventSourceConfig | None, EventSource | None]:
    yaml_config = context.config.triggers.event_sources.get(source_id)
    registry = _event_sources_registry(context)
    registered = registry.get(source_id) if registry is not None else None
    conflict = yaml_config is not None and (registered is not None or expect_registered)
    if room_scoped and conflict:
        return None, None
    if conflict:
        msg = (
            f"Event source {source_id!r} conflicts between YAML triggers.event_sources "
            "and a registered EventSource; remove the duplicate YAML event source."
        )
        raise ValueError(msg)
    return yaml_config, registered


async def _build_event_source_context(
    context: ToolRuntimeContext,
    *,
    owner_user_id: str,
    target_room_id: str | None = None,
    target_agent: str | None = None,
    read_calling_state: bool = False,
    room_state_cache: _RoomStateCache | None = None,
) -> EventSourceContext:
    cache = room_state_cache if room_state_cache is not None else {}

    target_client = None
    target_room_state = None
    if target_room_id is not None:
        target_room_id = resolve_room_id(target_room_id, context.runtime_paths)
        target_client = _client_for_room(context, target_room_id, preferred_agent=target_agent)
        target_room_state = await _cached_room_state(target_client, target_room_id, cache)
    calling_room_id = resolve_room_id(context.room_id, context.runtime_paths) if read_calling_state else None
    calling_room_state = (
        await _cached_room_state(
            _client_for_room(context, calling_room_id, preferred_agent=context.agent_name),
            calling_room_id,
            cache,
        )
        if calling_room_id is not None
        else None
    )
    client = target_client or context.client
    return EventSourceContext(
        owner_user_id=owner_user_id,
        config=context.config,
        runtime_paths=context.runtime_paths,
        target_room_id=target_room_id,
        target_agent=target_agent,
        target_room_state=target_room_state,
        calling_room_state=calling_room_state,
        client=client,
        credentials_manager=get_runtime_credentials_manager(context.runtime_paths),
    )


async def _unavailable_event_source_message(context: ToolRuntimeContext, source_id: str) -> str:
    allowed = [str(item["source_id"]) for item in await _visible_event_sources_payload(context)]
    suffix = f"Available event sources: {', '.join(allowed)}" if allowed else "No event sources are available to you."
    return f"Event source {source_id!r} is unavailable. {suffix}"


def _yaml_event_source_entry(source_id: str, cfg: ExternalEventSourceConfig) -> dict[str, object] | None:
    base: dict[str, object] = {"source_id": source_id, "kind": cfg.kind}
    if isinstance(cfg, GitHubEventSourceConfig):
        return base | {"allowed_repos": list(cfg.allowed_repos), "allowed_events": list(cfg.allowed_events)}
    if isinstance(cfg, (Ed25519EventSourceConfig, HmacEventSourceConfig)):
        return base | {"allowed_kinds": list(cfg.allowed_kinds)}
    return None


async def _visible_event_sources_payload(context: ToolRuntimeContext) -> list[dict[str, object]]:
    policy = context.config.triggers
    if not policy.is_reactive_active:
        return []
    registry = _event_sources_registry(context)
    registered_sources = registry.all() if registry is not None else ()
    conflicted = set(policy.event_sources) & {source.source_id for source in registered_sources}
    sources = [
        entry
        for source_id, cfg in sorted(policy.event_sources.items())
        if source_id not in conflicted
        and is_source_subscriber_allowed(cfg, context.requester_id, context.config, context.runtime_paths)
        and (entry := _yaml_event_source_entry(source_id, cfg)) is not None
    ]
    if registered_sources:
        discovery_ctx = await _build_event_source_context(context, owner_user_id=context.requester_id)
        for registered in registered_sources:
            if (
                registered.source_id in conflicted
                or (descriptor := await safe_describe_event_source(registered, discovery_ctx)) is None
            ):
                continue
            sources.append(
                {
                    "source_id": registered.source_id,
                    "kind": "registered",
                    "description": descriptor.description,
                    "allowed_kinds": list(descriptor.allowed_kinds),
                    "match_fields": list(descriptor.match_fields),
                    "example": descriptor.example,
                    "private_room_only": descriptor.private_room_only,
                    "default_once": descriptor.default_once,
                    "default_new_thread": descriptor.default_new_thread,
                    "default_reopen_on_fire": descriptor.default_reopen_on_fire,
                },
            )
    sources.sort(key=lambda item: str(item["source_id"]))
    return sources


def _truncate_preview(text: str | None, limit: int) -> str | None:
    if text is None or len(text) <= limit:
        return text
    return f"{text[: limit - 3]}..."


def _firing_summary_payload(firing: FiringRecord, *, include_event: bool = True) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": firing.id,
        "trigger_id": firing.trigger_id,
        "status": firing.status,
        "triage_reason": firing.triage_reason if include_event else None,
        "matrix_event_id": firing.matrix_event_id,
        "attempt_count": firing.attempt_count,
        "created_at": firing.created_at,
        "updated_at": firing.updated_at,
        "event": None,
    }
    if include_event:
        payload.update(
            dedupe_key=firing.dedupe_key,
            error_message=firing.error_message,
            event={
                "source_type": firing.event.source_type,
                "kind": firing.event.kind,
                "actor": firing.event.actor,
                "event_id": firing.event.event_id,
                "room_id": firing.event.room_id,
                "thread_id": firing.event.thread_id,
                "title": firing.event.title,
                "text": _truncate_preview(firing.event.text, _HISTORY_TEXT_PREVIEW_CHARS),
            },
        )
    return payload


async def _build_updated_reactive_record(
    context: ToolRuntimeContext,
    *,
    existing: ReactiveTriggerRecord,
    args: _TriggerParams,
    now: float,
    call: _TriggerCall,
) -> ReactiveTriggerRecord:
    new_expires_at = (
        existing.expires_at
        if args["expires_in_hours"] is None
        else _validate_expires_in_hours(args["expires_in_hours"], now=now)
    )
    if args["enabled"] is True and new_expires_at is not None and now >= new_expires_at:
        raise ValueError(EXPIRED_TRIGGER_REENABLE_ERROR)
    policy = context.config.triggers
    new_source = await _resolve_updated_source(context, existing=existing, args=args, call=call)
    new_triage = _resolve_updated_triage(context, existing=existing, args=args)
    if args["max_fires_per_hour"] is not None:
        _validate_max_fires_per_hour(args["max_fires_per_hour"], policy=policy)
    if args["cooldown_seconds"] is not None:
        _validate_cooldown_seconds(args["cooldown_seconds"])
    target_updates = {k: args[k] for k in ("prompt", "reopen_on_fire", "silent", "draft_only") if args[k] is not None}
    if args["draft_only"] is True:
        target_updates.setdefault("reopen_on_fire", True)
    new_target = (
        TriggerTargetSpec.model_validate(existing.target.model_dump() | target_updates)
        if target_updates
        else existing.target
    )
    if args["enabled"] is None:
        new_enabled, new_disabled_reason = existing.enabled, existing.disabled_reason
    elif args["enabled"]:
        new_enabled, new_disabled_reason = True, None
    else:
        new_enabled = False
        new_disabled_reason = "pr_closed" if existing.disabled_reason == "pr_closed" else "manual"
    return ReactiveTriggerRecord.model_validate(
        {
            **existing.model_dump(),
            "description": existing.description if args["description"] is None else args["description"],
            "source": new_source.model_dump(),
            "triage": new_triage,
            "target": new_target.model_dump(),
            "enabled": new_enabled,
            "disabled_reason": new_disabled_reason,
            "once": existing.once if args["once"] is None else args["once"],
            "max_fires_per_hour": (
                existing.max_fires_per_hour if args["max_fires_per_hour"] is None else args["max_fires_per_hour"]
            ),
            "cooldown_seconds": (
                existing.cooldown_seconds if args["cooldown_seconds"] is None else args["cooldown_seconds"]
            ),
            "expires_at": new_expires_at,
            "updated_at": now,
        },
    )


def _validate_source_update_field_compatibility(source: TriggerSourceSpec, args: _TriggerParams) -> None:
    if any(args[name] is not None for name in ("pattern", "senders", "include_bots")) and not isinstance(
        source,
        RoomMessageSourceSpec,
    ):
        msg = "pattern, senders, and include_bots are only valid for room_message triggers."
        raise ValueError(msg)
    if args["match"] is not None and not isinstance(source, ExternalEventSourceSpec):
        msg = "match is only valid for external_event triggers."
        raise ValueError(msg)
    if has_script_source(args) and not isinstance(source, ScriptCheckSourceSpec):
        msg = "source or path is only valid for script_check triggers."
        raise ValueError(msg)
    if args["poll_interval_seconds"] is not None and not isinstance(source, ScriptCheckSourceSpec):
        msg = "poll_interval_seconds is only valid for script_check triggers."
        raise ValueError(msg)


async def _resolve_updated_source(
    context: ToolRuntimeContext,
    *,
    existing: ReactiveTriggerRecord,
    args: _TriggerParams,
    call: _TriggerCall,
) -> TriggerSourceSpec:
    _validate_source_update_field_compatibility(existing.source, args)

    policy = context.config.triggers
    if isinstance(existing.source, ScriptCheckSourceSpec) and args["poll_interval_seconds"] is not None:
        poll_s = clamp_script_check_poll_interval(
            args["poll_interval_seconds"],
            min_seconds=policy.min_script_check_poll_interval_seconds,
        )
        return existing.source.model_copy(update={"poll_interval_seconds": poll_s})

    if isinstance(existing.source, RoomMessageSourceSpec):
        new_pattern = (
            existing.source.pattern if args["pattern"] is None else (None if args["pattern"] == "" else args["pattern"])
        )
        new_senders = list(existing.source.senders) if args["senders"] is None else list(args["senders"])
        new_include_bots = existing.source.include_bots if args["include_bots"] is None else args["include_bots"]
        return RoomMessageSourceSpec(
            room_id=existing.source.room_id,
            thread_id=existing.source.thread_id,
            senders=new_senders,
            pattern=new_pattern,
            include_bots=new_include_bots,
        )

    if isinstance(existing.source, ExternalEventSourceSpec) and args["match"] is not None:
        source_id = existing.source.source_id
        unavailable = f"Event source {source_id!r} is unavailable."
        source_config, registered = _resolve_event_source(
            context,
            source_id,
            expect_registered=existing.source.is_registered,
            room_scoped=call.scoped,
        )
        if existing.source.is_registered:
            unavailable_error = (
                _trigger_not_found(existing.trigger_id, reactive_lookup=True)
                if call.scoped
                else ValueError(unavailable)
            )
            if registered is None:
                raise unavailable_error
            ctx = await _build_event_source_context(
                context,
                owner_user_id=existing.owner_user_id,
                target_room_id=existing.target.room_id,
                target_agent=existing.target.agent,
                read_calling_state=call.scoped,
                room_state_cache=call.room_state_cache,
            )
            if call.scoped:
                call.authorize(existing, reactive_lookup=True)
            descriptor = (
                call.cached_source_descriptor(existing.owner_user_id, registered)
                if call.scoped
                else await safe_describe_event_source(registered, ctx)
            )
            if descriptor is None:
                raise unavailable_error
            validated = await registered.validate_subscription(
                ctx,
                kind=existing.source.kind,
                match=dict(args["match"]),
                existing_binding=MappingProxyType(dict(existing.source.binding)),
            )
            return ExternalEventSourceSpec.model_validate(
                existing.source.model_dump()
                | {
                    "match": validated.match,
                    "private_room_only": _private_room_only(
                        saved=existing.source,
                        registered=registered,
                        descriptor=descriptor,
                    ),
                },
            )

        if source_config is None or not is_source_subscriber_allowed(
            source_config,
            context.requester_id,
            context.config,
            context.runtime_paths,
        ):
            raise ValueError(unavailable)
        new_match = dict(args["match"])
        validate_subscription_against_source(source_config, kind=existing.source.kind, match=new_match)
        return ExternalEventSourceSpec.model_validate(existing.source.model_dump() | {"match": new_match})

    return existing.source


def _resolve_updated_triage(
    context: ToolRuntimeContext,
    *,
    existing: ReactiveTriggerRecord,
    args: _TriggerParams,
) -> TriageSpec | None:
    if all(args[name] is None for name in _TRIAGE_PARAMS):
        return existing.triage
    if existing.source.source_type == "thread_tag":
        msg = "Triage is not supported for thread_tag triggers."
        raise ValueError(msg)

    instructions = args["triage_instructions"]
    judgment = args["triage_judgment"]
    threshold = args["triage_threshold"]
    if instructions == "":
        if judgment is not None or threshold is not None:
            msg = "Cannot set triage_judgment or triage_threshold while clearing triage_instructions."
            raise ValueError(msg)
        return None
    if existing.triage is not None:
        if instructions is None:
            instructions = existing.triage.instructions
        if judgment is None:
            judgment = existing.triage.judgment
        if threshold is None:
            threshold = existing.triage.threshold
    return _build_triage_spec(
        context,
        triage_instructions=instructions,
        triage_judgment=judgment,
        triage_threshold=threshold,
    )


def _build_dry_run_event_and_match(
    context: ToolRuntimeContext,
    *,
    rule: ReactiveTriggerRecord,
    args: _TriggerParams,
    now: float,
) -> tuple[TriggerEvent, bool, str | None]:
    extra_data = dict(args["sample_data"]) if args["sample_data"] is not None else {}
    raw_kind = args["kind"]
    if isinstance(rule.source, RoomMessageSourceSpec):
        sample_actor = args["actor"] if args["actor"] is not None else context.requester_id
        raw_thread_id = extra_data.get("thread_id")
        sample_thread_id = (
            raw_thread_id
            if "thread_id" in extra_data and (raw_thread_id is None or isinstance(raw_thread_id, str))
            else rule.source.thread_id
        )
        event = TriggerEvent(
            source_type="room_message",
            source_id=rule.source.room_id,
            kind=raw_kind.strip() if raw_kind and raw_kind.strip() else "room.message",
            event_id="dry_run",
            timestamp=now,
            room_id=rule.source.room_id,
            thread_id=sample_thread_id,
            actor=sample_actor,
            text=args["text"] if args["text"] is not None else "",
            data={"room_id": rule.source.room_id, "sender": sample_actor, **extra_data},
        )
        if sample_actor in managed_entity_user_ids(rule.target.agent, context.config, context.runtime_paths):
            return (
                event,
                False,
                "Dry run only (no state changed or message sent); messages from the target agent or team are always skipped.",
            )
        if not rule.source.include_bots and not is_human_room_trigger_actor(
            sample_actor,
            context.config,
            context.runtime_paths,
            room_id=rule.source.room_id,
        ):
            return (
                event,
                False,
                "Dry run only (no state changed or message sent); bot/non-human messages are skipped when include_bots=False.",
            )
        matched = matches_room_message(
            rule.source,
            event,
            config=context.config,
            runtime_paths=context.runtime_paths,
        )
        return event, matched, None

    if isinstance(rule.source, ExternalEventSourceSpec):
        sample_kind = raw_kind.strip() if raw_kind is not None and raw_kind.strip() else rule.source.kind
        event = TriggerEvent(
            source_type="external_event",
            source_id=rule.source.source_id,
            kind=sample_kind,
            event_id="dry_run",
            timestamp=now,
            actor=args["actor"],
            text=args["text"],
            data=extra_data,
        )
        if rule.source.is_registered:
            if (registered := _registered_source_for_rule(context, rule)) is None:
                msg = f"Registered event source {rule.source.source_id!r} is currently unavailable."
                raise ValueError(msg)
            matched = registered.matches_rule(
                rule,
                event,
                audience=registered.dry_run_audience(rule),
                has_thread_binding=False,
            )
        else:
            matched = matches_external_event(rule.source, event)
        return event, matched, None

    if isinstance(rule.source, (GitHubPRSourceSpec, ScriptCheckSourceSpec)):
        return (
            _dry_run_github_pr(rule.source, args, extra_data, raw_kind, now)
            if isinstance(rule.source, GitHubPRSourceSpec)
            else (
                build_script_check_dry_run_event(
                    rule.trigger_id,
                    actor=args["actor"],
                    text=args["text"],
                    sample_data=extra_data,
                    now=now,
                ),
                True,
                None,
            )
        )

    raw_tag_val = extra_data.get("tag")
    raw_tag = raw_tag_val if isinstance(raw_tag_val, str) else rule.source.tag
    sample_tag = _normalize_watch_thread_tag(raw_tag)
    raw_transition_val = extra_data.get("transition")
    if isinstance(raw_transition_val, str):
        sample_transition = raw_transition_val.strip()
    elif raw_kind and raw_kind.strip().startswith("thread_tag."):
        sample_transition = raw_kind.strip().removeprefix("thread_tag.")
    else:
        sample_transition = rule.source.transition
    raw_thread_val = extra_data.get("thread_id")
    sample_thread_id = raw_thread_val if isinstance(raw_thread_val, str) else rule.source.thread_id
    sample_actor = args["actor"] if args["actor"] is not None else context.requester_id
    event = TriggerEvent(
        source_type="thread_tag",
        source_id=rule.source.room_id,
        kind=raw_kind.strip() if raw_kind and raw_kind.strip() else f"thread_tag.{sample_transition}",
        event_id="dry_run",
        timestamp=now,
        room_id=rule.source.room_id,
        thread_id=sample_thread_id,
        actor=sample_actor,
        text=args["text"],
        data={
            "room_id": rule.source.room_id,
            "thread_id": sample_thread_id,
            "tag": sample_tag,
            "transition": sample_transition,
            **extra_data,
        },
    )
    matched = (
        sample_thread_id == rule.source.thread_id
        and sample_tag.lower() == rule.source.tag.lower()
        and sample_transition == rule.source.transition
    )
    return event, matched, None


def _gh_pr_allowed(ctx: ToolRuntimeContext, owner: str, src: GitHubPRSourceSpec) -> bool:
    fn = ghpr.check_github_pr_source_access
    return fn(owner_user_id=owner, source_spec=src, config=ctx.config, runtime_paths=ctx.runtime_paths) is None


_GH_PR_DRY_RUN_CATEGORIES: dict[str, GitHubPREventType] = {
    "activity": "activity",
    "comment": "activity",
    "review": "activity",
    "review_comment": "activity",
    "review_comments": "activity",
    "ci": "ci",
    "ci_failure": "ci",
    "ci_passing": "ci",
    "merge": "merge",
    "merged": "merge",
    "github_pr.merged": "merge",
    "close": "close",
    "closed": "close",
    "github_pr.closed": "close",
}
_GH_PR_IGNORED_NOTE = "Dry run only (no state changed or message sent); activity from this actor is ignored."


def _dry_run_github_pr(
    src: GitHubPRSourceSpec,
    args: _TriggerParams,
    extra: Mapping[str, Any],
    raw_kind: str | None,
    now: float,
) -> tuple[TriggerEvent, bool, str | None]:
    norm = raw_kind.strip().lower() if isinstance(raw_kind, str) and raw_kind.strip() else None
    explicit_cat = (
        _GH_PR_DRY_RUN_CATEGORIES.get(str(extra["category"]).strip().lower()) if "category" in extra else None
    )
    raw_items = extra.get("items")
    items = [item for item in raw_items if isinstance(item, Mapping)] if isinstance(raw_items, list) else []

    if norm == "github_pr.update":
        ekind = "github_pr.update"
        cat = explicit_cat or next((e for e in src.events if e in {"activity", "ci"}), None)
    else:
        cat = _GH_PR_DRY_RUN_CATEGORIES.get(norm) if norm else (explicit_cat or src.events[0])
        ekind = "github_pr.merged" if cat == "merge" else ("github_pr.closed" if cat == "close" else "github_pr.update")

    data: dict[str, Any] = {"repo": src.repo, "number": src.number, "terminal": ekind != "github_pr.update", **extra}
    event = TriggerEvent.model_validate(
        {
            "source_type": "github_pr",
            "source_id": src.repo.lower(),
            "kind": ekind,
            "data": data,
            "event_id": "dry_run",
            "timestamp": now,
            "actor": args["actor"],
            "title": f"{src.repo}#{src.number}",
            "text": args["text"],
        },
    )
    repo_ok = isinstance(data.get("repo"), str) and data["repo"].lower() == src.repo.lower()
    if not (repo_ok and type(data.get("number")) is int and data["number"] == src.number):
        return event, False, None

    top_actor_type = extra.get("actor_type") if isinstance(extra.get("actor_type"), str) else None
    if norm in {None, "github_pr.update"} and items:
        ignored_activity = False
        for item in items:
            item_type = str(item.get("type") or "").strip().lower()
            item_cat = _GH_PR_DRY_RUN_CATEGORIES.get(item_type, "activity" if item_type else None)
            if item_cat not in src.events:
                continue
            item_actor = item.get("actor") if isinstance(item.get("actor"), str) else args["actor"]
            item_actor_type = item.get("actor_type") if isinstance(item.get("actor_type"), str) else top_actor_type
            if item_cat == "activity" and ghpr.is_ignored_activity_actor(
                src,
                actor=item_actor,
                actor_type=item_actor_type,
            ):
                ignored_activity = True
                continue
            return event, True, None
        return event, False, (_GH_PR_IGNORED_NOTE if ignored_activity else None)

    if cat not in src.events:
        return event, False, None
    if cat == "activity" and ghpr.is_ignored_activity_actor(src, actor=args["actor"], actor_type=top_actor_type):
        return event, False, _GH_PR_IGNORED_NOTE
    return event, True, None


async def _read_thread_tag_present(
    context: ToolRuntimeContext,
    source: ThreadTagSourceSpec,
    *,
    preferred_agent: str,
) -> bool:
    watch_client = _client_for_room(context, source.room_id, preferred_agent=preferred_agent) or context.client
    return await read_thread_tag_present(watch_client, source)


async def _read_reenable_tag_state(
    context: ToolRuntimeContext,
    record: ReactiveTriggerRecord,
    *,
    enabling: bool,
) -> bool | None:
    if not enabling or not isinstance(record.source, ThreadTagSourceSpec):
        return None
    return await _read_thread_tag_present(context, record.source, preferred_agent=record.target.agent)


def _validate_optional_trigger_id(trigger_id: str | None) -> str | None:
    if trigger_id is None:
        return None
    stripped = trigger_id.strip()
    if not stripped or TRIGGER_ID_PATTERN.fullmatch(stripped) is None:
        msg = "trigger_id must match ^[A-Za-z0-9_-]{1,64}$"
        raise ValueError(msg)
    return stripped


def _normalize_watch_thread_tag(tag: str) -> str:
    """Normalize user-provided thread tag names so underscores/case match stored canonical tags."""
    if not isinstance(tag, str):
        msg = "tag must be a non-empty string."
        raise ThreadTagsError(msg)
    return normalize_tag_name(tag.strip().replace("_", "-"))


def _resolve_unique_trigger_id(
    trigger_id: str | None,
    *,
    external_store: ExternalTriggerStore,
    reactive_store: ReactiveTriggerStore,
) -> str:
    if trigger_id is not None:
        stripped = trigger_id.strip()
        if not stripped or TRIGGER_ID_PATTERN.fullmatch(stripped) is None:
            msg = "trigger_id must match ^[A-Za-z0-9_-]{1,64}$"
            raise ValueError(msg)
        if (
            external_store.get_record(stripped) is not None
            or reactive_store.get_trigger_row_identity(stripped) is not None
        ):
            msg = f"Trigger already exists: {stripped}"
            raise ReactiveTriggerDuplicateError(msg)
        return stripped

    for _ in range(10):
        candidate = generate_trigger_id()
        if external_store.get_record(candidate) is None and reactive_store.get_trigger_row_identity(candidate) is None:
            return candidate
    msg = "Failed to generate a unique trigger_id."
    raise ReactiveTriggerStoreError(msg)


def _build_triage_spec(
    context: ToolRuntimeContext,
    *,
    triage_instructions: str | None,
    triage_judgment: str | None,
    triage_threshold: float | None,
) -> TriageSpec | None:
    judgment = None if triage_judgment == "" else triage_judgment
    if triage_instructions is None:
        if judgment is not None or triage_threshold is not None:
            msg = "triage_instructions is required when triage_judgment or triage_threshold is specified."
            raise ValueError(msg)
        return None
    values: dict[str, str | float | None] = {
        "instructions": triage_instructions,
        "judgment": judgment,
    }
    if triage_threshold is not None:
        values["threshold"] = triage_threshold
    spec = TriageSpec.model_validate(values)
    if resolve_judgment(context.config, spec.judgment) is None:
        available = ", ".join(sorted(context.config.judgments)) or "(none)"
        if spec.judgment is None:
            msg = f"No triage_judgment specified and judgments.default is not configured. Available judgment aliases: {available}"
        else:
            msg = f"Unknown triage_judgment {spec.judgment!r}. Available judgment aliases: {available}"
        raise ValueError(msg)
    return spec


def _require_target_room_configured_for_entity(
    context: ToolRuntimeContext,
    *,
    agent_name: str,
    raw_room_id: str,
    resolved_room_id: str,
    current_room_id: str,
) -> None:
    config = context.current_config
    entity_rooms = get_rooms_for_entity(agent_name, config)
    if raw_room_id in entity_rooms or resolved_room_id in entity_rooms:
        return
    configured_entities = configured_routable_entity_names_for_room(
        config,
        resolved_room_id,
        context.runtime_paths,
        room_aliases=(raw_room_id,),
    )
    if agent_name in configured_entities:
        return
    if not configured_entities and _targets_own_dynamic_current_room(
        context,
        config=config,
        agent_name=agent_name,
        resolved_room_id=resolved_room_id,
        current_room_id=current_room_id,
    ):
        return
    msg = f"Target room {resolved_room_id} must already be configured for target entity {agent_name!r}."
    raise ReactiveTriggerStoreError(msg)


def _targets_own_dynamic_current_room(
    context: ToolRuntimeContext,
    *,
    config: Config,
    agent_name: str,
    resolved_room_id: str,
    current_room_id: str,
) -> bool:
    if agent_name != context.agent_name or resolved_room_id != current_room_id:
        return False
    agent_config = config.agents.get(agent_name)
    if agent_config is None:
        return False
    return agent_config.private is not None or config.generated_agent(agent_name) is not None


def _bot_joined_room(bot: AgentBot, room_id: str) -> bool:
    if not getattr(bot, "running", False) or bot.client is None:
        return False
    rooms = getattr(bot.client, "rooms", None)
    return isinstance(rooms, Mapping) and room_id in rooms


def _find_joined_bot_for_room(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    preferred_agent: str | None = None,
) -> AgentBot | None:
    if context.orchestrator is None:
        return None
    bots = context.orchestrator.agent_bots
    if preferred_agent is not None:
        preferred = bots.get(preferred_agent)
        if preferred is not None and _bot_joined_room(preferred, room_id):
            return preferred
    for bot in bots.values():
        if _bot_joined_room(bot, room_id):
            return bot
    return None


def _client_for_room(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    preferred_agent: str | None = None,
) -> nio.AsyncClient | None:
    bot = _find_joined_bot_for_room(context, room_id, preferred_agent=preferred_agent)
    if bot is not None and bot.client is not None:
        return bot.client
    current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
    if room_id == current_room_id:
        return context.client
    rooms = getattr(context.client, "rooms", None)
    if isinstance(rooms, Mapping) and room_id in rooms:
        return context.client
    if hasattr(context.client, "room_get_state") or hasattr(context.client, "joined_members"):
        return context.client
    return None


def _observed_room_for(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    preferred_agent: str | None = None,
) -> nio.MatrixRoom | None:
    client = _client_for_room(context, room_id, preferred_agent=preferred_agent)
    if client is None:
        return None
    rooms = getattr(client, "rooms", None)
    if not isinstance(rooms, Mapping):
        return None
    return rooms.get(room_id)


def _watch_room_candidate_entities(
    context: ToolRuntimeContext,
    *,
    raw_room_id: str,
    resolved_room_id: str,
) -> list[str]:
    candidates: list[str] = []
    if context.orchestrator is not None:
        for agent_name, bot in context.orchestrator.agent_bots.items():
            if _bot_joined_room(bot, resolved_room_id) and agent_name not in candidates:
                candidates.append(agent_name)
    for entity_name in configured_routable_entity_names_for_room(
        context.config,
        resolved_room_id,
        context.runtime_paths,
        room_aliases=(raw_room_id,),
    ):
        if entity_name not in candidates:
            candidates.append(entity_name)
    return candidates


async def _live_room_membership(
    client: nio.AsyncClient,
    room_id: str,
    owner_ids: set[str],
    room_state_cache: _RoomStateCache,
) -> bool | None:
    if hasattr(client, "room_get_state"):
        room_state = await _cached_room_state(client, room_id, room_state_cache)
        return None if room_state is None else _owner_joined(room_state, owner_ids)
    if hasattr(client, "joined_members"):
        response = await client.joined_members(room_id)
        if isinstance(response, nio.JoinedMembersResponse):
            return any(member.user_id in owner_ids for member in response.members)
    return None


async def _verify_owner_joined_room(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    room_state_cache: _RoomStateCache,
    preferred_agent: str | None = None,
    require_live: bool = False,
) -> None:
    """Verify that the requester is joined to room_id using preferred_agent when joined or another joined reader."""
    current_room_id = resolve_room_id(context.room_id, context.runtime_paths)
    owner_ids = equivalent_requester_ids(context.requester_id, context.config, context.runtime_paths)
    client = _client_for_room(context, room_id, preferred_agent=preferred_agent)
    if client is not None:
        live_joined = await _live_room_membership(client, room_id, owner_ids, room_state_cache)
        if live_joined is True:
            return
        if live_joined is False:
            msg = f"You must be joined to room {room_id} to access this trigger."
            raise ReactiveTriggerStoreError(msg)
        if require_live:
            msg = f"Cannot verify that you are joined to room {room_id}."
            raise ReactiveTriggerStoreError(msg)
        rooms = getattr(client, "rooms", None)
        room = rooms.get(room_id) if isinstance(rooms, Mapping) else None
        users = getattr(room, "users", None)
        if isinstance(users, Mapping) and users:
            if any(uid in users for uid in owner_ids):
                return
            msg = f"You must be joined to room {room_id} to access this trigger."
            raise ReactiveTriggerStoreError(msg)

    if room_id == current_room_id and not require_live:
        return
    msg = f"Cannot verify that you are joined to room {room_id}."
    raise ReactiveTriggerStoreError(msg)


async def _read_initial_room_cursor(
    context: ToolRuntimeContext,
    *,
    room_id: str,
    preferred_agent: str | None,
    now: float,
) -> RoomCursor:
    reader: ConversationReader | None = None
    bot = _find_joined_bot_for_room(context, room_id, preferred_agent=preferred_agent)
    if bot is not None:
        reader = getattr(bot, "conversation_reader", None)
    if reader is None:
        reader = context.conversation_reader

    started = RoomCursor(created_ts=int(now * 1000), logical_event_id="")
    if reader is not None and hasattr(reader, "latest_room_cursor"):
        try:
            latest = await reader.latest_room_cursor(room_id, exclude_event_types=POLL_START_EVENT_TYPES)
        except Exception:
            logger.warning(
                "Failed to read latest room cursor for reactive trigger; falling back to current timestamp",
                room_id=room_id,
                exc_info=True,
            )
            latest = None
        if latest is not None:
            journal_head = RoomCursor(created_ts=latest.created_ts, logical_event_id=latest.logical_event_id)
            return max(
                (started, journal_head),
                key=lambda cursor: (cursor.created_ts, cursor.logical_event_id),
            )

    return started


def _require_script_check_authoring(context: ToolRuntimeContext) -> ScriptRunManager:
    if failure := check_script_check_access(
        context.config,
        context.runtime_paths,
        context.agent_name,
        require_placement=False,
    ):
        raise ReactiveTriggerStoreError(failure.message)
    if (
        context.turn_restrictions.denies(SCRIPT_CHECK_WRITE_CAPABILITY)
        or is_automation_source_kind(context.source_kind)
        or is_automation_source_kind(context.automation_origin)
        or context.automation_origin == TurnIntent.JOB_FOLLOW_UP
    ):
        msg = default_capability_denial_message(SCRIPT_CHECK_WRITE_CAPABILITY)
        raise ReactiveTriggerStoreError(msg)
    if context.tool_function_filter is not None:
        msg = "script_check authoring is not allowed during a tool-filtered turn."
        raise ReactiveTriggerStoreError(msg)
    if context.persona is not None and context.persona.tools is not None:
        msg = "script_check authoring is not allowed for a tool-restricted persona."
        raise ReactiveTriggerStoreError(msg)
    if (context.correlation_id or "").startswith(("background-script:", "workflow:", "script-check:")):
        msg = "script_check authoring is not allowed from background script or workflow contexts."
        raise ReactiveTriggerStoreError(msg)
    current_call = current_tool_call()
    identity = context.execution_identity
    if DETACHED_SESSION_ID in {
        context.session_id,
        identity.session_id,
        None if current_call is None else current_call.context.session_id,
    }:
        msg = "script_check authoring is not allowed from detached tool contexts."
        raise ReactiveTriggerStoreError(msg)
    if identity.channel != "matrix" or identity.session_id is None:
        msg = "script_check triggers require a Matrix room turn with an active session identity."
        raise ReactiveTriggerStoreError(msg)
    if identity.recipient != context.agent_name:
        msg = "script_check authoring is only supported during a direct agent turn."
        raise ReactiveTriggerStoreError(msg)
    script_runtime = None if context.orchestrator is None else getattr(context.orchestrator, "script_runtime", None)
    script_manager = None if script_runtime is None else script_runtime.tool_manager
    if script_manager is None:
        msg = "Background script runtime is not ready."
        raise ReactiveTriggerStoreError(msg)
    return script_manager


def _require_script_check_reenable(context: ToolRuntimeContext, source: ScriptCheckSourceSpec) -> None:
    if failure := check_script_check_access(
        context.config,
        context.runtime_paths,
        source.agent,
        require_placement=source.requires_placement,
    ):
        raise ReactiveTriggerStoreError(failure.message)
