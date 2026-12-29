"""The supported import surface for plugin code.

Plugins import MindRoom's entry points and the types they annotate with from here; the modules that own them may
change between releases.
`GoogleCloudToolkit` and the `mindroom.memory` helpers stay in their documented modules so importing this one
does not load their heavier runtime dependencies.
`tests/test_plugin_api.py` pins this surface's names, parameter names and kinds, and the other parts its docstring
lists, and fails on a change to them until the change is pinned there with `PLUGIN_API_VERSION`, this surface's version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.agent_loop.helper import HelperResult, complete_prompt
from mindroom.ai_policy import (
    current_ai_policy_scope,
    rebind_ai_policy_scope,
    refresh_active_ai_policy_scope,
    require_tags_allowed,
    retained_destination,
)
from mindroom.approval.plugin_decisions import (
    ToolApprovalDecisionRefusedError,
    ToolApprovalDecisionResult,
    ToolApprovalDecisionStatus,
    decide_tool_approval,
    tool_approval_arguments,
)
from mindroom.automations.registry import automation
from mindroom.automations.steps import Ask, AutomationContext, Done
from mindroom.automations.threads import automation_threads
from mindroom.command_registry import CommandContext, command
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME, VOICE_PREFIX, RuntimePaths, resolve_config_relative_path
from mindroom.dispatch_source import ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.embeddings.base import Embedder
from mindroom.entity_directory import ManagedEntity, entity_directory
from mindroom.event_sources import (
    EventSource,
    EventSourceAccessDenial,
    EventSourceContext,
    EventSourceDeliveryReceipt,
    EventSourceDeliveryReceipts,
    EventSourceDeliveryState,
    EventSourceDescriptor,
    EventSourceEmitter,
    EventSourceFiringStatus,
    EventSourceInactiveError,
    EventSourceNoticeError,
    EventSourceNoticeErrorReason,
    EventSourceNoticeReceipt,
    EventSourceNoticeState,
    EventSourceReceiptReadError,
    ValidatedSubscription,
)
from mindroom.file_access import resolve_agent_file, write_agent_file
from mindroom.hooks.context import (
    AfterAnswerContext,
    AfterResponseContext,
    AgentLifecycleContext,
    ApprovalDecidedContext,
    ApprovalDecisionInfo,
    ApprovalRequestedContext,
    ApprovalRequestInfo,
    BeforeRequestContext,
    BeforeResponseContext,
    CancelledResponseContext,
    CompactionHookContext,
    ConfigReloadedContext,
    ContactBeforeSendContext,
    CustomEventContext,
    FinalResponseDraft,
    FinalResponseTransformContext,
    HookBindings,
    HookContext,
    JudgmentCompletedContext,
    MessageEnrichContext,
    MessageEnvelope,
    MessageReceivedContext,
    ReactionReceivedContext,
    RequestMessage,
    RequestToolCall,
    ResponseDraft,
    ResponseResult,
    RoomMemberJoinedContext,
    RoomMemberLeftContext,
    ScheduleFiredContext,
    SessionHookContext,
    SystemEnrichContext,
    ToolAfterCallContext,
    ToolBatchCall,
    ToolBeforeBatchContext,
    ToolBeforeCallContext,
    ToolEnvironmentContext,
    ToolResultTransformContext,
    TranscriptLine,
    TurnLifecycleContext,
    TurnPlanContext,
    TurnPromptCacheEstimate,
)
from mindroom.hooks.decorators import hook
from mindroom.hooks.types import (
    EVENT_AGENT_STARTED,
    EVENT_AGENT_STOPPED,
    EVENT_APPROVAL_DECIDED,
    EVENT_APPROVAL_REQUESTED,
    EVENT_BOT_READY,
    EVENT_COMPACTION_AFTER,
    EVENT_COMPACTION_BEFORE,
    EVENT_CONFIG_RELOADED,
    EVENT_CONTACT_BEFORE_SEND,
    EVENT_JUDGMENT_COMPLETED,
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_BEFORE_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_MESSAGE_ENRICH,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
    EVENT_MESSAGE_RECEIVED,
    EVENT_REACTION_RECEIVED,
    EVENT_ROOM_MEMBER_JOINED,
    EVENT_ROOM_MEMBER_LEFT,
    EVENT_SCHEDULE_FIRED,
    EVENT_SESSION_STARTED,
    EVENT_SYSTEM_ENRICH,
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TOOL_RESULT_TRANSFORM,
    EVENT_TURN_AFTER_ANSWER,
    EVENT_TURN_BEFORE_REQUEST,
    EVENT_TURN_ENDED,
    EVENT_TURN_PAUSED,
    EVENT_TURN_RESOLVE_PLAN,
    EVENT_TURN_RESUMED,
    EVENT_TURN_STARTED,
    ApprovalOutcome,
    BoundTurnRerunner,
    EnrichmentItem,
    HookMatrixAdmin,
    HookMessageSender,
    HookRoomStateEventsQuerier,
    HookRoomStateSnapshotQuerier,
    ModelSelectionSource,
    RoomStateEvent,
    TurnAgentMode,
    TurnOutcome,
    TurnPlan,
    TurnRerunResult,
    TurnRerunStatus,
    WorkflowPlan,
)
from mindroom.interactive_models import InteractivePrompt
from mindroom.judgment.observation import JudgmentSummary
from mindroom.llm.errors import ModelStageError
from mindroom.llm.media import Audio, File, Image, Video, file_text, is_text_mime_type
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    ModelProvider,
    ModelRequest,
    ReasoningDelta,
    ReasoningReset,
    StreamEvent,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
)
from mindroom.llm.tool_search import arguments_object
from mindroom.llm.usage import ProviderCall, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.memory.contracts import (
    MemoryAddResult,
    MemoryBackendUnavailableError,
    MemoryCallContext,
    MemoryCapabilities,
    MemoryExposure,
    MemoryPolicyError,
    MemoryProvider,
)
from mindroom.memory.shared import MemoryEntrypointContext, MemoryNotFoundError, MemoryResult, MemorySearchOutcome
from mindroom.message_target import MessageTarget
from mindroom.oauth.discovery import OAuthDiscoveryConfig, oauth_runtime_bootstrapper
from mindroom.oauth.google import google_cloud_oauth_provider
from mindroom.oauth.providers import (
    OAuthAccessVerificationContext,
    OAuthAccessVerificationResult,
    OAuthConnectionRequired,
    OAuthConsentGroup,
    OAuthProvider,
    OAuthProviderError,
)
from mindroom.oauth.service import build_oauth_connect_instruction, oauth_connect_url
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root, write_file_within_root
from mindroom.plugin_context import PluginContext, current_plugin_context
from mindroom.plugin_lifecycle import PluginLifecycle
from mindroom.plugin_worker_services import (
    WorkerService,
    WorkerServiceError,
    WorkerServiceState,
    ensure_worker_service,
    stop_worker_service,
)
from mindroom.providers.pipeline.wrapped import ModelStage, RequestProjection
from mindroom.providers.registry import build_model_provider
from mindroom.public_fetch import PublicFetchError, PublicFetchResult, fetch_public_url, fetch_public_url_sync
from mindroom.redaction import redact_sensitive_text
from mindroom.requester_identity import (
    canonical_human_requester_id,
    equivalent_requester_ids,
    is_access_checked_requester_id,
    is_platform_administrator,
)
from mindroom.requester_identity import is_human_requester_id as is_human_user
from mindroom.run_telemetry import RunTelemetry
from mindroom.tool_system.atlassian_connections import (
    AtlassianConnectionConfig,
    atlassian_connection_oauth_provider,
    register_atlassian_connection_tools,
)
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.context_scope import CurrentCall, current_call, get_tool_runtime_context
from mindroom.tool_system.declarations import (
    ApprovalAlias,
    ConfigField,
    FunctionDisableRule,
    SetupType,
    ToolCategory,
    ToolExecutionTarget,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
)
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.google_workspaces import (
    GoogleWorkspaceConfig,
    google_workspace_oauth_providers,
    register_google_workspace_tools,
)
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugin_imports import PLUGIN_API_VERSION
from mindroom.tool_system.plugin_room_access import resolve_accessible_room_id, shared_room_ids
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import report_tool_progress
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.runtime_context import (
    ToolRuntimeContext,
    current_execution_identity,
    emit_custom_event,
    live_runtime_config,
)
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.toolkits import toolkit_functions
from mindroom.tool_system.worker_routing import (
    ResolvedWorkerTarget,
    ToolExecutionIdentity,
    dump_worker_target,
    load_worker_target,
)
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust
from mindroom.turns.interactive_answers import (
    InteractiveAnswerRefusedError,
    InteractiveAnswerResult,
    InteractiveAnswerStatus,
    answer_interactive_question,
)
from mindroom.workspaces import runs_in_sandbox_runner

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.embeddings.base import EmbeddingPurpose

__all__ = [
    "ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND",
    "EVENT_AGENT_STARTED",
    "EVENT_AGENT_STOPPED",
    "EVENT_APPROVAL_DECIDED",
    "EVENT_APPROVAL_REQUESTED",
    "EVENT_BOT_READY",
    "EVENT_COMPACTION_AFTER",
    "EVENT_COMPACTION_BEFORE",
    "EVENT_CONFIG_RELOADED",
    "EVENT_CONTACT_BEFORE_SEND",
    "EVENT_JUDGMENT_COMPLETED",
    "EVENT_MESSAGE_AFTER_RESPONSE",
    "EVENT_MESSAGE_BEFORE_RESPONSE",
    "EVENT_MESSAGE_CANCELLED",
    "EVENT_MESSAGE_ENRICH",
    "EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM",
    "EVENT_MESSAGE_RECEIVED",
    "EVENT_REACTION_RECEIVED",
    "EVENT_ROOM_MEMBER_JOINED",
    "EVENT_ROOM_MEMBER_LEFT",
    "EVENT_SCHEDULE_FIRED",
    "EVENT_SESSION_STARTED",
    "EVENT_SYSTEM_ENRICH",
    "EVENT_TOOL_AFTER_CALL",
    "EVENT_TOOL_BEFORE_BATCH",
    "EVENT_TOOL_BEFORE_CALL",
    "EVENT_TOOL_ENVIRONMENT",
    "EVENT_TOOL_RESULT_TRANSFORM",
    "EVENT_TURN_AFTER_ANSWER",
    "EVENT_TURN_BEFORE_REQUEST",
    "EVENT_TURN_ENDED",
    "EVENT_TURN_PAUSED",
    "EVENT_TURN_RESOLVE_PLAN",
    "EVENT_TURN_RESUMED",
    "EVENT_TURN_STARTED",
    "PLUGIN_API_VERSION",
    "ROUTER_AGENT_NAME",
    "TRUSTED_INTERNAL_RELAY_SOURCE_KIND",
    "VOICE_PREFIX",
    "AfterAnswerContext",
    "AfterResponseContext",
    "AgentLifecycleContext",
    "ApprovalAlias",
    "ApprovalDecidedContext",
    "ApprovalDecisionInfo",
    "ApprovalOutcome",
    "ApprovalRequestInfo",
    "ApprovalRequestedContext",
    "Ask",
    "AtlassianConnectionConfig",
    "Audio",
    "AutomationContext",
    "BeforeRequestContext",
    "BeforeResponseContext",
    "BoundTurnRerunner",
    "CancelledResponseContext",
    "CommandContext",
    "CompactionHookContext",
    "Config",
    "ConfigField",
    "ConfigReloadedContext",
    "ContactBeforeSendContext",
    "CurrentCall",
    "CustomEventContext",
    "Done",
    "Embedder",
    "EnrichmentItem",
    "EventSource",
    "EventSourceAccessDenial",
    "EventSourceContext",
    "EventSourceDeliveryReceipt",
    "EventSourceDeliveryReceipts",
    "EventSourceDeliveryState",
    "EventSourceDescriptor",
    "EventSourceEmitter",
    "EventSourceFiringStatus",
    "EventSourceInactiveError",
    "EventSourceNoticeError",
    "EventSourceNoticeErrorReason",
    "EventSourceNoticeReceipt",
    "EventSourceNoticeState",
    "EventSourceReceiptReadError",
    "File",
    "FinalResponseDraft",
    "FinalResponseTransformContext",
    "FunctionDisableRule",
    "GoogleWorkspaceConfig",
    "HelperResult",
    "HookBindings",
    "HookContext",
    "HookMatrixAdmin",
    "HookMessageSender",
    "HookRoomStateEventsQuerier",
    "HookRoomStateSnapshotQuerier",
    "Image",
    "InteractiveAnswerRefusedError",
    "InteractiveAnswerResult",
    "InteractiveAnswerStatus",
    "InteractivePrompt",
    "JudgmentCompletedContext",
    "JudgmentSummary",
    "ManagedEntity",
    "MemoryAddResult",
    "MemoryBackendUnavailableError",
    "MemoryCallContext",
    "MemoryCapabilities",
    "MemoryEntrypointContext",
    "MemoryExposure",
    "MemoryNotFoundError",
    "MemoryPolicyError",
    "MemoryProvider",
    "MemoryResult",
    "MemorySearchOutcome",
    "Message",
    "MessageEnrichContext",
    "MessageEnvelope",
    "MessageReceivedContext",
    "MessageTarget",
    "ModelProvider",
    "ModelRequest",
    "ModelScope",
    "ModelSelectionSource",
    "ModelStage",
    "ModelStageError",
    "OAuthAccessVerificationContext",
    "OAuthAccessVerificationResult",
    "OAuthConnectionRequired",
    "OAuthConsentGroup",
    "OAuthDiscoveryConfig",
    "OAuthProvider",
    "OAuthProviderError",
    "PluginContext",
    "PluginLifecycle",
    "ProviderCall",
    "PublicFetchError",
    "PublicFetchResult",
    "ReactionReceivedContext",
    "ReasoningDelta",
    "ReasoningReset",
    "RequestMessage",
    "RequestProjection",
    "RequestToolCall",
    "ResolvedWorkerTarget",
    "ResponseDraft",
    "ResponseResult",
    "RoomMemberJoinedContext",
    "RoomMemberLeftContext",
    "RoomStateEvent",
    "RunTelemetry",
    "RuntimePaths",
    "ScheduleFiredContext",
    "SenderKind",
    "SessionHookContext",
    "SetupType",
    "StreamEvent",
    "StreamProgress",
    "SystemEnrichContext",
    "TextDelta",
    "TokenCounts",
    "ToolAfterCallContext",
    "ToolApprovalDecisionRefusedError",
    "ToolApprovalDecisionResult",
    "ToolApprovalDecisionStatus",
    "ToolBatchCall",
    "ToolBeforeBatchContext",
    "ToolBeforeCallContext",
    "ToolCallReady",
    "ToolCategory",
    "ToolEnvironmentContext",
    "ToolExecutionIdentity",
    "ToolExecutionTarget",
    "ToolFileAccess",
    "ToolManagedInitArg",
    "ToolResultTransformContext",
    "ToolRuntimeContext",
    "ToolStatus",
    "ToolTraceEntry",
    "ToolValue",
    "Toolkit",
    "TranscriptLine",
    "TurnAgentMode",
    "TurnCompleted",
    "TurnIntent",
    "TurnLifecycleContext",
    "TurnOrigin",
    "TurnOutcome",
    "TurnPlan",
    "TurnPlanContext",
    "TurnPromptCacheEstimate",
    "TurnRerunResult",
    "TurnRerunStatus",
    "TurnTrust",
    "ValidatedSubscription",
    "Video",
    "WorkerService",
    "WorkerServiceError",
    "WorkerServiceState",
    "WorkflowPlan",
    "answer_interactive_question",
    "arguments_object",
    "atlassian_connection_oauth_provider",
    "automation",
    "automation_threads",
    "build_embedder",
    "build_model_provider",
    "build_oauth_connect_instruction",
    "canonical_human_requester_id",
    "command",
    "complete_prompt",
    "config_plugins",
    "current_call",
    "current_execution_identity",
    "current_plugin_context",
    "decide_tool_approval",
    "dump_worker_target",
    "emit_custom_event",
    "ensure_worker_service",
    "entity_directory",
    "equivalent_requester_ids",
    "fetch_public_url",
    "fetch_public_url_sync",
    "file_text",
    "get_logger",
    "get_tool_by_name",
    "get_tool_runtime_context",
    "google_cloud_oauth_provider",
    "google_workspace_oauth_providers",
    "hook",
    "is_access_checked_requester_id",
    "is_human_user",
    "is_platform_administrator",
    "is_text_mime_type",
    "load_worker_target",
    "oauth_connect_url",
    "oauth_runtime_bootstrapper",
    "open_directory_within_root",
    "read_regular_file_within_root",
    "redact_sensitive_text",
    "register_atlassian_connection_tools",
    "register_google_workspace_tools",
    "register_tool_with_metadata",
    "report_tool_progress",
    "resolve_accessible_room_id",
    "resolve_agent_file",
    "resolve_config_relative_path",
    "resolve_turn_model",
    "shared_room_ids",
    "stop_worker_service",
    "tool",
    "tool_approval_arguments",
    "toolkit_functions",
    "write_agent_file",
    "write_file_within_root",
]


@dataclass(frozen=True, slots=True)
class _PluginEmbedder:
    """Check plugin policy before delegating to the retained embedder."""

    _inner: Embedder
    _check_policy: Callable[[], None]

    @property
    def sends_batches(self) -> bool:
        """Return whether one provider request can carry several texts."""
        return self._inner.sends_batches

    def embed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text if policy still allows it."""
        self._check_policy()
        return self._inner.embed(texts, purpose=purpose)

    async def aembed(self, texts: Sequence[str], *, purpose: EmbeddingPurpose) -> list[list[float]]:
        """Return one vector per text asynchronously if policy still allows it."""
        self._check_policy()
        return await self._inner.aembed(texts, purpose=purpose)


def build_embedder(config: Config, runtime_paths: RuntimePaths) -> Embedder:
    """Build a primary-only ``memory.embedder`` client that checks AI policy before every call."""
    if runs_in_sandbox_runner(runtime_paths):
        msg = "build_embedder only works in the primary runtime; declare the tool with requires_primary_runtime=True."
        raise RuntimeError(msg)

    bound_scope = current_ai_policy_scope()
    destination = config.memory.embedder.model_copy(deep=True)

    def check_policy() -> None:
        live = live_runtime_config() or config
        with rebind_ai_policy_scope(bound_scope), refresh_active_ai_policy_scope(live):
            require_tags_allowed(
                live.ai_policy,
                purpose="embedding",
                destination="memory.embedder",
                tags=retained_destination(destination, live.memory.embedder).tags,
            )

    check_policy()
    from mindroom.embeddings.factory import create_configured_embedder  # noqa: PLC0415

    return _PluginEmbedder(create_configured_embedder(config, runtime_paths), check_policy)
