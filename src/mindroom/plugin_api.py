"""The supported import surface for plugin code.

Plugins import MindRoom's entry points and the types they annotate with from here; the modules that own them may
change between releases.
`GoogleCloudToolkit` and the `mindroom.memory` helpers stay in their documented modules, because those modules load
heavier runtime dependencies at import and this one stays free of provider SDKs.
`tests/test_plugin_api.py` pins this surface's names, parameter names and kinds, and the other parts its docstring
lists, and fails on a change to them until the change is pinned there with `PLUGIN_API_VERSION`, this surface's version.
"""

from __future__ import annotations

from mindroom.agent_loop.helper import HelperResult, complete_prompt
from mindroom.approval.plugin_decisions import (
    ToolApprovalDecisionRefusedError,
    ToolApprovalDecisionResult,
    ToolApprovalDecisionStatus,
    decide_tool_approval,
)
from mindroom.automations.registry import automation
from mindroom.automations.steps import Ask, AutomationContext, Done
from mindroom.automations.threads import automation_threads
from mindroom.command_registry import CommandContext, command
from mindroom.config.main import Config
from mindroom.constants import ROUTER_AGENT_NAME, VOICE_PREFIX, RuntimePaths, resolve_config_relative_path
from mindroom.dispatch_source import ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND, TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.entity_directory import ManagedEntity, entity_directory
from mindroom.event_sources import (
    EventSource,
    EventSourceAccessDenial,
    EventSourceContext,
    EventSourceDescriptor,
    EventSourceEmitter,
    EventSourceInactiveError,
    ValidatedSubscription,
)
from mindroom.file_access import resolve_agent_file, write_agent_file
from mindroom.hooks.context import (
    AfterResponseContext,
    AgentLifecycleContext,
    ApprovalDecidedContext,
    ApprovalDecisionInfo,
    ApprovalRequestedContext,
    ApprovalRequestInfo,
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
    ModelSelectionSource,
    RoomStateEvent,
    TurnAgentMode,
    TurnOutcome,
    TurnPlan,
    TurnRerunResult,
    TurnRerunStatus,
    WorkflowPlan,
)
from mindroom.judgment.observation import JudgmentSummary
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.provider import ModelProvider
from mindroom.llm.usage import ProviderCall, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.message_target import MessageTarget
from mindroom.oauth.discovery import OAuthDiscoveryConfig, oauth_runtime_bootstrapper
from mindroom.oauth.google import google_cloud_oauth_provider
from mindroom.oauth.providers import OAuthConnectionRequired, OAuthConsentGroup, OAuthProvider, OAuthProviderError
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
from mindroom.providers.registry import build_model_provider
from mindroom.public_fetch import PublicFetchError, PublicFetchResult, fetch_public_url, fetch_public_url_sync
from mindroom.redaction import redact_sensitive_text
from mindroom.requester_identity import is_human_requester_id as is_human_user
from mindroom.requester_identity import is_platform_administrator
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
)
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.toolkits import toolkit_functions
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, dump_worker_target, load_worker_target
from mindroom.turn_model import ModelScope, resolve_turn_model
from mindroom.turn_origin import SenderKind, TurnIntent, TurnOrigin, TurnTrust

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
    "EVENT_TURN_ENDED",
    "EVENT_TURN_PAUSED",
    "EVENT_TURN_RESOLVE_PLAN",
    "EVENT_TURN_RESUMED",
    "EVENT_TURN_STARTED",
    "PLUGIN_API_VERSION",
    "ROUTER_AGENT_NAME",
    "TRUSTED_INTERNAL_RELAY_SOURCE_KIND",
    "VOICE_PREFIX",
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
    "EnrichmentItem",
    "EventSource",
    "EventSourceAccessDenial",
    "EventSourceContext",
    "EventSourceDescriptor",
    "EventSourceEmitter",
    "EventSourceInactiveError",
    "File",
    "FinalResponseDraft",
    "FinalResponseTransformContext",
    "GoogleWorkspaceConfig",
    "HelperResult",
    "HookBindings",
    "HookContext",
    "HookMatrixAdmin",
    "HookMessageSender",
    "Image",
    "JudgmentCompletedContext",
    "JudgmentSummary",
    "ManagedEntity",
    "MessageEnrichContext",
    "MessageEnvelope",
    "MessageReceivedContext",
    "MessageTarget",
    "ModelProvider",
    "ModelScope",
    "ModelSelectionSource",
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
    "SystemEnrichContext",
    "TokenCounts",
    "ToolAfterCallContext",
    "ToolApprovalDecisionRefusedError",
    "ToolApprovalDecisionResult",
    "ToolApprovalDecisionStatus",
    "ToolBatchCall",
    "ToolBeforeBatchContext",
    "ToolBeforeCallContext",
    "ToolCategory",
    "ToolEnvironmentContext",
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
    "atlassian_connection_oauth_provider",
    "automation",
    "automation_threads",
    "build_model_provider",
    "build_oauth_connect_instruction",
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
    "fetch_public_url",
    "fetch_public_url_sync",
    "get_logger",
    "get_tool_by_name",
    "get_tool_runtime_context",
    "google_cloud_oauth_provider",
    "google_workspace_oauth_providers",
    "hook",
    "is_human_user",
    "is_platform_administrator",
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
    "toolkit_functions",
    "write_agent_file",
    "write_file_within_root",
]
