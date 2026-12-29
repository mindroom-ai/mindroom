"""The plugin API exports exactly the supported plugin entry points, pinned together with `PLUGIN_API_VERSION`.

Plugins import these names (docs/plugins.md, docs/hooks.md, docs/tools/atlassian.md), so removing a name, an enum
member, a documented method, property, or exception attribute, or a manifest field, renaming, reordering, or changing
the kind of a parameter, or changing a constant's value breaks them; update this pin together with the plugin docs and the fleet,
and bump `PLUGIN_API_VERSION` as docs/plugins.md says.
"""

from __future__ import annotations

import asyncio
import enum
import hashlib
import inspect
import json
import pkgutil
from dataclasses import replace
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Literal, get_origin, get_type_hints
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import nio
import ollama
import pytest
import typing_extensions
from aiohttp import ClientError
from fastapi import HTTPException

from mindroom import plugin_api, plugin_http, plugin_testing
from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.api import room_reads
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.worker_projection import worker_config_data
from mindroom.embeddings import factory, ollama_embedder
from mindroom.history.types import HistoryScope
from mindroom.message_target import MessageTarget
from mindroom.tool_system import plugin_imports
from mindroom.tool_system.progress import tool_progress_reporter
from mindroom.tool_system.runtime_context import live_config_context
from tests.access_schema_support import membership_config, membership_index
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import (
    make_conversation_reader_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

_EXPORTS = [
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

# Every hook context puts the base parameters first and ends with the keyword-only ones, which start with the three
# `emit` fills for each hook. A tool hook context makes its event name and every field of its own keyword-only.
_HOOK = "event_name, config, runtime_paths, correlation_id"
_HOOK_HELPERS = (
    "plugin_name, settings, logger, runtime_started_at, message_sender, agent_message_snapshot_reader, matrix_admin, "
    "room_state_querier, room_state_putter, turn_id, parent_turn_id, room_state_events_querier, "
    "room_state_snapshot_querier"
)
_TOOL_HOOK = f"config, runtime_paths, correlation_id, *, event_name, {_HOOK_HELPERS}"

# Each callable's parameter names and kinds, written as a signature without annotations or defaults.
# A class lists its constructor parameters; underscore-prefixed ones are MindRoom's own wiring and are left out.
_SIGNATURES = {
    "AfterResponseContext": f"({_HOOK}, result, *, {_HOOK_HELPERS}, run, memory_exposures)",
    "AgentLifecycleContext": (
        f"({_HOOK}, entity_name, entity_type, rooms, matrix_user_id, joined_room_ids, stop_reason, *, {_HOOK_HELPERS})"
    ),
    "ApprovalAlias": "(judged_as, judge, allow_non_resumable_passthrough)",
    "ApprovalDecidedContext": f"({_HOOK}, *, {_HOOK_HELPERS}, decision, agent_name, room_id, thread_id)",
    "ApprovalDecisionInfo": (
        "(*, approval_id, card_event_id, tool_name, outcome, reason, decided_by, created_timed_grant)"
    ),
    "ApprovalRequestInfo": (
        "(*, approval_id, card_event_id, tool_name, requester_id, arguments_preview, arguments_truncated, approvable, "
        "auto_approve_minutes, expires_at, scheduled_for)"
    ),
    "ApprovalRequestedContext": f"({_HOOK}, *, {_HOOK_HELPERS}, approval, agent_name, room_id, thread_id)",
    "Ask": "(text, new_thread, then, summary)",
    "AutomationContext": (
        "(agent_name, config, runtime_paths, entry, options, settings, requester_id, execution_identity, workspace, "
        "state_dir)"
    ),
    "AtlassianConnectionConfig": "(*, name, display_name, site_url, cloud_id, products, write, requester_scoped, client_config_service)",
    "Audio": "(*, id, url, filepath, content, format, mime_type, duration, sample_rate, channels, transcript, expires_at, metadata)",
    "BeforeResponseContext": f"({_HOOK}, draft, *, {_HOOK_HELPERS}, memory_exposures)",
    "CancelledResponseContext": f"({_HOOK}, info, *, {_HOOK_HELPERS}, run)",
    "CommandContext": (
        "(room_id, thread_id, sender_id, requester_id, event_id, command_name, args_text, raw_text, agent_name, "
        "is_admin, logger, plugin_context)"
    ),
    "CompactionHookContext": (
        f"({_HOOK}, agent_name, scope, room_id, thread_id, transcript, session_id, token_count_before, "
        f"token_count_after, compaction_summary, *, {_HOOK_HELPERS}, workspace_root, kind, mode, summary_model, "
        "compacted_at, compacted_run_count, requester_id)"
    ),
    "ConfigField": (
        "(name, label, type, required, default, placeholder, description, options, validation, authored_override, env)"
    ),
    "ConfigReloadedContext": (
        f"({_HOOK}, changed_entities, added_entities, removed_entities, plugin_changes, *, {_HOOK_HELPERS})"
    ),
    "ContactBeforeSendContext": (
        f"({_TOOL_HOOK}, agent_name, room_id, thread_id, requester_id, contact_id, counterparty_id, "
        "counterparty_name, rules, text, message_received_depth, verdict, feedback)"
    ),
    "CurrentCall": "(*, call_id, toolkit, session_id, session_state, history_scope, runtime)",
    "CustomEventContext": (
        f"({_HOOK}, payload, source_plugin, room_id, thread_id, sender_id, message_received_depth, *, {_HOOK_HELPERS})"
    ),
    "Done": "(notice, resolve, on_loop)",
    "EnrichmentItem": "(key, text, cache_policy, persist, minimal_required)",
    "EventSource": "()",
    "EventSourceAccessDenial": "(reason, retry)",
    "EventSourceContext": (
        "(owner_user_id, config, runtime_paths, target_room_id, target_agent, target_room_state, "
        "calling_room_state, client, credentials_manager)"
    ),
    "EventSourceDeliveryReceipt": (
        "(*, trigger_id, room_id, event_id, dedupe_key, state, firing_status, matrix_event_id, created_at, updated_at)"
    ),
    "EventSourceDeliveryReceipts": "(*, source_id, outcome, receipts, retention_seconds)",
    "EventSourceDescriptor": (
        "(source_id, description, allowed_kinds, match_fields, example, default_once, default_new_thread, "
        "default_thread_key_from_event, default_reopen_on_fire, private_room_only, default_max_fires_per_hour)"
    ),
    "EventSourceEmitter": "(source_id, token)",
    "EventSourceNoticeError": "(reason, *, retry)",
    "EventSourceNoticeReceipt": "(*, source_id, room_id, event_id, state, matrix_event_id, created_at, updated_at, retention_seconds)",
    "File": "(*, id, url, filepath, content, mime_type, file_type, filename, size, format, name, metadata)",
    "FinalResponseDraft": "(response_text, response_kind, envelope)",
    "FinalResponseTransformContext": f"({_HOOK}, draft, *, {_HOOK_HELPERS}, memory_exposures)",
    "FunctionDisableRule": "(setting, functions, when)",
    "GoogleWorkspaceConfig": "(*, name, display_name, client_config_service, allowed_hosted_domains, services)",
    "HelperResult": "(*, content, usage, stop_reason, fallback_model)",
    "HookBindings": (
        "(registry, registry_state, message_sender, matrix_admin, room_state_querier, room_state_putter, "
        "agent_message_snapshot_reader, runtime_started_at, *, room_state_events_querier, room_state_snapshot_querier)"
    ),
    "HookContext": f"({_HOOK}, *, {_HOOK_HELPERS})",
    "Image": "(*, id, url, filepath, content, format, mime_type, detail, original_prompt, revised_prompt, alt_text, metadata)",
    "JudgmentCompletedContext": f"({_HOOK}, *, {_HOOK_HELPERS}, summary, agent_name, room_id, thread_id)",
    "JudgmentSummary": (
        "(*, question_id, kind, backend, outcome, latency_ms, state_bytes, model_name, model_id, "
        "decision, probability, threshold, failure, input_tokens, output_tokens, batch_answered, batch_abstained, "
        "provider_calls)"
    ),
    "ManagedEntity": "(name, kind, display_name, tool_names)",
    "MemoryAddResult": "(status, similar)",
    "MemoryBackendUnavailableError": "()",
    "MemoryCapabilities": "(stores_conversations, supports_entrypoint_context, supports_scope_hint)",
    "MemoryEntrypointContext": "(source_path, text)",
    "MemoryExposure": "(backend, token)",
    "MemoryNotFoundError": "(memory_id)",
    "MemoryPolicyError": "()",
    "MemorySearchOutcome": "(results, degraded_reason)",
    "Message": (
        "(*, role, content, id, compressed_content, name, tool_call_id, tool_calls, tool_name, tool_args, "
        "tool_call_error, stop_after_tool_call, images, audio, videos, files, reasoning_content, "
        "redacted_reasoning_content, provider_data, meta, metrics, created_at, from_history, is_turn_context, "
        "ephemeral, history_content, saved_tool_output)"
    ),
    "MessageEnrichContext": f"({_HOOK}, envelope, target_entity_name, target_member_names, *, {_HOOK_HELPERS})",
    "MessageEnvelope": (
        "(source_event_id, target, body, attachment_ids, mentioned_agents, agent_name, hook_source, "
        "message_received_depth, dispatch_policy_source_kind, *, origin)"
    ),
    "MessageReceivedContext": f"({_HOOK}, envelope, skip_plugin_names, suppress, *, {_HOOK_HELPERS})",
    "MessageTarget": "(room_id, source_thread_id, resolved_thread_id, reply_to_event_id, session_id)",
    "ModelRequest": (
        "(*, messages, tools, tool_choice, tool_free_text, output_schema, overrides, deferred_tools, portable_replay, "
        "native_compaction, compact_on_demand, strip_encrypted_replay, fallback_model, retry_budget, live_vision, "
        "check_dispatch, on_send, provider_call_sink, deadline_error, force_fresh_allowance, refused_routes, "
        "rejected_inline_files, stamp_inline_retry_route, cache_anchor_id, prompt_hold, prompt_hold_pin, "
        "optional_tail_id, requires_optional_tail)"
    ),
    "ModelScope": "(entity, room_id, thread_id, explicit, explicit_context_window, planned)",
    "OAuthAccessVerificationContext": "(access_token, tool_settings, is_callback, *, egress_flow)",
    "OAuthAccessVerificationResult": "(status, detail)",
    "OAuthConsentGroup": "(key, display_name)",
    "OAuthDiscoveryConfig": (
        "(resource, discovery, authorization_server, authorization_url, token_url, registration_url, "
        "dynamic_client_registration, token_endpoint_auth_method, pkce_code_challenge_method, allow_insecure_env, "
        "allow_private_env, error_label, client_registration)"
    ),
    "OAuthProvider": (
        "(id, display_name, authorization_url, token_url, scopes, credential_service, tool_config_service, "
        "client_config_services, shared_client_config_services, default_redirect_path, extra_auth_params, "
        "extra_token_params, token_endpoint_auth_method, pkce_code_challenge_method, allow_empty_scopes, "
        "requester_scoped_credentials, tool_config_oauth_fallback_fields, allowed_email_domains, "
        "allowed_hosted_domains, allowed_email_domains_env, allowed_hosted_domains_env, status_capabilities, "
        "token_parser, token_exchanger, claim_validator, runtime_bootstrapper, account_claims_reader, "
        "legacy_credentials, consent_group, optional_scopes, access_verifier)"
    ),
    "PluginContext": "(plugin_name, runtime_paths)",
    "PluginLifecycle": "(plugin_name, process_state)",
    "ProviderCall": (
        "(*, provider_attempt_id, provider, started_at, duration_ms, outcome, model_name, model_id, run_id, "
        "parent_run_id, workflow_run_id, tokens, time_to_first_token_ms, cost_usd, cost_unknown, node_name, request_tokens, "
        "codex_usage_scope, claude_explicit_profile)"
    ),
    "PublicFetchError": "(message, *, code, status_code)",
    "PublicFetchResult": "(url, content_type, content)",
    "ReactionReceivedContext": (
        f"({_HOOK}, room_id, event_id, sender_id, reaction_key, target_event_id, thread_id, *, {_HOOK_HELPERS}, "
        "target_run_id, agent_name, target_entity_name)"
    ),
    "ResolvedWorkerTarget": (
        "(worker_scope, routing_agent_name, execution_identity, tenant_id, account_id, worker_key, private_agent_names, "
        "placement)"
    ),
    "ResponseDraft": "(response_text, response_kind, tool_trace, extra_content, envelope, suppress)",
    "ResponseResult": (
        "(response_text, response_event_id, delivery_kind, response_kind, envelope, *, interactive_prompt, revision_event_id)"
    ),
    "RoomMemberJoinedContext": (
        f"({_HOOK}, agent_name, room_id, event_id, user_id, sender_id, display_name, avatar_url, membership, "
        f"prev_membership, *, {_HOOK_HELPERS})"
    ),
    "RoomMemberLeftContext": (
        f"({_HOOK}, agent_name, room_id, event_id, user_id, sender_id, display_name, avatar_url, membership, "
        f"prev_membership, *, {_HOOK_HELPERS})"
    ),
    "RoomStateEvent": "(event_type, state_key, sender, content, event_id, origin_server_ts)",
    "RunTelemetry": (
        "(*, run_id, parent_run_id, workflow_run_id, model_name, model_id, provider, fallback_from, budget_fallback_from, "
        "tokens, time_to_first_token_ms, duration_ms, cost_usd, cost_unknown, subagents_cost_usd, tool_count, "
        "tool_error_count, provider_calls)"
    ),
    "ScheduleFiredContext": (
        f"({_HOOK}, task_id, workflow, room_id, thread_id, created_by, message_text, suppress, *, {_HOOK_HELPERS})"
    ),
    "SessionHookContext": f"({_HOOK}, agent_name, scope, session_id, room_id, thread_id, *, {_HOOK_HELPERS})",
    "StreamProgress": "(commits, produced_work, hosted_tool, tool_args, tool_call_key)",
    "SystemEnrichContext": f"({_HOOK}, envelope, target_entity_name, target_member_names, *, {_HOOK_HELPERS})",
    "TextDelta": "(text, separate)",
    "TokenCounts": (
        "(*, input_tokens, output_tokens, total_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, "
        "audio_input_tokens, audio_output_tokens, audio_total_tokens)"
    ),
    "ToolAfterCallContext": (
        f"({_TOOL_HOOK}, tool_name, arguments, agent_name, room_id, thread_id, requester_id, session_id, result, "
        "error, blocked, duration_ms, message_received_depth, shown)"
    ),
    "InteractiveAnswerResult": "(status)",
    "InteractivePrompt": "(creator_agent, question_text, options, option_labels, source_event_id, recommended_key)",
    "ToolApprovalDecisionResult": "(status)",
    "AfterAnswerContext": f"({_TOOL_HOOK}, agent_name, room_id, thread_id, requester_id, session_id, messages, message_received_depth, answer, continuations)",
    "BeforeRequestContext": f"({_TOOL_HOOK}, agent_name, room_id, thread_id, requester_id, session_id, messages, message_received_depth, model_name, token_limit)",
    "ReasoningDelta": "(text, started_at)",
    "ReasoningReset": "()",
    "RequestMessage": "(*, role, text, id, tool_calls, tool_call_id, tool_name, has_media, is_context)",
    "RequestProjection": "(rewrite, inputs)",
    "RequestToolCall": "(*, id, name, arguments)",
    "ToolBatchCall": "(*, tool_call_id, tool_name, index, arguments, paused)",
    "ToolCallReady": "(call)",
    "ToolBeforeBatchContext": (
        f"({_TOOL_HOOK}, calls, agent_name, room_id, thread_id, requester_id, session_id, message_received_depth, shown)"
    ),
    "ToolBeforeCallContext": (
        f"({_TOOL_HOOK}, tool_name, arguments, agent_name, room_id, thread_id, requester_id, session_id, "
        "message_received_depth, shown, declined, decline_reason)"
    ),
    "ToolEnvironmentContext": (
        f"({_TOOL_HOOK}, function_name, registered_toolkit, arguments, agent_name, room_id, requester_id, "
        "message_received_depth, declined, decline_reason)"
    ),
    "ToolResultTransformContext": (
        f"({_TOOL_HOOK}, tool_name, arguments, agent_name, room_id, thread_id, requester_id, session_id, result, "
        "message_received_depth, shown)"
    ),
    "ToolRuntimeContext": (
        "(agent_name, target, requester_id, client, config, runtime_paths, plugins, conversation_reader, relations, "
        "agent_reply_memberships, transport_agent_name, active_model_name, room, storage_path, attachment_ids, "
        "runtime_attachment_ids, runtime_media_attachments, hooks, correlation_id, message_received_depth, "
        "orchestrator, tool_function_filter, persona, membership, membership_turn_id, source_kind, config_provider, "
        "cli_approval_handler, hook_source, tool_output_paths, tool_calls_shown, turn_id, parent_turn_id, "
        "fork_parent_scopes, automation_origin, *, silent, turn_restrictions)"
    ),
    "ToolValue": "(*, content, structured_content, images, audios, videos, files)",
    "Toolkit": "(*, name, tools, instructions)",
    "TranscriptLine": "(role, sender, display_name, text)",
    "TurnCompleted": "(*, message, stop_reason, raw_stop_reason, omitted_optional_tail, live_image_received)",
    "TurnLifecycleContext": f"({_HOOK}, envelope, outcome, *, {_HOOK_HELPERS}, run, routing_metadata)",
    "TurnPlan": "(model_name, agent_mode, routing_metadata, workflow)",
    "WorkflowPlan": "(*, name, args, max_cost_usd)",
    "TurnPlanContext": (
        f"({_HOOK}, envelope, agent_name, session_id, prompt, has_media, default_model_name, model_source, "
        "model_locked, default_agent_mode, mode_locked, available_models, available_tools, minimal_mode_available, "
        f"prompt_cache_idle_estimate, is_regeneration, is_rerun, rerun_of_event_id, available_workflows, *, {_HOOK_HELPERS})"
    ),
    "TurnPromptCacheEstimate": "(status, reason, idle_seconds)",
    "TurnRerunResult": "(status, agent_name, rerun_id, reason)",
    "ValidatedSubscription": "(kind, match, binding)",
    "Video": "(*, id, url, filepath, content, format, mime_type, duration, width, height, fps, eta, original_prompt, revised_prompt, metadata)",
    "WorkerService": "(name, module, idle_timeout_seconds)",
    "WorkerServiceState": "(state, port, exit_code)",
    "TurnOrigin": (
        "(transport_sender_id, requester_id, sender_entity_name, requester_entity_name, sender_kind, requester_kind, "
        "intent, source_kind, trust, acts_for_requester, automation_origin, restrictions, silent)"
    ),
    "arguments_object": "(value)",
    "atlassian_connection_oauth_provider": "(connection)",
    "automation": "(name, *, requires_file_memory)",
    "automation_threads": "(runtime_paths)",
    "build_embedder": "(config, runtime_paths)",
    "build_model_provider": "(config, runtime_paths, model_name, *, execution_identity, purpose)",
    "build_oauth_connect_instruction": "(provider, connect_url)",
    "canonical_human_requester_id": "(user_id, config, runtime_paths)",
    "command": "(name, *, description, syntax, aliases, side_effects, admin_only, allow_entity_for_human)",
    "complete_prompt": "(provider, prompt, *, instructions, schema, overrides, tool_choice, run_id)",
    "config_plugins": "(config, runtime_paths)",
    "current_call": "()",
    "current_execution_identity": "()",
    "current_plugin_context": "(plugin_name)",
    "decide_tool_approval": "(approval_id, *, acting_user_id, approve, auto_approve_minutes, reason)",
    "answer_interactive_question": "(question_event_id, *, revision_event_id, option, acting_user_id)",
    "dump_worker_target": "(target)",
    "emit_custom_event": "(plugin_name, event_name, payload)",
    "ensure_worker_service": "(context, service, target)",
    "entity_directory": "(config, runtime_paths)",
    "equivalent_requester_ids": "(user_id, config, runtime_paths)",
    "fetch_public_url": "(url, *, max_bytes, use_env_proxy, user_agent)",
    "fetch_public_url_sync": "(url, *, max_bytes, use_env_proxy, user_agent)",
    "file_text": "(data)",
    "get_logger": "(name)",
    "get_tool_by_name": (
        "(tool_name, runtime_paths, *, tools, runs_in_worker, credential_overrides, credentials_manager, "
        "runtime_config, tool_config_overrides, tool_init_overrides, runtime_overrides, "
        "allowed_shared_services, tool_output_workspace_root, agent_state_root, "
        "tool_output_auto_save_threshold_bytes, workspace_in_worker, in_sandbox_request, sandbox, worker_sandbox, "
        "worker_target)"
    ),
    "get_tool_runtime_context": "()",
    "google_cloud_oauth_provider": "()",
    "google_workspace_oauth_providers": "(workspace)",
    "hook": "(event, *, name, priority, timeout_ms, agents, rooms, required, scope)",
    "is_access_checked_requester_id": "(user_id, config, runtime_paths)",
    "is_human_user": "(user_id, config, runtime_paths)",
    "is_platform_administrator": "(user_id, config, runtime_paths)",
    "is_text_mime_type": "(mime_type)",
    "load_worker_target": "(data)",
    "oauth_connect_url": "(provider, runtime_paths, *, worker_target, include_optional_scopes)",
    "oauth_runtime_bootstrapper": "(config)",
    "open_directory_within_root": "(root, relative_path, *, create, mode)",
    "read_regular_file_within_root": "(root, relative_path, *, max_bytes, truncate)",
    "redact_sensitive_text": "(value, *, max_length)",
    "register_atlassian_connection_tools": "(connection)",
    "register_google_workspace_tools": "(workspace)",
    "register_tool_with_metadata": (
        "(*, name, display_name, description, category, status, setup_type, default_execution_target, "
        "requires_primary_runtime, consumes_workspace_paths, file_access, executes_code, ai_service_tool, "
        "requires_room_context, "
        "requires_conversation, icon, icon_color, config_fields, agent_override_fields, authored_override_validator, "
        "dependencies, auth_provider, oauth_fallback_fields, docs_url, helper_text, function_names, workspace_writers, "
        "approval_aliases, action_scoped_grants, retired_functions, function_action_toggles, disabled_function_rules, "
        "worker_inert_agent_functions, managed_init_args, supports_toolkit_filters)"
    ),
    "report_tool_progress": "(text)",
    "resolve_accessible_room_id": "(context, room_id, *, contact_room_ok)",
    "resolve_agent_file": "(raw_path, *, workspace_root, file_access, field_name)",
    "resolve_config_relative_path": "(raw_path, runtime_paths)",
    "resolve_turn_model": "(config, runtime_paths, scope, budget)",
    "shared_room_ids": "(context, *, contact_room_ok)",
    "stop_worker_service": "(context, service, target)",
    "tool": (
        "(function, /, *, name, description, returns, offer_background_after, offer_output_path, read_only, "
        "required_capability, capability_verifier, capability_error_formatter)"
    ),
    "tool_approval_arguments": "(approval_id, *, acting_user_id)",
    "toolkit_functions": "(toolkit)",
    "write_agent_file": "(raw_path, payload, *, workspace_root, file_access)",
    "write_file_within_root": "(root, relative_path, payload, *, file_mode, dir_mode, exclusive)",
}

# Classes plugins annotate with or catch, and exceptions without an introspectable constructor, are pinned by name.
# Pinning every constructor would make each new config, path, or trace field a plugin API change.
_ANNOTATION_TYPES = [
    "Config",
    "EventSourceInactiveError",
    "EventSourceReceiptReadError",
    "MemoryCallContext",
    "MemoryResult",
    "ModelStageError",
    "InteractiveAnswerRefusedError",
    "OAuthConnectionRequired",
    "OAuthProviderError",
    "RuntimePaths",
    "ToolApprovalDecisionRefusedError",
    "ToolExecutionIdentity",
    "ToolTraceEntry",
    "WorkerServiceError",
]

# Plugins use the enums through their members, so each member name is pinned in definition order.
_ENUM_MEMBERS = {
    "ApprovalOutcome": ["APPROVED", "DENIED", "EXPIRED", "CANCELLED"],
    "SenderKind": ["USER", "MANAGED_ENTITY"],
    "SetupType": ["NONE", "API_KEY", "OAUTH", "SPECIAL"],
    "ToolCategory": [
        "EMAIL",
        "ENTERTAINMENT",
        "SOCIAL",
        "DEVELOPMENT",
        "RESEARCH",
        "INFORMATION",
        "PRODUCTIVITY",
        "COMMUNICATION",
        "INTEGRATIONS",
        "SMART_HOME",
    ],
    "ToolExecutionTarget": ["PRIMARY", "WORKER"],
    "ToolFileAccess": ["NONE", "AGENT", "UNCONFINED"],
    "ToolManagedInitArg": [
        "RUNTIME_PATHS",
        "CREDENTIALS_MANAGER",
        "WORKER_TARGET",
        "RUNTIME_CONFIG",
        "TOOL_OUTPUT_WORKSPACE_ROOT",
        "WORKSPACE_IN_WORKER",
        "CURRENT_ROOM_ID",
        "AGENT_NAME",
        "FILE_ACCESS",
        "AGENT_STATE_ROOT",
        "SHARED_DIRECTORY_ROOTS",
        "IN_SANDBOX_REQUEST",
    ],
    "ToolStatus": ["AVAILABLE", "REQUIRES_CONFIG"],
    "TurnIntent": [
        "USER_MESSAGE",
        "MANAGED_MESSAGE",
        "ROUTER_HANDOFF",
        "ROUTER_NOTICE",
        "SCHEDULED_FIRE",
        "EXTERNAL_TRIGGER",
        "HOOK_MESSAGE",
        "HOOK_DISPATCH",
        "TRUSTED_INTERNAL_RELAY",
        "JOB_FOLLOW_UP",
    ],
    "TurnOutcome": ["COMPLETED", "CANCELLED", "FAILED"],
    "TurnTrust": ["EXTERNAL", "TRUSTED_INTERNAL", "TRUSTED_USER_RELAY"],
}

# The methods and properties docs/plugins.md and docs/hooks.md have plugins use, by owning class, each method's
# parameters written as `_SIGNATURES` writes them. `ScheduleFiredContext` overrides `send_message` with the same ones.
_SEND_MESSAGE = (
    "(self, room_id, text, *, thread_id, extra_content, trigger_dispatch, mentions, wake_mentioned, requester_id)"
)
_MEMBERS = {
    "mindroom.plugin_api.Embedder": {
        "sends_batches": "property",
        "embed": "(self, texts, *, purpose)",
        "aembed": "(self, texts, *, purpose)",
    },
    "mindroom.plugin_api.MemoryProvider": {
        "context_label": "property",
        "capabilities": "property",
        "add": "(self, ctx, content, *, metadata)",
        "search": "(self, ctx, query, *, limit, editable, recall)",
        "list_all": "(self, ctx, *, limit)",
        "get": "(self, ctx, memory_id)",
        "update": "(self, ctx, memory_id, content)",
        "delete": "(self, ctx, memory_id)",
        "store_conversation": "(self, ctx, messages)",
        "load_entrypoint_context": "(self, ctx)",
        "aclose": "(self)",
    },
    "mindroom.plugin_api.MemoryCallContext": {
        "agent_name": "property",
        "room_id": "property",
        "thread_id": "property",
        "query_room_state_events": "(self, room_id, event_type)",
        "query_room_state_snapshot": "(self, room_id, event_types)",
        "exposures": "property",
        "expose": "(self, token)",
    },
    "mindroom.plugin_api.ReactionReceivedContext": {"request_rerun": "(self, *, model_name)"},
    "mindroom.plugin_api.TurnRerunResult": {"accepted": "property"},
    "mindroom.plugin_api.HookContext": {
        "state_root": "property",
        "send_message": _SEND_MESSAGE,
        "query_room_state": "(self, room_id, event_type, state_key)",
        "query_room_state_events": "(self, room_id, event_type)",
        "query_room_state_snapshot": "(self, room_id, event_types)",
        "get_latest_agent_message_snapshot": "(self, room_id, sender, *, thread_id)",
        "put_room_state": "(self, room_id, event_type, state_key, content)",
    },
    "mindroom.plugin_api.ScheduleFiredContext": {"send_message": _SEND_MESSAGE},
    "mindroom.plugin_api.MessageEnrichContext": {"add_metadata": "(self, key, text, *, cache_policy, persist)"},
    "mindroom.plugin_api.SystemEnrichContext": {"add_instruction": "(self, key, text, *, cache_policy)"},
    "mindroom.plugin_api.AfterAnswerContext": {"continue_with": "(self, text)", "stop": "(self)"},
    "mindroom.plugin_api.BeforeRequestContext": {"count_tokens": "(self, messages)"},
    "mindroom.plugin_api.ToolBatchCall": {"decline": "(self, reason)", "set_stage": "(self, stage)"},
    "mindroom.plugin_api.ToolBeforeCallContext": {"chat_preview": "(self)", "decline": "(self, reason)"},
    "mindroom.plugin_api.ToolAfterCallContext": {"chat_preview": "(self)"},
    "mindroom.plugin_api.ToolEnvironmentContext": {
        "set_env": "(self, name, value)",
        "unset_env": "(self, name)",
        "pass_through": "(self, name)",
        "prepend_path": "(self, directory)",
        "decline": "(self, reason)",
    },
    "mindroom.plugin_api.ContactBeforeSendContext": {
        "rewrite": "(self, text)",
        "revise": "(self, feedback)",
        "deny": "(self, reason)",
    },
    "mindroom.plugin_api.MessageEnvelope": {
        "room_id": "property",
        "requester_id": "property",
        "sender_id": "property",
        "source_kind": "property",
    },
    "mindroom.plugin_api.ModelProvider": {"stream": "(self, request)"},
    "mindroom.plugin_api.TurnOrigin": {
        "may_dispatch_without_mention": "property",
        "may_answer_interactive_prompt": "property",
    },
    "mindroom.plugin_api.ToolRuntimeContext": {
        "room_id": "property",
        "thread_id": "property",
        "resolved_thread_id": "property",
        "execution_identity": "property",
        "resolve_worker_target": "(self)",
    },
    "mindroom.plugin_api.RuntimePaths": {"env_value": "(self, name, *, default)"},
    "mindroom.plugin_api.PluginContext": {
        "settings": "property",
        "config": "property",
        "state_root": "property",
        "is_active": "(self)",
    },
    "mindroom.plugin_api.EventSource": {
        "describe_for_user": "(self, ctx)",
        "validate_subscription": "(self, ctx, *, kind, match, existing_binding)",
        "dry_run_audience": "(self, rule)",
        "matches_rule": "(self, rule, event, *, audience, has_thread_binding)",
        "check_delivery_access": "(self, ctx, *, rule, event)",
        "check_history_access": "(self, ctx, *, rule, event)",
    },
    "mindroom.plugin_api.EventSourceEmitter": {
        "deliver_notice": "(self, *, owner_user_id, room_id, event_id, text, thread_id, content)",
        "notice_receipt": "(self, *, owner_user_id, room_id, event_id)",
        "delivery_receipts": "(self, *, owner_user_id, event_id, dedupe_key, trigger_id, room_id)",
        "emit": (
            "(self, *, kind, event_id, text, title, summary, actor, thread_key, data, timestamp, "
            "owner_user_ids, audience, dedupe_key)"
        ),
    },
    "mindroom.plugin_api.PluginLifecycle": {
        "context": "(self)",
        "register_event_source": "(self, source)",
    },
    "mindroom.plugin_api.HookMessageSender": {
        "__call__": (
            "(self, room_id, body, thread_id, source_hook, extra_content, *, trigger_dispatch, mentions, wake_mentioned)"
        ),
    },
    "mindroom.plugin_http.RoomReader": {
        "human_members": "(self)",
        "power": "(self)",
        "plaintext_power": "(self)",
        "is_direct": "(self)",
        "agents": "(self)",
        "agent": "(self, agent_user_id)",
        "modes": "(self)",
        "set_modes": "(self, *, thread, reply)",
        "history": "(self)",
        "terminals": "(self, workspace, *, create)",
    },
    "mindroom.plugin_http.WorkerTerminals": {
        "open": "(self, *, cols, rows, cwd)",
        "sessions": "(self)",
        "close": "(self, session_id)",
        "attach": "(self, session_id)",
    },
    "mindroom.terminal.client.TerminalStream": {"send_input": "(self, data, *, empty_line)"},
    "mindroom.plugin_http.RoomHistory": {"since": "(self, recorded_under)"},
    "mindroom.plugin_http.WorkerRelay": {
        "http": "(self, method, path, *, service, port, headers, body)",
        "websocket": "(self, path, *, service, port, protocols, headers)",
        "relay_messages": "(self, websocket, upstream)",
        "ports": "(self)",
    },
    "mindroom.plugin_http.RoomMessenger": {
        "notice": "(self, text, *, thread_id, content)",
        "notify_members": "(self, text, *, mentions, thread_id, content)",
        "relay": "(self, text, *, mentions, thread_id, content)",
    },
    "mindroom.plugin_http.RoomPower": {
        "level": "(self, user_id)",
        "is_admin": "(self, user_id)",
        "may_send": "(self, user_id, event_type)",
    },
    "mindroom.plugin_api.HookMatrixAdmin": {
        "get_joined_rooms": "(self)",
        "retain_room": "(self, room_id)",
        "resolve_alias": "(self, alias)",
        "create_room": "(self, *, name, alias_localpart, topic, power_user_ids)",
        "invite_user": "(self, room_id, user_id)",
        "force_join_user": "(self, room_id, user_id)",
        "kick_user": "(self, room_id, user_id, *, reason)",
        "get_room_members": "(self, room_id)",
        "get_profile_avatar": "(self, user_id)",
        "get_room_state_event": "(self, room_id, event_type, state_key)",
        "add_room_to_space": "(self, space_room_id, room_id)",
        "put_room_state": "(self, room_id, event_type, state_key, content)",
    },
    "mindroom.plugin_testing.LoadedPlugin": {
        "add_room": "(self, room_id, members, *, power_levels, direct, history_visibility, key)",
        "client": "(self, user_id)",
        "sign_out": "(self, user_id)",
        "call_tool": "(self, tool, function, arguments, *, agent, sender, room)",
        "fire": "(self, event, *, agent, sender, room, body, **fields)",
    },
    "mindroom.tool_system.invocation.CallResult": {"succeeded": "property", "failure_text": "property"},
    "mindroom.history.types.HistoryScope": {"key": "property"},
    "mindroom.custom_tools.google_service.GoogleCloudToolkit": {
        "_google_cloud_credentials": "(self)",
        "_google_cloud_client": "(self, name, factory)",
        "_google_cloud_error_result": "(self, service_name, operation, exc)",
    },
}

# The attributes docs/plugins.md has a route read on an exception it catches, by owning class; each instance sets them,
# so `_MEMBERS` cannot pin them.
_EXCEPTION_ATTRIBUTES = {"mindroom.plugin_api.OAuthConnectionRequired": ["connect_url"]}

# Plugins compare with these values, and docs/hooks.md writes the event names as literals in `@hook(...)`.
_CONSTANTS = {
    "ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND": "active_thread_follow_up",
    "EVENT_AGENT_STARTED": "agent:started",
    "EVENT_AGENT_STOPPED": "agent:stopped",
    "EVENT_APPROVAL_DECIDED": "approval:decided",
    "EVENT_APPROVAL_REQUESTED": "approval:requested",
    "EVENT_BOT_READY": "bot:ready",
    "EVENT_COMPACTION_AFTER": "compaction:after",
    "EVENT_COMPACTION_BEFORE": "compaction:before",
    "EVENT_CONFIG_RELOADED": "config:reloaded",
    "EVENT_CONTACT_BEFORE_SEND": "contact:before_send",
    "EVENT_JUDGMENT_COMPLETED": "judgment:completed",
    "EVENT_MESSAGE_AFTER_RESPONSE": "message:after_response",
    "EVENT_MESSAGE_BEFORE_RESPONSE": "message:before_response",
    "EVENT_MESSAGE_CANCELLED": "message:cancelled",
    "EVENT_MESSAGE_ENRICH": "message:enrich",
    "EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM": "message:final_response_transform",
    "EVENT_MESSAGE_RECEIVED": "message:received",
    "EVENT_REACTION_RECEIVED": "reaction:received",
    "EVENT_ROOM_MEMBER_JOINED": "room:member_joined",
    "EVENT_ROOM_MEMBER_LEFT": "room:member_left",
    "EVENT_SCHEDULE_FIRED": "schedule:fired",
    "EVENT_SESSION_STARTED": "session:started",
    "EVENT_SYSTEM_ENRICH": "system:enrich",
    "EVENT_TOOL_AFTER_CALL": "tool:after_call",
    "EVENT_TOOL_BEFORE_BATCH": "tool:before_batch",
    "EVENT_TOOL_BEFORE_CALL": "tool:before_call",
    "EVENT_TOOL_ENVIRONMENT": "tool:environment",
    "EVENT_TOOL_RESULT_TRANSFORM": "tool:result_transform",
    "EVENT_TURN_AFTER_ANSWER": "turn:after_answer",
    "EVENT_TURN_BEFORE_REQUEST": "turn:before_request",
    "EVENT_TURN_ENDED": "turn:ended",
    "EVENT_TURN_PAUSED": "turn:paused",
    "EVENT_TURN_RESOLVE_PLAN": "turn:resolve_plan",
    "EVENT_TURN_RESUMED": "turn:resumed",
    "EVENT_TURN_STARTED": "turn:started",
    "ROUTER_AGENT_NAME": "router",
    "TRUSTED_INTERNAL_RELAY_SOURCE_KIND": "trusted_internal_relay",
    "VOICE_PREFIX": "🎤 ",
}


# Every manifest field docs/plugins.md documents, set as a plugin sets it.
_MANIFEST = {
    "name": "demo",
    "mindroom_plugin_api": "1.0",
    "tools_module": "tools.py",
    "oauth_module": "oauth.py",
    "memory_module": "memory.py",
    "hooks_module": "hooks.py",
    "routes_module": "routes.py",
    "lifecycle_module": "lifecycle.py",
    "origin_module": "origin.py",
    "model_module": "model.py",
    "skills": ["skills"],
    "reserved_namespaces": ["com.example.demo."],
}

# What docs/plugins.md has plugins and their tests import from other modules, which `mindroom.plugin_api` cannot re-export without
# loading FastAPI or heavier runtime dependencies, with each one's parameters written as `_SIGNATURES` writes them.
_HTTP_EXPORTS = [
    "AgentWorkspace",
    "ClientUser",
    "RoomHistory",
    "RoomMessenger",
    "RoomModes",
    "RoomPower",
    "RoomReader",
    "TerminalError",
    "WorkerRelay",
    "WorkerTerminals",
    "client_origins",
    "client_rooms",
    "client_stream",
    "client_user_oauth_access_token",
    "event_source_delivery_receipts",
    "event_source_emitter",
    "plugin_context",
    "plugin_origin_url",
    "require_client_user",
    "require_platform_administrator",
    "require_room_member",
    "require_room_messenger",
    "require_room_reader",
    "runtime_room_reader",
    "stream_room_reader",
    "tool_room_plaintext_power",
    "worker_relay",
]
_TESTING_EXPORTS = ["LoadedPlugin", "Room", "SentMessage", "TurnRefused", "load_plugin"]
_ELSEWHERE_SIGNATURES = {
    "mindroom.custom_tools.google_service.GoogleCloudToolkit": (
        "(*, name, tools, runtime_paths, credentials_manager, worker_target, runtime_config, **kwargs)"
    ),
    "mindroom.memory.refresh_agent_memory_search": "(agent_name, root, config, runtime_paths, execution_identity)",
    "mindroom.memory.write_scope_markdown_file": "(scope_path, relative_path, payload)",
    "mindroom.plugin_http.AgentWorkspace": (
        "(name, user_id, display_name, private, root, files, terminal, worker_target, config)"
    ),
    "mindroom.plugin_http.ClientUser": "(user_id)",
    "mindroom.plugin_http.RoomHistory": "(visibility)",
    "mindroom.plugin_http.RoomMessenger": "(user)",
    "mindroom.plugin_http.RoomModes": "(thread, reply, reply_in_effect)",
    "mindroom.plugin_http.RoomPower": "(power_levels, creators, encrypted)",
    "mindroom.plugin_http.RoomReader": "(user, members)",
    "mindroom.plugin_http.client_origins": "(connection)",
    "mindroom.plugin_http.client_rooms": "(request, candidates)",
    "mindroom.plugin_http.client_stream": "(websocket, room_id, *, admit, allow_native_bearer, on_invalidation)",
    "mindroom.plugin_http.client_user_oauth_access_token": "(request, user, provider_id, agent_name)",
    "mindroom.plugin_http.event_source_delivery_receipts": "(request, user, source_id, *, event_id, dedupe_key, trigger_id, room_id)",
    "mindroom.plugin_http.event_source_emitter": "(request, source_id)",
    "mindroom.plugin_http.plugin_context": "(connection)",
    "mindroom.plugin_http.plugin_origin_url": "(connection, label)",
    "mindroom.plugin_http.require_client_user": "(request)",
    "mindroom.plugin_http.require_platform_administrator": "(request)",
    "mindroom.plugin_http.require_room_member": "(request, room_id)",
    "mindroom.plugin_http.require_room_messenger": "(request, room_id)",
    "mindroom.plugin_http.require_room_reader": "(request, room_id)",
    "mindroom.plugin_http.runtime_room_reader": "(runtime_paths, user, room_id, *, expected_config)",
    "mindroom.plugin_http.stream_room_reader": "(websocket, user, room_id)",
    "mindroom.plugin_http.TerminalError": "(status_code, detail)",
    "mindroom.plugin_http.tool_room_plaintext_power": "(context)",
    "mindroom.terminal.session.TerminalInfo": "(id, cols, rows, alive, exit_code, created_at)",
    "mindroom.plugin_http.WorkerRelay": "()",
    "mindroom.plugin_http.worker_relay": "(connection, target)",
    "mindroom.plugin_testing.Room": "(room_id, members, power_levels, direct, history_visibility, key, sent)",
    "mindroom.plugin_testing.SentMessage": "(text, thread_id, source, content, mentions)",
    "mindroom.plugin_testing.load_plugin": "(path, tmp_dir, *, config, settings)",
    "mindroom.tool_system.invocation.CallResult": "(status, value, error)",
}

# The plugin API version these pins describe, and their digest.
_PINNED_VERSION = ((1, 76), "68af0651002bfa9f13aaa4a86bcc0554ff7944fb67e55a872b1f562a05a2c140")


def _is_enum(obj: object) -> bool:
    return isinstance(obj, type) and issubclass(obj, enum.Enum)


def _member_shape(obj: object) -> str:
    return "property" if isinstance(obj, property) else _parameter_shape(obj)


def _parameter_shape(obj: object) -> str:
    signature = inspect.signature(obj)
    parameters = [
        parameter.replace(annotation=inspect.Parameter.empty, default=inspect.Parameter.empty)
        for name, parameter in signature.parameters.items()
        if not name.startswith("_")
    ]
    return str(inspect.Signature(parameters))


def test_plugin_api_exports_exactly_the_supported_names() -> None:
    """Adding or removing a supported name is a deliberate change to this list."""
    assert plugin_api.__all__ == _EXPORTS
    assert all(hasattr(plugin_api, name) for name in plugin_api.__all__)


@pytest.mark.asyncio
async def test_build_embedder_uses_the_configured_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The public builder embeds queries and documents through the configured provider."""
    config = plugin_api.Config.model_validate(
        {"memory": {"embedder": {"provider": "ollama", "config": {"model": "nomic-embed-text"}}}},
    )
    vectors = {"query": [0.1], "first": [0.2], "second": [0.3]}

    def handle(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        assert data["model"] == "nomic-embed-text"
        return httpx.Response(200, json={"model": data["model"], "embeddings": [vectors[data["input"]]]})

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(ollama_embedder, "AsyncClient", partial(ollama.AsyncClient, transport=transport))
    embedder: plugin_api.Embedder = plugin_api.build_embedder(config, test_runtime_paths(tmp_path))

    live = config.model_copy(deep=True)
    live.memory.embedder.config.model = "replacement"
    assert not embedder.sends_batches
    with live_config_context(lambda: live):
        assert await embedder.aembed(["query"], purpose="query") == [[0.1]]
        assert await embedder.aembed(["first", "second"], purpose="document") == [[0.2], [0.3]]


def test_build_embedder_raises_when_blocked_by_policy(tmp_path: Path) -> None:
    """A blocked embedder is not replaced by another provider."""
    config = plugin_api.Config.model_validate({"ai_policy": {"default": []}})

    with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
        plugin_api.build_embedder(config, test_runtime_paths(tmp_path))


@pytest.fixture
def plugin_embedder_config() -> plugin_api.Config:
    """Configure one tagged embedder and two agents with initially unrestricted scopes."""
    return plugin_api.Config.model_validate(
        {
            "memory": {"embedder": {"provider": "ollama", "config": {"model": "fixture-model"}, "tags": ["local"]}},
            "agents": {"builder": {"display_name": "Builder"}, "caller": {"display_name": "Caller"}},
        },
    )


@pytest.fixture
def create_plugin_embedder(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record construction and embedding calls without contacting a provider."""
    create = Mock(spec=factory.create_configured_embedder, return_value=Mock(spec=plugin_api.Embedder))
    monkeypatch.setattr(factory, "create_configured_embedder", create)
    return create


def test_build_embedder_refuses_a_projected_worker_config_before_factory(
    plugin_embedder_config: plugin_api.Config,
    tmp_path: Path,
    create_plugin_embedder: Mock,
) -> None:
    """A runner must not construct a default embedder from a config without primary embedder settings."""
    config = plugin_api.Config.model_validate(worker_config_data(plugin_embedder_config.runtime_model_dump()))
    assert config.memory.embedder != plugin_embedder_config.memory.embedder
    runner = replace(test_runtime_paths(tmp_path), process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"})
    with pytest.raises(RuntimeError, match="requires_primary_runtime=True"):
        plugin_api.build_embedder(config, runner)
    create_plugin_embedder.assert_not_called()


def test_build_embedder_checks_live_policy_before_factory(
    plugin_embedder_config: plugin_api.Config,
    tmp_path: Path,
    create_plugin_embedder: Mock,
) -> None:
    """A stale config passed by the plugin cannot authorize construction after a reload."""
    live = plugin_embedder_config.model_copy(
        update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})},
    )

    with live_config_context(lambda: live), pytest.raises(AIPolicyError, match=r"memory\.embedder"):
        plugin_api.build_embedder(plugin_embedder_config, test_runtime_paths(tmp_path))
    create_plugin_embedder.assert_not_called()


@pytest.mark.asyncio
async def test_built_embedder_checks_live_policy_before_sync_and_async_calls(
    plugin_embedder_config: plugin_api.Config,
    tmp_path: Path,
    create_plugin_embedder: Mock,
) -> None:
    """Both call styles refuse before a retained client can send anything."""
    embedder = plugin_api.build_embedder(plugin_embedder_config, test_runtime_paths(tmp_path))
    live = plugin_embedder_config.model_copy(
        update={"ai_policy": AIPolicyConfig(default="any", purposes={"embedding": []})},
    )

    with live_config_context(lambda: live):
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            embedder.embed(["query"], purpose="query")
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            await embedder.aembed(["document"], purpose="document")
    create_plugin_embedder.return_value.embed.assert_not_called()
    create_plugin_embedder.return_value.aembed.assert_not_called()


@pytest.mark.parametrize("revoked", ["builder", "caller"])
@pytest.mark.usefixtures("create_plugin_embedder")
def test_built_embedder_checks_both_builder_and_caller_live_scopes(
    plugin_embedder_config: plugin_api.Config,
    tmp_path: Path,
    revoked: str,
) -> None:
    """Even originally unrestricted principals must not lose their live allowlists when a client is reused."""
    with agent_ai_policy_scope(plugin_embedder_config, "builder"):
        embedder = plugin_api.build_embedder(plugin_embedder_config, test_runtime_paths(tmp_path))
    live = plugin_embedder_config.model_copy(deep=True)
    live.agents[revoked].allow_ai_tags = []

    with (
        live_config_context(lambda: live),
        agent_ai_policy_scope(plugin_embedder_config, "caller"),
        pytest.raises(AIPolicyError, match=r"memory\.embedder"),
    ):
        embedder.embed(["query"], purpose="query")


@pytest.mark.parametrize("change", ["retag", "replace"])
@pytest.mark.usefixtures("create_plugin_embedder")
def test_built_embedder_does_not_borrow_live_destination_tags(
    plugin_embedder_config: plugin_api.Config,
    tmp_path: Path,
    change: str,
) -> None:
    """New tags and replacement routes do not authorize a client for the old destination."""
    embedder = plugin_api.build_embedder(plugin_embedder_config, test_runtime_paths(tmp_path))
    live = plugin_embedder_config.model_copy(deep=True)
    if change == "retag":
        live.memory.embedder.tags = ["new-tag"]
    else:
        live.memory.embedder.config.model = "replacement"
    live.ai_policy = AIPolicyConfig(default=live.memory.embedder.tags)

    with live_config_context(lambda: live), pytest.raises(AIPolicyError, match=r"memory\.embedder") as denied:
        embedder.embed(["query"], purpose="query")
    assert denied.value.destination_tags == ()


def test_plugin_requester_identities_follow_live_aliases_and_account_kinds(tmp_path: Path) -> None:
    """Tools can distinguish human owners from access-checked bots without caching alias mappings."""
    human, bridge, bot = (f"@{name}:example.com" for name in ("human", "bridge", "bot"))
    config = membership_config(tmp_path)
    paths = runtime_paths_for(config)
    managed = entity_ids(config, paths)["talent"].full_id
    config.bot_accounts = [bot]
    config.authorization.aliases = {human: [bridge, bot]}

    assert plugin_api.canonical_human_requester_id(bridge, config, paths) == human
    assert plugin_api.equivalent_requester_ids(human, config, paths) == {human, bridge}
    assert plugin_api.equivalent_requester_ids(bot, config, paths) == {bot}
    assert plugin_api.is_access_checked_requester_id(human, config, paths)
    assert plugin_api.is_access_checked_requester_id(bot, config, paths)
    assert not plugin_api.is_access_checked_requester_id(managed, config, paths)
    assert plugin_api.canonical_human_requester_id(bot, config, paths) is None

    config.agents.pop("talent")
    config.authorization.aliases = {human: [managed]}
    assert plugin_api.canonical_human_requester_id(managed, config, paths) is None
    assert plugin_api.canonical_human_requester_id(bridge, config, paths) == bridge


def test_provider_call_from_dict_keeps_strict_request_token_validation() -> None:
    """Plugins can reject a damaged request breakdown without changing best-effort reads."""
    tokens = plugin_api.TokenCounts(input_tokens=7)
    call = plugin_api.ProviderCall(
        provider_attempt_id="one",
        provider="OpenAI",
        started_at=1.5,
        duration_ms=10.0,
        outcome="completed",
        tokens=tokens,
        request_tokens=(tokens,),
    )
    payload = call.to_dict()
    assert plugin_api.ProviderCall.from_dict(payload, strict_request_tokens=True) == call
    damaged = payload | {"request_tokens": [{"input_tokens": -1}]}
    assert plugin_api.ProviderCall.from_dict(damaged, strict_request_tokens=True) is None
    best_effort = plugin_api.ProviderCall.from_dict(damaged)
    assert best_effort is not None
    assert best_effort.tokens == tokens
    assert best_effort.request_tokens == ()


def test_provider_call_keeps_optional_opaque_codex_attribution() -> None:
    """Plugins can omit attribution; a retained attempt preserves an opaque key without showing it in repr."""
    payload = {
        "provider_attempt_id": "one",
        "provider": "OpenAI Codex",
        "started_at": 1.5,
        "duration_ms": 10.0,
        "outcome": "completed",
    }
    legacy = plugin_api.ProviderCall.from_dict(payload)
    assert legacy is not None
    assert legacy.codex_usage_scope is None
    assert "codex_usage_scope" not in legacy.to_dict()

    opaque = "e865bda52861c31e"
    retained = plugin_api.ProviderCall.from_dict(payload | {"codex_usage_scope": opaque})
    assert retained is not None
    assert retained.to_dict()["codex_usage_scope"] == opaque
    assert opaque not in repr(retained)


def test_report_tool_progress_only_forwards_to_an_active_reporter() -> None:
    """A plugin can report progress during a tool call or call the same code without a listener."""
    reports: list[str] = []

    plugin_api.report_tool_progress("Before the call")
    with tool_progress_reporter(reports.append):
        plugin_api.report_tool_progress("Processed 3 of 10 files")
    plugin_api.report_tool_progress("After the call")

    assert reports == ["Processed 3 of 10 files"]


@pytest.mark.asyncio
async def test_memory_api_preserves_identity_and_records_opaque_tokens() -> None:
    """Calls project only supplied facts, reread live state and record exposures in order when bound."""
    identity = plugin_api.ToolExecutionIdentity("matrix", "writer", "@a:x", "!room:x", "$source", "$root", "session")
    records: list[plugin_api.MemoryExposure] = []
    reader = AsyncMock(side_effect=[{}, None, OSError("transport")])
    ctx = plugin_api.MemoryCallContext(
        backend="plugin:notes",
        caller="writer",
        config=MagicMock(),
        runtime_paths=MagicMock(),
        identity=identity,
        operation="get",
        session_id=identity.session_id,
        requester_id=identity.requester_id,
        scope=None,
        room_state_events_querier=reader,
        _exposures=records,
    )
    assert ctx.identity is identity
    assert ctx.operation == "get"
    assert (ctx.agent_name, ctx.team_name, ctx.room_id, ctx.thread_id) == ("writer", None, "!room:x", "$root")
    assert replace(ctx, identity=replace(identity, resolved_thread_id=None)).thread_id == "$source"
    assert await ctx.query_room_state_events("!room:x", "state") == {}
    reader.assert_awaited_once_with("!room:x", "state")
    assert await ctx.query_room_state_events("!room:x", "state") is None
    with pytest.raises(OSError, match="transport"):
        await ctx.query_room_state_events("!room:x", "state")
    team = replace(ctx, caller=("editor", "writer"), team_name="research")
    assert team.agent_name is None
    assert team.team_name == "research"
    assert ctx.exposures == ()
    ctx.expose("ref-A")
    first = ctx.exposures
    team.expose("ref-A")
    assert first == (plugin_api.MemoryExposure("plugin:notes", "ref-A"),)
    assert ctx.exposures == team.exposures == first * 2
    assert records == [plugin_api.MemoryExposure("plugin:notes", "ref-A")] * 2
    assert "ref-A" not in repr(ctx)
    assert ctx == replace(ctx, _exposures=None)
    detached = replace(ctx, identity=None, room_state_events_querier=None, _exposures=None)
    assert detached.room_id is detached.thread_id is detached.turn_id is detached.exposures is None
    assert await detached.query_room_state_events("!room:x", "state") is None
    detached.expose("ignored")
    assert len(records) == 2


def test_memory_api_safe_defaults() -> None:
    """A provider opts into capabilities; typed failures disclose no provider details."""
    assert plugin_api.MemoryCapabilities() == plugin_api.MemoryCapabilities(False, False, False)
    assert plugin_api.MemoryAddResult("created").similar == ()
    assert str(plugin_api.MemoryPolicyError()) == "Memory access denied."
    assert str(plugin_api.MemoryBackendUnavailableError()) == "Memory backend unavailable."


def test_observability_fields_preserve_positional_hook_construction() -> None:
    """Existing hook contexts accept the same positional arguments, without a telemetry value."""
    config, paths = MagicMock(), MagicMock()
    envelope = MagicMock(spec=plugin_api.MessageEnvelope)
    result = plugin_api.ResponseResult("Reply", "$reply", "sent", "ai", envelope)
    after = plugin_api.AfterResponseContext(plugin_api.EVENT_MESSAGE_AFTER_RESPONSE, config, paths, "corr", result)
    before = plugin_api.BeforeResponseContext(
        plugin_api.EVENT_MESSAGE_BEFORE_RESPONSE,
        config,
        paths,
        "corr",
        MagicMock(),
    )
    final = plugin_api.FinalResponseTransformContext(
        plugin_api.EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM,
        config,
        paths,
        "corr",
        MagicMock(),
    )
    assert before.memory_exposures == final.memory_exposures == after.memory_exposures == ()
    cancelled = plugin_api.CancelledResponseContext(
        plugin_api.EVENT_MESSAGE_CANCELLED,
        config,
        paths,
        "corr",
        MagicMock(),
    )
    ended = plugin_api.TurnLifecycleContext(
        plugin_api.EVENT_TURN_ENDED,
        config,
        paths,
        "corr",
        envelope,
        plugin_api.TurnOutcome.COMPLETED,
    )
    reaction = plugin_api.ReactionReceivedContext(
        plugin_api.EVENT_REACTION_RECEIVED,
        config,
        paths,
        "corr",
        "!room:example.org",
        "$react",
        "@user:example.org",
        "👍",
        "$reply",
        None,
    )
    assert after.run is cancelled.run is ended.run is reaction.target_run_id is None


def test_each_exported_callable_keeps_its_parameter_names_and_kinds() -> None:
    """A plugin calls these by position or keyword as documented, so each parameter's name and kind stay put.

    Protocols and classes pinned by name in `_ANNOTATION_TYPES` have no pinned constructor.
    """
    exported = {name: getattr(plugin_api, name) for name in plugin_api.__all__}
    shapes = {
        name: _parameter_shape(obj)
        for name, obj in exported.items()
        if callable(obj)
        and get_origin(obj) is not Literal
        and not _is_enum(obj)
        and not typing_extensions.is_protocol(obj)
        and name not in _ANNOTATION_TYPES
    }
    assert shapes == _SIGNATURES
    assert all(isinstance(exported[name], type) for name in _ANNOTATION_TYPES)


def test_each_exported_enum_keeps_its_member_names() -> None:
    """Plugins write members such as `ToolCategory.DEVELOPMENT`, so renaming or removing one breaks them."""
    exported = {name: getattr(plugin_api, name) for name in plugin_api.__all__}
    members = {name: list(obj.__members__) for name, obj in exported.items() if _is_enum(obj)}
    assert members == _ENUM_MEMBERS


def test_each_documented_method_and_property_keeps_its_name_and_parameters() -> None:
    """Plugins call these methods and read these properties as the docs show, so each one stays put."""
    shapes = {
        owner: {name: _member_shape(getattr(pkgutil.resolve_name(owner), name)) for name in members}
        for owner, members in _MEMBERS.items()
    }
    assert shapes == _MEMBERS


def test_each_documented_exception_attribute_is_set() -> None:
    """A route reads these attributes of an exception it catches, as the docs show, so renaming one breaks it."""
    attributes = {
        owner: [name for name in names if name in vars(pkgutil.resolve_name(owner)("message"))]
        for owner, names in _EXCEPTION_ATTRIBUTES.items()
    }
    assert attributes == _EXCEPTION_ATTRIBUTES


def test_each_exported_constant_keeps_its_value() -> None:
    """A plugin that compares with a constant's value, or writes it as a literal, breaks when the value changes."""
    exported = {name: getattr(plugin_api, name) for name in plugin_api.__all__}
    assert {name: value for name, value in exported.items() if isinstance(value, str)} == _CONSTANTS


def test_each_documented_manifest_field_is_read(tmp_path: Path) -> None:
    """MindRoom ignores unknown manifest fields, so renaming a documented one would silently drop it from every plugin."""
    root = tmp_path.resolve()
    module_files = tuple(value for key, value in _MANIFEST.items() if key.endswith("_module"))
    for module in module_files:
        (root / module).touch()
    (root / "skills").mkdir()
    (root / "mindroom.plugin.json").write_text(json.dumps(_MANIFEST))
    (root / "later").mkdir()
    (root / "later" / "mindroom.plugin.json").write_text(json.dumps({**_MANIFEST, "mindroom_plugin_api": "1.999"}))

    plugin = plugin_imports.load_plugin_base(root)

    modules = (
        plugin.tools_module_path,
        plugin.oauth_module_path,
        plugin.memory_module_path,
        plugin.hooks_module_path,
        plugin.routes_module_path,
        plugin.lifecycle_module_path,
        plugin.origin_module_path,
        plugin.model_module_path,
    )
    assert plugin.name == "demo"
    assert modules == tuple(root / module for module in module_files)
    assert (plugin.skill_dirs, plugin.reserved_namespaces) == ([root / "skills"], ("com.example.demo.",))
    with pytest.raises(plugin_imports.PluginValidationError, match=r"needs plugin API 1\.999"):
        plugin_imports.load_plugin_base(root / "later")


def test_the_entry_points_plugins_import_from_other_modules_keep_their_parameter_names_and_kinds() -> None:
    """`mindroom.plugin_http` and `mindroom.plugin_testing` export exactly their helpers, and each keeps its parameters."""
    shapes = {path: _parameter_shape(pkgutil.resolve_name(path)) for path in _ELSEWHERE_SIGNATURES}

    assert plugin_http.__all__ == _HTTP_EXPORTS
    assert plugin_testing.__all__ == _TESTING_EXPORTS
    assert shapes == _ELSEWHERE_SIGNATURES


def test_the_pins_record_the_plugin_api_version_they_describe() -> None:
    """A change to the pinned surface fails here until the version is bumped and pinned with the surface's digest."""
    pins = [
        _EXPORTS,
        _SIGNATURES,
        _ENUM_MEMBERS,
        _MEMBERS,
        _EXCEPTION_ATTRIBUTES,
        _CONSTANTS,
        _MANIFEST,
        _HTTP_EXPORTS,
        _TESTING_EXPORTS,
        _ELSEWHERE_SIGNATURES,
    ]
    digest = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()

    assert (plugin_api.PLUGIN_API_VERSION, digest) == _PINNED_VERSION, (
        "The plugin API changed: bump PLUGIN_API_VERSION in mindroom/tool_system/plugin_imports.py, the minor for an "
        f"addition and the major for a breaking change, and set _PINNED_VERSION to (the new version, {digest!r})."
    )


def test_approval_info_types_resolve_runtime_annotations() -> None:
    """Plugin schema generators can resolve the public approval payload annotations."""
    request_hints = get_type_hints(plugin_api.ApprovalRequestInfo)
    decision_hints = get_type_hints(plugin_api.ApprovalDecisionInfo)

    assert request_hints["expires_at"] is datetime
    assert request_hints["scheduled_for"] == datetime | None
    assert decision_hints["outcome"] is plugin_api.ApprovalOutcome


def test_response_result_resolves_runtime_annotations() -> None:
    """Plugins can inspect the interactive prompt's type at runtime."""
    assert get_type_hints(plugin_api.ResponseResult)["interactive_prompt"] == plugin_api.InteractivePrompt | None


def test_event_source_receipt_types_resolve_runtime_annotations() -> None:
    """FastAPI and other schema generators can resolve the receipt fields at runtime."""
    receipt = get_type_hints(plugin_api.EventSourceDeliveryReceipt)
    response = get_type_hints(plugin_api.EventSourceDeliveryReceipts)
    assert receipt["state"] == plugin_api.EventSourceDeliveryState == Literal["pending", "delivered", "not_delivered"]
    assert (
        receipt["firing_status"]
        == plugin_api.EventSourceFiringStatus
        == Literal["pending", "claimed", "delivered", "triaged_no", "failed", "skipped"]
    )
    notice = get_type_hints(plugin_api.EventSourceNoticeReceipt)
    assert notice["state"] == plugin_api.EventSourceNoticeState == Literal["pending", "delivered", "unknown"]
    assert get_type_hints(plugin_api.EventSourceEmitter.deliver_notice)["return"] is str
    assert get_type_hints(plugin_api.EventSourceEmitter.notice_receipt)["return"] is plugin_api.EventSourceNoticeReceipt
    assert response["receipts"] == tuple[plugin_api.EventSourceDeliveryReceipt, ...]
    assert response["outcome"] == Literal["found", "unknown"]
    assert (
        get_type_hints(plugin_http.event_source_delivery_receipts)["return"] is plugin_api.EventSourceDeliveryReceipts
    )


async def _room_access_context(
    tmp_path: Path,
    *,
    room_members: dict[str, tuple[str, ...] | Exception],
    current_room_id: str = "!current:example.com",
    requester_id: str = "@member:example.com",
) -> ToolRuntimeContext:
    """Build a ToolRuntimeContext with real authorization against a grant room."""
    config = membership_config(
        tmp_path,
        agent_rooms=["grant"],
        access={"current_room_members": False, "members_of_rooms": ["grant"]},
    )
    runtime_paths = runtime_paths_for(config)
    agent_id = entity_ids(config, runtime_paths)["talent"].full_id
    memberships = await membership_index(config, {"grant": {requester_id}})

    async def joined_members(room_id: str) -> nio.JoinedMembersResponse:
        entry = room_members[room_id]
        if isinstance(entry, Exception):
            raise entry
        return nio.JoinedMembersResponse(
            members=[nio.RoomMember(user_id, None, None) for user_id in (*entry, agent_id)],
            room_id=room_id,
        )

    client = AsyncMock()
    client.user_id = agent_id
    client.rooms = {room_id: MagicMock(spec=nio.MatrixRoom) for room_id in room_members}
    client.joined_members = AsyncMock(side_effect=joined_members)
    return make_test_tool_runtime_context(
        agent_name="talent",
        target=MessageTarget.resolve(room_id=current_room_id, thread_id=None, reply_to_event_id=None),
        requester_id=requester_id,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        room=None,
        agent_reply_memberships=memberships,
    )


@pytest.mark.asyncio
async def test_tool_room_plaintext_power_reads_the_turn_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tools get the same fresh power and failure modes without an implicit membership check."""
    context = await _room_access_context(tmp_path, room_members={})
    actor = context.requester_id
    create = {"type": "m.room.create", "state_key": "", "sender": actor, "content": {"room_version": "12"}}
    encryption = {"type": "m.room.encryption", "state_key": "unexpected", "content": {}}
    member = {"type": "m.room.member", "state_key": context.client.user_id, "content": {"membership": "join"}}

    async def stalled_read(_room_id: str) -> None:
        await asyncio.Event().wait()

    states = [
        nio.RoomGetStateResponse([create, member], context.room_id),
        nio.RoomGetStateResponse([create, member, encryption], context.room_id),
        nio.RoomGetStateResponse([create, member], "!foreign:example.com"),
        nio.RoomGetStateResponse([create, member | {"content": {"membership": "leave"}}], context.room_id),
    ]
    read = AsyncMock(side_effect=states)
    joined_members = AsyncMock()
    monkeypatch.setattr(context.client, "room_get_state", read)
    monkeypatch.setattr(context.client, "joined_members", joined_members)
    power = await plugin_http.tool_room_plaintext_power(context)
    assert power is not None
    assert power.is_admin(actor)
    assert await plugin_http.tool_room_plaintext_power(context) is None
    with pytest.raises(HTTPException) as wrong_room:
        await plugin_http.tool_room_plaintext_power(context)
    assert wrong_room.value.status_code == 503
    with pytest.raises(HTTPException) as left_room:
        await plugin_http.tool_room_plaintext_power(context)
    assert left_room.value.status_code == 503
    assert [call.args for call in read.await_args_list] == [(context.room_id,)] * len(states)

    monkeypatch.setattr(room_reads, "_ROOM_READ_TIMEOUT_SECONDS", 0.01)
    read.side_effect = stalled_read
    with pytest.raises(HTTPException) as stalled:
        await plugin_http.tool_room_plaintext_power(context)
    assert stalled.value.status_code == 503
    joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_resolve_accessible_room_id_allows_denies_and_validates(tmp_path: Path) -> None:
    """resolve_accessible_room_id resolves defaults and room refs, and enforces room access."""
    ctx = await _room_access_context(
        tmp_path,
        room_members={
            "!current:example.com": ("@member:example.com",),
            "!joined:example.com": ("@member:example.com",),
            "!victim:example.com": ("@victim:example.com",),
        },
    )

    assert await plugin_api.resolve_accessible_room_id(ctx) == ("!current:example.com", None)
    assert await plugin_api.resolve_accessible_room_id(ctx, "!joined:example.com") == ("!joined:example.com", None)
    assert await plugin_api.resolve_accessible_room_id(ctx, "!victim:example.com") == (
        None,
        "Not authorized to access the target room.",
    )

    unknown_room_id, unknown_error = await plugin_api.resolve_accessible_room_id(ctx, "nonexistent-room")
    assert unknown_room_id is None
    assert unknown_error is not None
    assert "Unknown room" in unknown_error

    assert await plugin_api.resolve_accessible_room_id(ctx, "   ") == (None, "room_id must be a non-empty string.")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_resolve_accessible_room_id_respects_contact_room_ok(tmp_path: Path) -> None:
    """Contact rooms stay denied by default and open only when contact_room_ok=True."""
    ctx = await _room_access_context(
        tmp_path,
        room_members={
            "!current:example.com": ("@member:example.com",),
            "!contact:example.com": ("@member:example.com",),
        },
    )
    ctx.client.rooms["!contact:example.com"].display_name = "Contact Room"
    record = MagicMock()
    record.party.return_value.owner = "@member:example.com"

    with patch(
        "mindroom.custom_tools.attachment_helpers.contact_room",
        side_effect=lambda _config, _paths, room_id, _agent: (
            (record, "a") if room_id == "!contact:example.com" else None
        ),
    ):
        assert await plugin_api.resolve_accessible_room_id(ctx, "!contact:example.com") == (
            None,
            "Not authorized to access the target room.",
        )
        assert await plugin_api.resolve_accessible_room_id(ctx, "!contact:example.com", contact_room_ok=True) == (
            "!contact:example.com",
            None,
        )
        assert await plugin_api.resolve_accessible_room_id(ctx, "Contact Room", contact_room_ok=True) == (
            "!contact:example.com",
            None,
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_resolve_accessible_room_id_catches_transport_errors(tmp_path: Path) -> None:
    """Transport errors during alias resolution or membership checks return an error tuple instead of raising."""
    ctx = await _room_access_context(
        tmp_path,
        room_members={
            "!current:example.com": ("@member:example.com",),
            "!timeout:example.com": TimeoutError("slow"),
            "!client-error:example.com": ClientError("boom"),
        },
    )
    ctx.client.room_resolve_alias = AsyncMock(side_effect=ClientError("alias lookup failed"))

    assert await plugin_api.resolve_accessible_room_id(ctx, "!timeout:example.com") == (
        None,
        "Could not verify access to the target room.",
    )
    assert await plugin_api.resolve_accessible_room_id(ctx, "!client-error:example.com") == (
        None,
        "Could not verify access to the target room.",
    )
    assert await plugin_api.resolve_accessible_room_id(ctx, "#alias:example.com") == (
        None,
        "Could not verify access to the target room.",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_shared_room_ids_filters_preserves_order_handles_errors_and_contact_flag(tmp_path: Path) -> None:
    """shared_room_ids preserves room order, enforces current membership, drops errored rooms, and honors contact_room_ok."""
    ctx = await _room_access_context(
        tmp_path,
        room_members={
            "!z-room:example.com": ("@member:example.com",),
            "!denied:example.com": ("@victim:example.com",),
            "!client-error:example.com": ClientError("boom"),
            "!timeout:example.com": TimeoutError("slow"),
            "!contact-joined:example.com": ("@member:example.com",),
            "!contact-invited:example.com": ("@other:example.com",),
            "!current:example.com": ("@other:example.com",),
            "!a-room:example.com": ("@member:example.com",),
        },
    )
    record = MagicMock()
    record.party.return_value.owner = "@member:example.com"
    contact_rooms = {"!contact-joined:example.com", "!contact-invited:example.com"}

    with patch(
        "mindroom.custom_tools.attachment_helpers.contact_room",
        side_effect=lambda _config, _paths, room_id, _agent: (record, "a") if room_id in contact_rooms else None,
    ):
        # Current room and an invited-but-not-joined contact room are allowed by resolve_accessible_room_id,
        # while shared_room_ids strictly requires the requester to be joined right now.
        assert await plugin_api.resolve_accessible_room_id(ctx) == ("!current:example.com", None)
        assert await plugin_api.resolve_accessible_room_id(
            ctx,
            "!contact-invited:example.com",
            contact_room_ok=True,
        ) == ("!contact-invited:example.com", None)

        assert await plugin_api.shared_room_ids(ctx) == [
            "!z-room:example.com",
            "!a-room:example.com",
        ]
        assert await plugin_api.shared_room_ids(ctx, contact_room_ok=True) == [
            "!z-room:example.com",
            "!contact-joined:example.com",
            "!a-room:example.com",
        ]


def test_compaction_hook_context_keeps_positional_construction(tmp_path: Path) -> None:
    """CompactionHookContext still accepts pre-1.40 positional arguments with new kw-only fields defaulting to None."""
    config = membership_config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    scope = HistoryScope(kind="agent", scope_id="general")
    ctx = plugin_api.CompactionHookContext(
        plugin_api.EVENT_COMPACTION_AFTER,
        config,
        runtime_paths,
        "corr-1",
        "general",
        scope,
        "!room:example.com",
        "$thread",
        (),
        "session-1",
        500,
        120,
        "Summary text",
    )
    assert (ctx.agent_name, ctx.token_count_before, ctx.token_count_after, ctx.compaction_summary) == (
        "general",
        500,
        120,
        "Summary text",
    )
    assert (
        ctx.workspace_root,
        ctx.kind,
        ctx.mode,
        ctx.summary_model,
        ctx.compacted_at,
        ctx.compacted_run_count,
        ctx.requester_id,
    ) == (None, None, None, None, None, None, None)
