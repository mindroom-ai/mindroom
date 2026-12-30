"""Fire one scheduled task: hook emission, message construction, Matrix delivery, failure notices."""

from __future__ import annotations

import hashlib
import typing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from mindroom.agent_activity.models import now_ms
from mindroom.agent_activity.recorder import ActivityContext, activity_enabled, record_activity
from mindroom.constants import ORIGINAL_SENDER_KEY, PER_FIRE_THREAD_ROOT_KEY, SKIP_MENTIONS_KEY, SOURCE_KIND_KEY
from mindroom.dispatch_source import SCHEDULED_SOURCE_KIND, SILENT_SCHEDULE_SOURCE_KIND
from mindroom.entity_resolution import entity_identity_registry
from mindroom.failure_text import failure_text
from mindroom.hooks.context import HookBindings, ScheduleFiredContext
from mindroom.hooks.execution import emit
from mindroom.hooks.sender import build_hook_message_sender
from mindroom.hooks.state import (
    build_hook_room_state_events_querier,
    build_hook_room_state_putter,
    build_hook_room_state_querier,
    build_hook_room_state_snapshot_querier,
)
from mindroom.hooks.types import EVENT_SCHEDULE_FIRED
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix import client_delivery
from mindroom.matrix.mentions import format_message_with_mentions, resolve_mentioned_user_ids_from_text
from mindroom.matrix.message_builder import build_message_content, silent_wake_extra_content, wake_event_type
from mindroom.matrix.provenance import FrozenContent
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix_content_keys import SCHEDULED_HISTORY_LIMIT_KEY, SCHEDULED_MODEL_KEY, SCHEDULED_TASK_ID_KEY
from mindroom.message_target import MessageTarget
from mindroom.scheduling.recurring_schedule import (
    RecurringDeliveryHeldError,
    prepare_recurring_delivery,
    recurring_delivery_content,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.registry import HookRegistrySource
    from mindroom.hooks.types import HookMatrixAdmin
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.scheduling.recurring_schedule import RecurringOccurrence
    from mindroom.scheduling.tasks import ScheduledWorkflow

__all__ = [
    "ScheduledWorkflowOutcome",
    "execute_scheduled_workflow",
    "scheduled_trigger_message_type",
    "send_scheduled_failure_notice",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class ScheduledWorkflowOutcome:
    """Typed result of firing one scheduled workflow."""

    status: Literal["delivered", "suppressed", "failed", "retry", "held"]
    failure_reason: str | None = None
    event_id: str | None = field(default=None, compare=False)


class _InvalidScheduledTriggerError(ValueError):
    """The authored trigger cannot be delivered for this occurrence."""


def _validate_scheduled_workflow_message(message_text: str) -> None:
    """Reject an empty trigger body before Matrix accepts it as delivered."""
    if not message_text.strip():
        msg = "Scheduled workflow message is empty after hooks"
        raise _InvalidScheduledTriggerError(msg)


async def _build_workflow_message_content(
    workflow: ScheduledWorkflow,
    target: MessageTarget,
    config: Config,
    runtime_paths: RuntimePaths,
    message_text: str,
    conversation_reader: ConversationReader,
) -> dict[str, typing.Any]:
    """Build Matrix message content for a scheduled workflow."""
    if workflow.new_thread:
        return format_message_with_mentions(
            config,
            runtime_paths,
            message_text,
            thread_event_id=None,
        )
    automated_message = (
        f"⏰ [Automated Task]\n{message_text}\n\n_Note: Automated task - follow-up expected when complete._"
    )
    latest_thread_event_id = None
    if target.resolved_thread_id is not None and not workflow.silent:
        latest_thread_event_id = await conversation_reader.latest_thread_event_id(
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
        )
    return format_message_with_mentions(
        config,
        runtime_paths,
        automated_message,
        thread_event_id=None if workflow.silent else target.resolved_thread_id,
        latest_thread_event_id=latest_thread_event_id,
    )


async def _build_scheduled_failure_content(
    target: MessageTarget,
    error_message: str,
    conversation_reader: ConversationReader,
) -> dict[str, typing.Any]:
    """Build a failure message that follows the scheduled workflow target."""
    latest_thread_event_id = None
    if target.resolved_thread_id is not None:
        latest_thread_event_id = await conversation_reader.latest_thread_event_id(
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
        )
    return build_message_content(
        body=error_message,
        thread_event_id=target.resolved_thread_id,
        latest_thread_event_id=latest_thread_event_id,
        # It echoes the task description, which may name agents.
        extra_content={SKIP_MENTIONS_KEY: True},
    )


async def send_scheduled_failure_notice(
    client: nio.AsyncClient,
    target: MessageTarget,
    error_message: str,
    conversation_reader: ConversationReader,
) -> None:
    """Send a visible failure notice that follows the scheduled workflow target."""
    error_content = await _build_scheduled_failure_content(target, error_message, conversation_reader)
    await client_delivery.send_message_outcome(client, target.room_id, error_content, provenance=SYSTEM_OUTPUT)


async def _notify_scheduled_workflow_failure(
    client: nio.AsyncClient,
    workflow: ScheduledWorkflow,
    target: MessageTarget,
    error: str,
    conversation_reader: ConversationReader,
) -> None:
    """Send the visible failure notice for one scheduled workflow when possible."""
    error_message = f"❌ Scheduled task failed: {workflow.description}\nError: {error!s}"
    error_content = await _build_scheduled_failure_content(target, error_message, conversation_reader)
    try:
        await client_delivery.send_message_outcome(client, target.room_id, error_content, provenance=SYSTEM_OUTPUT)
    except Exception:
        logger.exception("Failed to send scheduled workflow failure message")


async def _prepare_scheduled_trigger(
    client: nio.AsyncClient,
    workflow: ScheduledWorkflow,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader,
    hook_registry_state: HookRegistrySource,
    task_id: str,
    matrix_admin: HookMatrixAdmin | None,
    target: MessageTarget,
    correlation_id: str,
) -> dict[str, typing.Any] | None:
    """Run hooks and build content before a recurring delivery is frozen."""
    message_text = workflow.message
    hook_registry = hook_registry_state.registry
    if hook_registry.has_hooks(EVENT_SCHEDULE_FIRED):
        bindings = HookBindings(
            registry_state=hook_registry_state,
            message_sender=build_hook_message_sender(
                client,
                config,
                runtime_paths,
                conversation_reader=conversation_reader,
            ),
            matrix_admin=matrix_admin,
            room_state_querier=build_hook_room_state_querier(client),
            room_state_events_querier=build_hook_room_state_events_querier(client),
            room_state_snapshot_querier=build_hook_room_state_snapshot_querier(client),
            room_state_putter=build_hook_room_state_putter(client),
        )
        context = ScheduleFiredContext(
            **bindings.context_kwargs(
                EVENT_SCHEDULE_FIRED,
                config=config,
                runtime_paths=runtime_paths,
                correlation_id=correlation_id,
            ),
            task_id=task_id,
            workflow=workflow,
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
            created_by=workflow.created_by,
            message_text=message_text,
        )
        await emit(hook_registry, EVENT_SCHEDULE_FIRED, context)
        if context.suppress:
            logger.info("Scheduled workflow suppressed by hook", task_id=task_id, room_id=target.room_id)
            return None
        message_text = context.message_text

    _validate_scheduled_workflow_message(message_text)
    content = await _build_workflow_message_content(
        workflow,
        target,
        config,
        runtime_paths,
        message_text,
        conversation_reader,
    )
    if workflow.created_by:
        content[ORIGINAL_SENDER_KEY] = workflow.created_by
    content[SOURCE_KIND_KEY] = SILENT_SCHEDULE_SOURCE_KIND if workflow.silent else SCHEDULED_SOURCE_KIND
    if workflow.silent:
        content.update(silent_wake_extra_content(task_id, workflow.description, target.resolved_thread_id))
    else:
        content[SCHEDULED_TASK_ID_KEY] = task_id
        if workflow.new_thread:
            content[PER_FIRE_THREAD_ROOT_KEY] = True
    if workflow.history_limit is not None:
        content[SCHEDULED_HISTORY_LIMIT_KEY] = workflow.history_limit
    if workflow.model is not None:
        content[SCHEDULED_MODEL_KEY] = workflow.model
    return content


def scheduled_trigger_message_type(silent: bool) -> str:
    """Return the Matrix event type a workflow's trigger is sent as."""
    return wake_event_type(silent=silent)


def _workflow_digest(workflow: ScheduledWorkflow) -> str:
    return hashlib.sha256(workflow.model_dump_json().encode()).hexdigest()


async def _deliver_scheduled_trigger(
    client: nio.AsyncClient,
    workflow: ScheduledWorkflow,
    target: MessageTarget,
    content: dict[str, typing.Any],
    occurrence: RecurringOccurrence | None,
    owner_stopped: Callable[[], bool],
    task_id: str,
) -> ScheduledWorkflowOutcome:
    """Freeze recurring content before sending and classify the typed Matrix result."""
    if occurrence is not None and occurrence.checkpoint.prepared is None:
        prepared = await client_delivery.prepare_message_content(
            client,
            target.room_id,
            content,
            provenance=SYSTEM_OUTPUT,
        )
        if isinstance(prepared, client_delivery.MatrixDeliveryFailure):
            status = (
                "failed" if prepared.kind is client_delivery.MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE else "retry"
            )
            return ScheduledWorkflowOutcome(status=status, failure_reason=prepared.detail)
        if owner_stopped():
            # A stopping owner's client is disposed under a durable upload's wait, which then falls back to truncated
            # text; the replacement prepares the trigger again instead.
            return ScheduledWorkflowOutcome(status="retry", failure_reason="owner stopped during preparation")
        occurrence = await prepare_recurring_delivery(occurrence, prepared, client.device_id)

    message_type = scheduled_trigger_message_type(workflow.silent)
    if occurrence is None:
        # A one-time task fires once per saved workflow: a replacement's repeat stays one event, an edit posts anew.
        digest = _workflow_digest(workflow)[:16]
        delivered = await client_delivery.send_message_outcome(
            client,
            target.room_id,
            content,
            message_type=message_type,
            provenance=SYSTEM_OUTPUT,
            transaction_id=f"schedule_{target.room_id}_{task_id}_{digest}",
        )
    else:
        assert occurrence.checkpoint.prepared is not None
        delivered = await client_delivery.send_frozen_outcome(
            client,
            target.room_id,
            FrozenContent(occurrence.checkpoint.prepared.content),
            message_type=message_type,
            transaction_id=occurrence.transaction_id,
        )
    if isinstance(delivered, client_delivery.MatrixDeliveryFailure):
        # Once frozen, keep the trigger even if a later send rejects its content; a stopped owner's replacement sends.
        return ScheduledWorkflowOutcome(
            status="retry" if occurrence is not None or owner_stopped() else "failed",
            failure_reason=delivered.detail,
        )
    logger.info(
        "Executed scheduled workflow",
        description=workflow.description,
        thread_id=target.resolved_thread_id,
        new_thread=workflow.new_thread,
        event_id=delivered.event_id,
    )
    return ScheduledWorkflowOutcome(status="delivered", event_id=delivered.event_id)


async def execute_scheduled_workflow(
    client: nio.AsyncClient,
    workflow: ScheduledWorkflow,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation_reader: ConversationReader,
    hook_registry_state: HookRegistrySource,
    task_id: str = "scheduled-task",
    matrix_admin: HookMatrixAdmin | None = None,
    *,
    occurrence: RecurringOccurrence | None = None,
    owner_stopped: Callable[[], bool] = lambda: False,
) -> ScheduledWorkflowOutcome:
    """Execute a scheduled workflow by posting its message to the thread.

    Its `schedule:fired` hooks run under ``hook_registry_state``, the scheduled-task runtime's hook lifetime.
    """
    if not workflow.room_id:
        logger.error("Cannot execute workflow without room_id")
        return ScheduledWorkflowOutcome(status="failed", failure_reason="missing room_id")

    target = MessageTarget.for_scheduled_task(workflow)
    started = now_ms()
    content = None

    with bound_log_context(**target.log_context):
        try:
            content = recurring_delivery_content(occurrence, client.device_id) if occurrence is not None else None
            if content is None:
                content = await _prepare_scheduled_trigger(
                    client,
                    workflow,
                    config,
                    runtime_paths,
                    conversation_reader,
                    hook_registry_state,
                    task_id,
                    matrix_admin,
                    target,
                    f"{EVENT_SCHEDULE_FIRED}:{occurrence.transaction_id if occurrence is not None else task_id}",
                )
            outcome = (
                ScheduledWorkflowOutcome(status="suppressed", failure_reason="suppressed by hook")
                if content is None
                else await _deliver_scheduled_trigger(
                    client,
                    workflow,
                    target,
                    content,
                    occurrence,
                    owner_stopped,
                    task_id,
                )
            )
        except _InvalidScheduledTriggerError as error:
            outcome = ScheduledWorkflowOutcome(status="failed", failure_reason=str(error))
        except RecurringDeliveryHeldError as error:
            outcome = ScheduledWorkflowOutcome(status="held", failure_reason=str(error))
        except Exception as error:
            logger.exception("Failed to execute scheduled workflow")
            outcome = ScheduledWorkflowOutcome(
                status="retry" if occurrence is not None else "failed",
                failure_reason=failure_text(error),
            )
        if outcome.status in {"retry", "held"}:
            logger.warning(
                "Scheduled delivery remains pending",
                task_id=task_id,
                status=outcome.status,
                reason=outcome.failure_reason,
            )
        elif activity_enabled(runtime_paths):
            try:
                _record_schedule(
                    client,
                    workflow,
                    config,
                    runtime_paths,
                    task_id,
                    occurrence,
                    target,
                    outcome,
                    content,
                    started,
                )
            except Exception:
                logger.warning("scheduled_task_activity_record_failed")
        if outcome.status == "failed":
            assert outcome.failure_reason is not None
            await _notify_scheduled_workflow_failure(
                client,
                workflow,
                target,
                outcome.failure_reason,
                conversation_reader,
            )
        return outcome


def _record_schedule(
    client: nio.AsyncClient,
    workflow: ScheduledWorkflow,
    config: Config,
    paths: RuntimePaths,
    task_id: str,
    occurrence: RecurringOccurrence | None,
    target: MessageTarget,
    outcome: ScheduledWorkflowOutcome,
    content: dict[str, typing.Any] | None,
    started: int,
) -> None:
    registry = entity_identity_registry(config, paths)
    mentioned = (
        content.get("m.mentions", {}).get("user_ids", ())
        if content is not None
        else resolve_mentioned_user_ids_from_text(workflow.message, config, paths)
    )
    names = {registry.current_entity_name_for_user_id(user_id, include_router=False) for user_id in mentioned} - {None}
    if not names:
        names.add(registry.current_entity_name_for_user_id(client.user_id))
    run = occurrence.transaction_id if occurrence else _workflow_digest(workflow)
    for name in names:
        if name is not None:
            record_activity(
                config,
                paths,
                ActivityContext(name, workflow.created_by, target.room_id, target.resolved_thread_id, outcome.event_id),
                "schedule",
                (target.room_id, task_id, run, name),
                "completed" if outcome.status == "delivered" else "failed",
                "Scheduled task delivery",
                timestamp_ms=started,
                duration_ms=max(0, now_ms() - started),
                raw_status=outcome.status,
            )
