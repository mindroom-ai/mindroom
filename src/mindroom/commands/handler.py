"""Command handling helpers extracted from bot dispatch logic."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from mindroom.authorization import (
    is_sender_allowed_for_entity_replies_in_room,
)
from mindroom.command_registry import CommandContext, command_has_side_effects
from mindroom.commands import config_confirmation
from mindroom.commands.auto_approve_commands import handle_auto_approve_command
from mindroom.commands.compact_commands import handle_compact_command
from mindroom.commands.config_commands import handle_config_command
from mindroom.commands.desktop_commands import (
    DesktopCommandScope,
    desktop_room_agent,
    handle_desktop_command,
)
from mindroom.commands.encryption_commands import handle_e2ee_command, handle_encrypt_command
from mindroom.commands.goal_commands import handle_goal_command
from mindroom.commands.mode_commands import handle_mode_command
from mindroom.commands.model_commands import handle_model_command, handle_structured_model_command
from mindroom.commands.now_command import handle_now_command
from mindroom.commands.parsing import Command, CommandType, get_compact_command_entries
from mindroom.commands.reply_mode_commands import handle_reply_mode_command
from mindroom.commands.room_model_commands import handle_room_model_command
from mindroom.commands.thread_mode_commands import handle_thread_mode_command
from mindroom.entity_resolution import (
    configured_routable_entity_ids_for_room,
    entity_identity_registry,
    persisted_bot_user_ids,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.room_membership import room_membership_is_complete
from mindroom.message_target import MessageTarget
from mindroom.model_selection import MODEL_SELECTION_CONTENT_KEY
from mindroom.plugin_context import build_plugin_context
from mindroom.requester_identity import is_platform_administrator, resolve_human_requester_alias
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.scheduling.errors import SchedulingError, refused_for_power
from mindroom.scheduling.tasks import (
    cancel_all_scheduled_tasks,
    cancel_scheduled_task,
    list_scheduled_tasks,
)
from mindroom.tool_jobs.client_cancel import (
    JobCancelRequest,
    cancel_jobs_command,
    conversation_jobs,
    jobs_listing,
    person_may_cancel,
)
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.plugins import PluginInactiveError, config_plugins
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.workflow_runs.answers import answer_command
from mindroom.workflow_runs.graph import redacted_title
from mindroom.workflow_runs.models import WorkflowRunState, display_run_status
from mindroom.workflow_runs.saved import SavedWorkflow, list_saved

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    import nio
    import structlog

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.commands.compact_commands import AdmitCompaction
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.desktop.identity import DesktopControllerIdentity
    from mindroom.event_journal.goals import GoalStore
    from mindroom.event_journal.replies import AppliedTransition
    from mindroom.matrix.identity import MatrixID
    from mindroom.model_selection import CommandResultContent
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.plugins import ConfigPlugins, PluginReloadResult
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.models import WorkflowRun

__all__ = ["CommandHandlerContext", "generate_welcome_message_for_room", "handle_command"]

logger = get_logger(__name__)

_SCHEDULE_COMMAND_TYPES = frozenset({CommandType.LIST_SCHEDULES, CommandType.CANCEL_SCHEDULE})
# Desktop pairing, confirmations, and admin changes need the human in person.
_COMMAND_TYPES_AN_ENTITY_MAY_RUN_FOR_A_HUMAN = _SCHEDULE_COMMAND_TYPES | {
    CommandType.HELP,
    CommandType.MODE,
    CommandType.MODEL,
    CommandType.UNKNOWN,
}
_PLUGIN_COMMAND_TIMEOUT_SECONDS = 30.0


async def _background_jobs_command(
    context: CommandHandlerContext,
    room: nio.MatrixRoom,
    command: Command,
    requester_user_id: str,
    thread_id: str | None,
) -> str:
    """List or cancel the background jobs of this conversation, for clients without the jobs bar."""
    runtime = get_background_runtime(context.runtime_paths)
    if runtime is None:
        return "Background jobs are not enabled."
    if command.type == CommandType.JOBS:
        return jobs_listing(conversation_jobs(runtime, room_id=room.room_id, thread_id=thread_id))

    def may_cancel(job: BackgroundJob) -> bool:
        return person_may_cancel(
            requester_user_id,
            config=context.config,
            runtime_paths=context.runtime_paths,
            may_talk=lambda sender: is_sender_allowed_for_entity_replies_in_room(
                sender,
                [job.owner.recipient],
                context.config,
                room.room_id,
                context.runtime_paths,
                context.agent_reply_memberships,
            ),
        )

    return await cancel_jobs_command(
        runtime,
        room_id=room.room_id,
        request=JobCancelRequest(job_id=command.args["job_id"], thread_id=thread_id),
        may_cancel=may_cancel,
    )


def _format_workflows_listing(
    runs: Sequence[WorkflowRun],
    saved: Sequence[tuple[str, SavedWorkflow]],
    *,
    statuses: Mapping[str, str] | None = None,
) -> str:
    """Format recent workflow runs and saved workflows for chat output (`!workflows`)."""
    sections: list[str] = []
    if runs:
        statuses = statuses or {}
        lines = [
            f"- {run.agent_name}: `{run.run_id}` ({statuses.get(run.run_id, run.state.value)}, attempt {run.attempt})"
            + (f": {title}" if (title := redacted_title(run.title)) else "")
            for run in runs
        ]
        sections.append("Workflow runs:\n" + "\n".join(lines))
    if saved:
        lines = [
            f"- {agent}: `{item.name}`"
            + (f": {item.description}" if item.description else "")
            + (f" (args: {', '.join(f'`{arg}`' for arg in item.args)})" if item.args else "")
            for agent, item in saved
        ]
        sections.append("Saved workflows:\n" + "\n".join(lines))
    return "\n\n".join(sections) or "No workflow runs or saved workflows here."


async def _workflows_command(
    context: CommandHandlerContext,
    room: nio.MatrixRoom,
    requester_user_id: str,
    thread_id: str | None,
) -> str:
    """List the requester's workflow runs here and the saved workflows of workflow-enabled agents in the room."""
    if context.workflow_engine is None:
        return "Workflows are not running here."
    candidate_entities = await context.responder_candidates_for_room(room, requester_user_id)
    engine = context.workflow_engine

    def load_listing() -> str:
        runs = engine.store.list_runs(
            owner_user_id=requester_user_id,
            room_id=room.room_id,
            thread_root_event_id=thread_id,
            top_level_only=True,
            limit=20,
        )
        statuses = {
            run.run_id: display_run_status(run, engine.store.nodes(run.run_id, light=True))
            for run in runs
            if run.state in (WorkflowRunState.STARTING, WorkflowRunState.WAITING)
        }
        saved: list[tuple[str, SavedWorkflow]] = []
        if candidate_entities:
            registry = entity_identity_registry(context.config, context.runtime_paths)
            agents = dict.fromkeys(
                name
                for entity_id in candidate_entities
                if (name := registry.current_entity_name_for_user_id(entity_id.full_id, include_router=False))
                and name in context.config.agents
                and "workflow" in context.config.resolve_agent(name).tools.tool_names
            )
            for name in sorted(agents):
                identity = build_requester_execution_identity(
                    agent_name=name,
                    runtime_paths=context.runtime_paths,
                    requester_id=requester_user_id,
                )
                storage = resolve_agent_storage(
                    name,
                    context.config,
                    context.runtime_paths,
                    execution_identity=identity,
                )
                workspace = storage.workspace(context.config, context.runtime_paths).root
                with suppress(OSError, ValueError):
                    saved.extend((name, item) for item in list_saved(workspace))
        return _format_workflows_listing(runs, saved, statuses=statuses)

    return await asyncio.to_thread(load_listing)


class _CommandEvent(Protocol):
    """Minimal canonical text-event shape required by command handling."""

    @property
    def sender(self) -> str: ...

    @property
    def event_id(self) -> str: ...

    @property
    def source(self) -> dict[str, Any]: ...


class _CommandResultRecorder(Protocol):
    """Checkpoint readable text and optional structured metadata together."""

    def __call__(self, response_text: str, *, extra_content: CommandResultContent | None = None) -> Awaitable[None]:
        """Save one authoritative command result."""


@dataclass(frozen=True)
class CommandHandlerContext:
    """Dependencies required by command handling."""

    client: nio.AsyncClient
    config: Config
    runtime_paths: RuntimePaths
    logger: structlog.stdlib.BoundLogger
    stable_target: MessageTarget
    record_handled_turn: Callable[[str], Awaitable[None]]
    record_command_result: _CommandResultRecorder
    send_response: Callable[[str], Awaitable[str | None]]
    agent_reply_memberships: AgentReplyMembershipIndex
    responder_candidates_for_room: Callable[[nio.MatrixRoom, str], Awaitable[list[MatrixID]]]
    reload_plugins: Callable[[], Awaitable[PluginReloadResult]]
    controller_identity: Callable[[str], DesktopControllerIdentity]
    # Runs saved schedules.
    scheduled_tasks: ScheduledTaskRuntime
    # Writes one room state event through the room's steward: (room_id, event_type, content, state_key=...).
    put_room_state: Callable[..., Awaitable[bool | None]]
    # The same write, returning the homeserver's answer (None without a steward) so a refusal can be quoted.
    room_state_response: Callable[..., Awaitable[nio.RoomPutStateResponse | nio.RoomPutStateError | None]]
    # Whether the room's steward holds the power to write one state event type: (room_id, event_type).
    steward_may_write_state: Callable[[str, str], bool]
    plugins: ConfigPlugins
    budget_monitor: BudgetMonitor | None = None
    # Takes `!answer` for the questions of workflow runs.
    workflow_engine: WorkflowEngine | None = None
    admit_compaction: AdmitCompaction | None = None
    current_config: Callable[[], Config] | None = None
    applied_desktop_share_config: Callable[[], Config] | None = None
    agent_name: str = ""
    goals: GoalStore | None = None
    receipt_order: int | None = None
    after_goal_stop: Callable[[str, AppliedTransition], Awaitable[None]] | None = None


def _format_agent_description(agent_name: str, config: Config, tools: ToolRegistry) -> str:
    """Format a concise agent description for the welcome message."""
    if agent_name in config.agents:
        agent_config = config.agents[agent_name]
        tool_names = resolve_agent_tools(config, agent_name, tools).tool_names
        desc_parts = []

        # Add role first
        if agent_config.role:
            desc_parts.append(agent_config.role)

        # Add tools with better formatting
        if tool_names:
            # Wrap each tool name in backticks
            formatted_tools = [f"`{tool}`" for tool in tool_names[:3]]
            tools_str = ", ".join(formatted_tools)
            if len(tool_names) > 3:
                tools_str += f" +{len(tool_names) - 3} more"
            desc_parts.append(f"(🔧 {tools_str})")

        return " ".join(desc_parts) if desc_parts else ""

    if agent_name in config.teams:
        team_config = config.teams[agent_name]
        agent_count = len(team_config.agents)
        noun = "agent" if agent_count == 1 else "agents"
        team_desc = f"Team of {agent_count} {noun}"
        if team_config.role:
            return f"{team_config.role} ({team_desc})"
        return team_desc

    return ""


def _format_welcome_message(
    candidate_entities: Iterable[MatrixID],
    config: Config,
    runtime_paths: RuntimePaths,
) -> str:
    """Generate the welcome message text for resolved responder candidates."""
    entity_list = []
    candidate_entity_ids = list(candidate_entities)
    registry = entity_identity_registry(config, runtime_paths) if candidate_entity_ids else None
    tools = config_plugins(config, runtime_paths).tools
    for entity_id in candidate_entity_ids:
        assert registry is not None
        entity_name = registry.current_entity_name_for_user_id(entity_id.full_id, include_router=False)
        if entity_name is None:
            continue
        description = _format_agent_description(entity_name, config, tools)
        entity_entry = f"• **{config.entity_display_name(entity_name)}** (alias `{entity_name}`)"
        if description:
            entity_entry += f": {description}"
        entity_list.append(entity_entry)

    welcome_msg = "🎉 **Welcome to MindRoom!**\n\nThe AI agents and teams in this room answer you directly. 🤖\n\n"

    if entity_list:
        welcome_msg += "🧠 **Available agents and teams in this room:**\n"
        welcome_msg += "\n".join(entity_list)
        welcome_msg += "\n\n"

    quick_commands = "\n".join(get_compact_command_entries())
    welcome_msg += (
        "💬 **How to interact:**\n"
        "• Mention an agent or team with @ to get their attention using its configured alias\n"
        "• Use `/help` to see available commands (or `!help` in clients that intercept `/`, such as Element)\n"
        "• Agents stay in existing Matrix threads, including compatible plain replies from bridges and non-thread clients\n"
        "• Multiple agents can collaborate when you mention them together; mention a team directly for its team workflow\n"
        "• 🎤 Voice messages are automatically transcribed and work perfectly!\n\n"
        "⚡ **Quick commands:**\n"
        f"{quick_commands}\n\n"
        "✨ Feel free to ask any agent or team for help or start a conversation!"
    )

    return welcome_msg


def generate_welcome_message_for_room(room_id: str, config: Config, runtime_paths: RuntimePaths) -> str:
    """Generate the welcome of a configured room, which lists the responders the config assigns to it."""
    candidate_entities = configured_routable_entity_ids_for_room(config, room_id, runtime_paths)
    return _format_welcome_message(candidate_entities, config, runtime_paths)


def _require_response_event_id(raw_response_event_id: str | None) -> str:
    """Return one visible Matrix response ID or keep the command retryable."""
    if isinstance(raw_response_event_id, str) and raw_response_event_id:
        return raw_response_event_id
    msg = "Command response delivery did not return a Matrix event ID"
    raise RuntimeError(msg)


def _format_plugin_reload_summary(result: PluginReloadResult) -> str:
    """Return a short user-facing summary for one plugin reload."""
    plugin_count = len(result.active_plugin_names)
    task_label = "task" if result.cancelled_task_count == 1 else "tasks"
    plugin_label = "plugin" if plugin_count == 1 else "plugins"
    active_plugins = ", ".join(result.active_plugin_names) if result.active_plugin_names else "none"
    summary = (
        f"✅ Reloaded {plugin_count} {plugin_label}; cancelled {result.cancelled_task_count} {task_label}; "
        f"active: {active_plugins}"
    )
    if result.skipped:
        summary += "; skipped: " + "; ".join(f"{plugin.path} ({plugin.error})" for plugin in result.skipped)
    return summary


def _room_admin_sender(context: CommandHandlerContext, event: _CommandEvent, requester_user_id: str) -> str:
    """Return the sender whose room power may authorize a room-admin command besides the requester."""
    # A managed entity's own room power never authorizes a command it posted for a human.
    if event.sender in persisted_bot_user_ids(context.runtime_paths):
        return requester_user_id
    return event.sender


async def _run_schedule_command(
    context: CommandHandlerContext,
    room: nio.MatrixRoom,
    command: Command,
) -> str:
    """Run one schedule command and return its reply, raising ``SchedulingError`` when the operation did not happen."""
    thread_id = context.stable_target.resolved_thread_id
    if command.type == CommandType.LIST_SCHEDULES:
        return await list_scheduled_tasks(
            client=context.client,
            room_id=room.room_id,
            runtime_paths=context.runtime_paths,
            thread_id=thread_id,
            config=context.config,
        )
    if command.args.get("cancel_all", False):
        return await cancel_all_scheduled_tasks(
            client=context.client,
            room_id=room.room_id,
            runtime_paths=context.runtime_paths,
            task_runtime=context.scheduled_tasks,
        )
    return await cancel_scheduled_task(
        client=context.client,
        room_id=room.room_id,
        task_id=command.args["task_id"],
        runtime_paths=context.runtime_paths,
        task_runtime=context.scheduled_tasks,
    )


async def _run_plugin_command(  # noqa: PLR0911
    context: CommandHandlerContext,
    room: nio.MatrixRoom,
    event: _CommandEvent,
    command: Command,
    requester_user_id: str,
    *,
    acts_for_requester: bool,
) -> str:
    unavailable = "❌ This plugin command is no longer available."
    registered = context.plugins.commands.match_plugin_command(command.args["name"])
    if registered is None:
        return unavailable
    metadata = registered.metadata
    if acts_for_requester and not metadata.allow_entity_for_human:
        return "❌ Agents cannot run this command for you. Send it yourself."
    is_admin = is_platform_administrator(requester_user_id, context.config, context.runtime_paths)
    if metadata.admin_only and not is_admin:
        return "❌ Admin only."
    plugin_name = metadata.plugin_name
    assert plugin_name is not None
    log = context.logger.bind(plugin_name=plugin_name, command_name=metadata.name, event_id=event.event_id)
    try:
        plugin_context = build_plugin_context(
            plugin_name,
            context.config,
            context.runtime_paths,
            context.current_config or (lambda: context.config),
            plugins=context.plugins,
        )
        if not plugin_context.is_active():
            return unavailable
        invocation = CommandContext(
            room_id=room.room_id,
            thread_id=context.stable_target.resolved_thread_id,
            sender_id=event.sender,
            requester_id=requester_user_id,
            event_id=event.event_id,
            command_name=metadata.name,
            args_text=command.args["args_text"],
            raw_text=command.raw_text,
            agent_name=context.agent_name,
            is_admin=is_admin,
            logger=log,
            plugin_context=plugin_context,
        )
        async with asyncio.timeout(_PLUGIN_COMMAND_TIMEOUT_SECONDS):
            result = await registered.handler(invocation)
    except PluginInactiveError:
        return unavailable
    except Exception:
        log.warning("plugin_command_failed", exc_info=True)
        return "❌ The plugin command failed."
    if result is None or isinstance(result, str):
        return result or ""
    log.warning("plugin_command_invalid_result")
    return "❌ The plugin command failed."


async def handle_command(  # noqa: C901, PLR0912, PLR0915
    *,
    context: CommandHandlerContext,
    room: nio.MatrixRoom,
    event: _CommandEvent,
    command: Command,
    requester_user_id: str,
    acts_for_requester: bool = False,
    contact_owner_substituted: bool = False,
    has_turn_restrictions: bool = False,
) -> bool:
    """Dispatch a chat command; return whether it delivered a visible response."""
    context.logger.info("Handling command", command_type=command.type.value)

    effective_thread_id = context.stable_target.resolved_thread_id

    response_text = ""
    result_extra_content = None

    if command.type is CommandType.PLUGIN:
        if contact_owner_substituted or send_refused(room.room_id):
            # A visible refusal would itself be blocked by the contact-room send guard.
            context.logger.info("plugin_command_refused_for_contact", room_id=room.room_id, event_id=event.event_id)
            return False
        if has_turn_restrictions:
            # Plugin handlers run outside the capability checks of the tool path.
            response_text = "❌ Plugin commands are not available on restricted turns."
        else:
            response_text = await _run_plugin_command(
                context,
                room,
                event,
                command,
                requester_user_id,
                acts_for_requester=acts_for_requester,
            )

    elif acts_for_requester and command.type not in _COMMAND_TYPES_AN_ENTITY_MAY_RUN_FOR_A_HUMAN:
        response_text = "❌ Agents cannot run this command for you. Send it yourself."

    elif command.type is CommandType.GOAL:
        if has_turn_restrictions or contact_owner_substituted:
            response_text = "Goal commands are unavailable on restricted turns."
        else:
            response_text = await handle_goal_command(
                context,
                command,
                requester_user_id,
                _room_admin_sender(context, event, requester_user_id),
            )
    elif command.type == CommandType.HELP:
        topic = command.args.get("topic")
        response_text = context.plugins.commands.format_help(topic)

    elif command.type == CommandType.RELOAD_PLUGINS:
        if not is_platform_administrator(requester_user_id, context.config, context.runtime_paths):
            response_text = "❌ Admin only."
        else:
            try:
                response_text = _format_plugin_reload_summary(await context.reload_plugins())
            except Exception as exc:
                context.logger.exception("Plugin reload command failed", error=str(exc))
                response_text = f"❌ Plugin reload failed: {exc}"

    elif command.type == CommandType.MODE:
        response_text = handle_mode_command(
            command.args.get("args_text", ""),
            config=context.config,
            runtime_paths=context.runtime_paths,
            target=MessageTarget.resolve(
                room.room_id,
                context.stable_target.source_thread_id or EventInfo.from_event(event.source).thread_id,
                event.event_id,
            ),
            requester_id=requester_user_id,
            membership_index=context.agent_reply_memberships,
        )

    elif command.type == CommandType.COMPACT:
        response_text = await handle_compact_command(
            command.args.get("args_text", ""),
            config=context.config,
            runtime_paths=context.runtime_paths,
            target=MessageTarget.resolve(
                room.room_id,
                context.stable_target.source_thread_id or EventInfo.from_event(event.source).thread_id,
                event.event_id,
            ),
            requester_id=requester_user_id,
            membership_index=context.agent_reply_memberships,
            budget_monitor=context.budget_monitor,
            admit_compaction=context.admit_compaction,
        )

    elif command.type == CommandType.HI:
        candidate_entities = await context.responder_candidates_for_room(room, requester_user_id)
        response_text = _format_welcome_message(candidate_entities, context.config, context.runtime_paths)

    elif command.type == CommandType.DESKTOP:
        args_text = command.args.get("args_text", "")
        live_config = context.current_config() if context.current_config is not None else context.config
        if not room_membership_is_complete(room):
            response_text = "❌ Couldn't confirm this room's membership; try again in a moment."
        elif (
            desktop_agent_name := desktop_room_agent(
                live_config,
                context.runtime_paths,
                room,
                requester_user_id,
                args_text=args_text,
            )
        ) is None:
            response_text = (
                "❌ Use `/desktop` in a private room containing only you and one Desktop-enabled agent, "
                "or specify the agent name (e.g. `/desktop setup <agent>`). "
                "Only owners can set up or inspect Desktop pairing for a personal or user-created agent."
            )
        else:
            # An alias may act as the requester for other features, but cannot use a generated agent's Desktop pairing.
            desktop_requester = (
                event.sender
                if live_config.generated_agent_owners(desktop_agent_name) is not None
                else requester_user_id
            )
            response_text = handle_desktop_command(
                args_text,
                scope=DesktopCommandScope(
                    config=live_config,
                    runtime_paths=context.runtime_paths,
                    agent_name=desktop_agent_name,
                    requester_id=desktop_requester,
                    controller_identity=context.controller_identity,
                    sender_id=event.sender,
                    applied_share_config=context.applied_desktop_share_config,
                ),
            )

    elif command.type in _SCHEDULE_COMMAND_TYPES:
        try:
            response_text = await _run_schedule_command(context, room, command)
        except SchedulingError as error:
            response_text = str(refused_for_power(error) or f"❌ {error}")

    elif command.type in {CommandType.JOBS, CommandType.CANCEL_JOB}:
        # A command sent outside any thread speaks for the whole room, though its reply opens a thread.
        thread_id = context.stable_target.source_thread_id
        response_text = await _background_jobs_command(context, room, command, requester_user_id, thread_id)

    elif command.type == CommandType.ANSWER:
        response_text = "Workflows are not running here."
        if context.workflow_engine is not None:
            response_text = await answer_command(
                context.workflow_engine,
                room_id=room.room_id,
                thread_id=context.stable_target.source_thread_id,
                sender=requester_user_id,
                text=command.args["text"],
            )

    elif command.type == CommandType.WORKFLOWS:
        thread_id = context.stable_target.source_thread_id
        response_text = await _workflows_command(context, room, requester_user_id, thread_id)

    elif command.type == CommandType.CONFIG:
        authorization = context.config.authorization
        if not authorization.config_command_enabled:
            response_text = "❌ Config command disabled."
        elif not is_platform_administrator(requester_user_id, context.config, context.runtime_paths):
            response_text = "❌ Admin only."
        else:
            resolved_requester_user_id = resolve_human_requester_alias(
                requester_user_id,
                context.config,
                context.runtime_paths,
            )
            # Handle config command
            args_text = command.args.get("args_text", "")
            response_text, change_info = await handle_config_command(
                args_text,
                runtime_paths=context.runtime_paths,
            )

            # If we have change_info, this is a config set that needs confirmation
            if change_info:
                # Send the preview message
                raw_response_event_id = await context.send_response(response_text)
                response_event_id = _require_response_event_id(raw_response_event_id)

                await config_confirmation.ensure_pending_change(
                    context.client,
                    context.runtime_paths,
                    event_id=response_event_id,
                    room_id=room.room_id,
                    thread_id=effective_thread_id,
                    config_path=change_info["config_path"],
                    new_value=change_info["new_value"],
                    new_value_withheld=change_info["new_value_withheld"],
                    requester=resolved_requester_user_id,
                )

                await context.record_handled_turn(response_event_id)
                return True  # Exit early since we've handled the response

    elif command.type == CommandType.MODEL:
        content = event.source.get("content", {})
        if MODEL_SELECTION_CONTENT_KEY in content:
            response_text, result_extra_content = await handle_structured_model_command(
                content,
                client=context.client,
                config=context.config,
                runtime_paths=context.runtime_paths,
                membership_index=context.agent_reply_memberships,
                room_id=room.room_id,
                thread_id=effective_thread_id,
                requester_user_id=event.sender,
                command_event_id=event.event_id,
                budget_monitor=context.budget_monitor,
            )
        else:
            response_text, result_extra_content = handle_model_command(
                command.args.get("args_text", ""),
                client=context.client,
                config=context.config,
                runtime_paths=context.runtime_paths,
                membership_index=context.agent_reply_memberships,
                room_id=room.room_id,
                room=room,
                thread_id=effective_thread_id,
                requester_user_id=requester_user_id,
                command_event_id=event.event_id,
                budget_monitor=context.budget_monitor,
            )

    elif command.type == CommandType.ROOM_MODEL:
        response_text = await handle_room_model_command(
            command.args.get("args_text", ""),
            client=context.client,
            config=context.config,
            runtime_paths=context.runtime_paths,
            room_id=room.room_id,
            room=room,
            requester_user_id=requester_user_id,
            sender_user_id=_room_admin_sender(context, event, requester_user_id),
            put_state=context.room_state_response,
        )

    elif command.type == CommandType.THREAD_MODE:
        response_text = await handle_thread_mode_command(
            command.args.get("args_text", ""),
            client=context.client,
            config=context.config,
            runtime_paths=context.runtime_paths,
            room_id=room.room_id,
            requester_user_id=requester_user_id,
            sender_user_id=_room_admin_sender(context, event, requester_user_id),
            put_state=context.room_state_response,
        )

    elif command.type == CommandType.REPLY_MODE:
        response_text = await handle_reply_mode_command(
            command.args.get("args_text", ""),
            client=context.client,
            config=context.config,
            runtime_paths=context.runtime_paths,
            room_id=room.room_id,
            requester_user_id=requester_user_id,
            sender_user_id=_room_admin_sender(context, event, requester_user_id),
            put_state=context.room_state_response,
        )

    elif command.type == CommandType.AUTO_APPROVE:
        response_text = await handle_auto_approve_command(
            command.args.get("args_text", ""),
            config=context.config,
            runtime_paths=context.runtime_paths,
            put_room_state=context.put_room_state,
            room=room,
            thread_id=effective_thread_id,
            requester_user_id=requester_user_id,
            logger=context.logger,
            membership_index=context.agent_reply_memberships,
        )

    elif command.type == CommandType.NOW:
        response_text = handle_now_command(
            command.args.get("args_text", ""),
            config=context.config,
            runtime_paths=context.runtime_paths,
            requester_user_id=requester_user_id,
            room_id=room.room_id,
            event_id=event.event_id,
        )

    elif command.type == CommandType.ENCRYPT:
        response_text = await handle_encrypt_command(
            command.args.get("args_text", ""),
            client=context.client,
            room_id=room.room_id,
            requester_user_id=requester_user_id,
            sender_user_id=_room_admin_sender(context, event, requester_user_id),
            put_state=context.room_state_response,
            steward_may_write_state=context.steward_may_write_state,
        )

    elif command.type == CommandType.E2EE:
        response_text = await handle_e2ee_command(
            client=context.client,
            room_id=room.room_id,
        )

    elif command.type == CommandType.UNKNOWN:
        # Handle unknown commands
        response_text = "❌ Unknown command. Try `/help` (or `!help`) for available commands."

    if response_text:
        if command_has_side_effects(command, context.plugins.commands):
            await context.record_command_result(response_text, extra_content=result_extra_content)
        raw_response_event_id = await context.send_response(response_text)
        response_event_id = _require_response_event_id(raw_response_event_id)
        await context.record_handled_turn(response_event_id)
    return bool(response_text)
