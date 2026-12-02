"""List, in a thread reply's turn context, the room's other threads with messages since the agent's last reply there.

The note is a one-shot runtime event in turn context: it follows the prompt without taking a cache breakpoint.
It is read from the agent's own projection of the room, so it names only threads its Matrix account received there,
and it carries no message text beyond each thread's title.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from mindroom.agent_cli.cli_shell_window import standard_cli_eligible
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.resolution import room_activity
from mindroom.constants import THREAD_SUMMARY_CONTENT_KEY
from mindroom.delegation.personas import persona_allows
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import message_preview, trusted_visible_sender_ids
from mindroom.matrix.conversation_reads import projected_visible_message
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.thread_summary.state import human_summary_authorizer, summary_state
from mindroom.tool_jobs.settings import background_tool_jobs_enabled, toolkit_is_background_excluded
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.runtime_context import current_plugins

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.main import Config
    from mindroom.config.room_activity import RoomActivityConfig
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.reads import ThreadActivity
    from mindroom.llm.messages import Message
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.response_turn import ResponseTurnContext

logger = get_logger(__name__)
_MINUTE_MS = 60_000
# The newest messages of the window one note counts; a busier window leaves its oldest uncounted.
_ROW_LIMIT = 1_000
# How many of a thread's newest messages are searched for its current summary title.
_SUMMARY_TAIL = 50
_MAX_NAMES = 3
_TITLE_LENGTH = 80
_NAME_LENGTH = 40
_READ_TOOL = "matrix_message"
_FOOTER = f'Read one with {_READ_TOOL}(action="read", thread_id="...") if it bears on this request.'
_NESTED_FOOTER = f"Read one via the {_READ_TOOL} tool if it bears on this request."


def _read_footer(ctx: ResponseTurnContext, config: Config, runtime_paths: RuntimePaths) -> str | None:
    """Point to a read route this turn can use, without which the note only costs tokens."""
    narrowed = ctx.persona.tools if ctx.persona is not None else ctx.tool_names
    agent = ctx.entity_label
    tools = resolve_agent_tools(config, agent, current_plugins(config, runtime_paths).tools)
    candidates = {entry.name: entry for entry in tools.candidates(depth=ctx.delegation_depth)}
    read = candidates.get(_READ_TOOL)
    if read is None or (narrowed is not None and not persona_allows(narrowed, _READ_TOOL, _READ_TOOL)):
        return None
    if read.defer != "code_mode" or ctx.eager_deferred_tools or narrowed is not None:
        return _FOOTER
    identity = ctx.execution_identity
    target = resolve_agent_execution(agent, config, runtime_paths, identity).worker_target
    functions, _ = tools.functions_for(read, runtime_paths, target)
    # Neither nested route can dispatch a function that may need approval.
    if _READ_TOOL not in (functions or ()) or tool_may_require_approval(config, _READ_TOOL, agent_name=agent):
        return None
    if (code_mode := candidates.get("code_mode")) is not None and (
        ctx.supports_native_tool_approval or not tool_may_require_approval(config, "code_mode", agent_name=agent)
    ):
        functions, _ = tools.functions_for(code_mode, runtime_paths, target)
        if "code_mode" in (functions or ()):
            return _NESTED_FOOTER
    shell = candidates.get("shell")
    if (
        shell is not None
        and shell.defer != "code_mode"
        and ctx.agent_cli_in_shell
        and standard_cli_eligible(config, runtime_paths, agent, identity, worker_target=target)
    ):
        functions, _ = tools.functions_for(shell, runtime_paths, target)
        # A job approval keeps the CLI window; an approval that pauses the reply does not.
        approval_as_job = (
            ctx.supports_native_tool_approval
            and ctx.delegation_depth == 0
            and not ctx.inline_tools
            and background_tool_jobs_enabled(config, runtime_paths)
            and not toolkit_is_background_excluded("shell", config, runtime_paths)
        )
        if SHELL_FUNCTION in (functions or ()) and (
            approval_as_job or not tool_may_require_approval(config, SHELL_FUNCTION, agent_name=agent)
        ):
            return _NESTED_FOOTER
    return None


async def room_activity_context_message(
    ctx: ResponseTurnContext,
    *,
    runtime: BotRuntimeView,
    runtime_paths: RuntimePaths,
    reader: ConversationReader,
    agent_user_id: str,
) -> Message | None:
    """Build a notice for a thread reply when room activity is enabled and other threads changed."""
    config = runtime.config
    settings = room_activity(config, ctx.entity_label)
    client = runtime.client
    # A minimal turn shows its model turn context only as a context document, so the note would go unread there.
    if (
        not settings.enabled
        or ctx.agent_mode == "minimal"
        or ctx.room_id is None
        or ctx.thread_id is None
        or client is None
        or ctx.worker_sandbox is not None
    ):
        return None
    # The note is optional turn context, so failing to build it never costs the reply; a stop still stops it.
    try:
        footer = _read_footer(ctx, config, runtime_paths)
        if footer is None:
            return None
        note = await _room_activity_note(
            reader,
            settings,
            room_id=ctx.room_id,
            thread_id=ctx.thread_id,
            agent_user_id=agent_user_id,
            thread_history=ctx.thread_history or (),
            member_display_names=ctx.member_display_names,
            trusted_sender_ids=trusted_visible_sender_ids(config, runtime_paths),
            authorize_human=human_summary_authorizer(
                client,
                ctx.room_id,
                config,
                runtime_paths,
                ctx.entity_label,
                runtime.agent_reply_memberships,
            ),
            now_ms=int(time.time() * 1000),
            footer=footer,
        )
    except Exception as error:
        logger.warning("Room activity note unavailable", room_id=ctx.room_id, error_type=type(error).__name__)
        return None
    return None if note is None else runtime_enrichment_message("room_activity", note, event="notice")


async def _room_activity_note(
    reader: ConversationReader,
    settings: RoomActivityConfig,
    *,
    room_id: str,
    thread_id: str,
    agent_user_id: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    member_display_names: Mapping[str, str],
    trusted_sender_ids: Collection[str],
    authorize_human: Callable[[str], bool],
    now_ms: int,
    footer: str,
) -> str | None:
    """Return the note for a reply in ``thread_id``, or None when no other thread of the room had new messages."""
    window_start = now_ms - settings.window_minutes * _MINUTE_MS
    # The agent's own summary notice of this thread is no reply, and the activity since its reply stays new.
    last_reply = max(
        (
            message.timestamp
            for message in thread_history
            if message.sender == agent_user_id and THREAD_SUMMARY_CONTENT_KEY not in message.content
        ),
        default=0,
    )
    activity = await reader.room_thread_activity(
        room_id=room_id,
        since_ts=max(window_start, last_reply),
        until_ts=now_ms,
        exclude_thread_id=thread_id,
        thread_limit=settings.max_threads,
        row_limit=_ROW_LIMIT,
        summary_tail=_SUMMARY_TAIL,
        summary_key=THREAD_SUMMARY_CONTENT_KEY,
    )
    if not activity:
        return None
    lines = [
        _thread_line(
            thread,
            agent_user_id=agent_user_id,
            member_display_names=member_display_names,
            trusted_sender_ids=trusted_sender_ids,
            authorize_human=authorize_human,
            now_ms=now_ms,
        )
        for thread in activity
    ]
    since = (
        "since your last reply here" if last_reply > window_start else f"in the last {settings.window_minutes} minutes"
    )
    return "\n".join([f"Other threads in this room with activity {since}:", *lines, footer])


def _thread_line(
    thread: ThreadActivity,
    *,
    agent_user_id: str,
    member_display_names: Mapping[str, str],
    trusted_sender_ids: Collection[str],
    authorize_human: Callable[[str], bool],
    now_ms: int,
) -> str:
    """Describe one thread's new messages in one line."""
    new = thread.recent
    names: list[str] = []
    own_reply: int | None = None
    for message in new:
        if message.sender == agent_user_id:
            own_reply = own_reply or message.created_ts
            continue
        name = message_preview(
            member_display_names.get(message.sender) or message.sender.removeprefix("@").partition(":")[0],
            _NAME_LENGTH,
        )
        if name not in names:
            names.append(name)
    parts = [_people(names)] if names else []
    parts.append(f"{len(new)} new message{'' if len(new) == 1 else 's'}, last {_ago(new[0].created_ts, now_ms)}")
    if own_reply is not None:
        parts.append(f"you replied there {_ago(own_reply, now_ms)}")
    state = summary_state(
        [projected_visible_message(message) for message in thread.summaries],
        thread_id=thread.thread_id,
        trusted_sender_ids=trusted_sender_ids,
        authorize_human=authorize_human,
    )
    title = state.summary if state is not None and state.summary else _first_line(thread)
    label = f'"{message_preview(title, _TITLE_LENGTH)}" ' if title else ""
    return f"- {label}(thread {thread.thread_id}): {'; '.join(parts)}"


def _first_line(thread: ThreadActivity) -> str:
    """Return the first non-blank line of the thread's root, or nothing when its root cannot be read."""
    if thread.root is None:
        return ""
    body = projected_visible_message(thread.root).body
    return next((line for line in body.splitlines() if line.strip()), "")


def _people(names: list[str]) -> str:
    """Name at most ``_MAX_NAMES`` writers, the most recent first, and count the rest."""
    rest = len(names) - _MAX_NAMES
    if rest <= 0:
        return ", ".join(names)
    return f"{', '.join(names[:_MAX_NAMES])} and {rest} other{'' if rest == 1 else 's'}"


def _ago(timestamp_ms: int, now_ms: int) -> str:
    return f"{max(1, (now_ms - timestamp_ms) // _MINUTE_MS)} min ago"
