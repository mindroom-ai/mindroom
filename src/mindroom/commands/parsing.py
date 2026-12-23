"""Command parsing and handling for user commands."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from mindroom.constants import VOICE_PREFIX
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

__all__ = [
    "BUILTIN_HELP_TOPICS",
    "COMMAND_TYPES_WITH_SIDE_EFFECTS",
    "BuiltinCommandSpec",
    "Command",
    "CommandType",
    "builtin_command_specs",
    "command_input",
    "command_parser",
    "format_command_entry",
    "get_command_help",
    "get_compact_command_entries",
    "parse_goal_text",
]

logger = get_logger(__name__)


class CommandType(Enum):
    """Types of commands supported."""

    HELP = "help"
    RELOAD_PLUGINS = "reload_plugins"
    LIST_SCHEDULES = "list_schedules"
    CANCEL_SCHEDULE = "cancel_schedule"
    JOBS = "jobs"  # List the conversation's background jobs
    CANCEL_JOB = "cancel_job"  # Cancel background jobs
    ANSWER = "answer"  # Answer a workflow run's question
    WORKFLOWS = "workflows"  # List workflow runs and saved workflows
    CONFIG = "config"  # Configuration command
    DESKTOP = "desktop"  # Requester-scoped Desktop pairing
    MODE = "mode"
    COMPACT = "compact"  # Compact context now
    MODEL = "model"  # Per-thread model override command
    ROOM_MODEL = "room_model"  # Room-level model override command
    THREAD_MODE = "thread_mode"  # Room-level thread mode override command
    REPLY_MODE = "reply_mode"  # Room-level reply mode override command
    AUTO_APPROVE = "auto_approve"  # Per-thread window that skips tool approval
    ENCRYPT = "encrypt"  # Room encryption enablement command
    E2EE = "e2ee"  # Encryption diagnostics command
    HI = "hi"  # Welcome message command
    NOW = "now"  # The sender's personal status
    GOAL = "goal"
    PLUGIN = "plugin"
    UNKNOWN = "unknown"  # Special type for unrecognized commands


# Command documentation for each command type
_COMMAND_DOCS = {
    CommandType.MODE: (
        "/mode <agent> minimal|standard|show|reset",
        "Switch one agent between standard tools and a Bash-only interface",
    ),
    CommandType.COMPACT: (
        "/compact [agent_or_team]",
        "Compact context now, after any in-progress reply in this conversation",
    ),
    CommandType.LIST_SCHEDULES: ("/list_schedules", "List scheduled tasks"),
    CommandType.CANCEL_SCHEDULE: ("/cancel_schedule <id>", "Cancel a scheduled task"),
    CommandType.JOBS: ("/jobs", "List the background jobs running here"),
    CommandType.CANCEL_JOB: ("/cancel_job <id|all>", "Cancel a background job, or all of them here"),
    CommandType.ANSWER: ("/answer [id] <answer>", "Answer a question a workflow run asked you"),
    CommandType.WORKFLOWS: ("/workflows", "List this conversation's workflow runs and saved workflows"),
    CommandType.HELP: ("/help [topic]", "Get help"),
    CommandType.RELOAD_PLUGINS: ("/reload-plugins", "Reload configured plugins (admin only)"),
    CommandType.CONFIG: ("/config <operation>", "Manage configuration"),
    CommandType.DESKTOP: (
        "/desktop [setup|status|list|confirm|rotate|rename|disconnect]",
        "Add computers with `setup`; `list` shows `pair:<ref>` selectors for `--computer <selector>` "
        "on `rotate`, `rename`, and `disconnect`",
    ),
    CommandType.MODEL: ("/model [name|name@level|list|reset]", "Show or switch the model used in the current thread"),
    CommandType.ROOM_MODEL: (
        "/room_model [name|name@level|list|reset]",
        "Show the room model default or switch it (set/reset require a room admin)",
    ),
    CommandType.THREAD_MODE: (
        "/thread_mode [room|thread|reset|show]",
        "Show or switch the thread mode used in the current room (room admin only)",
    ),
    CommandType.REPLY_MODE: (
        "/reply_mode [auto|mentions|reset|show]",
        "Show or switch whether agents need a mention to start a conversation here (set/reset require a room admin)",
    ),
    CommandType.AUTO_APPROVE: (
        "/auto_approve [<minutes>|<hours>h|off]",
        "Run your tool calls in this thread without approval for a while, or show or end that window",
    ),
    CommandType.ENCRYPT: (
        "/encrypt [confirm]",
        "Enable end-to-end encryption for this room (irreversible, room admin only)",
    ),
    CommandType.E2EE: ("/e2ee", "Show encryption diagnostics for this room"),
    CommandType.HI: ("/hi", "Show welcome message"),
    CommandType.GOAL: ("/goal <task>", "Start a persistent goal, or use /goal to inspect it"),
    CommandType.NOW: ("/now [<status> [45m|2h|1d]|clear]", "Tell your agents what you are up to for a while"),
}
# Every noncanonical spelling the parser accepts; the first word of each syntax is the canonical spelling.
_COMMAND_ALIASES = {
    CommandType.RELOAD_PLUGINS: ("reload_plugins",),
    CommandType.LIST_SCHEDULES: (
        "list_schedule",
        "inspect_schedules",
        "inspect_schedule",
        "list-schedules",
        "list-schedule",
        "listschedules",
        "listschedule",
        "inspect-schedules",
        "inspect-schedule",
        "inspectschedules",
        "inspectschedule",
    ),
    CommandType.CANCEL_SCHEDULE: ("cancel-schedule", "cancelschedule"),
    CommandType.CANCEL_JOB: ("cancel-job", "canceljob"),
    CommandType.ROOM_MODEL: ("room-model", "roommodel"),
    CommandType.THREAD_MODE: ("thread-mode", "threadmode"),
    CommandType.REPLY_MODE: ("reply-mode", "replymode"),
    CommandType.AUTO_APPROVE: ("auto-approve", "autoapprove"),
}
_WELCOME_COMMAND_TYPES = (CommandType.HI, CommandType.LIST_SCHEDULES, CommandType.HELP)
_MAX_LEADING_MENTIONS = 16
_COMPACT_COMMAND_DOC_OVERRIDES = {
    CommandType.HELP: ("/help [topic]", "Get detailed help"),
    CommandType.HI: ("/hi", "Show this welcome message again"),
}


def format_command_entry(syntax: str, description: str, *, bullet: str = "") -> str:
    """Format one command for either a help topic or a command list."""
    entry = f"`{syntax}` - {description}"
    return f"{bullet} {entry}" if bullet else entry


@dataclass(frozen=True, slots=True)
class BuiltinCommandSpec:
    """A documented built-in."""

    type: CommandType
    name: str
    syntax: str
    description: str
    aliases: tuple[str, ...] = ()


def _builtin_name(syntax: str) -> str:
    return syntax[1:].split(maxsplit=1)[0]


def builtin_command_specs() -> Iterator[BuiltinCommandSpec]:
    """Yield built-ins in help order."""
    for kind in CommandType:
        if (doc := _COMMAND_DOCS.get(kind)) is not None:
            syntax, description = doc
            yield BuiltinCommandSpec(kind, _builtin_name(syntax), syntax, description, _COMMAND_ALIASES.get(kind, ()))


def get_compact_command_entries(command_types: tuple[CommandType, ...] | None = None) -> list[str]:
    """Get compact command entries for welcome and other short command lists."""
    return [
        format_command_entry(
            *_COMPACT_COMMAND_DOC_OVERRIDES.get(cmd_type, _COMMAND_DOCS[cmd_type]),
            bullet="\u2022",
        )
        for cmd_type in (command_types or _WELCOME_COMMAND_TYPES)
    ]


COMMAND_TYPES_WITH_SIDE_EFFECTS = frozenset(
    {
        CommandType.RELOAD_PLUGINS,
        CommandType.CANCEL_SCHEDULE,
        CommandType.CANCEL_JOB,
        CommandType.ANSWER,
        CommandType.DESKTOP,
        CommandType.MODEL,
        CommandType.MODE,
        CommandType.COMPACT,
        CommandType.ROOM_MODEL,
        CommandType.THREAD_MODE,
        CommandType.REPLY_MODE,
        CommandType.AUTO_APPROVE,
        CommandType.ENCRYPT,
        CommandType.NOW,
    },
)


@dataclass
class Command:
    """Parsed command with arguments."""

    type: CommandType
    args: dict[str, Any]
    raw_text: str


def _without_leading_mentions(text: str, names: tuple[str, ...]) -> str:
    """Return a command without the mentions before it, which aim it: `@Research Expert !model`."""
    rest = text
    for _ in range(_MAX_LEADING_MENTIONS):
        body = rest.removeprefix("@")
        spans = [len(n) for n in names if body[: len(n)].lower() == n.lower() and body[len(n) :][:1].isspace()]
        if not spans:
            break
        rest = body[max(spans) :].lstrip()
    return rest if rest.startswith(("!", "/")) else text


def command_input(message: str, mention_names: tuple[str, ...]) -> str:
    """Normalize an authored command or modifier candidate without recognizing it."""
    return _without_leading_mentions(message.strip().removeprefix(VOICE_PREFIX).lstrip(), mention_names)


def parse_goal_text(text: str) -> tuple[Literal["status", "pause", "clear", "usage", "resume", "start"], str] | None:
    """Classify normalized goal text, preserving the authored objective."""
    parts = text.split(maxsplit=1)
    if not parts or parts[0].lower() not in {f"/{CommandType.GOAL.value}", f"!{CommandType.GOAL.value}"}:
        return None
    if len(parts) == 1:
        return "status", ""
    body = parts[1].strip()
    if (action := body.lower()) in ("pause", "clear", "resume"):
        return action, ""
    if body.split(maxsplit=1)[0].lower() in {"pause", "clear", "resume", "edit", "done"}:
        return "usage", ""
    return "start", body


def _builtin_pattern(
    kind: CommandType,
    args_pattern: str = "",
    *,
    flags: re.RegexFlag = re.IGNORECASE,
) -> re.Pattern[str]:
    names = (_builtin_name(_COMMAND_DOCS[kind][0]), *_COMMAND_ALIASES.get(kind, ()))
    alternatives = "|".join(map(re.escape, names))
    return re.compile(rf"^!(?:{alternatives}){args_pattern}$", flags)


class _CommandParser:
    """Parser for user commands in messages."""

    HELP_PATTERN = _builtin_pattern(CommandType.HELP, r"(?:\s+(.+))?")
    RELOAD_PLUGINS_PATTERN = _builtin_pattern(CommandType.RELOAD_PLUGINS)
    LIST_SCHEDULES_PATTERN = _builtin_pattern(CommandType.LIST_SCHEDULES)
    CANCEL_SCHEDULE_PATTERN = _builtin_pattern(CommandType.CANCEL_SCHEDULE, r"\s+(.+)")
    JOBS_PATTERN = _builtin_pattern(CommandType.JOBS)
    CANCEL_JOB_PATTERN = _builtin_pattern(CommandType.CANCEL_JOB, r"\s+(\S+)")
    ANSWER_PATTERN = _builtin_pattern(CommandType.ANSWER, r"\s+(.+)", flags=re.IGNORECASE | re.DOTALL)
    WORKFLOWS_PATTERN = _builtin_pattern(CommandType.WORKFLOWS)
    CONFIG_PATTERN = _builtin_pattern(CommandType.CONFIG, r"(?:\s+(.+))?")
    DESKTOP_PATTERN = _builtin_pattern(CommandType.DESKTOP, r"(?:\s+(.+))?")
    MODE_PATTERN = _builtin_pattern(CommandType.MODE, r"(?:\s+(.+))?")
    COMPACT_PATTERN = _builtin_pattern(CommandType.COMPACT, r"(?:\s+(.+))?")
    MODEL_PATTERN = _builtin_pattern(CommandType.MODEL, r"(?:\s+(.+))?")
    ROOM_MODEL_PATTERN = _builtin_pattern(CommandType.ROOM_MODEL, r"(?:\s+(.+))?")
    THREAD_MODE_PATTERN = _builtin_pattern(CommandType.THREAD_MODE, r"(?:\s+(.+))?")
    REPLY_MODE_PATTERN = _builtin_pattern(CommandType.REPLY_MODE, r"(?:\s+(.+))?")
    AUTO_APPROVE_PATTERN = _builtin_pattern(CommandType.AUTO_APPROVE, r"(?:\s+(.+))?")
    ENCRYPT_PATTERN = _builtin_pattern(CommandType.ENCRYPT, r"(?:\s+(.+))?")
    NOW_PATTERN = _builtin_pattern(CommandType.NOW, r"(?:\s+(.+))?")
    E2EE_PATTERN = _builtin_pattern(CommandType.E2EE)
    HI_PATTERN = _builtin_pattern(CommandType.HI)

    _ARGS_TEXT_COMMANDS = (
        (CONFIG_PATTERN, CommandType.CONFIG),
        (DESKTOP_PATTERN, CommandType.DESKTOP),
        (MODE_PATTERN, CommandType.MODE),
        (COMPACT_PATTERN, CommandType.COMPACT),
        (MODEL_PATTERN, CommandType.MODEL),
        (ROOM_MODEL_PATTERN, CommandType.ROOM_MODEL),
        (THREAD_MODE_PATTERN, CommandType.THREAD_MODE),
        (REPLY_MODE_PATTERN, CommandType.REPLY_MODE),
        (AUTO_APPROVE_PATTERN, CommandType.AUTO_APPROVE),
        (ENCRYPT_PATTERN, CommandType.ENCRYPT),
        (NOW_PATTERN, CommandType.NOW),
    )

    def parse(  # noqa: C901, PLR0911, PLR0912
        self,
        message: str,
        mention_names: tuple[str, ...] = (),
        *,
        resolve_plugin_name: Callable[[str], str | None] | None = None,
    ) -> Command | None:
        """Parse a message for commands.

        Args:
            message: The message text to parse
            mention_names: The names the agents and teams the message mentions can read as in its text
            resolve_plugin_name: A generation snapshot lookup returning the command's canonical name

        Returns:
            Parsed command or None if no command found

        """
        raw_text = command_input(message, mention_names)
        if goal := parse_goal_text(raw_text):
            action = goal[0]
            if action in {"resume", "start"}:
                return None  # Authored, model-bearing dispositions.
            return Command(CommandType.GOAL, {"action": action}, raw_text)
        # `/cmd` parses like `!cmd`, but only a known command: other `/` text (paths, `/s`) is conversation.
        is_slash = raw_text.startswith("/")
        message = f"!{raw_text[1:]}" if is_slash else raw_text
        if not message.startswith("!"):
            return None

        if self.HI_PATTERN.match(message):
            return Command(
                type=CommandType.HI,
                args={},
                raw_text=raw_text,
            )

        match = self.HELP_PATTERN.match(message)
        if match:
            topic = match.group(1)
            return Command(
                type=CommandType.HELP,
                args={"topic": topic},
                raw_text=raw_text,
            )

        if self.RELOAD_PLUGINS_PATTERN.match(message):
            return Command(type=CommandType.RELOAD_PLUGINS, args={}, raw_text=raw_text)

        if self.LIST_SCHEDULES_PATTERN.match(message):
            return Command(
                type=CommandType.LIST_SCHEDULES,
                args={},
                raw_text=raw_text,
            )

        match = self.CANCEL_SCHEDULE_PATTERN.match(message)
        if match:
            task_id = match.group(1).strip()
            cancel_all = task_id.lower() == "all"
            return Command(
                type=CommandType.CANCEL_SCHEDULE,
                args={"task_id": task_id, "cancel_all": cancel_all},
                raw_text=raw_text,
            )

        if self.JOBS_PATTERN.match(message):
            return Command(type=CommandType.JOBS, args={}, raw_text=raw_text)

        match = self.CANCEL_JOB_PATTERN.match(message)
        if match:
            target = match.group(1).strip()
            return Command(
                type=CommandType.CANCEL_JOB,
                args={"job_id": None if target.lower() == "all" else target},
                raw_text=raw_text,
            )

        match = self.ANSWER_PATTERN.match(message)
        if match:
            return Command(type=CommandType.ANSWER, args={"text": match.group(1).strip()}, raw_text=raw_text)

        if self.WORKFLOWS_PATTERN.match(message):
            return Command(type=CommandType.WORKFLOWS, args={}, raw_text=raw_text)
        for pattern, command_type in self._ARGS_TEXT_COMMANDS:
            if match := pattern.match(message):
                return Command(type=command_type, args={"args_text": (match.group(1) or "").strip()}, raw_text=raw_text)

        if self.E2EE_PATTERN.match(message):
            return Command(type=CommandType.E2EE, args={}, raw_text=raw_text)

        token, *args = message.split(maxsplit=1)
        if resolve_plugin_name is not None and (name := resolve_plugin_name(token[1:])) is not None:
            return Command(CommandType.PLUGIN, {"name": name, "args_text": args[0] if args else ""}, raw_text)
        if is_slash:
            return None
        logger.debug("unknown_command", command=message)
        return Command(
            type=CommandType.UNKNOWN,
            args={"raw_command": message},
            raw_text=raw_text,
        )


_BUILTIN_HELP_SECTIONS = {
    ("schedule",): """**Scheduling**

Ask any agent with the `scheduler` tool in natural language to create or edit one-time or recurring schedules.

**Examples (just tell an agent):**
- "Remind me in 15 minutes to check the deployment."
- "Every weekday at 9am, ask @ops for the status report."
- "Every 5 minutes, silently check the inbox for urgent mail with no history."
- "Edit schedule abc123 to run at 10am instead."

**Schedule Management Commands:**
- `/list_schedules` - List pending scheduled tasks in this room or thread
- `/cancel_schedule <id>` - Cancel a scheduled task (or `/cancel_schedule all`)

How it works:
- Agents schedule one-time tasks (by timestamp or delay) and recurring 5-field cron tasks in local time (DST-safe)
- Agents can configure per-run history limits, silent delivery, fresh threads per fire, and per-schedule model overrides
- Use `/list_schedules` to find task IDs before editing with an agent or cancelling""",
    ("reload-plugins", "reload_plugins"): """**Reload Plugins Command**

Usage: `/reload-plugins` - Force-reload all configured plugins from disk

Alternative syntax: `/reload_plugins`

Notes:
- Admin only: platform administrators.
- Use this when you want to force a plugin reload immediately instead of waiting for the file watcher.
- The reply shows the active plugin set and the count of cancelled background tasks.""",
    ("list_schedules", "inspect_schedules"): """**List Schedules Command**

Usage: `/list_schedules`

Alternative syntax: `/listschedules`, `/list-schedules`, `/list_schedule`, `/listschedule`, `/list-schedule`, `/inspect_schedules`

Shows pending scheduled tasks. When used in a thread, shows tasks for that thread. When used in the main room, shows all tasks in the room.""",
    ("cancel", "cancel_schedule"): """**Cancel Schedule Command**

Usage: `/cancel_schedule <id>` - Cancel a scheduled task
       `/cancel_schedule all` - Cancel ALL scheduled tasks in this room

Alternative syntax: `/cancelschedule`, `/cancel-schedule`

Examples:
- `/cancel_schedule abc123` - Cancel the task with ID abc123
- `/cancel_schedule all` - Cancel all scheduled tasks

Use `/list_schedules` to see task IDs.""",
    ("config",): """**Config Command**

Usage: `/config <operation>` - View and modify MindRoom configuration

**Viewing Configuration:**
- `/config show` - Show entire configuration
- `/config get <path>` - Get a specific configuration value
- `/config get agents` - Show all agents
- `/config get models.default` - Show default model
- `/config get agents.analyst.display_name` - Show analyst's display name

**Modifying Configuration:**
- `/config set <path> <value>` - Set a configuration value
- `/config set agents.analyst.display_name "Research Expert"` - Change display name
- `/config set models.default.id my-model` - Change default model
- `/config set defaults.markdown false` - Stop telling agents their replies are shown as Markdown
- `/config set timezone America/New_York` - Set timezone

**Path Syntax:**
- Use dot notation to navigate nested config (e.g., `agents.analyst.role`)
- Arrays use indexes (e.g., `agents.analyst.tools.0` for first tool)
- String values with spaces must be quoted

**Permission:** Disabled by default.
Set `authorization.config_command_enabled: true`; the caller must also be a platform administrator.

**Note:** Configuration changes are immediately saved to config.yaml and affect all new agent interactions.""",
    ("mode",): """**Agent Mode Command**

Usage: `/mode <agent> minimal|standard|show|reset`

- `/mode helper minimal` - Use a Bash-only model interface with the agent's configured tools available through the CLI
- `/mode helper standard` - Restore the standard tool interface
- `/mode helper show` - Show the saved choice
- `/mode helper reset` - Remove the choice and return to standard mode

How it works:
- Applies to this agent's next Matrix response in the same conversation and survives restarts
- Thread agents require an existing thread; room-mode agents use one choice for the whole room
- Private agents keep a separate choice for each requester; other agents and conversations are unaffected
- Teams and OpenAI-compatible API requests do not use this selection
- Minimal mode requires existing run/check/kill shell permissions and MindRoom's API server, reachable from wherever the agent's shell runs; a refusal lists everything missing
- If deployment settings change and minimal mode becomes unavailable, use `/mode <agent> standard` in the same conversation""",
    ("model",): """**Model Command**

Usage: `/model [name|name@level|list|reset]` - Show or switch the model used in the current thread

**Examples:**
- `/model` or `/model list` - Show the current thread's model overrides, each with the entities it applies to, and the available models
- `/model opus` - Make the agents and teams you may address in this thread use the `opus` model
- `/model sol@high` - Use `sol` at its `high` reasoning level, for a model whose config lists reasoning levels
- `/model reset` - Remove the override of the agents and teams you may address so room-level model selection applies to them again

How it works:
- The override applies from the next message in the thread to the agents, teams, and router you may address
- Every other entity keeps its own thread override or room-level model
- Model names come from the `models:` section of config.yaml; `/model list` shows each model's reasoning levels
- The override is scoped to one thread and survives restarts; other threads and rooms are unaffected
- Use `/room_model` for a room default set in the room, or `room_models` in config.yaml for an authored room default""",
    ("room_model", "room-model", "roommodel"): """**Room Model Command**

Usage: `/room_model [name|name@level|list|reset]` - Show or switch the default model used in the current room

**Examples:**
- `/room_model` or `/room_model list` - Show the current room override and available models
- `/room_model opus` - Make `opus` the default for every agent, team, and the router in this room
- `/room_model sol@high` - Make `sol` at its `high` reasoning level the room default
- `/room_model reset` - Remove the override so the room default returns to configured room or entity models

How it works:
- The override is the room's `model` setting, which a client's room settings can change too
- It applies from the next model run and survives restarts without changing config.yaml
- Thread overrides take precedence over this room default
- The override takes precedence over `room_models` in config.yaml
- Only Matrix room admins can set or reset the override with this command""",
    ("encrypt", "e2ee", "encryption"): """**Encryption Commands**

Usage: `/encrypt [confirm]` - Enable end-to-end encryption for the current room
       `/e2ee` - Show encryption diagnostics for the current room

**Examples:**
- `/encrypt` - Review what enabling encryption means for this room
- `/encrypt confirm` - Enable encryption (room admin only)
- `/e2ee` - Show room encryption state, bot device, and decryption-failure counters

How it works:
- Enabling encryption is **irreversible**; a room can never go back to unencrypted
- Invitees can read earlier encrypted messages if history is `shared` or `world_readable` and the inviter's app or
  agent shares the keys. Joining without an invite shares no earlier keys, and messages sent while history was `invited`
  or `joined`, or by agents before this version, are not shared.
- Managed rooms can also be encrypted from config via `room_defaults.encrypted: true`
  or `rooms.<key>.encrypted: true`""",
    ("thread_mode", "thread-mode", "threadmode"): """**Thread Mode Command**

Usage: `/thread_mode [room|thread|reset|show]` - Show or switch the thread mode used in the current room

**Examples:**
- `/thread_mode` or `/thread_mode show` - Show the current room override
- `/thread_mode room` - Use one continuous conversation for the whole room
- `/thread_mode thread` - Use Matrix threads for separate conversations in this room
- `/thread_mode reset` - Remove the room override and use configured modes again

How it works:
- The override applies to future agent replies in the current Matrix room
- The override is the room's `thread_mode` setting, which a client's room settings can change too, not config.yaml
- Only Matrix room admins can set or reset the override with this command""",
    ("reply_mode", "reply-mode", "replymode"): """**Reply Mode Command**

Usage: `/reply_mode [auto|mentions|reset|show]` - Show or switch whether agents need a mention to start a conversation

**Examples:**
- `/reply_mode` or `/reply_mode show` - Show the reply mode this room uses
- `/reply_mode mentions` - Answer only messages that mention an agent or team, and follow-ups in threads an agent or team already replied in or is still answering
- `/reply_mode auto` - Also let the agent or team that fits best, or the room's only one, answer messages that mention no one
- `/reply_mode reset` - Remove the room override and use `rooms.<room>.reply_mode` from config.yaml again

How it works:
- The override applies to future messages in the current Matrix room
- The override is the room's `reply_mode` setting, which a client's room settings can change too, and takes precedence over config.yaml
- Only Matrix room admins can set or reset the override with this command""",
    ("auto_approve", "auto-approve", "autoapprove"): """**Auto-Approve Command**

Usage: `/auto_approve [<minutes>|<hours>h|off]` - Run your tool calls in this thread without approval for a while

**Examples:**
- `/auto_approve 30` - Skip approval cards for your tool calls in this thread for 30 minutes
- `/auto_approve 2h` - Do the same for 2 hours (at most 24 hours)
- `/auto_approve` - Show when the current window ends
- `/auto_approve off` - End the window now

How it works:
- Every tool call you request in this thread runs without an approval card until the window ends
- In a room without threads, the window covers the whole room
- Approval cards already waiting for you in this thread are approved when you turn it on
- Other people in the thread still approve their own calls
- `/auto_approve off` does not stop auto-approval started from an approval card; stop that on the card""",
    (CommandType.GOAL.value,): """**Conversation goals**

Use `/goal <task>` to start a persistent goal, or `/goal` for status. `!goal` works too.
The owner works until `complete_goal`, or parks for an event with `wait_goal`.
Use `/goal pause` to stop work, `/goal resume` to continue, or `/goal clear` before starting a different task.
Only the requester can resume. Admins can also pause or clear.""",
}
_BUILTIN_HELP_BY_TOPIC = {topic: text for topics, text in _BUILTIN_HELP_SECTIONS.items() for topic in topics}
BUILTIN_HELP_TOPICS = frozenset(_BUILTIN_HELP_BY_TOPIC)


def get_command_help(topic: str | None = None, *, plugin_entries: Sequence[str] = ()) -> str:
    """Return a built-in topic's help or the command index, including any plugin entries."""
    if topic is not None and (help_text := _BUILTIN_HELP_BY_TOPIC.get(topic.lower())) is not None:
        return help_text

    commands = builtin_command_specs()
    commands_text = "\n".join(format_command_entry(cmd.syntax, cmd.description, bullet="-") for cmd in commands)
    plugin_section = "\n\n**Plugin commands**\n" + "\n".join(plugin_entries) if plugin_entries else ""

    return f"""**Available Commands**

{commands_text}{plugin_section}

**Scheduling:**
- Ask any agent in natural language to create or edit one-time or recurring schedules (via the `scheduler` tool)
- Use `/list_schedules` and `/cancel_schedule <id>` to inspect or cancel schedules directly
- Use `/help schedule` for more details

For detailed help on a command, use: `/help <command>`

Every command also works with `!` instead of `/` (for example `!help`), which you need in clients that intercept `/`, such as Element."""


# Global parser instance
command_parser = _CommandParser()
