# Chat Commands

Chat commands are messages starting with `/` that you type in any Matrix room where MindRoom agents or teams are present.
Every command also works with `!` instead of `/` (`!help`, `!list_schedules`, etc.), everywhere, including clients such as Element that intercept unknown `/` commands before they are sent.
Use them to get help, manage schedules, switch models or modes, manage room encryption, and, when enabled, change configuration from chat.
This page lists the built-in commands and covers `/help`, `/hi`, `/config`, and conversation goals; the other commands are documented on the linked pages.

## Command List

| Command | Description | Details |
|---------|-------------|---------|
| `/help [topic]` | Get help on commands or a specific topic | [`/help`](#help) |
| `/hi` | Show the welcome message again | [`/hi`](#hi) |
| `/goal [task\|pause\|resume\|clear]` | Start, inspect, pause, resume, or clear a persistent goal | [`/goal`](#goal) |
| `/now [<status> [45m\|2h\|1d]\|clear]` | Show, set, or clear what you are up to for a while, so your agents know | [Personal Status](https://docs.mindroom.chat/tools/matrix-and-attachments/#personal-status) |
| `/list_schedules` | List pending scheduled tasks | [Scheduling](https://docs.mindroom.chat/scheduling/#list_schedules) |
| `/cancel_schedule <id>` | Cancel a scheduled task | [Scheduling](https://docs.mindroom.chat/scheduling/#cancel_schedule) |
| `/jobs` | List the background jobs running in this thread, or in the whole room when sent outside any thread | [Background jobs](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) |
| `/cancel_job <id\|all>` | Cancel a background job by the short ID `/jobs` shows, or all of them in this thread, or in the whole room when sent outside any thread | [Background jobs](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) |
| `/answer [id] <answer>` | Answer a question a workflow run asked you in this thread, with an option's number or text; the ID is needed only when several questions are open | [Questions](https://docs.mindroom.chat/tools/workflows/#questions) |
| `/workflows` | List your recent workflow runs here and the saved workflows you can use | [Saved workflows](https://docs.mindroom.chat/tools/workflows/#saved-workflows) |
| `/desktop [setup\|status\|list\|confirm\|rotate\|rename\|disconnect]` | Manage your paired computers for one agent | [Desktop](https://docs.mindroom.chat/tools/desktop/#desktop) |
| `/mode <agent> minimal\|standard\|show\|reset` | Switch one agent between standard tools and a Bash-only interface | [Minimal Agent Mode](https://docs.mindroom.chat/tools/agent-cli/#mode) |
| `/compact [agent_or_team]` | Compact context now, after any in-progress reply (bare `/compact` applies to every agent or configured team you may address that has a conversation here) | [History](https://docs.mindroom.chat/configuration/history/#manual-compaction) |
| `/model [name\|name@level\|list\|reset]` | Show or switch the model used in the current thread | [Models](https://docs.mindroom.chat/configuration/models/#model) |
| `/room_model [name\|name@level\|list\|reset]` | Show the room model default or switch it (set/reset require a room admin) | [Models](https://docs.mindroom.chat/configuration/models/#room_model) |
| `/thread_mode [room\|thread\|reset\|show]` | Show or switch the thread mode used in the current room (set/reset require a room admin) | [Threads](https://docs.mindroom.chat/configuration/threads/#thread_mode) |
| `/reply_mode [auto\|mentions\|reset\|show]` | Show or switch whether agents need a mention to start a conversation in the current room (set/reset require a room admin) | [Threads](https://docs.mindroom.chat/configuration/threads/#reply_mode) |
| `/auto_approve [<minutes>\|<hours>h\|off]` | Run your tool calls in this thread without approval for a while, or show or end that window | [Tool Approval](https://docs.mindroom.chat/tool-approval/#auto-approve-everything) |
| `/encrypt [confirm]` | Enable end-to-end encryption for this room (irreversible, room admin only) | [Matrix](https://docs.mindroom.chat/matrix/#encrypt) |
| `/e2ee` | Show encryption diagnostics for this room | [Matrix](https://docs.mindroom.chat/matrix/#e2ee) |
| `/config <operation>` | View and modify configuration (disabled by default, platform administrators only) | [`/config`](#config) |
| `/reload-plugins` | Force-reload all configured plugins (platform administrators only) | [Plugins](https://docs.mindroom.chat/plugins/#reload-plugins) |

In MindRoom Chat for Mac on Apple silicon, bare `/desktop` opens the access sheet instead of reporting status, just like the **Give Mac Access** button (shown as **Mac Access** once connected).
Subcommands such as `/desktop status` still go to the agent.

Command names are case-insensitive.
Other messages starting with `!` (apart from `!goal`) get ``❌ Unknown command. Try `/help` (or `!help`) for available commands.``
A message starting with `/` that is not a command, such as a file path like `/home/me/notes.txt`, is an ordinary message.

## Command Handling

The agent or team a command is aimed at answers it.
A command that mentions agents or teams, such as `@code !model`, is answered by the one among them with the lowest Matrix ID.
The mention is a mention pill from your Matrix client; a typed `@name` that is no pill before a command makes the message ordinary conversation.
A command in a thread with one agent is answered by that agent.
Any other command is answered by the agent or team in the room with the lowest Matrix ID, whatever the room's reply mode.
The first MindRoom account that sees a command saves who answers it, and only that agent or team answers.
`/desktop` has its own room requirements; see [`/desktop`](https://docs.mindroom.chat/tools/desktop/#desktop).
A command that changes room state, such as `/thread_mode`, `/auto_approve` or `/encrypt confirm`, answers `I need moderator rights in this room to ...` and changes nothing when no MindRoom account in the room may send state events.
To grant the rights, open the room's member list in your Matrix client, select an agent that is already joined, and set its role to Moderator.

Commands follow the same [authorization](https://docs.mindroom.chat/authorization/) rules as ordinary messages.
"Room admin" means a Matrix room administrator, while "platform administrator" means a user listed in `administrators`.

Commands must be typed as text; voice messages are never turned into commands.

An agent can send `/help`, `/mode`, `/model`, and the schedule commands on your behalf, and they run with your permissions.
Any other command sent by an agent for you is refused with `❌ Agents cannot run this command for you. Send it yourself.`

## `/help`

`/help` lists all commands, and `/help <topic>` shows detailed usage and examples for one topic.

```
/help
/help schedule
/help config
```

**Topics:** `goal`, `schedule`, `list_schedules`, `inspect_schedules`, `cancel`, `cancel_schedule`, `config`, `mode`, `model`, `room_model`, `room-model`, `roommodel`, `thread_mode`, `thread-mode`, `threadmode`, `reply_mode`, `reply-mode`, `replymode`, `auto_approve`, `auto-approve`, `autoapprove`, `reload-plugins`, `reload_plugins`, `encrypt`, `e2ee`, `encryption`

Any other topic shows the general command list.

## `/goal`

Start a goal with `/goal <task>` or `!goal <task>`:

```text
/goal Review the release notes and draft a summary of changes that affect administrators.
```

The first message follows normal mentions and routing and starts one goal for this thread (or room in room mode).
Choose one agent or a configured team; an ad hoc group of agents cannot own a persistent goal.
An agent can also propose `start_goal` for your explicit approval.
Normal tool approvals still apply.
Your follow-ups to the same agent or team continue the goal without changing the objective.
The owner can call `complete_goal` with an outcome, `wait_goal` to wait without spending tokens, or `pause_goal` to require an explicit resume.
If the owner asks for input and waits for your reply, answer it in the same conversation to continue the original goal without `/goal resume` or granting tool approval.
An event wait ends on your reply or, in a thread, an eligible scheduled check, trigger, or background job for you and that owner.
`defaults.max_automatic_wakes` limits automated wakes per start or resume (default 10); exceeding it pauses the goal.

- `/goal` shows the objective, owner, requester, status and wake count.
- `/goal pause` stops the current reply and pauses the goal, as does 🛑 Stop on that reply.
- `/goal resume` continues a paused or waiting goal immediately and resets the wake count.
- `/goal clear` stops any open goal's reply and removes the goal.
  To change the objective, clear it and start a new goal.

Only the requester can resume; room and platform administrators can also pause or clear.
Use the controls above to stop work reliably; ordinary messages are conversation, not commands.
The words `pause`, `resume`, `clear`, `edit` and `done` are reserved at the start of a task.
Of the `/goal` commands, only starting or resuming calls a model.

## `/hi`

`/hi` shows the room's welcome message again: the agents and teams you can address, their roles and tools, and quick-start instructions.

## `/config`

`/config` views and changes `config.yaml` from chat.
It is disabled by default; set `authorization.config_command_enabled: true` (boolean, default `false`) to enable it.
Even when enabled, only platform administrators can use it.
Otherwise it replies `❌ Config command disabled.` or `❌ Admin only.`

```
/config show
/config get agents
/config get agents.analyst.display_name
/config set agents.analyst.display_name "Research Expert"
/config set models.default.id gpt-6.3-astra
/config set defaults.markdown false
/config set agents.analyst.tools [shell, filesystem]
```

`/config` alone is the same as `/config show`.
Paths use dot notation, such as `agents.analyst.role`, and list items use indexes, such as `agents.analyst.tools.0` for the first tool.
Values are parsed as YAML, so `false`, `42`, and `[shell, filesystem]` become a boolean, a number, and a list.
Quote a value to keep its exact spacing.

Shown values are redacted like `config_manager` output; see [Access, Redaction, and Saving](https://docs.mindroom.chat/tools/agent-orchestration/#access-redaction-and-saving).
`/config set` refuses a value containing the `***redacted***` marker or masked URL credentials such as `***@host`, so copying shown values back cannot overwrite a hidden secret; set the field to its real value instead.

### Configuration Confirmations

`/config set` validates the change against the full configuration and replies with an error ending in `Changes were NOT applied.` when it is invalid.
A valid change gets a preview of the current and new values, with ✅ and ❌ reactions.
Only the user who requested the change can confirm or cancel it, and that user must still be a platform administrator.
Unconfirmed changes expire after 24 hours.

The agent or team that answered `/config set` keeps the pending change on the MindRoom host, not in the room, and it alone acts on the reactions.
Pending changes survive a MindRoom restart, except a secret value, which is never saved: its confirmation asks you to run `/config set` again.

On confirmation, the change is saved to `config.yaml` and applies to new agent interactions unless it [requires a restart](https://docs.mindroom.chat/configuration/#configuration-file).
If `config.yaml` changes while a confirmed change is being saved, for example through a dashboard save, the change is refused with `Changes were NOT applied.`; run `/config set` again.

## Stop Button

Cancel an in-progress response by reacting with 🛑 on the message being generated.
When `defaults.show_stop_button` is `true` (the default), MindRoom adds that 🛑 reaction to the message for you to click.
Setting `show_stop_button: false` hides only that reaction; a 🛑 reaction you add yourself still cancels.

The stop button only works on messages still being generated, and 🛑 reactions from agents are ignored.
The exception is an agent's [`stop_reply`](https://docs.mindroom.chat/tools/matrix-and-attachments/#stop_reply) call, which stops a reply on behalf of the user it works for.
See [Cancellation and Errors](https://docs.mindroom.chat/streaming/#cancellation-and-errors) for how a cancelled response is finalized.
