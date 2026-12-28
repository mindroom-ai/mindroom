# Tool Approval

<video controls playsinline preload="metadata" aria-label="A shell command waits for approval with its full arguments, then runs once" style="width: 100%" poster="https://github.com/user-attachments/assets/8ef91e00-ae48-4f84-a81e-2c0da32244f7">
  <source src="https://github.com/user-attachments/assets/aa309851-09c7-4953-9285-94589b2dbe4c" type="video/mp4">
</video>

Use the top-level `tool_approval` block to make chosen tool calls wait for a person to approve them in the Matrix conversation.
This example gates Slack sending and message management, allows read-only `matrix_message` calls while gating writes, gates `run_shell_command` for one agent, and delegates other shell calls to a review script:

```yaml
tool_approval:
  default: auto_approve
  timeout_days: 7
  rules:
    - match: [slack_send, slack_manage]
      action: require_approval
    - match: matrix_message
      arguments:
        action: read
      action: auto_approve
    - match: matrix_message
      action: require_approval
    - match: run_shell_command
      agents: research
      action: require_approval
    - match: run_shell_command
      script: ./approval_scripts/shell_review.py
      timeout_days: 3
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `default` | `auto_approve` or `require_approval` | `auto_approve` | Decision for calls that no rule matches |
| `timeout_days` | number, greater than 0 and at most 36500 | `7` | How long an approval card stays open before it expires |
| `rules` | list | `[]` | Ordered rules; the first matching rule wins |
| `rules[].match` | string or non-empty list of strings | Required | Case-sensitive glob (or list of globs) over exposed function names, not toolkit identifiers, so the same function name in another toolkit also matches |
| `rules[].agents` | string or non-empty list of strings | Unset | Optional case-sensitive glob (or list of globs) over configured agent names (for personal agents, the generated instance name rather than the template name); unset matches every agent |
| `rules[].arguments` | mapping | Unset | Optional mapping of supplied top-level argument names to scalar matchers or non-empty lists of matchers; every listed key must match |
| `rules[].mcp_read_only` | boolean | Unset | `true` matches an MCP tool whose trusted, current catalog declares `readOnlyHint: true`; `false` matches everything else, including non-MCP tools |
| `rules[].action` | `auto_approve` or `require_approval` | — | Fixed decision; set exactly one of `action` or `script` |
| `rules[].script` | string | — | Config-relative Python file defining `check(tool_name, arguments, agent_name) -> bool`, which may be `async`; approval is required only when it returns `True` |
| `rules[].timeout_days` | number, greater than 0 and at most 36500 | `tool_approval.timeout_days` | Expiry window for this rule |
| `scheduled_any_arguments` | boolean | `true` | Let a requester approve a scheduled tool call for any arguments to the same tool, not only the exact arguments; see [Pre-Approved Tool Calls](https://docs.mindroom.chat/scheduling/#pre-approved-tool-calls) |

`rules[].arguments` checks the same supplied top-level arguments that `script` rules receive (after call decoding, before tool defaults are filled in, so omitted arguments with defaults do not match).
String matchers use case-sensitive globs, booleans, numbers, and `null` use strict equality (`true` never matches `1`, and `false` never matches `0`), a list matches if any element matches, and multiple keys combine with AND.
Prefer fail-closed allowlisting (`auto_approve` specific safe argument values, followed by a fallback `require_approval` rule) over denylisting dangerous values under `default: auto_approve`, because omitted defaults and path or formatting variations (where `*` matches `/`) can bypass a denylist rule.
An `auto_approve` rule that matches `args` for the built-in `run_shell_command` or `run_worker_command` only covers the default working directory unless the rule also matches `workdir`.
Avoid glob allowlists on shell commands or free-text arguments (for example, `command: "git status*"` also matches `git status; rm -rf ~`); use a `script` rule when you need to parse, normalize, or denylist argument values.

[`config_manager`](https://docs.mindroom.chat/tools/agent-orchestration/#config_manager) calls that only read configuration, `manage_config(operation="inspect")` and `manage_agent(operation="validate")`, never ask for approval, even when a rule matches them or `default` is `require_approval`.

A tool can declare that its calls do what calls of another function do, such as a plugin function that types command lines into a shell; that function's rules then judge them too, so a `run_shell_command` rule also asks before such a tool runs a line it matches.
[Approval aliases](https://docs.mindroom.chat/plugins/#approval-aliases) explains how its own rules and that function's rules combine.

### MCP Read-Only Hints

Only use the hint to skip approval for [MCP servers](https://docs.mindroom.chat/mcp/) you trust: it is a declaration by the server, not a guarantee that the tool cannot write.
MindRoom requires a verified MCP toolkit owner; a matching function name alone does not establish ownership.
It checks the current catalog for the call's credential scope without reconnecting or refreshing credentials.
For `<prefix>_call_tool`, it checks the remote tool named in `tool_name`, not hints in the call arguments.
Missing or false hints, stale or unavailable catalogs, and OAuth credentials that have changed or are due for refresh count as not read-only.
The rule still has to match the function, agent, and arguments.

The `inventory_*` glob matches exposed function names starting with `inventory_` across MCP toolkits, not a particular server.
For example, these rules auto-approve matching MCP calls with `readOnlyHint: true`, including those from another trusted server, and require approval for all other calls with that prefix:

```yaml
tool_approval:
  rules:
    - match: "inventory_*"
      mcp_read_only: true
      action: auto_approve
    - match: "inventory_*"
      action: require_approval
```

Use a narrow `match` with `mcp_read_only: false` if you only want to gate calls not known to be read-only; a broad glob also matches non-MCP functions.
The MCP gateway cannot pause for approval, so it still hides or rejects functions for which the rule chain could require it.

## Approving and Denying

In MindRoom Chat, open **Activity → Needs you** and choose **Approve** or **Deny** on the pending request, if offered.
You can also answer the card where the request was posted:

- React to the approval card with `✅` to approve the tool call or `❌` to deny it.
- Reply to the card to deny the call with a reason; the start of the reply is recorded as the denial reason.
- Only the original human requester can approve or deny their pending call.
  A plugin can let them answer elsewhere, such as from a chat message; see [Deciding approvals from a plugin](https://docs.mindroom.chat/plugins/#deciding-approvals-from-a-plugin).
  When an agent acts on a request relayed by another agent's reply, the original human is asked.
- Tool calls requested by agents, the system, or configured bridge bots are denied instead of waiting for approval.
- An unanswered card expires after its `timeout_days` and the call is denied.
- A gated call can also be approved once, ahead of time, when an agent schedules it; see [Pre-Approved Tool Calls](https://docs.mindroom.chat/scheduling/#pre-approved-tool-calls).

In Element X, a reply only denies the call from inside the thread view, so use `❌` to deny reliably.
If the card says the full arguments are too long to show, use MindRoom Chat to review them before approving.

With background jobs on, the default, most gated calls ask from their job instead; see [Background job approvals](https://docs.mindroom.chat/tools/agent-orchestration/#approvals) for how long the reply waits and what Stop does.
A call that pauses its reply instead, such as a tool that asks for confirmation itself, a subagent call, or any gated call with background jobs off, works as follows.
While approval is pending, the agent stops typing and counts as still responding in that conversation: later messages to it there wait until the approval ends and get a ⏳ reaction, while other conversations and agents carry on.
Stopping the reply with 🛑, or deleting the message it answers, cancels the approval and expires its card, and deleting the message also removes the reply; an edit that regenerates the reply cancels it too (see [Message Edits](https://docs.mindroom.chat/configuration/threads/#message-edits)).
The paused reply keeps its pending approval across restarts and config reloads, and an approved call resumes the reply.
The approved call runs only with the exact arguments shown on the card.

A restart interrupts an ordinary background job waiting for approval and denies its cards.
In a [workflow](https://docs.mindroom.chat/tools/workflows/#restarts-and-interruptions), an agent waiting for approval keeps its card across a restart, but a script's direct `tool()` or `shell()` call waiting for approval asks again on the next attempt.

### Auto-Approval for a Few Minutes

Eligible cards also offer auto-approval for 5, 10, or 30 minutes.
It covers the original call, matching pending calls, and later calls for the same room, thread, requester, agent, and exact tool operation, with any arguments (for non-action-scoped tools such as `matrix_message` or `run_shell_command`, a timed grant covers the whole function just as it does with `script` rules).
It is offered only in a thread and when the card shows the complete arguments, and never for tools that request confirmation themselves, background-script approvals, or scheduled calls.
The requester can stop auto-approval from the originating card, and any config change or room membership change ends matching grants; calls already approved still run.

### Auto-Approve Everything

Send `!auto_approve 30` (minutes) or `!auto_approve 2h` in a thread to run every tool call you request there without approval cards, for 1 minute up to 24 hours.
It covers every agent and team in that thread, script rules, tools that ask for their own confirmation, background jobs, and background scripts, and turning it on approves the cards already waiting for you there.
Other people in the thread still approve their own calls, an agent cannot turn it on for you, and a tool call scheduled to run later still asks when it is scheduled.
In a room that uses `thread_mode: room`, the window covers the whole room.
`!auto_approve` shows when the window ends and `!auto_approve off` ends it early; restarts and config reloads keep it.
`!auto_approve off` does not stop auto-approval started from an approval card; stop that on the card.
A window needs a MindRoom account that may send the `io.mindroom.auto_approve` state event, which the rooms MindRoom creates allow; elsewhere the command answers `I need moderator rights in this room to turn on auto-approve.`
The window opens only after the room shows it, so a refused window never approves a tool call.
`/auto_approve off` always ends the window, and says when the room refuses to show that or the update fails.
After a failed update, running `/auto_approve off` again clears what the room shows.
MindRoom Chat shows the open window in the thread header.

## Approval Card Contents

Cards show a redacted preview of the tool arguments, and clients can expand the complete redacted arguments when the preview is truncated.
Fields whose names mark them as secret, such as `password`, `credentials`, or an `Authorization` header, are hidden while their field name stays visible.
Inside text, only credentials in known token formats, such as `sk-…`, `ghp_…`, `github_pat_…`, `xoxb-…`, `AIza…`, and JSON Web Tokens, are replaced by numbered placeholders like `⟦secret-1⟧`; equal tokens get the same number.
Other inline secrets, such as `export DB_PASSWORD=hunter2` or an inline `Authorization: Basic …` header, stay visible, so keep secrets in credentials or secret-named fields.
Deny the call when a hidden field or a placeholder where a command, host, path, or delimiter belongs could change what runs.

A card cannot be approved when its arguments exceed 2 MB, nest deeper than 32 levels, or fail to upload; approving it denies the call with `Cannot approve: the tool arguments cannot be shown in full`.
Have the agent retry with a smaller payload, such as saving large content to a workspace file or sending it as an attachment, or auto-approve the tool with a script rule.

## Tools That Cannot Pause for Approval

[Chat completions](https://docs.mindroom.chat/openai-api/) hide tool functions that could require approval, including under script rules; [runs started by mapped human requesters](https://docs.mindroom.chat/run-api/#approve-a-tool-call) can ask for approval over the API.
Skill and knowledge-search functions (`skill` and `search_knowledge_base`) cannot pause for approval on any channel, so they are hidden when a required-approval rule or `default: require_approval` applies to them.
Add an `auto_approve` rule for such a function to keep it available.

## Who Posts the Card

The agent or team whose turn asks for approval posts the card and edits it when the call is decided.
A card is denied when the agent or team that posted it leaves the room.
Whether the owner account is in the room, or leaves it, changes nothing for a card an agent or team posted.
A card still pending from an earlier release, which the router posted, expires at the upgrade and keeps its pending look when the owner account cannot edit it.
An approval for a scheduled tool call ends when the agent that asked leaves the room, even if it rejoins.
When an agent or team is removed from the configuration, its pending cards may stay unedited, and a notice in the conversation says the request ended.
