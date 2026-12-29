> Plugins — Approvals, identity, skills, hooks & commands. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Deciding approvals from a plugin

A plugin can offer a tool call's requester another place to answer its [approval card](https://docs.mindroom.chat/tool-approval/), such as a chat message with buttons, by calling `decide_tool_approval` from `mindroom.plugin_api` with the `approval_id` that [`approval:requested`](https://docs.mindroom.chat/hooks/#event-notes) reported:

```python
# plugin.py
from mindroom.plugin_api import ApprovalRequestedContext, decide_tool_approval, hook


@hook("approval:requested")
async def offer_buttons(ctx: ApprovalRequestedContext) -> None:
    # Show the requester the tool and arguments preview; link to the Matrix card if truncated.
    # If ctx.approval.scheduled_for is not None, show when the scheduled call will run.
    # Offer approve buttons only if ctx.approval.approvable, with timed options from ctx.approval.auto_approve_minutes.
    ...


async def on_button(approval_id: str, user_id: str, choice: str) -> None:
    # user_id is the Matrix ID of the person who pressed the button, as the plugin verified it.
    if choice == "deny":
        await decide_tool_approval(approval_id, acting_user_id=user_id, approve=False, reason="Denied from Slack")
    elif choice == "once":
        await decide_tool_approval(approval_id, acting_user_id=user_id, approve=True)
    else:
        await decide_tool_approval(approval_id, acting_user_id=user_id, approve=True, auto_approve_minutes=int(choice))
```

Before offering an approve button, check `ctx.approval.approvable` and `ctx.approval.arguments_truncated`.
If the preview is truncated but the card is approvable, show the requester the full arguments before they approve: `await tool_approval_arguments(approval_id, *, acting_user_id)` returns them as the card shows them, or you can link to the Matrix card.
Reading uses the same access rules as deciding and raises `ToolApprovalDecisionRefusedError` if access is refused or the card is not approvable.
It raises `LookupError` for an unknown or finished approval and `RuntimeError` when MindRoom is not running, the card cannot be read, or it is called during a tool call.
If the card is not approvable, offer only a deny button: approving raises `ToolApprovalDecisionRefusedError` without deciding the card, while denying still works.

`await decide_tool_approval(approval_id, *, acting_user_id, approve, auto_approve_minutes=None, reason=None)` records the requester's decision and edits the card.
It also resumes a waiting reply or background job, or authorizes a scheduled call on approval.
`approve` must be a `bool`.
`auto_approve_minutes`, if given, must be an `int` of 5, 10, or 30 and is only valid with `approve=True`; it starts [auto-approval for that long](https://docs.mindroom.chat/tool-approval/#auto-approval-for-a-few-minutes).
`reason` must be a `str` or `None`.
A reason is only valid with `approve=False`; passing one with `approve=True` raises `ValueError`.
Invalid argument types or values raise `TypeError` or `ValueError`.
It returns a `ToolApprovalDecisionResult` whose `status` is `"decided"` when the requested decision was recorded, `"already_decided"` when the approval was already decided or expired, or `"not_found"` for an unknown or no longer available request card.
`acting_user_id` must identify the approval's requester, who must currently be a joined member of the card's room and allowed to use its agent there. Otherwise the decision raises `ToolApprovalDecisionRefusedError`.
A timed approval also raises `ToolApprovalDecisionRefusedError` if the card does not offer it or can no longer start a grant, for example after a configuration change.
It raises `RuntimeError` if MindRoom is not running, if the agent that posted the card is not in its room, if the homeserver's current membership could not be verified, or if called during a tool call.
MindRoom trusts the `acting_user_id` it is given, so the plugin must verify who answered, such as by mapping a Slack user to the Matrix ID they linked, before deciding for them.
**Security for Matrix-based plugins:** Verify the sender is a real human and ignore messages marked `io.mindroom.agent_authored`, even when their Matrix sender looks like the requester. Otherwise an agent could trigger approvals on a user's behalf.
Declare `"mindroom_plugin_api": "1.47"` or higher to use `decide_tool_approval`, and `"mindroom_plugin_api": "1.72"` or higher to use `tool_approval_arguments`.

## Answering interactive questions from a plugin

A plugin can offer the options of an agent's [interactive question](https://docs.mindroom.chat/interactive/) somewhere else, such as buttons in a chat app, by calling `answer_interactive_question` from `mindroom.plugin_api` when someone picks one:

```python
from mindroom.plugin_api import InteractiveAnswerRefusedError, answer_interactive_question


async def on_button(question_event_id: str, revision_event_id: str, user_id: str, option: int) -> None:
    # user_id is the Matrix ID of the person who pressed the button, as the plugin verified it.
    try:
        await answer_interactive_question(
            question_event_id, revision_event_id=revision_event_id, option=option, acting_user_id=user_id,
        )
    except InteractiveAnswerRefusedError as error:
        ...  # Show the person str(error).
```

Use the [after-response hook](https://docs.mindroom.chat/hooks/#message-objects) to build the buttons from `interactive_prompt`: keep `response_event_id` as `question_event_id` and `revision_event_id` with them.
The numeric keys `"1"` through `"n"` of `options` and `option_labels` give the button order; pass the selected number as an `int`.
MindRoom posts the answer on the person's behalf as "<name> chose <number>: <label>", targeting only that question revision even if older questions are still open.
The result's `status` is `"submitted"` when Matrix accepted the message, not necessarily when it won the selection.
It is `"already_answered"` if the revision was already answered or `"not_found"` if it is no longer visible, is unknown, or its agent is not running.
It raises `InteractiveAnswerRefusedError` if the person cannot send messages or use the agent in that room, the room is a contact room, or the option does not exist.
It raises `TypeError` if `option` is not an `int`, and `RuntimeError` if MindRoom is not running, no MindRoom account is in the room, the room's membership could not be verified, the answer could not be sent, or it is called during a tool call.
MindRoom trusts the `acting_user_id` it is given, so the plugin must verify who answered before answering for them.
A plugin that uses it declares `"mindroom_plugin_api": "1.72"` in its manifest.

## People, agents, and administrators

These functions in `mindroom.plugin_api` tell people from MindRoom's own accounts and check administrators.
Each takes a `config` and `runtime_paths`, such as a hook's `ctx.config` and `ctx.runtime_paths` or a `PluginContext`'s.
They read the Matrix accounts MindRoom keeps in the primary's storage, so a tool that uses them sets [`requires_primary_runtime=True`](#decorator-fields).

| Function | Returns |
|----------|---------|
| `entity_directory(config, runtime_paths)` | A mapping from the current Matrix user ID of the owner account and each configured agent and team to its `ManagedEntity` |
| `is_human_user(user_id, config, runtime_paths)` | `False` for the owner account, an agent, a team, the [internal user](https://docs.mindroom.chat/matrix/#internal-user), and the [`bot_accounts`](https://docs.mindroom.chat/authorization/#bot-accounts), and `True` for anyone else |
| `is_platform_administrator(user_id, config, runtime_paths)` | Whether the user is in `administrators` or is a person's [bridge alias](https://docs.mindroom.chat/authorization/#bridge-aliases) for one |

A `ManagedEntity` has the entity's config `name`, its `kind` (`"router"` for the owner account, `"agent"`, or `"team"`), its `display_name`, and, for an agent, the `tool_names` its config gives it: the toolkits its `tools` and the defaults it takes name, a preset replaced by its toolkits, with the toolkits those imply, less those its settings turn off, such as `memory` when its memory backend is `none`, and with those its settings add, such as `delegate` for `delegate_to`.
The directory leaves out an entity whose Matrix account MindRoom has not created yet, such as one a config reload just added.
A tool name grants nothing, so never decide what a caller may do from one.

A route only administrators may use depends on `require_platform_administrator` from `mindroom.plugin_http`, which returns the same `ClientUser` as `require_client_user`.
It answers 401 as `require_client_user` does, and 403 unless the caller is an administrator in the config MindRoom serves at that moment, so a config change that removes someone from `administrators` refuses their next request.
A plugin that uses these helpers declares `"mindroom_plugin_api": "1.5"` in its manifest.

The following requester identity helpers in `mindroom.plugin_api` require `"mindroom_plugin_api": "1.69"`.
They use the bridge aliases in the supplied config, so pass the current config rather than caching the result across calls.

| Function | Returns |
|----------|---------|
| `canonical_human_requester_id(user_id, config, runtime_paths) -> str \| None` | The canonical human Matrix ID, resolving a human bridge alias, or `None` for an invalid ID, a configured bot, or a MindRoom account including previously managed bots |
| `equivalent_requester_ids(user_id, config, runtime_paths) -> set[str]` | The canonical ID and its equivalent bridge aliases; a configured bot account matches only itself |
| `is_access_checked_requester_id(user_id, config, runtime_paths) -> bool` | Whether responder access rules apply to the requester, including humans and configured bot accounts, rather than a grant of access or proof of human ownership |

`equivalent_requester_ids` checks equivalence, not whether an ID is human, and its results can include previously managed bot accounts.
For a human-only check, pass each candidate ID to `canonical_human_requester_id` and reject candidates for which it returns `None`.

## Plugin skills

Each directory listed in the manifest `skills` array becomes a skill search root, and each skill subdirectory needs a `SKILL.md`.
See [Skills](https://docs.mindroom.chat/skills/) for the `SKILL.md` format, precedence, and the per-agent `skills:` allowlist that plugin skills also require.

## Reserved namespaces

A plugin whose Matrix events clients trust, such as cards it sends, lists their prefixes in the manifest `reserved_namespaces` so agents cannot forge them.
While the plugin is loaded, `matrix_api_write` (in the `matrix_api` toolkit) refuses an event type starting with one of those prefixes (`Event type '...' is reserved by a plugin and cannot be written by a tool.`) and `content` holding such a key at any depth, as in the `m.new_content` of an edit (`content must not set plugin-reserved keys (...)`).
Every other built-in tool fixes the event type and top-level content keys it sends, and the plugin's own sends are not affected.
An agent whose code execution tools run in the primary process instead of a worker is fully trusted and can still send anything; see [Security posture](https://docs.mindroom.chat/architecture/security-posture/).

## Hooks

Plugins can ship typed event hooks for message enrichment, response transformation, lifecycle observation, tool-call gating, reactions, schedules, and custom events.
See [Hooks](https://docs.mindroom.chat/hooks/) for the `@hook` decorator, events, execution modes, timeouts and errors, the hook context and Matrix helpers, and testing.

## Chat commands

Use `@command` from `mindroom.plugin_api` in the plugin's tools or hooks module, and declare `"mindroom_plugin_api": "1.57"` in its manifest.

```python
from mindroom.plugin_api import CommandContext, command


@command("greet", description="Send a greeting", syntax="/greet [name]", aliases=("hello",))
async def greet(ctx: CommandContext) -> str:
    return f"Hello, {ctx.args_text or 'there'}!"
```

Room users can run `/greet` or `!greet` and find it under `/help` or `/help greet`.
Names and aliases are case-insensitive and cannot shadow another command or built-in, even if they differ only by hyphens or underscores.
Return text to reply in the same conversation, or `None` to finish without sending a reply.
Use `ctx.plugin_context` for this plugin's settings and state directory.
Set `admin_only=True` to require a platform administrator and `allow_entity_for_human=True` to let an agent run the command on a person's behalf.
A contact counterparty cannot invoke a plugin command as the room's local owner, and a turn carrying capability denials cannot invoke one at all.
Set `side_effects=True` for a command that changes state so recovery does not repeat an interrupted invocation.
