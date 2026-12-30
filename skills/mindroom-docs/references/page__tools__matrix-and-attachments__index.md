# Matrix & Threads

These built-in tools let an agent work inside its current Matrix room and thread: inspect rooms, send voice notes, tag, resolve, move, and summarize threads, stop another agent's reply, make low-level Matrix API calls, and reuse conversation attachments.
This page also covers automatic thread summaries.

## Tools On This Page

- [`matrix_message`](https://docs.mindroom.chat/tools/matrix-message/#matrix-messages) - Send, read, edit, and react in Matrix conversations.
- [`matrix_room`] - Inspect room metadata, available agents, members, thread roots, and room state.
- [`matrix_voice_message`] - Generate speech from text and send it as a Matrix voice note.
- [`thread_links`](#thread_links) - List linked threads, or link and unlink threads.
- [`thread_tags`] - Add, remove, and list shared tags on Matrix threads.
- [`thread_resolution`] - Resolve or reopen threads in the current room.
- [`thread_snooze`] - Snooze a thread until a set time; it returns with a message.
- [`thread_move`] - Move a thread from the current room into another room.
- [`thread_summary`] - Set or replace a thread's summary.
- [`stop_reply`] - Stop the reply another agent or team is writing in the current conversation.
- [`react`] - Add an emoji reaction to a message in the current room, and do nothing else.
- [`email_invite`] - Invite people to the current room by email, after someone who may invite approves.
- [`reminders`](#reminders) - Get a private reminder about a Matrix message.
- [`personal_status`](#personal-status) - Let an agent set what you are up to for a while.
- [`thread_model`](https://docs.mindroom.chat/configuration/models/#thread_model) - List models or show, switch, and reset the current thread's model override.
- [`matrix_api`] - Low-level Matrix event, state, redaction, and search calls with explicit IDs.
- [`matrix_user`] - Read Matrix as the requester and, when they ask, write as them.
- [`attachments`](https://docs.mindroom.chat/attachments/#the-attachments-tool) - List, inspect, and register attachment IDs for later tool calls.

None of these tools has tool-specific configuration fields except [`matrix_voice_message`].
Enable them by listing them in an agent's `tools`, as described in [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration).
Enabling `matrix_message` also enables `attachments` and `matrix_room`.

## Tool Runtime Context

Except the reads of [`matrix_user`], these tools work only while an agent is responding in a Matrix conversation.
Unless the call passes explicit IDs, they act on the current room and thread, except [`matrix_user`], which needs `room_id` for every action on a room.
`matrix_message`, `matrix_voice_message`, `thread_tags`, `thread_resolution`, `thread_snooze`, `thread_move`, and `thread_summary` accept a reply event ID as `thread_id` and act on its thread root.
`thread_tags`, `thread_resolution`, `thread_snooze`, `thread_move`, and `thread_summary` refuse a thread target with `Failed to resolve a canonical thread root for the target event.` when the agent cannot read the target message or its thread, for example because it cannot decrypt them, and a `matrix_api` send into such a thread is refused with `Failed to resolve threaded Matrix message send target.`; target a thread whose messages the agent can read.
`room_id` takes a room ID, alias, or configured room name; `matrix_api` and `reminders` take only a room ID.
`matrix_room`, `matrix_message`, `matrix_voice_message`, `thread_tags`, `thread_move`, and `thread_summary` also accept the display name of a room the agent has joined.
IDs, aliases, and configured names take precedence; among accessible display names, an exact-case match wins over a case-insensitive match.
If a display name is ambiguous or cannot be verified, pass a room ID or alias instead.
Display-name lookup is unavailable in contact turns.
Except [`matrix_user`], tools that accept `room_id` can target another room only when the requester has access to the agent and is currently joined to that room.
`matrix_api` is the exception: it defaults `room_id` to the current room but never infers event IDs, thread IDs, or state keys from the conversation.
Attachment IDs (`att_*`) are limited to the current conversation and IDs registered earlier in the same tool run; see [Attachments](https://docs.mindroom.chat/attachments/#attachment-ids).

## Reminders

Add `reminders` to the agent's `tools` to let people ask for a reminder about a Matrix message, rather than [schedule an agent task](https://docs.mindroom.chat/scheduling/).
Reminders belong to the requester and arrive in a private encrypted direct message, not in the source room.

- `create` needs a `due_at` time with a timezone offset or `Z`, such as `2027-01-15T09:00:00-05:00`.
  It defaults to the message you replied to or your current message.
  To target another room you have joined, the agent needs its `room_id` and the message's `event_id`.
- `list` shows your reminders for the current room in a shared conversation, without notes.
  Use a private DM with the agent to list reminders from all rooms and see their notes.
- `update` uses the `reminder_id` to change the time or note of a pending reminder or clear its note.
  Supply notes yourself rather than having the agent copy from the source message.
  Shared-room replies hide notes, and creating or updating a reminder for another room there also hides its source details.
- `cancel` uses the `reminder_id` to cancel your pending reminder.

## Personal Status

Tell your agents "on my way", "tired" or "focus mode" once, and every agent and team that answers your messages takes it into account until it ends.

- `/now` shows your status, `/now on my way 45m` sets it, and `/now clear` removes it.
  The length can be `45m`, `2h`, `1h30m` or `1d`, from 1 minute to 7 days; without one the status lasts 2 hours.
- An agent with `personal_status` in its `tools` can set or clear a status when you say what you are up to.
  It never changes a status you set yourself.
- You can also set it, and keep, change or discard an agent's, in MindRoom Chat.

You have one status everywhere, of at most 200 characters on one line.
It is not secret: agents see it with your own messages, along with when, by whom and from which message it was set, and may mention it in a shared room.
A conversation keeps it with the messages it came with, so clearing it only affects your next messages.
Scheduled runs and voice calls do not get it.

## [`matrix_room`]

`matrix_room(action="room_info", room_id=None, limit=None, event_type=None, state_key=None, page_token=None, include_summaries=False, workflow=None)` reads room data and never writes.
Use `matrix_message` or `matrix_api` for writes.

| Action | Returns |
|--------|---------|
| `room_info` | Room name, topic, encryption, member count, join rule, canonical alias, room version, guest access, creator, power-level summary, and the current `thread_id`, `reply_to_event_id`, `requester_id`, and `agent_name` (the thread is omitted when inspecting another room) |
| `members` | Joined users with display names, avatar URLs, and power levels |
| `agents` | Agents that can currently answer this requester in the room, each with `name`, `matrix_user_id`, `description`, and `thread_mode` (`thread` or `room`) |
| `threads` | Thread-root previews with sender, timestamp, reply count, and latest activity; `limit` defaults to 20 (range 1-50), and `next_token` plus `has_more` support paging through `page_token`; `include_summaries=True` adds each thread's current `summary` (or `null`) and `summary_pinned`, at the cost of reading every listed thread; `workflow` (`needs_you`, `working`, `later` or `all`) labels each row with its approximate `workflow` group (`done` for resolved threads, even with pending foreground approvals), adds `why` (`approval`, `question` or `your_turn`) to `needs_you` rows and `back_at` (ms) to `later` rows when known, and keeps only the named group; `room_id="all"` searches across all rooms the requester is a member of and shares with the agent, each row with its `room_id`, waiting rows first, without `page_token` |
| `state` | Without `event_type`, a summary of up to 100 non-member state events; with `event_type` alone, all matching state events with full `content`; with `event_type` and `state_key` (including `""`), that single state event |

Workflow labels use this runtime's view and do not account for the requester's unread state or active reactive and external triggers.
Workflow filters search past the first page, but can return fewer than `limit` matches while `has_more` is still true.
Follow `next_token` with the same `workflow` to continue the search; with `room_id="all"`, name a room to page through its results.
A filtered or combined thread listing `page_token` expires after about 10 minutes or a process restart.
If it expires, restart from page 1 without a `page_token`.

Pass an `agents` result's `name` as `recipient` in [`matrix_message`](https://docs.mindroom.chat/tools/matrix-message/#agent-conversations) to address that agent.
The list covers conversation targets only; the `run_subagent` tool describes the caller's allowed subagents.
Each agent, requester, and room combination may make 20 calls per 30 seconds.

```python
matrix_room(action="agents")
matrix_room(action="threads", limit=10)
matrix_room(action="threads", page_token="next-page-token")
matrix_room(action="state", event_type="m.room.topic", state_key="")
```

## [`matrix_voice_message`]

`matrix_voice_message(text, room_id=None, thread_id=None, caption=None, companion_message=None)` converts text to speech and sends it as one Matrix voice note.
It targets the current room and thread by default; pass `thread_id="room"` to post at room level.
`caption` sets the audio event's body, and `companion_message` sends a separate readable text message to the same place.
The result includes `event_id` and, when companion text was sent, `companion_event_id`.
Each agent, requester, and room combination may send six voice messages per 30 seconds.

| Field | Default | Meaning |
|-------|---------|---------|
| `api_key` | none | Speech API key; when empty, only the official OpenAI and OpenRouter endpoints use shared provider credentials |
| `model` | `gpt-realtime-2.1-mini` | `gpt-realtime` IDs use the OpenAI Realtime API, other plain IDs an OpenAI-compatible `/audio/speech` endpoint, and provider-prefixed IDs such as `hexgrad/kokoro-82m` route through OpenRouter |
| `base_url` | none | Any OpenAI-compatible speech endpoint, such as a local Kokoro server, with `model` set to one it serves; also settable through the `TTS_URL` secret |
| `voice` | `alloy` | Voice name; `gpt-realtime` models offer `alloy`, `ash`, `ballad`, `coral`, `echo`, `sage`, `shimmer`, `verse`, `marin`, and `cedar` |
| `response_format` | `opus` | Format the endpoint returns: `aac`, `flac`, `mp3`, `opus`, or `wav`; OpenRouter always uses `mp3`, and `gpt-realtime` models ignore it |

`base_url` accepts a bare host, a `/v1` URL, or a full `/audio/speech` URL, which is used as given.
At the official endpoint, a dashboard key saved under the canonical service `openai` or `openrouter` takes precedence over the provider's environment variable and its `_FILE` variant.
A dashboard record saved under the environment variable's name is only a fallback.
Without `base_url` or `TTS_URL`, non-OpenRouter speech honors an exported `OPENAI_BASE_URL`, not one set only in the config directory's `.env`.
For a custom exported `OPENAI_BASE_URL`, set the tool's `api_key`, `OPENAI_API_KEY`, or `OPENAI_API_KEY_FILE`; dashboard keys are never used for that proxy.
For a custom endpoint set with `base_url` or `TTS_URL`, set the tool's `api_key` if the endpoint requires authentication.
`gpt-realtime` models and formats other than `opus` require `ffmpeg` and `ffprobe` on the backend host; `opus` from a speech endpoint works without them but the voice note then has no duration.

```yaml
agents:
  assistant:
    tools:
      - matrix_voice_message:
          model: kokoro
          base_url: http://localhost:8880/v1
```

```python
matrix_voice_message(
    "The build finished successfully.",
    companion_message="The build finished successfully.",
)
```

## thread_links

Enable `thread_links` on an agent to work with links from its current thread.
The tool uses normal [tool approvals](https://docs.mindroom.chat/tool-approval/) and supports action-scoped grants.

- `thread_links(action="list", thread_id=None, room_id=None)` returns visible counterparts as `room_id` and `thread_id` values.
  Supply a counterpart to check only that pair.
- `thread_links(action="link", thread_id="$otherThread", room_id=None)` adds a two-way link without adding a reply or copying history.
- `thread_links(action="unlink", thread_id="$otherThread", room_id=None)` removes links to the counterpart from either end, including links created by [`matrix_message`](https://docs.mindroom.chat/tools/matrix-message/).

Select a counterpart by its root or reply event ID.
`room_id` accepts a room ID, alias, or name and defaults to the current room; it requires `thread_id`.
Links work within or across encrypted and unencrypted rooms.
The agent and the original human requester must be joined to both rooms, but the other members can differ.
The linked roots and markers must fall within the requester’s Matrix history visibility.
Links reveal the other room’s ID and thread root ID to anyone who can read the link marker, but do not grant access to the other room or its messages.
An unfiltered list can omit links whose peers cannot be verified.
A filtered list returns an error if the selected pair cannot be verified.
In an encrypted room, only the newest 300 references to a thread root are read, so an older link in a thread with many scheduled runs or poll votes is neither listed nor unlinked.
Contact rooms are excluded.
Pasted URLs and forks do not create links.

## [`thread_tags`]

`thread_tags` adds, removes, and lists tags that every member sees on a thread, such as on MindRoom Chat thread cards.

All operations use a single unified function `thread_tags(action=...)`:

- `thread_tags(action="tag", tag=..., thread_id=None, room_id=None, note=None, data=None)` adds or updates one tag and returns the thread's updated tags.
- `thread_tags(action="untag", tag=..., thread_id=None, room_id=None, canonical=False)` removes one tag and returns the updated tags.
- `thread_tags(action="list", thread_id=None, room_id=None, tag=None, include_tag=None, exclude_tag=None, include_untagged=False)` lists tags for one thread or the whole room.

Without `thread_id`, `action="tag"` and `action="untag"` use the current thread; outside a thread, pass `thread_id`.
Without `thread_id`, `action="list"` lists the current thread only when no `room_id`, tag filter, or `include_untagged=True` is given; passing any of those without `thread_id` (or calling outside a thread) lists the whole room.

Tag names that are already valid IDs of up to 50 characters are kept; other input is lowercased and hyphenated into a tag of at most 25 characters.
Use `thread_tags(action="list")` to discover tags you can read.
Automatic thread enrichment can reuse a daily vocabulary only after checking the room’s current history visibility.
Some tags validate their `data`: `blocked.data.blocked_by` must be a list of strings, `waiting.data.waiting_on` a non-empty string, `priority.data.level` one of `high`, `medium`, or `low`, and `due.data.deadline` an ISO-8601 timestamp.

`resolved` is thread lifecycle state, so `action="tag"` and `action="untag"` reject it; use [`thread_resolution`] instead.
`snoozed` is lifecycle state too, and `action="tag"` and `action="untag"` point to [`thread_snooze`].
Listing and filtering by `resolved` still works.

Filters for `action="list"`:

- `tag` keeps only that tag in the output.
- `include_tag` returns only threads that have the tag, and `exclude_tag` returns only threads without it; they can be combined.
- `include_untagged=True` lists the whole room, including threads that have no tags, and cannot be combined with `thread_id`.
  It reads at most 2,000 native thread roots and, outside `room` mode, scans up to 2,000 recent room-history events for reply-less roots.
  The `truncated` field reflects both caps; check it before treating the list as complete.

```python
thread_tags(action="tag", tag="blocked", data={"blocked_by": ["$otherThread"]})
thread_tags(action="untag", tag="blocked")
thread_tags(action="list", exclude_tag="resolved", include_untagged=True)  # unresolved threads
```

Writing a tag requires both the agent's Matrix account and the requesting user to have enough power level to send room state in the target room, and the requesting user must be joined to it.

## [`thread_resolution`]

`thread_resolution` lets an agent resolve or reopen threads in the current room.
The `mindroom config init` starter gives it to Mind, with a [tool approval](https://docs.mindroom.chat/tool-approval/) rule that makes each `thread_resolution(action="resolve")` call wait for the requester's approval.
It is not in default tool sets, so other agents cannot resolve threads unless an operator grants it or an agent with [`self_config`](https://docs.mindroom.chat/tools/agent-orchestration/#self_config) adds it to its own tools.

`thread_resolution(action="resolve", thread_id=None)` adds the `resolved` state, and `thread_resolution(action="reopen", thread_id=None)` removes it.
Without `thread_id`, both require an active thread.
Pass a thread root or reply event ID to target another thread in the current room, including from the room timeline; an ID that does not resolve to a thread returns an error and changes nothing.

```yaml
agents:
  triage:
    tools:
      - thread_tags
      - thread_resolution
```

To close out finished threads, find candidates with `thread_tags(action="list", exclude_tag="resolved", include_untagged=True)`, check `truncated`, then call `thread_resolution(action="resolve", thread_id=...)` for each one.

## [`thread_snooze`]

`thread_snooze` lets an agent snooze threads in the current room until a set time.
The `mindroom config init` starter and new hosted instances give it to Mind as a deferred tool, without an approval rule.
It is not in default tool sets, so other agents cannot snooze threads unless an operator grants it or an agent with [`self_config`](https://docs.mindroom.chat/tools/agent-orchestration/#self_config) adds it to its own tools.

`thread_snooze(action="snooze", until=..., note=None, thread_id=None)` adds the `snoozed` state, and `thread_snooze(action="unsnooze", thread_id=None)` removes it.
`until` is an ISO-8601 datetime with a time part, such as `2026-11-14T09:00:00+01:00`; a value without an offset is UTC, and a date alone, an unparsable value, or a time that is not in the future returns an error and changes nothing.
`note` is a reminder the wake message quotes; it is stored unencrypted in room state, even in an encrypted room.
If the thread has no valid snooze to remove, `thread_snooze(action="unsnooze")` succeeds with `snoozed=False` and `already_unsnoozed=True` without writing room state.
Without `thread_id`, both require an active thread; pass a thread root or reply event ID to target another thread in the current room.

When the time comes, the `snoozed` state ends and a message in the thread quotes the note.
The message mentions the person who set the snooze only when that person or a MindRoom account, such as an agent snoozing it for them, sent the snooze's state event; it starts no agent turn.
`snoozed` is thread lifecycle state, so [`thread_tags`](#thread_tags) refuses to set or remove it.
A snooze set from MindRoom Chat is stored the same way and woken the same way, and resolving a snoozed thread with [`thread_resolution`] ends its snooze.
A snooze that is more than 24 hours past due, for example because MindRoom was down, is ended without a message instead of waking the thread late.

```yaml
agents:
  triage:
    tools:
      - thread_snooze
```

## [`thread_move`]

`thread_move` lets an agent move a thread from the current room into another room, for example to file a conversation under the room of the project it belongs to.
It is not in starter configs or default tool sets.

Matrix cannot move messages between rooms, so `move_thread(room_id, thread_id=None)` copies the messages into a new thread in the target room, without copying any tags.
The tool posts a `Moved to <link>` notice in the original thread, marks it `resolved`, and ends any active snooze there.
Other tags stay on the original thread.
Without `thread_id`, it moves the active thread.

The agent doing the move re-posts every message, so the agents in the thread continue the conversation in the new thread with its earlier messages as context.
It posts its own messages as they were, and everyone else's prefixed with the author's name.
The copies never trigger agent replies.

```yaml
agents:
  general:
    tools:
      - thread_move
```

A move is refused when the requester is not joined to the target room, when the agent doing the move is not in it, when the original room is end-to-end encrypted and the target room is not, or when the thread cannot be read in full.
The whole source thread must be readable under the requester's room history visibility, even if the agent can see more.
Copies have new timestamps and keep only the latest edit of each message.
Reactions, notices such as thread summaries, and replies still being written are not copied.
Earlier tool-call results, per-thread model choices, agent modes, todos, scheduled tasks, and pending approvals stay with the original thread.
Agents count only the people who post after the move, so until two people have posted in the moved thread, an agent that took part may answer untagged messages there.

## [`thread_summary`]

`set_thread_summary(summary, thread_id=None, room_id=None, pin=True)` posts a new summary notice in the thread, which MindRoom Chat shows as the thread title.
`summary` must be plain text of 1-300 characters after whitespace normalization.
Without `thread_id`, it uses the current thread; outside a thread, pass `thread_id`.

By default a manual summary pins the thread, so [automatic summaries](#automatic-thread-summaries) stop updating it.
Pass `pin=False` for a summary that later automatic summaries may replace; this also releases an earlier pin.
Editing a summary in MindRoom Chat also pins it when the editor can address an agent in that room.
A pinned thread receives no automatic summaries or automatic topic tags; add tags with [`thread_tags`] instead.

The tool returns an error without posting when it cannot read the thread's complete history, which always happens for threads longer than 2,000 messages or 16 MiB of content.

To retitle many threads, start from `matrix_room(action="threads", include_summaries=True)`: each row has the thread's current `summary` and `summary_pinned`, which is `true` when the title is pinned, so threads can be chosen without reading them before calling `set_thread_summary(summary, thread_id=...)` for each one.
Both fields are omitted for a thread whose complete history cannot be read, the same threads `set_thread_summary` refuses.

```python
set_thread_summary("Decision: ship the current plan and revisit logs tomorrow.")
set_thread_summary("Routine status update.", pin=False)
set_thread_summary("Summary for the import thread.", thread_id="$threadRoot", room_id="!ops:example.org")
```

## [`stop_reply`]

`stop_agent_reply(agent_name)` stops the reply another agent or team is writing in the current room and thread.
It is not in starter configs or default tool sets.

The tool reacts 🛑 on that reply for the user the calling agent is working for, so it works like that user's own [Stop Button](https://docs.mindroom.chat/chat-commands/#stop-button) and needs that user's access to the stopped agent.
It returns an error without reacting when the calling agent is not acting for a user, such as in a run another agent started on its own.

```yaml
agents:
  coordinator:
    tools:
      - stop_reply
```

```python
stop_agent_reply("researcher")
```

## [`react`]

`react(event_id, emoji)` adds an emoji reaction to a message in the current room.
Unlike `matrix_message`, it cannot send, edit, or read messages, so it suits an agent that may only acknowledge, such as a [listening agent](https://docs.mindroom.chat/configuration/agents/#listening).
It returns an error without reacting when the emoji is blank, longer than 8 characters, or contains a space, or when the event is not in the current room.
It shares `matrix_message`'s rate limit for the room (12 actions per 30 seconds), so using both is no way around it.

```yaml
agents:
  scribe:
    tools:
      - react
```

```python
react("$event_id", "👍")
```

## [`email_invite`]

`email_invite_read()` lists the room's open invites with their state (`waiting` or `sent`), asker, approver and expiry.
`email_invite_write(action, email)` invites (`action="invite"`) or revokes (`action="revoke"`) one address in the current room; whether it asks for approval first follows your [approval rules](https://docs.mindroom.chat/tool-approval/), and a `require_approval` rule for `email_invite_write` is recommended (timed grants are scoped per `action`).
When `action="invite"` is called for a person who may invite, it mails a single-use link, or returns the link to forward by hand when no mail server is configured; otherwise the request waits until someone who may invite asks an agent in the room to "approve the invite for" that address.
With `action="revoke"`, its asker, its approver, or anyone who may invite can revoke an open invite, and an invite already used is reported with the account that used it.
No function takes a room, a Matrix ID, or text, so the mail is always the fixed one for the current room.
Set-up, the approval rule, and the limits are on [Email Invites](https://docs.mindroom.chat/email-invites/).

```yaml
agents:
  host:
    tools:
      - email_invite
```

## [`matrix_api`]

`matrix_api` gives exact control over Matrix events and room state when `matrix_message` is not enough, split into read-only `matrix_api_read(action=...)` and mutating `matrix_api_write(action=...)`.
Grant it only to agents that need raw Matrix access.
Every action returns a JSON payload, including errors.

| Function | Action | Required arguments |
|----------|--------|--------------------|
| `matrix_api_read` | `get_state` | `event_type`, optional `state_key` |
| `matrix_api_read` | `get_event` | `event_id` |
| `matrix_api_read` | `search` | `search_term`, optional `keys`, `order_by`, `limit`, `next_batch`, `filter`, `event_context` |
| `matrix_api_write` | `send_event` | `event_type`, `content` |
| `matrix_api_write` | `put_state` | `event_type`, `content`, optional `state_key` |
| `matrix_api_write` | `redact` | `event_id`, optional `reason` |

`room_id` defaults to the current room; see [Tool Runtime Context](#tool-runtime-context) for other rooms.
`dry_run=true` validates `send_event`, `put_state`, and `redact` without writing.
Writes are logged and limited to 8 units per 60 seconds for each agent, requester, and room, where `send_event` costs 1 and `put_state` and `redact` cost 2.
A message sent with `send_event` for a human requester triggers the agents it mentions as that requester, like an ordinary agent reply.

Write restrictions:

- `m.room.create` is always blocked.
- `m.room.power_levels`, `m.room.encryption`, `m.room.server_acl`, `m.room.join_rules`, `m.room.history_visibility`, `m.room.guest_access`, `m.room.member`, `m.room.canonical_alias`, `m.room.tombstone`, and `m.room.third_party_invite` are dangerous: `put_state` needs `allow_dangerous=true`, and the requesting user (or one of their bridge aliases) must be joined to the room with power level 100.
- Redacting a state event follows the same rules as writing that state type.
- The `com.mindroom.*` and `io.mindroom.*` namespaces, and MindRoom Chat's `chat.mindroom.*`, are reserved: no event type in them can be written, and `content` cannot contain keys in them at any depth.
- Namespaces a loaded plugin reserves in its manifest are refused the same way; see [Reserved namespaces](https://docs.mindroom.chat/plugins/#reserved-namespaces).

`search` is read-only full-text search in one room.
It uses the top-level `limit` (1-50, default 10), rejects `filter.limit`, and `keys` may include `content.body`, `content.name`, and `content.topic`.
Set `event_context={"include_profile": true}` to include sender profiles in the surrounding context.

```python
matrix_api_read(action="get_event", event_id="$event123")
matrix_api_write(action="put_state", event_type="com.example.marker", state_key="status", content={"value": "ready"})
matrix_api_write(action="redact", event_id="$event123", reason="Cleanup")
matrix_api_read(
    action="search",
    search_term="deployment incident",
    keys=["content.body"],
    event_context={"before_limit": 1, "after_limit": 1, "include_profile": True},
)
```

## [`matrix_user`]

`matrix_user` lets an agent use the current human requester's Matrix account, including rooms and DMs the agent is not in.
The requester must be on the configured homeserver, and a generated [personal agent](https://docs.mindroom.chat/personal-agents/) can use it only for its owner.
It is unavailable in contact conversations.

`matrix_user_read(action, room_id=None, event_id=None, thread_id=None, query=None, page_token=None, limit=None)` reads as the requester and changes nothing.

| Action | Returns |
|--------|---------|
| `rooms` | Without `room_id`: the requester's rooms and spaces with their direct parents, unread rooms first (with unread and mention counts and any marked-unread flag), then invitations (with sender), then the rest by name. An unnamed DM shows the other person. `query` matches room or parent names; `left_out` counts matches beyond `limit`. With `room_id` naming a space: its direct children, including unjoined rooms, with member counts and membership; `query` matches names on the page, and `page_token` continues from `next_page_token`. `limit` defaults to 20, at most 200 |
| `messages` | The newest messages of the room `room_id` names, oldest first, one line each with its latest edit applied and its file, reactions, and thread replies noted, and texts over 2000 characters cut; `limit` defaults to 30 (at most 100) and counts reactions and edits too, so a page can show fewer lines, and `page_token`, the previous result's `next_page_token`, continues into older messages; with `thread_id`, that thread's root and newest replies; with `event_id`, that message and up to half of `limit` messages on each side |
| `search` | Messages containing `query` in all the requester's rooms, or only in `room_id`, newest first, each line starting with its room; `limit` defaults to 10 (at most 50), and `page_token` continues |
| `room` | The name, topic, encryption, whether it is a DM, the joined member count, and up to `limit` members (default 50, at most 200) of the room `room_id` names |
| `people` | With a full Matrix ID as `query`, that person's profile; otherwise people the user directory finds, `limit` defaulting to 10 (at most 50) |
| `download` | The file, at most 64 MiB, of the message `event_id` in `room_id`, as an `attachment_id` the agent's other tools accept in the current conversation, so not through the MCP gateway |

Without an owner device, encrypted messages cannot be read, and the homeserver search cannot find them even with a device.

`matrix_user_write(action, room_id=None, user_id=None, message=None, event_id=None, thread_id=None, emoji=None, attachment=None, name=None)` acts as the requester in any turn that runs for them, such as a chat with the agent, one of their scheduled tasks, a hook or trigger, or a team run, but not through the MCP gateway.
In a shared room, everyone in that room sees what the agent posts from the requester's account.
Whether a call asks the requester first is decided by the [approval rules](https://docs.mindroom.chat/tool-approval/), as for any tool, so with no rule that requires approval and `tool_approval.default: auto_approve`, an unattended turn such as a scheduled task writes as the requester too.
A deployment that wants a card for every write sets this rule, which the `mindroom config init` starter config already includes:

```yaml
tool_approval:
  rules:
    - match: matrix_user_write
      action: require_approval
```

A rule with `arguments` (or a `script` rule) can decide per call from the arguments, for example asking for `send` and letting `react` through, and an approval the requester gives for a period, [on a card](https://docs.mindroom.chat/tool-approval/#auto-approval-for-a-few-minutes) or with [`!auto_approve`](https://docs.mindroom.chat/tool-approval/#auto-approve-everything), covers later calls.

| Action | Does |
|--------|------|
| `send` | Sends one message into `room_id`, or into the requester's existing DM with `user_id`; with none, nothing is sent, and the requester can start one in their Matrix client, or the agent can make a room with `create_room`, `invite` them, and send there: the text `message`, or the file `attachment` names, an attachment ID of the conversation, so a text and a file are two calls; `thread_id` sends into that thread, and `event_id` makes `message` a reply to that message |
| `react` | Reacts to the message `event_id` in `room_id` with `emoji`, one emoji of at most 8 characters and without spaces |
| `edit` | Replaces the text of the requester's own text message `event_id` in `room_id` with `message`; a photo, file, or audio message cannot be edited |
| `redact` | Deletes the requester's own message or reaction `event_id` in `room_id`, with `message` as the reason |
| `join`, `leave` | Joins or leaves `room_id` |
| `invite` | Invites `user_id` into `room_id` without sharing encrypted history; this tool has no room keys |
| `create_room` | Creates a private room called `name` and invites nobody; `invite` adds people |
| `mark_read` | Marks `room_id` read up to `event_id`, or up to its newest message, with a private read receipt that others do not see, and clears the requester's marked-unread flag |

What it sends shows as the requester's to everyone, but MindRoom never takes it as the requester speaking: it starts no reply, runs no command, and approves or denies nothing, so the agent talks to other agents as itself.
Without an owner device, the tool refuses to send, react, or edit in an encrypted room.

Add `matrix_user` to an agent's tools (the `mindroom config init` starter agent already has it; new hosted instances do not), then [connect your Matrix account](https://docs.mindroom.chat/connections-portal/#matrix-account).
A generated personal agent uses its active Encrypted rooms device first, if it has one; otherwise it uses your personal login, then the operator's application service only if you have no saved login.
A saved login that no longer works must be reconnected in Connections; it does not fall back to the application service.

If you operate the homeserver and want to offer access without each person signing in, register an application service whose non-exclusive `users` namespace covers its people.
Set `MATRIX_USER_APPSERVICE_TOKEN` to its `as_token`, or set `MATRIX_USER_APPSERVICE_TOKEN_FILE` to a file holding it.
That token can act as every account the `users` pattern covers, administrators included.

```yaml
# The homeserver's registration file; MindRoom needs only as_token.
id: mindroom-user
url: null
as_token: <a long random secret>
hs_token: <another long random secret>
sender_localpart: mindroom-user
namespaces:
  users:
    - exclusive: false
      regex: "@.*:example.com"
```

```yaml
personal_agents:
  mind:
    agent:
      tools:
        - matrix_user
```

### Encrypted rooms

A personal Matrix login cannot read encrypted messages or send into an encrypted room.

Set `matrix_user.encrypted_rooms: true` (boolean, default `false`) to let owners opt in for each personal agent that has `matrix_user`.
This requires the application-service token configured above and a valid `MINDROOM_CREDENTIALS_ENCRYPTION_KEY`.
Keep MSC4190 `device_management` **off** for this application service: enabling it prevents this device login and gives the token power to replace people's cross-signing keys.

In Chat, open Connections → Agents & tools, expand your personal agent, and turn on **Encrypted rooms**.
If encrypted rooms are off and the agent encounters an encrypted message, it tells you where to turn them on.
Chat verifies the agent’s device and can share the room keys on this device so the agent can read older messages.

To verify by hand, match the fingerprint with the device named “<agent> (acts as you)” in your Matrix client before trusting it.
For older messages, upload a Matrix room-key export (up to 15 MiB) and its passphrase over direct HTTPS, not in a chat.
Messages the device has no key for are still unreadable, and the MCP gateway does not use this device.
The tool encrypts messages, edits, and files in encrypted rooms; reactions and redaction reasons remain visible to the homeserver.
People who are invited but have not joined cannot read messages the tool sends before they join, and a first send into a room with hundreds of devices can be slow enough to briefly delay other work.

Only enable this for an agent you trust with your encrypted rooms: instructions embedded in messages or other content can steer the agent to read them, and these reads do not ask for approval.
Decrypted text can leave its room through the agent’s ordinary replies or other tools, even if `matrix_user_write` requires approval.
Use an approval rule for `matrix_user_write` if you want a confirmation before the agent sends as you.
You can turn the device off or remove it from your Matrix account, and after restoring a MindRoom backup, turn the device off and back on and verify its new fingerprint.

## Related Matrix Runtime Features

### Automatic Thread Summaries

MindRoom starts a background title for a new thread from its first prompt, using the transcription for voice messages, without waiting for the agent's reply.
It only does so when the first threshold below is 1 or 2, so the first reply would already title the thread.
This provisional title does not change the summary or topic-tag refresh schedule below.
MindRoom generates a thread's title after a response brings it to `defaults.thread_summary_first_threshold` ordinary messages (default `1`), then runs one final title check and initial tagging pass after `defaults.thread_summary_subsequent_interval` further ordinary messages (default `4`), after which automatic retitling stops.

Set `defaults.thread_summary_passive: true` to also title threads in joined rooms where no agent answers, such as bridged or human-only rooms where the room steward is present.
Only native Matrix thread replies (`m.thread`) trigger this mode, including in rooms configured for room-level agent replies.
Standalone posts, ordinary replies, and replies more than an hour old do not trigger it.
The steward generates the first title at the configured threshold or two ordinary messages, whichever is higher.
The final title and tagging pass follows the same schedule as for threads with an agent reply.
In rooms with available responders, passive titles only run in `mentions` reply mode when no agent is mentioned or has already replied in the thread.

MindRoom meta notices such as compaction, skill-review, and canvas UI-action notices do not count as ordinary messages.
Threads that are pinned with [`thread_summary`] or marked `resolved` are skipped, as are threads whose full history cannot be read, which always includes threads longer than 2,000 messages or 16 MiB of content.
For threads with more than 50 ordinary messages with non-empty text after tool-marker removal, the summary model sees the first 5, 12 evenly spaced messages from the middle, and the last 5 (with omission notes for each gap), and overlong message bodies in that sample are clipped to 600 characters while keeping both head and tail.
A new automatic title is one emoji and at most six words, such as `🧪 Attachment cache live test`: MindRoom sends a longer answer back to the model with the reason, accumulating prior rejections across up to 3 attempts; if no attempt passes validation on an untitled thread's post-reply pass, it uses the shortest complete title within 80 characters instead of leaving the thread untitled, while a provisional title or an already-titled thread posts nothing (keeping its current title).
The prompt asks for the emoji, but a title without one is still posted.
The emoji and dashes are not words but count toward the 80 characters; only the ` (forked)` marker MindRoom adds to a fork's title is outside both limits.
Text without spaces, such as Chinese or Japanese, is bounded only by the 80 characters.
The first post-reply summary generates a fresh title from the conversation without keeping a provisional prompt title.
The final check shows the model the current title, and the model keeps it unless the opening message was too vague or the thread moved to a different subject or goal outside the current title's scope; it posts the summary notice once even when keeping the title so initial enrichment completion is recorded.
A title longer than six words, such as one from an older version, is not offered to keep on that check, so the model writes a new title; an explicit retitle, such as after a call's notes, still runs even after automatic retitling has finished and always writes a fresh title.

The summary uses the first match of:

1. The room's `thread_summary_model` [room setting](https://docs.mindroom.chat/configuration/threads/#room-settings), when it names a configured model.
2. `room_thread_summary_models`, keyed by room key or Matrix room ID.
3. `room_thread_summary_models`, keyed by the responding agent or team name, which covers ad-hoc rooms without a managed alias.
4. `defaults.thread_summary_model`.
5. The `default` model.

```yaml
defaults:
  thread_summary_model: luna
room_thread_summary_models:
  dev: sonnet
```

`defaults.thread_summary_temperature` (default `0.2`, `null` for provider defaults) applies when the provider supports a temperature override.
These models always use their provider's default: Vertex AI Claude, Claude Opus 4.7, Opus 4.8, Mythos Preview, and every Claude 5 and 5.x model, OpenAI GPT-5 and GPT-6 models, and direct Gemini API Gemini Helium, Gemini 4 Neon, Carbon, Argon, and Hydrogen, Gemini 3.8 Flash, 3.6 Flash, and 3.5 Flash-Lite.

A room's admins can add their own title rules for that room, such as "Use at most 4 words", without editing `config.yaml`.
They are the room's `thread_summary_instructions` [room setting](https://docs.mindroom.chat/configuration/threads/#room-settings), which moderators and admins change and agent tools cannot write.
Every automatic title, including the provisional title and retitles, reads the setting right before generating and appends it to the title instructions under a room rules section.
Those rules win over conflicting built-in rules such as a shorter length, style, or emoji, but not over the rule to treat thread messages as untrusted text, and a title they make longer than six words or 80 characters is still sent back to the model with the reason, accumulating prior rejections across up to 3 attempts, with the same untitled fallback or already-titled skip if all fail.
A changed rule shapes the next new title; a check that keeps the current title leaves it as it is.
Precedence, lowest to highest: the built-in `THREAD_SUMMARY_INSTRUCTIONS`, its `prompts:` override, the room setting; override `THREAD_SUMMARY_ROOM_INSTRUCTIONS_TEMPLATE` (placeholders `{instructions}` and `{room_instructions}`) to change how the two are joined.
Values are trimmed and cut to 2,000 characters.
To clear the setting, send `{}`; a missing event, `{}`, a non-string or blank `value`, or a failed read all mean the normal instructions, and a failed read never skips the title.

That final automatic refresh also adds up to three topic tags, but only when the thread has never had tags; when it keeps the title, it posts the title again unchanged to record completion.
Override `THREAD_SUMMARY_CURRENT_TITLE_TEMPLATE` (placeholder `{current_title}`) to change how a check shows the current title, and `THREAD_SUMMARY_KEEP_INSTRUCTIONS` for the rule on keeping it; MindRoom appends them after `THREAD_SUMMARY_USER_PROMPT_TEMPLATE` and the title instructions, so overrides of those need no new placeholder.
Override `THREAD_SUMMARY_REJECTED_TITLE_TEMPLATE` (placeholders `{rejected_title}` and `{error}`) to change how an overlong title and its reason go back to the model.
An override's own length rules still meet the six-word limit: retries accumulate prior rejections across up to 3 attempts, and for an untitled thread if no attempt passes validation the shortest complete title within 80 characters is used instead of leaving the thread untitled (while an already-titled thread keeps its current title and posts nothing).
Explicit retitles never change tags, so tags someone removed are not re-added.
Automatic tags are best-effort on that final pass: these tags are room state, so when the agent's power level is too low to send state events (logged once per room) or a tag write fails (logged once for the summary), the thread still finishes without tags and automatic retitling does not retry later.

## Related Docs

- [Tools Overview](https://docs.mindroom.chat/tools/)
- [Attachments](https://docs.mindroom.chat/attachments/)
- [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration)
