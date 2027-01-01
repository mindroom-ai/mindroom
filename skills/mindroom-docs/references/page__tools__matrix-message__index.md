# Matrix messages

`matrix_message` lets an agent send, read, edit, and react to Matrix messages, and ask other agents to respond in a visible conversation.
It acts on the current room and thread unless the call selects another one.
When a normal Matrix reply is available, use it for unaddressed text-only replies in the current conversation.
For room details, available agents, members, thread discovery, and room state, use [`matrix_room`](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_room).
To get another agent's answer back inside the same tool call, use [`run_subagent`](https://docs.mindroom.chat/tools/agent-orchestration/#agent-delegation) instead.

## Setup

Add the tool to an agent; it has no tool-specific configuration fields.
Enabling `matrix_message` also enables `matrix_room` and [`attachments`](https://docs.mindroom.chat/attachments/#the-attachments-tool).

```yaml
agents:
  assistant:
    tools:
      - matrix_message
```

## Common calls

```python
# Ask another agent to respond in the current conversation.
matrix_message(action="send", recipient="code", message="Review the failing check.")

# Start a separate conversation with an immediately pinned title; keep the returned thread_id.
matrix_message(
    action="send",
    recipient="code",
    message="Investigate the regression.",
    new_thread=True,
    title="Investigate checkout regression",
)

# Read or continue that conversation later.
matrix_message(action="read", thread_id="$returned-root")
matrix_message(action="send", recipient="code", message="Also check the retry path.", thread_id="$returned-root")

# Send files in their listed order.
matrix_message(action="send", message="Results", attachments=["reports/results.txt", "att_screenshot"])

# Edit a message you sent, or react to a message.
matrix_message(action="edit", event_id="$message", message="Corrected results")
matrix_message(action="react", event_id="$message", message="✅")
```

## Agent conversations

<video controls playsinline preload="metadata" aria-label="One agent rolls back a broken deploy and hands the customer update to another" style="width: 100%" poster="https://github.com/user-attachments/assets/f0841f4c-b329-4f6e-beb8-db97385ca747" data-poster-light="https://github.com/user-attachments/assets/f0841f4c-b329-4f6e-beb8-db97385ca747" data-poster-dark="https://github.com/user-attachments/assets/4f646502-aa3d-45e0-9252-caeb82cff64b">
  <source src="https://github.com/user-attachments/assets/f52dc877-6750-41a7-b7df-682a28cbdbfc" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/dfae0111-bd08-465d-a316-b37fc3b8324f" type="video/mp4">
</video>

List possible recipients with `matrix_room(action="agents")` and pass a result's `name` as `recipient`; no Matrix mention is needed.
Only the chosen recipient responds, even if the text or a sent file's name mentions other agents, and without `recipient` no agent is started.
An unknown or unavailable name returns `Recipient '<name>' is not available in this room. Available recipients: ...`.
Recipients can be agents or teams.
An agent can address itself only when a human requested the current turn; otherwise use `run_subagent` for a fresh self-run.
[Contact Turns](https://docs.mindroom.chat/agent-contacts/#contact-turns) describes what `matrix_message` may send into and from an agent's contact room.

Sending returns immediately with the delivered event IDs; read the conversation later to see the response.
The recipient's reply wakes the sender only when it mentions the sender.

Thread-mode recipients accept `new_thread=True` or an explicit `thread_id`.
A task sent to a thread-mode recipient on the room timeline starts the response thread at the task message, and the returned `thread_id` identifies it.
Room-mode recipients share the room timeline: omit thread options or pass `thread_id="room"`; asking for a separate thread returns an error before anything is sent.

Add the bundled `agent-conversations` skill to agents that talk to each other, so they wake only the agent that should act, say who receives each answer, and finish without extra replies:

```yaml
agents:
  lead:
    tools: [matrix_message]
    skills: [agent-conversations]
```

## Choosing the conversation

Without `room_id`, the call targets the current room; without `thread_id`, `send` and `read` use the current conversation.
Selecting another room never carries over the current thread.
Pass `thread_id="room"` to target the room timeline, or `new_thread=True` on `send` to start a separate thread, even from inside a thread.
Pass `title` alongside `new_thread=True` to pin a plain-text thread title immediately in the same call (returning `title` and `title_event_id`).
If setting the title fails after delivery, the call still returns `status="ok"` with `event_id`, `thread_id`, and a `warning` (without `title_event_id`); do not resend an unkeyed message, and call `set_thread_summary` on `thread_id` instead.
`new_thread` and `thread_id` cannot be combined.
Calls to other rooms follow the [room access rules](https://docs.mindroom.chat/tools/matrix-and-attachments/#tool-runtime-context).

A successful send returns `room_id`, `thread_id`, and `event_id`; a null `thread_id` means the room timeline.
Keep the returned `thread_id` to read or continue a new thread, because it differs from `event_id` when a file became the thread root.
A new thread may not appear in `matrix_room(action="threads")` until it has a reply.

## Arguments

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `action` | `"send" \| "read" \| "edit" \| "react"` | required | Message operation. |
| `message` | `str \| None` | `None` | Text for send/edit; emoji for react, defaulting to 👍. |
| `recipient` | `str \| None` | `None` | Available agent or team name to request a response from; send only. |
| `room_id` | `str \| None` | `None` | Matrix room ID, alias, configured room name, or joined-room display name; current room by default. |
| `thread_id` | `str \| None` | `None` | Thread root ID, or `"room"` for the room timeline; current conversation by default. |
| `new_thread` | `bool` | `False` | Start a separate thread; send only, cannot be combined with `thread_id`. |
| `title` | `str \| None` | `None` | Optional plain-text thread title (max 300 chars) pinned immediately; `send` with `new_thread=True` only. |
| `event_id` | `str \| None` | `None` | Target message ID; required for edit and react. |
| `attachments` | `list[str] \| None` | `None` | Ordered attachment IDs or file paths; send only, at most five. |
| `idempotency_key` | `str \| None` | `None` | Nonblank key of at most 256 characters for [safe send retries](#safe-send-retries); text-only sends. |
| `limit` | `int \| None` | `None` | Messages to read, clamped to 1–50; default 20. |

The tool also takes the standard [`mindroom_output_path`](https://docs.mindroom.chat/tools/execution-and-coding/#workspace-and-tool-output-files) argument, which saves the tool result to a file; it does not change where the message goes.

`send` requires text, attachments, or both.
After a fresh successful send from one thread to another, MindRoom tries to link the two threads under the same [access rules as `thread_links`](https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_links).
This applies to new threads and attachment sends.
Linking does not change message delivery or its receipt.
`edit` requires non-empty text and can only edit messages the agent's own account sent.
Edit a native Matrix poll through [`polls(action="edit")`](https://docs.mindroom.chat/tools/polls/) instead.
[Interactive prompts](https://docs.mindroom.chat/interactive/) cannot be sent or edited through this tool and return `Interactive prompts are only supported in normal agent responses.`; put them in the agent's normal reply instead.
Room-timeline reads skip encrypted messages the agent cannot decrypt, and `limit` counts fetched events, so edits and unreadable messages can leave fewer visible messages than `limit`.
Each agent, room, and requester may make 12 calls per 30 seconds, and each attached file counts as one more call.

## Reading messages

`read` returns `messages` with one visible `body` per row, plus the sender, timestamps, `event_id` (the original), and `latest_event_id` (the visible revision).
Rows retain thread placement (or `thread_id_unknown` if it could not be determined), `room_id` for cross-room history, and `attachment_ids`, `filename`, and `has_tool_trace` when present.
`reply_to_event_id` identifies a direct reply on an unedited message and is never inferred from a thread fallback or an edit.
`sender` is the Matrix account that sent the event, while `original_sender` can name the requester behind a trusted send (including an ordinary agent send) or an automation owner without implying they wrote the text.
For a verified named handoff, `sender` is the agent that wrote it and `handoff_requester` replaces `original_sender` to identify the human who requested the work.
`automation_origin` identifies the kind of trusted automation, such as a schedule or trigger, even when relayed; `hook_source` identifies the hook when present.
Use `event_id` with `action="edit"` when a row has `can_edit: true`; only same-room thread rows have `can_edit`.
`read` omits raw event content and tool traces.
For diagnostics, if [`matrix_api_read`](https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_api) is separately available and authorized to read the event, request `matrix_api_read(action="get_event", event_id=latest_event_id, room_id=source_room_id)`, where the source is the row's `room_id` or the result's `room_id` for local rows.
For an edit, look in the raw event's `content["m.new_content"]` when that content is available; not every encrypted event can be decrypted.
Native unencrypted Matrix media can include an `mxc_uri` handle without media metadata; `attachment_ids` lists references carried by the message, not IDs inferred from native media, and does not guarantee the attachments are still available.

## Attachments

Each `attachments` entry is an [attachment ID](https://docs.mindroom.chat/attachments/#attachment-ids) (`att_*`) or a local file path, and files are sent in the listed order.
Local paths are registered as new attachments and follow the same [path rules and limits as `attachment(action="register", ...)`](https://docs.mindroom.chat/attachments/#registering-local-files).
Use `./att_filename` for a local file whose name starts with `att_`.
Every reference is checked before anything is sent.

With a `recipient`, the files arrive before the task text, and the recipient can open them even in a room-mode conversation.
Turn-scoped media, such as ephemeral screenshots, can only go to a recipient in a thread; sending it to a recipient on the room timeline returns an error suggesting `new_thread=True` with a thread-mode recipient or a registered local file.
Without a `recipient`, text comes before its files.
Files go to the selected thread, and room-mode or `thread_id="room"` sends keep them on the room timeline.
When a thread-mode agent sends outside an existing thread, text and files are grouped in a thread under the text, and several files without text are grouped under the first file.

Results include `attachment_event_ids`, `resolved_attachment_ids`, and `newly_registered_attachment_ids`.
If delivery fails partway, the error result still lists the files that arrived, and when a file fails before a recipient is addressed, the task text is not sent.

## Safe send retries

Pass `idempotency_key` on a text-only `send` so that retrying after a timeout or lost tool result never posts a duplicate.

```python
matrix_message(action="send", message="Review this result.", recipient="code", new_thread=True, idempotency_key="review-42")
```

A key is scoped to the requester, the sending agent, and the destination room; using it in another room creates a separate send.
A retry with the same key delivers the first call's message, recipient, thread target, and title, even if the retry's text, recipient, current thread, or title differs.
Only `status="ok"` confirms delivery; if delivery is uncertain after a timeout, a transient transport error, or a lost result, retry with the same key.
Do not retry a definite validation error, such as an instruction to reply normally.
Errors that end in `retry with the same idempotency_key.`, such as the 60-second `Idempotent Matrix send timed out; retry with the same idempotency_key.`, are safe to retry.
Retries recheck authorization for the sender and the original recipient, and they still count toward the rate limit.
There is no automatic retry; the agent decides when to retry.

Replaying a send with the same key does not create or repair thread links, even if it confirms that the message arrived.

Keys cannot be used with `read`, `edit`, `react`, or attachments.
They need persistent MindRoom storage and the same Matrix device across retries, so keep the storage across restarts.
A send whose device changed fails with `Idempotent Matrix send belongs to another sender or device; refusing unsafe replay.`, and a runtime without the required storage returns `Idempotent Matrix sends require durable control storage and a known Matrix sender and device.`.

Completed sends are remembered for eight days, after which reusing the key may post a new message.
Unfinished sends never expire, so retrying one later still delivers its original message.
Each requester, agent, and room keeps at most 10,000 remembered sends, 1,024 of them unfinished; beyond that, new keys fail with `Matrix message send capacity is exhausted; retry existing keys or wait for completed receipts to expire.` while existing keys keep working.

A subagent cannot send into its caller's inherited Matrix thread or room timeline, even by naming a reply in that thread or sending only attachments.
Use [private subagent updates](https://docs.mindroom.chat/tools/agent-orchestration/#private-subagent-updates), `workflow_peers` in a workflow, or the final answer to report back to the caller.
Subagents can still read the conversation and, if otherwise authorized, send to a new thread or a different conversation.
