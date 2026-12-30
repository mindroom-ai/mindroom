# Scheduling

Schedule agents or teams to do one-time or recurring work, such as reminders, daily reports, or periodic checks.
Ask an agent with the `scheduler` tool to create or edit schedules, and inspect or cancel them with the `scheduler` tool, chat commands, or the dashboard.

<video controls playsinline preload="metadata" aria-label="A user asks for a brief in two minutes, and the scheduler posts it on time" style="width: 100%" poster="https://github.com/user-attachments/assets/3e5d9ed0-fb9e-458b-a71a-33fa59fdfeba">
  <source src="https://github.com/user-attachments/assets/009818fe-93ee-496f-ad7f-7cd04ca41ab9" type="video/mp4">
</video>

## Commands

Use `/help schedule` (or `!help schedule`) for inline help on scheduling.
Create and edit schedules by asking an agent with the [`scheduler`](#scheduler) tool; use chat commands to list or cancel them directly.

### `!list_schedules`

List pending tasks in the current room, or in the current thread when used inside one.
Each entry shows its task ID, timing, mode (`Silent` or `Visible`), and selected model if any.

```
!list_schedules
```

**Aliases:** `!listschedules`, `!list-schedules`, `!list_schedule`, `!listschedule`, `!list-schedule`, `!inspect_schedules`, `!inspectschedules`, `!inspect-schedules`, `!inspect_schedule`, `!inspectschedule`, `!inspect-schedule`

### `!cancel_schedule`

Cancel one task, or every task in the room.

```
!cancel_schedule <task-id>
!cancel_schedule all
```

Use `!list_schedules` to find task IDs.
Only a pending task can be cancelled; a one-time task that already ran, and a task that failed or was cancelled, stay as they are.

**Aliases:** `!cancelschedule`, `!cancel-schedule`

## [`scheduler`]

<video controls playsinline preload="metadata" aria-label="A check asked for in conversation becomes a weekly scheduled task" style="width: 100%" poster="https://github.com/user-attachments/assets/7221a1d4-2429-4591-8b6f-aca242cc152b" data-poster-light="https://github.com/user-attachments/assets/7221a1d4-2429-4591-8b6f-aca242cc152b" data-poster-dark="https://github.com/user-attachments/assets/70ad19a8-6728-4344-9e6d-0258c43b5173">
  <source src="https://github.com/user-attachments/assets/3377307e-268f-4ae0-a0e6-061dd16c1627" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/4423fd02-b6c9-4cf5-bf10-ae50149ebd2e" type="video/mp4">
</video>

The `scheduler` tool lets an agent create, edit, list, and cancel scheduled tasks with structured parameters.
It is included in `defaults.tools` by default, needs no setup, and has no tool-specific configuration fields.
It only works from a live room or thread; elsewhere it returns `Scheduler tool is unavailable in this context.`

```yaml
agents:
  assistant:
    tools:
      - scheduler
```

| Function | Notes |
| --- | --- |
| `scheduler(action="create", message, new_thread, execute_at=None, delay_seconds=None, cron=None, description=None, timezone=None, history_limit=None, silent=False, model=None, skip_if_running=None)` | Provide `new_thread` and exactly one of `execute_at`, `delay_seconds`, or `cron` |
| `scheduler(action="edit", task_id, message=None, description=None, execute_at=None, delay_seconds=None, cron=None, timezone=None, history_limit=None, clear_history_limit=False, silent=None, model=None, skip_if_running=None)` | Patch semantics: omitted arguments keep current values; schedule type (`once` vs `cron`) cannot change |
| `scheduler(action="list")` | Lists pending tasks in the current room or thread |
| `scheduler(action="cancel", task_id)` | Cancels one pending task by ID |
| `schedule_tool_call(tool_name, arguments_json, execute_at, description)` | Offered when the agent has an approval-gated tool (or via `include_tools`); see [Pre-Approved Tool Calls](#pre-approved-tool-calls) |
| `run_scheduled_call(task_id, arguments_json=None)` | Offered alongside `schedule_tool_call`; runs a pre-approved scheduled call when its task asks |

- `message` is the exact trigger message posted when the schedule fires; include `@agent_name` or `@team_name` to choose who answers each run, and MindRoom verifies that every mentioned responder is allowed in the room.
  The task text never runs as a chat command, even when it starts with `!` or `/`.
- `new_thread=False` posts each run in the current room or thread.
  `new_thread=True` posts each run as a new room-level message, and the responder answers in a new thread under it with a fresh session.
- Timing requires exactly one of `execute_at` (ISO 8601 datetime with a time component, such as `2026-11-25T09:00:00-08:00` or naive wall time in `timezone`), `delay_seconds` (positive integer seconds, such as `900` for 15 minutes), or `cron` (5-field `minute hour day month weekday` evaluated in `timezone`).
  Naive `execute_at` values that fall in a nonexistent spring-forward DST gap or an ambiguous fall-back DST fold are refused until an explicit UTC offset is provided.
- `description` sets a short label for listings and defaults to the trimmed `message`.
- `timezone` accepts an IANA timezone name and defaults to the scheduling agent's configured timezone.
- `history_limit` caps how many recent messages each run sees: `0` for none, a positive integer for that many, unset for unlimited history; on edits, pass `clear_history_limit=True` to remove an existing limit.
- `skip_if_running=True` skips a recurring wake when MindRoom can see still-pending work from an earlier wake of that same schedule.
  A skipped occurrence advances the schedule without posting or being replayed.
  New recurring schedules skip overlaps by default; pass `skip_if_running=False` on creation or edit to allow overlapping runs.
  Stored recurring schedules without this setting allow overlaps.
  This setting does not block unrelated schedules or a first wake behind other work.
  Only work admitted for processing counts, not a wake or responder handoff still in transit through Matrix.
  Selected or approval-paused work counts regardless of bot readiness.
  A queued wake counts for a clear, ready responder or for an ordinary posting agent's own unmentioned wake when that agent is ready.
  A queued handoff requires a ready, joined recipient and a sender that is still managed, even if the room's steward changed.
  This is best effort: a wake with several possible responders and no selected turn may overlap.
  Retries of an already-prepared Matrix transaction do not check for overlap again.
- `silent=True` turns on [silent delivery](#silent-delivery); defaults to `False`.
- `model` picks a model alias (or `name@level`) for each run; see [Model selection](#model-selection).

```python
scheduler(action="create", message="@ops check the deployment", new_thread=False, delay_seconds=900)
scheduler(action="create", message="@ops check the deployment", new_thread=False, execute_at="2026-11-25T09:00:00-08:00")
scheduler(action="create", message="Post the on-call handoff summary", new_thread=True, cron="0 8 * * 1-5", timezone="America/Los_Angeles")
scheduler(action="create", message="@ops check deployment health", new_thread=False, cron="0 * * * *", history_limit=0, model="cheap")
scheduler(action="create", message="Check the inbox for urgent mail and report only if found", new_thread=False, cron="*/5 * * * *", history_limit=0, silent=True)
scheduler(action="list")
scheduler(action="edit", task_id="a1b2c3d4", execute_at="2026-11-25T10:00:00-08:00", history_limit=5, silent=False)
scheduler(action="cancel", task_id="a1b2c3d4")
```

## History Limits

Scheduled runs normally use the responder's configured conversation history.
Set `history_limit=0` when each run should see no prior room or thread messages; the system prompt and the task message remain available.
Set a positive integer `history_limit` to cap each run to recent messages, and pass `clear_history_limit=True` to `scheduler(action="edit", ...)` to restore unlimited history.

## Silent Delivery

Schedules are visible by default.
Pass `silent=True` to `scheduler(action="create", ...)` (or `action="edit"`) when the trigger and routine no-report results should stay out of the room timeline.
For visible schedules, see [Automation Replies](https://docs.mindroom.chat/streaming/#automation-replies) for when progress is shown and what happens if the run has nothing to report.

```python
scheduler(
    action="create",
    message="Check the inbox for urgent messages and report only when one arrives",
    new_thread=False,
    cron="*/5 * * * *",
    history_limit=0,
    silent=True,
)
```

A silent schedule does not show its trigger in the room or send a typing indicator.
Outside contact rooms, the reply starts collapsed in MindRoom Chat while the agent works.
Open it to see ordinary progress, including tool calls when enabled, or to use Stop.
The provisional draft can show `NO_REPLY` while the agent is still working; only a finished result can suppress the reply.
On supporting homeservers, collapsed progress does not send push notifications.
Collapsed progress is not confidential; other Matrix clients may show the ordinary reply.
A successful run whose final response is empty, whitespace, or has `NO_REPLY` (any case) alone on its last non-blank line removes its provisional reply if it has shown no finding or approval.
A final `NO_REPLY` line means do not notify, so a report must not end with it.
Findings and failures keep the same reply event ID.
Tools can still send messages explicitly.
A `message:before_response` hook can keep the draft from streaming before it decides what to show.
When a silent run pauses for a [tool approval](https://docs.mindroom.chat/tool-approval/), the reply shows the approval; when the run continues after the decision with nothing to report, the same reply ends with the run's text and any configured visible tool calls, without confirmed `NO_REPLY` control lines, or `Done.` when nothing else is left.
A team's silent run reports nothing only when its leader and every member do, so a member's finding stays visible even when the leader answers `NO_REPLY`.
After an approval, a team's run that reports nothing ends its waiting message with the leader's own text, or `Done.` when the leader wrote none, instead of the team's document.
With `new_thread=True`, the silent schedule starts its reply on the room timeline rather than creating a thread from the hidden trigger.
Pass `silent=True` or `silent=False` to `scheduler(action="edit", ...)` or toggle silent delivery in the dashboard to change the mode.

Outside contact rooms, a silent run with no retained reply records a room-readable `io.mindroom.scheduled.run` audit event when it has nothing to report or a hook suppresses its reply.
For eligible visible wakes, `show_tool_calls: false` also hides tool details in the no-report audit.
For silent wakes, `show_tool_calls: false` hides tools in live progress, but the separate audit can still include bounded tool previews.
The task text and the audit travel through Matrix and are subject to homeserver retention.

Each silent run writes a JSON receipt to `<agent-workspace>/.mindroom/scheduled_runs/`, so you can check what a silent run did.
A receipt records the prompt, room, thread, `status` (`started` or `completed`), `result` (`reported`, `no_report`, or `suppressed`), the final response text, and UTC start and completion times.
A receipt still in `started` means the run began but never reached a final response.
Team runs write a receipt to each member agent's workspace, and private agents write to the requester's workspace.
Workspace knowledge indexing skips these receipts.

## Model Selection

Pass `model` to `scheduler(action="create", ...)` to run each scheduled response with a model alias from `models:` in `config.yaml`, for example a cheaper model for simple recurring checks.

```python
scheduler(action="create", message="@ops check deployment health", new_thread=False, cron="0 * * * *", history_limit=0, model="cheap")
scheduler(action="edit", task_id="task42", model="cheap")
scheduler(action="edit", task_id="task42", model="")
```

The model applies to the whole scheduled response, including a team's coordinator and members.
It takes precedence over room and thread model settings without changing them for later messages.
Omitting `model` on creation uses normal model selection; omitting it on an edit keeps the saved choice, and an empty string restores normal model selection.

## Pre-Approved Tool Calls

An agent can store one of its own approval-gated tool calls to run later, and the requester approves it while scheduling it, so a gated action such as an external message runs at its time without a second approval.
The agent calls `schedule_tool_call(tool_name, arguments_json, execute_at, description)` from a thread.
`tool_name` must be one of that agent's own tools, `arguments_json` is a JSON object of the call's arguments, and `execute_at` is an ISO 8601 time with a UTC offset, such as `2026-10-04T09:00:00-04:00`.
The `tool_approval` policy must require approval for the call (or the tool must ask for its own confirmation), the scheduler must be an agent rather than a team, and the agent must be able to reply to the requester in that room; otherwise the scheduler refuses it.

```python
schedule_tool_call(
    tool_name="post_slack_message",
    arguments_json='{"channel": "U0123ABCD", "text": "Good morning! The report is ready."}',
    execute_at="2026-10-04T09:00:00-04:00",
    description="Morning report DM",
)
```

MindRoom stores the call and posts an approval card in the thread showing the tool, its arguments, and the send time; only the requester can approve or deny it, and it expires at the send time.
The requester approves either the stored arguments or, when the card offers it, any arguments to the same tool.
Approving any arguments lets the agent decide the arguments for that tool when the task runs, following the task's description, so choose it only when the content must be decided later.
The card offers it only when requesters approve their own calls; operators can stop offering it with [`tool_approval.scheduled_any_arguments`](https://docs.mindroom.chat/tool-approval/), and generic MCP `*_call_tool` calls and tools that ask for their own confirmation are always approved exactly.

When the task runs, it asks the agent to call `run_scheduled_call(task_id)`, which runs the stored call once with the stored arguments, without a new card, and posts an approved receipt naming who approved it, when, and for which scope.
With an any-arguments approval the agent may pass `arguments_json` to `run_scheduled_call` to replace the arguments for the same tool.
The approval can be used once, by that agent for that requester in that thread, from when the task runs until 15 minutes after its scheduled time.
If the card was not approved in time, `run_scheduled_call` runs nothing and the agent can call the tool directly, which asks for approval as usual.
If the requester denies the card, the task does not run, and cancelling the task withdraws the approval.
A pre-approved task cannot be edited; cancel it and schedule the call again.
The arguments are not posted in the task or its trigger message; MindRoom keeps them with the approval, and the card shows them with secrets hidden.
Recurring schedules cannot pre-approve calls.

## Timezone

The top-level `timezone` setting (default `UTC`) is the IANA timezone MindRoom uses for the current date in agent prompts, message timestamps, file-memory daily notes, automation `cron` times, and interpreting and displaying scheduled times.
An agent's own `timezone` overrides it for that agent, so one install can serve people in different timezones.
A team reply uses the timezone of the account that posts it: a configured team uses the top-level setting, and an [ad hoc team](https://docs.mindroom.chat/configuration/teams/#ad-hoc-teams) uses the timezone of the agent whose account posts its reply.
An unknown timezone name fails config validation.

```yaml
timezone: America/Los_Angeles
agents:
  atlas:
    display_name: Atlas
    timezone: Europe/Amsterdam
```

A schedule keeps the timezone it was created in (defaulting to the creating agent's timezone unless `timezone` is passed explicitly), and later listings and edits use that timezone too.
New recurring schedules evaluate their 5-field `cron` expression directly in that IANA timezone, so their local clock time stays consistent across daylight-saving transitions.
A recurring local-time cron scheduled during a fall-back repeated hour (for example `01:30`) fires on both occurrences, matching `croniter`.
The dashboard's Schedules page shows each recurring schedule's cron timezone (or `UTC (legacy)` for older UTC-based cron tasks) alongside its description, such as `At 09:00 (Europe/Amsterdam)`.
Existing recurring schedules created before local-time crons keep running in UTC until edited with a new `cron` expression via `scheduler(action="edit", ...)`.

## Permissions and Automatic Cancellation

Schedules belong to the room, not to their creator.
Any authorized participant in the room can edit or cancel any of its schedules by task ID, and listing inside a thread only filters the view.
Each run acts as the schedule's creator, as if the creator had sent the message, so it uses that person's access, per-user credentials, and private-agent workspace.
Editing a schedule with the `scheduler` tool makes the editor its new creator.

MindRoom cancels a schedule automatically once neither its creator nor any of the creator's [bridge aliases](https://docs.mindroom.chat/authorization/#bridge-aliases) is joined to the room.
Bot accounts and managed identities do not count.
A run waits rather than proceeding when membership cannot be confirmed.

## Persistence and Missed Runs

Schedules are stored in Matrix room state and survive restarts.
In a room MindRoom did not create, a room admin may need to raise one MindRoom account's power level to the room's state-event level, usually 50, before schedules can be saved; the account with the most power in the room stores the schedules of every agent there, and an agent that cannot save one answers `I need moderator rights in this room to save schedules.`
MindRoom only acts on schedule state written by its own owner, agent, or team accounts; schedule state written by any other account, including a room admin, is ignored and logged.
The homeserver must support `GET /_matrix/client/v3/rooms/{roomId}/state/{eventType}/{stateKey}?format=event` (Matrix spec v1.16), as Synapse, Tuwunel, and Dendrite do; otherwise reading tasks fails.

Before upgrading the scheduler, upgrade Chat to a version that reads both schedule event types and shows a legacy schedule and its matching slot as one schedule.
Upgrade the deployment together: do not run an older scheduler alongside it or downgrade to a writer that does not understand the paired state keys.
If a room grants write power separately for the legacy `com.mindroom.scheduled.task` type, grant it for `com.mindroom.scheduled.slot` too.
MindRoom automatically moves eligible pending schedules to slots when it restores a room, including at startup.
This requires an owner or eligible successor that can keep using the room and a MindRoom account that can write the slot state.
No manual migration is needed.
If a move is refused or cannot be confirmed, an already-running schedule keeps running.
If it is still pending and has not moved, MindRoom retries the move at the next scheduler startup, not during an in-process owner reload.

The dashboard API's `GET /api/schedules?include_cancelled=true` includes completed, cancelled, and failed schedules still available to the room's MindRoom steward in Matrix state or timeline history.
Retention, redaction, and room history visibility can remove older results; MindRoom keeps no separate archive.
Ordinary lists show pending schedules without looking through the timeline.

### Scheduled Task Restoration

The agent or team that saved a schedule runs it: it posts the trigger when the schedule is due.
A schedule saved by an earlier release that the router ran moves to the first agent or team its message mentions that is joined to the room and may post its trigger, else to the one with the lowest Matrix ID that may.
A recurring schedule or one-shot that is already due waits if that first candidate is unavailable, since it may have already attempted delivery under that account.
A future one-shot can instead move to the next eligible running agent or team that keeps the room.
Every agent restores the schedules it runs in a room when it joins that room, at startup, when it accepts an invitation, or when it joins a [room listed under one of its rooms](https://docs.mindroom.chat/rooms/#rooms-under-a-room), and its own pending configuration previews when `/config` is enabled.
Schedules keep running when their agent restarts, for example after a config edit: a one-time task that came due during the restart runs once the agent is back, and a recurring task runs the occurrence that came due if it is still within the catch-up window.
A one-time task missed by less than 24 hours runs once its agent's Matrix sync is ready; an older one is marked failed instead.
When an agent is removed from the config while MindRoom runs, each schedule it runs is marked failed and the agent says so in the schedule's thread, or in the room for a schedule without one; its schedules never move to another agent.
When it is removed while MindRoom is stopped, a bot that may save schedule state in a room marks the agent's schedules there failed and says so when it rejoins that room, and schedules in the agent's DMs stay pending.

### Recurring task recovery

After a restart or a late wake-up, a recurring task runs its latest missed occurrence if it is within the catch-up window, and multiple missed occurrences run once.
Occurrences outside the window are skipped and logged, and later runs keep the normal cadence.

```yaml
scheduler_catch_up_grace_seconds: 3600  # default; 0 disables catch-up
```

Recurring progress is kept in `tracking/recurring_schedules/` under the storage directory, which must persist across restarts.
Without it, MindRoom resumes from the next future occurrence without replaying past ones.
Schedule edits reset progress, including when a different editor takes over as creator.
Changing only `skip_if_running` with the same creator preserves progress and any already-prepared delivery.
Restarts do not post the same trigger twice.
For `schedule:fired` hooks that run more than once for the same occurrence, see [Hooks](https://docs.mindroom.chat/hooks/#event-notes).

## Automations

Automations are checks MindRoom runs on a cron schedule; when one passes, the agent posts the automation's prompt in its room and answers it with a normal, visible run.
MindRoom ships three, [`prompt_curation`](#prompt_curation), [`dreaming`](#dreaming), and [`exploration`](#exploration), and [plugins](https://docs.mindroom.chat/plugins/#automations) can add more.
The check runs in code, so a schedule that finds nothing to do costs no model call and posts nothing.
Enable them per agent in `config.yaml`, or under `defaults` for every eligible agent:

```yaml
defaults:
  automations: []                # inherited by agents that omit the field

agents:
  mind:
    memory_backend: file
    rooms: [personal]
    automations:
      - prompt_curation          # the built-in with its defaults
      # or: {name: prompt_curation, cron: "0 4 * * *", room: personal, trigger_tokens: 30000, model: opus}
      - dreaming
      - {name: weekly_digest, cron: "0 9 * * 1", options: {target: digest.md}}   # from a plugin
```

- An entry is a built-in name, or a mapping with `name` plus overrides; unknown fields fail config load.
- Any other name is an automation a loaded plugin provides: it needs `cron` and takes the `options` the plugin documents; an entry no loaded plugin provides is skipped with a warning in the log and fails `mindroom config validate`.
- `cron` is a five-field expression in the agent's [timezone](#timezone).
- `room` names a room as an entry of [`rooms`](https://docs.mindroom.chat/rooms/#configuration) does, and it must be a room the agent is in, because the agent posts the prompt itself; it defaults to the agent's first configured room.
- Each run starts in a new thread, even for an agent with `thread_mode: room`, and a re-check follows up in that thread.
- `agents.<name>.automations: []` turns inherited defaults off for one agent.
- A [private agent](https://docs.mindroom.chat/configuration/agents/#private-instances) runs its automations once for each requester who has used it, as that requester and on that requester's own files, and posts in their [personal room](https://docs.mindroom.chat/personal-rooms/) with the agent.
  Only the agent named by `personal_rooms.agent` can run automations as a private agent, its entries cannot set `room`, and it inherits only default entries without `room`.
  A requester without a personal room, or whom the agent may no longer answer, is skipped.
  Everyone who can read that personal room, such as an agent the requester invited or an adopted room's other participants, sees the prompts and replies, like any other reply there.
- `prompt_curation` and `dreaming` need `memory_backend: file`, and `exploration` needs `knowledge_graph: true`; an agent that lacks what a default entry needs skips it and keeps inheriting the others.
- Edits apply on config reload without restarting the agent.
- The agent posts the prompt in its own name and mentions itself, so it answers even in a room with other agents.
- When the response to a prompt is final, or an hour after the prompt was posted without one, the automation's next step runs: it posts a notice in the prompt's thread or asks the agent again.
- An agent, or each requester's instance of a private agent, runs one automation at a time; one that comes due meanwhile starts when the other ends.
- A check that cannot read what it checks posts a warning in the room.
- A restart skips an occurrence it missed, and prompts posted before the restart get no follow-up.

For conditions that need your own code, write a [plugin automation](https://docs.mindroom.chat/plugins/#automations), or gate an ordinary recurring schedule with a [`schedule:fired` hook](https://docs.mindroom.chat/hooks/#event-notes), which can suppress a fire or rewrite its message.

### `prompt_curation`

Agents append to `MEMORY.md` and their `context_files` far more often than they condense them, and every model call re-sends those files.
`prompt_curation` checks their total size daily and, once it passes the trigger, asks the agent for a gradual cut.

1. The check measures `MEMORY.md` plus the agent's `context_files` by the token estimate of the agent's configured model, not of a room or thread model override, which may count high ([how tokens are counted](https://docs.mindroom.chat/configuration/history/#how-tokens-are-counted)); for a private agent these are `MEMORY.md` and `private.context_files` in the requester's private root, because agent-level `context_files` load from the workspace every requester shares.
2. Above `trigger_tokens`, or when the preload has to withhold part of a file because it passes `defaults.max_preload_file_chars` (default `30000` characters per file), it posts a prompt with exact numbers, for example "bring them to at most 19800 tokens in total, but not below 18700", a cut between `min_reduction` and `max_reduction` (10 to 15%).
3. The prompt asks the agent to commit the files to git first, take content out of any file over that limit first (the prompt names those files), fold each later correction into the entry it corrects, keep each fact once in the file that owns it, move detail and history verbatim into `memory/` topic files with one-line pointers, and otherwise never invent facts or change their meaning.
4. Once the run ends, verify measures the files again; when any of these holds, it lists them in the thread and mentions the agent once to re-check its change against that commit:
    - a file can no longer be read safely;
    - a file shrank by more than 25%;
    - the files total less than the floor, or did not shrink;
    - a file was over the character limit and did not get shorter;
    - a file is no longer valid UTF-8;
    - total memory content (the files plus `memory/**`) dropped by more than `max_content_loss` of the files' size, which means detail was deleted instead of moved.

When the files changed and none of these holds, verify reports the new size and marks the thread resolved.
When the prompt files are unchanged, verify only checks that no `memory/` detail was deleted, and otherwise reports that nothing changed.
Verify never changes the files; the agent's answer to a re-check is not verified again, and the next pass comes on the next scheduled check.

| Field | Default | Description |
|---|---|---|
| `cron` | `0 4 * * *` | When to check |
| `room` | first configured room | Where to post the prompt |
| `trigger_tokens` | `20000` (min 1) | Post the prompt once the files exceed this many estimated tokens; a `MEMORY.md` the preload cannot show whole also posts it |
| `min_reduction` | `0.10` (at most `0.25`) | Smallest cut the prompt asks for; no file may shrink more than 25%, so no pass can be asked for more |
| `max_reduction` | `0.15` | Largest cut before verify asks for a re-check |
| `max_content_loss` | `0.05` | Largest net drop in total memory content, as a fraction of the files' size, before verify asks for a re-check |
| `model` | the agent's model | A key of `models` to run the prompt and its re-check with, for example one with a larger context window than the agent's everyday model |

`prompt_curation` needs `memory_backend: file`, because moved detail must stay searchable, and the prompt templates are overridable as `PROMPT_CURATION_PROMPT_TEMPLATE` and `PROMPT_CURATION_RECHECK_TEMPLATE`.

### `dreaming`

`dreaming` keeps the agent's `memory/` files current: each night it reconciles them with new conversations and daily notes, through a proposal that a second run reviews before MindRoom applies it.

1. It runs only when a [thread export](https://docs.mindroom.chat/thread-exports/) or a daily note from before today is new or changed since its last run, so a night without new threaded messages in the agent's rooms and without new daily notes costs nothing.
2. The agent proposes changes in a copy of `memory/`: it updates facts that later evidence corrects, marks superseded lines instead of deleting them, files new durable facts such as decisions, preferences, and stable settings in topic files with their source and date, records conflicting sources with both versions, and removes duplicates.
   It leaves transient tasks in the daily notes and never removes or doubts a fact only because newer notes do not mention it.
3. A second run, in a thread of its own, reviews the proposal against its sources and approves or rejects it.
4. MindRoom applies an approved proposal and marks both threads resolved.

MindRoom never changes `MEMORY.md`, context files, or today's daily note; the agent suggests changes to them in its report.
When the review rejects a proposal, a run stops unfinished or changes a file it may not, or memory changed during the run, nothing is applied; the next run, once a new thread export or daily note arrives, retries the same inputs and starts from any proposal that reached review and its review.
A run handles at most 40 inputs; the rest wait for later runs.
Turning the automation or thread exports on starts from conversations and notes of the last seven days instead of reviewing the older archive.
Each run keeps its agenda and report, and a run that reached review also its patch and verdict, in `.mindroom/dreaming/runs/<run>/` in the workspace, the newest 30 runs at least; undo an applied run with `git apply -R .mindroom/dreaming/runs/<run>/proposal.patch` from the workspace root.

| Field | Default | Description |
|---|---|---|
| `cron` | `15 3 * * *` | When to check |
| `room` | first configured room | Where both prompts are posted |
| `model` | the agent's model | A key of `models` to run both prompts with |

`dreaming` needs `memory_backend: file` and something to work from: [auto-flush](https://docs.mindroom.chat/memory/#file-auto-flush-worker) writes the daily notes it reviews and [thread exports](https://docs.mindroom.chat/thread-exports/) add threaded conversations, so with neither on, and no daily notes the agent writes itself, it never runs.
It also needs a tool that writes workspace files, such as `filesystem` or `shell`, because the agent edits its copy and writes its report and verdict as files; without one, every run stops unfinished.
Its prompt templates are overridable as `DREAMING_PROMPT_TEMPLATE` and `DREAMING_VERIFY_TEMPLATE`.

### `exploration`

`exploration` asks an agent with a [knowledge graph](https://docs.mindroom.chat/knowledge-graph/) to explore its data sources on a schedule, so the graph learns about projects, people, and documents nobody has asked about yet.

```yaml
agents:
  mind:
    knowledge_graph: true
    tools: [mcp_github, duckduckgo]
    rooms: [exploration]
    automations:
      - name: exploration
        cron: "0 */6 * * *"
        room: exploration
        max_tool_calls: 30
```

1. The check lists the tool calls the agent's conversations made since its last run, such as the repositories and searches people asked about.
2. When there are such calls, or `revisit_days` have passed since the last run and people talked to the agent since, the agent posts a prompt in a new thread to check what the graph knows, re-read those sources for changes, and follow references to what the graph lacks; an agent with [`knowledge_graph_edits`](https://docs.mindroom.chat/knowledge-graph/#letting-the-agent-fix-its-graph) is also asked to fix the mistakes it found in the graph.
3. The agent answers the prompt like any message, with its own tools and [approval rules](https://docs.mindroom.chat/tool-approval/); a shared agent's call that needs approval is denied, because no person asked for the run, while a private agent's call waits in the thread until its requester answers or the request expires.
4. When the run ends, MindRoom marks the thread resolved and adds its tool results to the graph; the agent's own summary is not added, and an interrupted run adds nothing.

The prompt tells the agent to only read, apart from fixing its graph when it may edit it, and to stay within `max_tool_calls`, but nothing enforces either: the agent's `max_tool_calls_per_turn` is the hard limit, and approval rules are what stop writes.
The prompt lists recent tool calls with their arguments, credential-like values removed and mentions disabled so it wakes nobody, so a shared agent's exploration needs a `room` whose members may see what the agent's conversations looked up; a private agent posts in each requester's personal room.
A turn whose message was redacted can still be listed until the agent next replies in that conversation.

| Field | Default | Description |
|---|---|---|
| `cron` | `30 2 * * *` | When to check |
| `room` | required for a shared agent | Where the prompt is posted |
| `max_tool_calls` | `40` (1 to 1000) | Tool calls the prompt asks one run to stay within |
| `max_leads` | `20` (0 to 200) | Most recent tool calls listed in the prompt |
| `revisit_days` | `7` (min 1) | Run without new tool calls once this many days have passed since the last run, if people talked to the agent since |
| `model` | the agent's model | A key of `models` to run the exploration with |

Its prompt template is overridable as `EXPLORATION_PROMPT_TEMPLATE`; for an agent with `knowledge_graph_edits`, its `{fix_step}` and `{fix_exception}` placeholders insert `EXPLORATION_FIX_STEP` and `EXPLORATION_FIX_EXCEPTION`, which are overridable too and start with their own separator, a line break and a comma.
Its model usage counts as ordinary replies, and extracting what it read counts as `knowledge_graph` usage.
