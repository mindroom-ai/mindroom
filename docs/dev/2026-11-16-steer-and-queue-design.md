# Steer and Queue

This record covers how a person chooses what a message does when it arrives while an agent is replying: steer the running reply, queue for after it, or let the mid-turn judge choose.
It spans the backend (`mindroom`) and MindRoom Chat (`mindroom-chat`).

## 2026-12-24 update

Defaulting to Steer for people's messages makes clients such as Element behave like MindRoom Chat without a client change.
Contact rooms keep Auto as the default for everyone because their turns run as the agent's owner even when they answer someone else.
See [Steer, Queue and Auto](../configuration/threads.md#steer-queue-and-auto) for the full rules.

## 2026-12-28 update

Bas wants one rule for every message: a file, image or voice message steers, queues or goes to the judge exactly as text does, whether or not it has a caption or transcript.
The 2026-12-24 backend had sent an unaddressed upload and untranscribed audio down the Auto path, because a later caption might address another agent; MindRoom Chat showed the Steer the person chose but the reply got a wrap-up notice instead.
The addressee of a message sent as several events is known only from its last event, so the composer's `io.mindroom.submission` marker carries that protection instead of the media type: an event that says `more` neither interrupts nor is answered until the last event or the 10 second submission bound.
An unmarked upload can interrupt at once rather than holding a Steer for a caption that may never come; an adjacent unmarked caption for someone else can take the upload with it if the turn still waits.
A marked send keeps its first part's place in the backlog even if another message comes before its last part.
A completed send can share a turn with compatible neighboring messages, so the newer text cannot supersede a separate turn for its media.
Rejected: a timer or a per-send state machine that arms the earlier events later, because the last event's own mode already interrupts for the whole send.
Limitation: an open submission whose last event is lost waits for the running reply to end, and under Auto the judge reads only the last event's text, never the earlier attachments.

## Goal

Bas wants the control Codex and Claude Code give: while the agent works, a message either steers the work, which reads it and carries on, or waits for the reply to finish.
Today neither happens on request.
A message that arrives during a reply is always queued; after each completed tool batch the reply either continues (the judge let the message wait) or gets `QUEUED_MESSAGE_NOTICE_TEXT`, which tells the model to summarize and stop without showing it the message, after which the message runs as its own turn.

Success: from the chat, a person picks Steer, Queue or Auto per message (holding Send) or by default (a chat setting).
Steer lets the current reply end where it is, so any follow-up appears below the person's message and can take it into account.

## Prior art

Read from the source on 2026-11-16 (Codex `~/repos/external/codex`, Claude Code 2.1.325 binary strings); the full table is in the `developing-mindroom-backend` skill's `references/mid-turn-messages.md`.

- Codex: Enter steers and Tab queues (`tui/src/keymap.rs`). A steer is drained at the top of every sampling-loop pass and recorded as a user message before the next model call (`core/src/session/turn.rs`). If the model finished as the steer arrived, the task loops again. With no active turn the steer becomes a new turn.
- Claude Code: Enter while working queues the message for "its next tool round", which is steering; there is no separate queue mode.
- Neither has a summarize-and-stop step.

The common goal is for the model to see its earlier tool calls and results and the person's new message when it carries on.
Codex keeps one turn; MindRoom starts a new one at that point (decision 3), because in a chat the continuation must be a new message below the person's, and a MindRoom turn is exactly one reply message with its own Stop, approvals and recovery.

## Decisions

1. **The mode travels on the message.**
   MindRoom Chat adds `io.mindroom.mid_turn` to the content of an outgoing text message: `"steer"`, `"queue"` or `"auto"`.
   A missing or unknown mode defaults to Steer for a person's message outside contact rooms.
   It defaults to Auto for messages in contact rooms and for messages from agents or automations.
2. **Queue** lets the message wait without asking the judge, adds the agent's `defer_reaction` if it has one, and runs it as its own turn once the reply ends, as a message the judge let wait does today.
   It does not release a tool call waiting to move to the background.
3. **Steer ends the running reply without a summary; any follow-up is a new reply.**
   - Steer can stop a reply before the model starts producing output or doing work; otherwise it stops after the current tool batch is recorded.
   - The reply's Matrix message finishes as it stands (its text so far and its tool trace, `stream_status: completed`), and the run is stored with its tool calls and results like any finished run.
   - If the reply rules in decision 4 call for an answer, it goes below the person's message with its own Stop, approvals and recovery.
   - The prompt can append a carry-on note to the person's text when the same agent answers its own Steer follow-up in the same conversation.
   - The prior tool calls and results are available through normal history, subject to its limits.
   - A reply the Steer ends with nothing visible (it wrote no text and its tool calls are hidden) has its placeholder removed, with no failure note.
     Accepted exception: when that reply is an approval resume, it ends with the existing text "Tool approval continuation completed" instead, because a reply held by an approval ends only through an acknowledged final message (see `docs/architecture/reply-messages.md`).
   - A Steer message releases a tool call waiting to move to the background, as a "cannot wait" verdict does today, so a long wait does not hold the steer back.
4. **Who can steer.**
   Only the person the running reply answers (its requester) can end it, because a steer changes a task someone else started.
   A Steer message from anyone else is handled as Auto.
   The agent that stopped answers an unaddressed Steer unless the steward routes it or the usual rules give the thread to another agent or team.
   Do not try to predict who else will answer; an agent with adaptive participation may still join in.
   The fallback does not override a mention, a fixed reply, or a team decision.
   When the steward routes a Steer, it can prefer an agent that has a visible stop for that message or is already answering this requester in the same conversation, but only if exactly one eligible agent matches.
   With no match or several matches, the steward chooses as usual.
   This preference must not skip sending or settling the route.
5. **Fallbacks.**
   If the running reply finishes before the Steer cuts it short, the usual reply rules still apply to the queued message.
   A Steer message that arrives when no reply is running is an ordinary message.
6. **Auto** is today's behavior with one change: with a judge configured, an explicit "cannot wait" verdict steers (decision 3) instead of sending the pause notice.
   A skipped, failed or timed-out judgment still sends the pause notice, and without a judge Auto keeps the pause notice.
   Whether to retire the pause notice entirely is decided after Steer has been used for a while.
7. **MindRoom Chat: hold Send for a menu, set the default in settings.**
   - Holding the Send button (500 ms; touch and mouse, through a pointer-based variant of `lib/hooks/useLongPress.ts`) while an agent is replying in the thread opens a small menu above it: Steer, Queue, Auto, each with a one-line hint. Picking one sends the message with that mode.
   - A tap or Enter sends with the default from a new setting on the Chats page, "When an agent is replying, Send" (Steer, Queue or Auto; default Steer, as in Codex and Claude Code). The setting roams with the account, which needs `roamingSettings.ts` to accept this enum.
   - When no agent is replying in the thread, holding Send does nothing special and the message carries the default mode.
   - Keyboard shortcuts for the other modes and a "Steer now" action on a queued message are left for later.
8. **Docs:** [Steer, Queue and Auto](../configuration/threads.md#steer-queue-and-auto) explains the message key, the modes, and who can steer or answer; no config key is added.

## Rejected

- **Steer inside one run, as Codex does (the first version of this design).**
  Injecting the text into the running loop and moving the run to a new Matrix event made one run span several replies.
  A pre-flight review (Sol, 2026-11-16) found two critical and eight important problems in that plan: approvals resumed against the old reply's sources, a steered message's turn claim could be stranded, several steers broke journal settlement, history indexes missed the steered text, and Stop at the hand-off had no defined outcome.
  Ending the run and handling the message as its own turn preserves the thread and lets the agent use ordinary history without that machinery.
- **Steer as a forced pause.**
  The reply would spend a model call on a summary, and the person's message would arrive as an unexplained new task.
- **A per-agent default mode in `config.yaml`.**
  Clients can send a mode explicitly or rely on the backend default.
- **Letting anyone steer.**
  In a shared thread one person could cut short another's task; Auto already lets the judge decide for them.

## Delivery

Two pull requests:

1. Backend: the key, Queue, Steer, Auto's judge steering, docs (decisions 1-6, 8).
2. MindRoom Chat: the hold menu, the setting, and the key on outgoing messages (decision 7).

## Testing

- Backend unit tests cover each mode with and without a judge, Steer during a tool batch or final text, and Steer by someone other than the requester.
  Check that a cut-short reply sends no notice and that the same agent can use the earlier tool calls when continuing the task.
  Check that Queue never asks the judge or releases a waiting call, and that Auto steers on a "cannot wait" verdict but pauses on a failed judgment.
- For explicit and default Steer, count completed replies to verify that the stopped agent answers, that routing and known thread ownership still take precedence, and that adaptive participation still works.
- In a disposable live deployment, test a long shell task steered with "also print the date", queued with "thanks", and Auto with a judge.
- Chat: unit tests for the long-press menu, the content key, and the setting; a Playwright spec that holds Send while a stubbed reply streams; screenshots in the pull request.
