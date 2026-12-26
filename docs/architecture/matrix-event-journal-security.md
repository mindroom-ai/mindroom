# Matrix event-journal security and plaintext lifecycle

MindRoom decrypts Matrix conversations to answer them, and answering them takes more than one process lifetime, so some of that plaintext has to be written down.
This page records which plaintext the event journal (`src/mindroom/event_journal/`) keeps durably, which principal owns it, and what removes it.
Where the journal is stored is documented in [Event Journal configuration](../deployment/storage.md#event-journal).

## Principal binding

One database holds every bot in a runtime, and its content rows are owned by a principal: the agent name joined to the full Matrix user ID.
The Matrix account alone is not a sufficient owner, because two agents can be configured onto one account and neither should read the other's conversations.
Room membership is not the boundary either, because two bots joined to the same room can hold different encryption keys and therefore decrypt different subsets of it.

Approval coordination deliberately crosses principals, because one principal keeps every approval card and grant while the responding entity owns the paused continuation.
It does so only by validating persisted card-to-continuation relationships inside the runtime, and it is not a way for ordinary conversation readers to select another principal.
Turn rows and redactions are scoped to the agent name alone, so a re-login under a new Matrix ID neither answers every outstanding message again nor forgets a deletion, and turn rows still hold conversation-derived text.
A redaction one login observes is applied to the projection, pending journal rows, and replies of every login of that agent, and never to another agent's rows; the logins share the deletion fact, not content.

## Where durable plaintext lives

- `journal_events.source_json` holds the full decrypted event only while that event still owes semantic work.
  A waiting message its sender edited holds the edited text instead of the original, and no archive of earlier edits.
  Redacting that edit removes its text from the row under every login of the agent, in the transaction that admits the redaction, and an edit written after its redaction is stored without its text.
  The row then keeps only the message's envelope, relation, send choices, and the ID of the withdrawn edit, so a replay must read the surviving text from Matrix again.
  A command that already started is the exception: its row keeps the withdrawn text until it settles, so a replay finishes from the command's checkpoint instead of reading as a different message.
  A reaction rerun stores the target event ID and optional model alias, not a copy of the original prompt.
  Settlement blanks it and keeps the row as proof the event already had its one turn, and context-only events are admitted settled without a payload.
  Unreadable history keeps only a settled envelope identity without its ciphertext, so a later decryption can add conversation context but never make the event actionable.
- `visible_messages.content_json` holds the current visible body of each logical message and keeps no edit history.
  Redacting a message deletes its row and its held edits, and redacting the revision on screen clears the body in the same transaction, after which no read returns that message until a refetch installs the server's replacement.
  The truncated preview carried by a message too large for one Matrix event is never stored as its body.
  A departure deletes the departing principal's projection for that room, including its held edits, while other bots in the room keep theirs; the agent's record of each redaction stays, so a bot that rejoins keeps hiding content redacted before it left.
- `unresolved_edits.content_json` holds an edit whose target has not arrived yet, and it is deleted the moment the target lands or is redacted.
  Redacting the held edit itself clears its payload but keeps its identity and ordering until the target arrives.
- `interactive_questions.question_json` holds question text and options for every revision, including superseded revisions needed for source replay and consumption proof.
  Redacting a revision deletes its row, and deleting the logical message deletes all of its revisions.
- `turns` holds turn identity, outcome, response context, and a command's checkpointed result text, and `turn_sources` holds each source's regeneration prompt and attribution.
  `turn_sources.prepared_voice_json` holds a voice source's checkpoint (prepared body, Matrix content, batching scope, and echo thread), which lets a retry skip transcription, is never copied into agent run metadata, and is removed on turn completion, on redaction of the source or of the message it answers for, and at the next retention pass once none of the turn's sources is unsettled and the turn has no recorded response context.
  A redaction clears, in the transaction that admits it, the prompt and checkpoint of the source it deletes and of a source whose selected edit it is, and every later write is checked against it, so text written after a deletion is never stored.
  Turns follow age and count retention once no unsettled source or unfinished turn fact protects them.
- `event_redactions` holds only the ids of each redacted event and its room, per agent, and is kept indefinitely, because history cleanup and replay derive from it; `legacy_summary_revisions` holds only ids an upgrade copied from older turn records.
- `matrix_delivery_outbox.payload_json` holds each frozen response, tool-approval event, or silent scheduled-run audit (including bounded prompt and tool previews) before it is sent, `response_intent_json` holds the unmaterialized response (including any encrypted inline-media descriptors) until its wire payload is installed, `result_json` holds local completion facts, which can include final response text and interactive metadata, and `reply_row_json` holds only whether the row shows just the reply's placeholder.
  Before rolling back to a binary that expects every outbox row to have a wire payload, verify there are no `payload_json IS NULL` rows, including permanently failed or retired rows that recovery skips.
  Rows an earlier release wrote can also hold source prompts inside a serialized prepared edit turn record, and reply text in `reply_row_json`.
- `approval_continuations.context_json` can hold the original `request_body`, `memory_prompt`, and `memory_thread_history[*].body` needed to resume an approved call, and `failure_detail` can hold the unredacted text of the error that failed a paused reply, which is redacted only where it is shown; both are deleted with the continuation after terminal delivery or cleanup.
  The same context can hold `memory_exposures` in plaintext until the continuation is deleted, so providers must use non-secret references, never memory text or credentials.
  The context also keeps IDs of retained files produced in the paused turn so approval can resume with those files, but stores no file bytes or ephemeral media handles and does not publish those IDs as reply attachment metadata.
- `approval_calls.reason` can hold the text of a human's denial reply to any approval card, and `tool_name`, `invoking_agent`, `approver_user_id`, and `resolved_by` name the call and the people involved.
  A paused reply's call is deleted with its continuation, or when the last card that shows it retires if that is later; a scheduled call's goes with its binding, a script or job run's when retention prunes the run, never before its cards retire, and an API run's in the transaction that deletes the run.
- `conversation_goals` holds the current or last completed objective, requester and owner, thread and reply identifiers, wake counters, outcome, and wait, pause or completion text until cleared, replaced or redacted.
  Goal status and control metadata are shared across responders, but `/goal` shows the objective only to the owner or a bot whose own projection has readable content for every source.
  Only the owner shows the reason because it may contain text from a later turn.
  `conversation_goal_sources` binds the goal to its original event IDs, including edits and coalesced sources, even after later replies take over.
  A redaction of any source observed by the owner deletes the goal and its bindings in the same transaction; the owner's tombstone also prevents a late start.
- `reply_messages.presentation_json` and `possibly_shown_json` hold what each AI reply shows and what its latest progress edit may have shown: visible text, tool trace, and team presentation state.
  `reply_messages.owed_write_json` can hold reply text and schedule attribution a Matrix write still owes, and `reply_spans.rollback_json` holds the presentation a claimed span restores if it rolls back.
  `reply_tool_calls.entry_json` records every tool call before it runs, with its redacted argument preview and, once it returns, its redacted result preview, whether or not the reply shows tool calls.
  These traces also carry internal tool-call and member-scope identities that Matrix message metadata omits, and a finished reply, its spans, and its tool calls are deleted with handled-turn retention.
- Approval terminal edits are frozen outbox stages stripped of full-argument transport fields and pending duration choices, keeping the compact argument preview and grant acknowledgement.
  `approval_cards`, `approval_card_events`, `approval_card_scopes`, and `approval_grant_locks` hold identities, scopes, and references rather than conversation text; a retired card and its events stay so a later click on them is recognized as terminal.
- `approval_grants.resolution_json` holds the terminal card body and redacted argument preview needed to publish a later revocation edit.
  Grant maintenance clears it when an unrevoked grant expires, when either owning principal leaves the room, or when the revocation edit is acknowledged, and acknowledged revocation outbox rows are removed once it is cleared.
  A revocation accepted before expiry keeps its material until acknowledged, and compact grant identity remains so a duplicate action cannot recreate a window.
- `scheduled_call_approvals.arguments_json` holds each scheduled call's unredacted arguments beside its task, room, thread, requester, and approver, while Matrix task state and the trigger carry only the task ID.
  Grant maintenance deletes the row 30 days after its send time or withdrawal, once its card has retired and any receipt is settled.
- `tool_jobs.job_json` keeps each background job's snapshot: its owner and conversation, the tool name, the call's unredacted arguments, a result summary of at most 500 characters, and for a background subagent the child's saved state.
  `tool_jobs.result_payload_json` keeps the job's full result, including returned media bytes, up to 64 MiB of encoded JSON.
  An ended job, read or not, is deleted 30 days after its last change, or one day after it when the call that started the job returned its result inline, once its turn has finished and no approval in its session is pending; redacting the message that started it or the bot leaving the room does not delete it sooner.
  `tool_job_owner` holds only the runtime generation that owns the jobs.
- `room_event_claims` holds room and event IDs with the name of the entity that runs one per-event job, such as a member hook, and no message text; a claim write removes the rows older than seven days, except command claims, which are kept.
- `api_runs` holds each API run's prompt in `input`, its answer in `output`, its failure text in `error`, the client's `Idempotency-Key` exactly as sent, and its caller, requester, and agent; without a mapped requester, the caller is a SHA-256 digest of the bearer key.
  `api_run_events.data` holds each finished message of the answer, redacted previews of tool arguments and results, approval requests with their arguments, approval decisions with their reasons, and the final output and error again.
  In approval arguments, only the values of fields whose names mark them as secret and tokens in known credential formats are hidden, so any other sensitive text is stored readable.
  Arguments too large or too deeply nested to review are not stored.
  Submitting a new run deletes every run that ended more than 30 days earlier, with its events and `approval_calls` rows; no timer does this, so an idle install keeps them longer.

There is no plaintext table keyed by media URL, and no runtime-wide process-local plaintext cache shared across bots.

## Known gaps

- Principals are separated by principal-bound queries only: neither SQLite nor PostgreSQL gives a principal its own database, schema, or connection.
- Outbox copies outlive the conversation: acknowledgement does not clear `payload_json` or `result_json`, projection redaction and membership cleanup do not remove them, and ordinary acknowledged or retired rows have no TTL or payload pruning.
  Only approval cleanup and withdrawal of a superseded, unattempted `INITIAL` delivery delete rows.
- A conversation read stops at a stored-content and an estimated decoded-size budget, because anyone who can post can make every message in a thread name one large file.
  A thread past that budget loses what needs its complete history, as one past the row limit does: untagged continuation in rooms with several responders, thread summaries, and mid-turn judgment.
- For messages still waiting on their file, that budget bounds what a strict read stores, not what it downloads: each waiting message that names an unreadable file still costs one download.
