# Silent runs are ordinary replies with quiet progress

A person opening a conversation should be able to inspect permitted progress while an agent checks whether it has anything to report.
Silence controls interruption and initial disclosure, not whether the agent can stream.
A quiet contact is a privacy boundary, not a silent automation; no progress is disclosed before admission or participation.

## Wire contract

Use an ordinary `m.room.message` parent and ordinary `m.replace` checkpoints targeting it, with the same live frames, threading and fallback rules as other replies.
The effective quiet progress content is `m.notice` with `io.mindroom.stream_status` set to `pending` or `streaming`, and both `io.mindroom.quiet_progress: true` and `io.mindroom.suppress_push: true`.
A checkpoint has the same markers both on the outer fallback and in `m.new_content`.
`io.mindroom.silent_scheduled` is reserved for wakes and immutable audit records, not the editable reply; `suppress_push` alone does not identify quiet work.
The quiet boolean may be hoisted beside the existing status and push hints on encrypted events; nothing else about the run belongs outside encryption.
A ciphertext hint does not authenticate quiet progress: classify using the trusted sender in that room and effective cleartext, not flags inherited from an older revision.

Chat collapses quiet progress in its normal conversation position, without adding notifications, unread state, or a Stop control.
Drafts are for expanded progress, not previews or Find.
Use the existing active-run lease to indicate Working; no separate running metadata is needed.
Server-side reply counts and thread ordering can move when the quiet notice arrives and when the public reply is posted.

## Settlement

A finding, visible error, or approval pause is a fresh ordinary message, with normal routing, attribution and push, and no quiet flags.
A receipt on the notice cannot mark the finding read; a new event also gives listening and `watch_room` a fresh cursor position instead of holding unrelated work behind a draft or missing its result.
One reply and one ordered outbox transaction own the transition, including redaction debt for the notice and the first public create.
A quiet create does not automatically reopen a thread; the first public create follows ordinary rules, including the same-turn resolution guard.
An explicit reopen on fire is independent.

Suppression retires the progress with the ordinary reply lifecycle and retains the existing immutable audit, grouped as before.
An ordinary visible automation suppresses only standalone `NO_REPLY`; explicit silent runs also suppress a final `NO_REPLY` line.
Keep the visible approval pause and its card, and finish a previously public reply in place without streaming unchecked drafts onto it.
A whole-response hook can withhold drafts even during a run, and audit-only data never belongs in frames or checkpoints.

## Alternatives and verification

A separate reference target would need another write and recovery path and does not use ordinary message placement, replacement, or delivery.
Frames alone do not give late readers a durable parent or fallback.
Exercise raw create, edit, terminal and retirement traffic, in clear and encrypted rooms, with reload, replay, approval and failures.
Upgrade Chat's reader before activating the writer; the abandoned live-reference protocol never shipped and has no compatibility path.
