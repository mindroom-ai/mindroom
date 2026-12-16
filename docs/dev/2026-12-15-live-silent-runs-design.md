# Silent runs are live replies with a quiet presentation

A person opening a thread must be able to see and inspect work already in progress, even when the agent is just checking whether there is anything to report.
Whether work is important enough to show is not a decision the agent can make in advance.
Silence controls interruption and initial disclosure, not whether the agent can stream permitted progress.

## One owner

Use the normal reply, span, progress renderer, active-run lease and durable delivery order.
A quiet contact is a privacy boundary, not a silent automation, and participation must still be established before showing work.
Keep existing model and deployment controls, including tool visibility, encryption and non-streaming model support.
Background jobs retain their own lifetimes; a continuation which enters a reply turn uses the same rules as any other turn.

## Two presentations

An ordinary reply keeps its normal Matrix parent.
A silent turn uses a provisional `io.mindroom.scheduled.run` event authored by the responding agent, related by `m.reference` to the thread root, not a thread reply.
It carries `io.mindroom.silent_scheduled: true`, `io.mindroom.suppress_push: true`, the normal `pending` or `streaming` status, and `io.mindroom.scheduled_run` version 1 with `outcome: running`, `task_id`, `trigger_event_id`, `agent_name`, and `started_at_ms`.
Include `thread_id` equal to the reference root; omit both for room mode.
A replacement has the same event type and an `m.replace` relation to the original live target; its `m.new_content` carries the running metadata and replacement progress.
Only the existing non-sensitive transport hints belong outside encryption.
Do not copy the wake body, prompt preview or audit-only traces into live metadata.
Use the same permitted live frames and checkpoint content as ordinary progress, targeting the provisional event with same-type replacements.

The existing active-run lease per sender and scope indicates Working without room-wide typing or any quiet-specific lease field.
Chat follows the existing reference history and sync stream, including late opens, decryption and redactions, without counting progress as a message, a new thread, an unread, a notification or a change in thread sort time.
A trusted live row is collapsed initially and is display-only.
Expanding shows the shared live reply surface and keeps the user's choice as updates arrive.

## Settlement

Keep a nullable live target on the reply, separate from its public event ID.
The latter identifies one public create and determines the target of deferred edits; binding a quiet event there would cause findings to become invisible edits or be rejected as duplicate creates.
A late provisional acknowledgement after settlement is a redaction obligation, not a new binding.
Retire the reference through the existing durable delivery and redaction machinery, including after restart.
A successful no-report result keeps the existing grouped audit, not a second completed progress message.
Preserve the distinct standalone and final-line no-report rules, suppression hooks, receipts and already-shown answers.
A finding, approval, error or visible cancellation uses the ordinary message path once, with its usual notification policy, rather than an edit of a hidden event.
An approved continuation can stream into a quiet reference without changing the public waiting message before settlement.
A missing state permission or optional live transport must not lose the reply or leak the wake.

## Alternatives and verification

A normal message hidden by CSS would still affect other clients, thread ordering and push delivery.
Editing a silent event into a finding would not create an ordinary notifying message.
Frames alone do not provide durable discovery on reload.
A second runner or job registry would duplicate lifecycle and authorization decisions.

Exercise creation before first text, reload, decryption, replay, interrupted delivery, ordinary findings, no-report grouping, approvals and failures on both sides of the contract.
Check the rendered timeline and actual Matrix traffic, not only component snapshots.
Ship the reader before activating the writer so existing clients continue to ignore the new provisional records and still receive findings.
