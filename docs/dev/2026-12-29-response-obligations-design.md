# Response obligations for admitted messages

A room can give five bots a copy of a message that requests just one answer.
Pending delivery of an observer's copy is not evidence that anyone still owes that answer.
Conversely, a request queued behind a human turn matters before a reply exists, including after a restart.
The first consumer is recurring automation, where counting the wrong thing either duplicates a prompt or suppresses an unrelated reminder.

## Decision

Keep the lifetime of work on the existing journal source, with a small durable classification of its responsibility.
Keep producer identity separate from the original Matrix event ID: two occurrences can share a producer but never satisfy each other.
Record the best available addressing evidence at admission, not from a future room snapshot taken by a timer.
A copy may be an observer, a candidate for one shared answer, or independently responsible.
An unclassified copy is not proof of an observer.
The actual authorized response decision takes precedence over provisional addressing, including when a previously unlikely responder takes over.
A shared answer discharges other candidates for that event, never another selected response or an independent rejection.
The distinction belongs to the decision, not to the identity of the bot that happened to answer.
A configured team named alongside two ordinary agents forming an ad-hoc team is coverable unless admission sees evidence of a separate rejection after the team's turn callbacks have been released.
Missing members do not by themselves establish a separate rejection for a team whose callbacks are still parked at startup.
Changes after admission do not rewrite the classification until authorized selection records the team's actual response decision.

A durable shared outcome must remain discoverable for a late copy even when the replay payload and reply presentation have gone.
Record it with the existing outcome transaction, without retaining bodies or settling another principal's source.
Ignoring an observer, losing a runtime, or simply attempting a route proves no answer.
A held approval still counts until its approved answer is durably handed to the outbox, even if the approval must remain held for delivery settlement.
An accepted handoff ends the steward's part; the addressed route counts independently once locally admitted.
This is not distributed exclusion while Matrix delivery is in flight.

## Boundaries

Classification is observational and grants no right to answer.
It must not run hooks, consult a model, wait for another bot, or change ordering, replay, or membership checks.
Limit additional work to events carrying the supported producer identity; ordinary messages need no new write.
Missing historical information cannot be recreated from erased payloads, so prefer conservative unknowns to invented completion.
Pre-upgrade rows have no trusted producer attribution, so the reader cannot match them to a producer.
A durable final answer handed off to the outbox is an answer for this read, not a promise that the homeserver will accept it.
Do not add leases, background reconciliation, or a second run ledger: each adds a new way to strand a schedule after a crash.
Do not reconstruct ownership from current availability, or equate a finished reply with completion of every request in the message.

## Verification

Check the read during a busy human turn, an approval hold, a silent response, independent responses and shared fallback, including a separately owed rejection.
Exercise a late observer after reopen, membership departure, ignored hooks, and a routed response whose original event differs from its physical source.
Compare with recurring-schedule overlap scenarios without changing timer behavior in this prerequisite.
