# When is an idle cache worth refreshing?

A human who comes back after an hour should be able to continue a large conversation verbatim without paying to rewrite the entire prefix.
That does not justify compacting earlier, generating an answer, or repeatedly paying for a thread nobody returns to.
A refresh is useful only if the next ordinary request can still extend what it refreshed.

## One answer, two clocks

Being idle for two hours and having a warm cache are compatible.
Only conversation activity changes an explicit inactivity timer, including a configured cold-model switch or compaction delay.
A confirmed provider read can extend the cache window for automatic expiry decisions, never the conversation clock.
The cold-cache judge and turn planner run before history replay, so they use the real reply time, not the refresh time.
A model switch can leave a paid refresh unused.

A warm replay lease is temporary evidence about one completed answer in one conversation store, scope and session, on one route.
A pre-send template is not evidence of completion.
The right to spend, attempts already made and confirmed refresh time have one owner, not independently evicted records.
A wake-up, fixed reply, config reload or history lookup must not recreate that right.
Losing the evidence may forgo a saving; it must not create another bill.
There is no durable refresh queue or startup sweep.

## What must still match

Retaining serialized requests would duplicate large histories and risk replaying redactions.
Keep the message-free template and the evidence needed to reconstruct the prefix from current history under the conversation lock.
Use the same route, held prompt, native checkpoint boundary and prefix proof as foreground replay.
A checkpoint cannot justify refreshing the context it replaced.
Replay-changing tool, model or prompt configuration changes invalidate the old opportunity, even if resending the old template would still hit.
Idle-only tuning changes are allowed while the same replay remains valid.
Only refresh unchanged prompt and memory copies that participated in the hit.
These are runtime state, not files to lock in a worker workspace; see the [security model](../architecture/security-posture.md).

## Choosing a single action

Keep the existing idle worker and its bounded conversation try-lock.
A pure policy chooses when to wait, compact, refresh or stop.
An eligible warm compaction takes precedence; once it dispatches, failure does not authorize a second provider operation for that answer.
A refresh replays the exact input before the answer with zero output on proven routes only, never a fallback or a cold retry.
No refresh changes the transcript, a compaction checkpoint or the visible reply time.

One refresh by default limits the cost of abandoned threads; an operator can choose more.
Require known, favorable cache rates and enough remaining allowance for another read, using settled costs rather than assuming each previous call was a pure read.
An unexpected miss can already have cost money before the provider reports it, so this is an admission decision, not a guaranteed price ceiling.
Charge actual usage to the original requester even on an unsuccessful attempt.
Writes, incomplete usage or insufficient reads do not justify another request or a new confirmed cache window.
Evaluate success with subsequent foreground cache reads and total cost including abandoned threads, not refresh success alone.
