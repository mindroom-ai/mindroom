# Buffered Matrix replies for memory providers

**Date:** 2026-12-12

**Status:** Implemented.

## Decision

A memory plugin can require MindRoom to collect an entire Matrix answer before showing it and ask the provider whether each attempt to send it is still allowed.
The provider decides whether its contributions may be disclosed; MindRoom makes sure the answer cannot take a path that skips the decision.
This is an additive opt-in to [pluggable memory backends](2026-12-11-pluggable-memory-backends-design.md), available in Plugin API 1.69 on top of 1.68.
Replies that cannot reach an opted-in provider keep their current behavior.

### Why checking before enqueue is not enough

Suppose recall is allowed while an agent is drafting an answer, but the room gains a member who cannot see that memory while Matrix is throttling the sender.
A draft hook or a check at enqueue can approve the answer for the old audience, then the outbox or HTTP client can send it to the new one without running that code again.
A restart can do the same with a frozen edit, and a final check cannot take back a preview that already showed the answer.
Buffering closes the early disclosure path; a fresh decision at the room-event HTTP attempt closes the gap between enqueue and retry.
Neither replaces the other.

## Decide before the reply can show content

Resolve protection from the admitted reply's effective memory selectors before running anything that can show answer content or call a protected provider.
Consider the actual team members and reachable synchronous delegation, including nested work and retained children whose results can feed this reply, not just the account posting it.
Use the existing participant, tool and target rules to bound that set; an otherwise ordinary parent buffers if it can call a protected child, even if it never does.
Refuse a reply that would need more than one protected selector; a shared selector is fine, and existing team-selection restrictions still apply.
An uncertain path must be excluded before it runs or the reply refused, not treated as ordinary or switched to buffered mode after output has escaped.

Take the existing collected-response path and bind the buffered scope to the exact selector, root reply turn and admitted room and thread, including across pauses.
Team members and inline delegates inherit that scope only for work contributing to the same reply.
At the memory facade, check the actual provider about to be called: a protected call contributing to a Matrix reply needs a matching scope and reply ledger before it can enter the provider.
A reload, newly resolved child or unsupported caller cannot acquire protected memory behind an unbuffered parent, even if it would return no rows.
An unavailable provider or a change to an incompatible selector is not permission to use a different provider or run the protected path without memory.

While a protected reply is running or paused, typing is the only visible progress signal: no placeholder or Stop button.
Keep normal draft transforms, suppression and completed-response behavior where they do not publish independently.
Do not publish drafts, reasoning, tool previews, content-bearing progress, delegated live frames or compaction output while collecting, including on resume or via a retained feed.
Withhold reply shortcuts that send outside FINAL; any safe terminal failure notice must be fixed text, not a rendering of partial output, tool arguments or provider errors.

## What survives a pause or restart

Reuse the reply identity and its append-only exposure ledger across recall, entrypoint context, tools, team members and contributing inline children.
Keep every opaque reference in order, including repeats and references from other providers; core cannot tell which contribution influenced the answer.
An explicit empty ledger means the reply recorded no exposures and still needs authorization; a missing or invalid ledger on protected work means core cannot establish that it is safe to send.

Reuse the existing approval continuation to save the protection requirement and the full ledger, including explicit emptiness; the old default from absent to empty is only for unprotected work.
On resume restore both into the same reply, append new contributions, and checkpoint the full ledger under the current approval claim before freezing FINAL; a second pause replaces the snapshot rather than duplicating the prefix.
The reply check does not approve tools: preserve existing consent and decision binding, and do not run a call whose required approval cannot safely be presented.
The current Matrix approval presentation can show partial text and exact tool arguments outside FINAL, so that presentation is unsupported for protected work.
A pause whose call already has a valid decision under the existing approval rules can use the continuation without showing a partial reply or a card.

Write a versioned authorization requirement into the existing FINAL outbox result metadata when the reply intent is enqueued.
Carry it unchanged into the frozen write, including when FINAL is an edit.
Use local delivery metadata, never Matrix content or diagnostics: retain the selector, canonical identity and complete final ledger, not a provider object, state snapshot or an earlier allow decision.
Bind it to the admitted requester, responding agent or team and its member scope, sending principal, destination room and resolved thread, and reply's turn ID, using the journal's target and edit identity rather than inferring any of them from text or a child session.
Carry the original `TurnOrigin` across delegation, approval pauses and FINAL recovery so the provider can distinguish human-requested from automated work.
Never substitute the approver for the original requester or infer human origin from a requester ID alone.
Unknown versions, missing protected metadata and mismatches must fail closed on live delivery and recovery alike.
The references must be non-secret because they can be persisted in plaintext under the existing [journal storage rules](../architecture/matrix-event-journal-security.md).

## Check the actual send

Add a default-off capability to the existing memory contract and require an async authorizer only for providers that opt in.
Validate that pairing at activation without adding a required method to the existing provider interface.
The authorizer receives the bound identity, original turn origin and immutable ledger, with the existing live room-state readers for that destination.
Read current state for each attempt when policy needs it, using a single live snapshot when facts must agree; a failed or missing read is not a successful empty result.

Extend the existing `scoped_room_send` policy so each matching room-event HTTP PUT awaits authorization just before transport, after preparation and any preceding awaits such as encryption work.
Bind the scope to the sending client, destination, wire event type and existing transaction ID; a client or send path that cannot enforce it must not transmit the protected payload.
Apply it to the first send and every actual retry, including HTTP client reattempts, allowed redirects, frozen edits and retries after restart.
A redirect that changes the destination or send identity is not a retry.
Compose it with existing reply, membership, encryption and shutdown guards, and recheck the scope and local fences after the await so a stopped or superseded sender cannot use a late allow.

For each attempt, resolve and borrow the currently serving instance of the exact saved selector in this runtime, never a stale turn binding, a different provider or a replacement that no longer honors the contract.
If the binding changes while the async check runs, do not use its decision; sending requires a fresh check against the current compatible instance.
The check does not cover unrelated requests such as room-state reads or key sharing.
It is not atomic with delivery: state can change after the last check, and a timed-out attempt may already have landed.

Use the existing [reply lifecycle and outbox](../architecture/reply-messages.md) to settle the same write, preserving its frozen payload, target and transaction ID without rerunning the model, tools or draft hooks.
A known acknowledgement, including one established by reconciliation, can finish the reply without new authorization because it is not a new send.
An uncertain attempt is not an acknowledgement; resending still needs authorization even if Matrix may deduplicate it.
If a previously attempted transaction no longer deduplicates, an inconclusive lookup must not turn protected debt into a fresh send.
An explicit denial permanently withholds that write; transient unavailability, including a missing provider or required live state, leaves the same write pending for a fresh check.
Neither may leak the withheld content in a note, reopen the turn to produce an ordinary answer, or undo a delivery that already landed.

## Limits and trade-offs

Start with a single inline text FINAL on the durable Matrix reply path, including a protected replacement of an existing reply.
Refuse protected output that needs a media upload, oversized sidecar, split continuations, background publication or another path that cannot carry the same obligation.
Refuse before starting the alternate publisher; do not upload the content or send a preview instead.
Reply mirrors, silent-run audit events, reaction buttons, immediate title or tag generation, and automatic skill learning can publish separately from FINAL.
A protected reply does not trigger them, even after delivery; it still records conversation memory, completion and event linkage.
Interactive prompts keep numbered choices inside FINAL.
Buffering costs time to first text, and a missing or incompatible authorizer can keep delivery debt pending until it is restored or the write is retired without sending.
This is a reply delivery contract for trusted deployed plugins, not a policy for voice, headless or any other channel, a constraint on arbitrary tool or plugin I/O, or a guarantee about model history, logs, previous replies or conversation writes.
The provider still owns read and write policy, and its ledger describes contributions to this reply, not all data that ever reached the conversation.

Turning streaming off or using a draft hook alone leaves separate publishers and retries outside the check.
A second queue, provenance store or policy engine would duplicate delivery ownership without fixing that timing gap; the existing reply records, continuation and scoped transport are enough.

## Deployment and evidence

Enable only after every process that can resume approvals or send outbox rows understands protection.
Before opting in, drain affected work that can safely finish and retire the rest without sending; old rows cannot be given trustworthy ledgers after the fact.
Keep compatible authorization for outstanding rows during reloads and removal, and drain or explicitly retire protected debt before rollback so an older binary cannot silently send it.

Evidence should come from a real opt-in plugin and observations at the HTTP attempt boundary, not just a mock of the draft hook.
Change room policy after enqueue and again between transport attempts, before the next check, and show that denial blocks the next PUT without changing the transaction ID or leaking another content-bearing event.
Cover solo, team and inline child replies, late provider changes, human and automated origins across approval and recovery, and the difference between an explicit empty ledger and missing or malformed protected data.
A resumed approval must carry additional exposures without replacing the requester with the approver.
Recovery evidence should distinguish a frozen create or edit under a same-selector reload, a transient outage followed by success, terminal denial and an already acknowledged event, with no model or tool replay.
Show that ordinary providers and non-Matrix channels behave as before.
Prove both that unsupported paths disclose no protected content and that protected replies never bypass required tool consent.
