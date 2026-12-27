# Auxiliary scratch in job follow-ups

## Goal

A job follow-up that continues a direct human's own request may run `run_worker_command` in auxiliary scratch beside a Docker primary.
Every other follow-up stays refused.

## Problem

Auxiliary scratch requires a live top-level reply to one direct human Matrix author.
When a reply starts a background job and ends, the job's follow-up continues the same request but has an internal sender, so the scratch lane refuses it.
`JOB_FOLLOW_UP` alone does not prove a direct human request, because schedules, triggers, hooks, router handoffs and relays also start jobs.

## Decisions

1. Each job records at admission whether a direct human asked for it.
   The flag is true only when the live context qualifies for auxiliary scratch and the physical author is the requester's own account rather than an alias.
   Missing or malformed values read as false, so jobs saved before the upgrade stay refused.
2. A follow-up that reports or can read a job without the flag gets a capability denial for auxiliary scratch.
   Existing `TurnRestrictions` code already unions denials, persists them before the reply is claimed, keeps them across a restart, and leaves a later job with stricter limits unread for its own follow-up.
3. A follow-up origin carries a separate positive marker, set only after that check and stored with a paused approval.
   Restoring an older snapshot without the marker refuses scratch.
4. `interactive_reply`, `_human_authored`, `automation_origin` and the unattended restrictions keep their meaning.
   Goals, steering, workflow controls and trigger authoring therefore do not change.
5. The live tool grant, the account recheck and the check after worker startup still apply to every call.

## Still refused

Silent, delegated, scheduled, triggered, routed and relayed turns, workflow agents, workflow control follow-ups, and follow-ups with any job from one of those.
Jobs started from an alias account are also refused in their follow-ups, although the direct reply to that alias still qualifies.

## Rejected

- Treating every follow-up as interactive: an automated job would gain scratch.
- Saving the physical author on every job and comparing authors in each owner: it needs a second path beside the restrictions for combining, persistence and late jobs.
- Reconstructing authorship from old messages: edits, aliases and mixed batches make that unreliable.

## Tests

- A human reply starts a job, its follow-up runs scratch, and a job started there qualifies its own follow-up.
- A follow-up with a mixed set of jobs is refused, including after a restart.
- An automated job that ends while a qualifying follow-up runs stays unread and gets its own follow-up.
- Old job, journal and approval records are refused.
- An approval pause and resume keeps a qualifying follow-up's access.
