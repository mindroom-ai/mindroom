# Durable turn authority

A recovered turn must never gain a capability because a process restarted, a record was incomplete, or a new turn did the work.
But a resumed approval, a background job, and a rerun do not mean the same thing by “the turn.”
Share the representation of restrictions and the code that binds a saved identity, not a universal resume envelope.

## Three lifecycles

**Exact same-turn resume** continues a paused attempt that still owns its pending sources.
An approval may keep the exact `GitHubPRScope` because the original subscriber, agent, room, and thread still own the operation.
Restoring that snapshot does not waive current requester access, source liveness, or claims on the paused reply.

**Derived execution** gives work a new execution boundary: a job, its follow-up, a standalone script, a workflow, or a delegate.
It may do less than the parent but never more: inherit denials, union any new denials, and drop the bound PR exception.
A follow-up must record the union before it can read jobs; a job that appears after that point waits if its denials are not already covered.
A saved script-check rule instead pins its own owner and source conversation for each poll; it does not replay the turn that authored it.

**Fresh rerun** starts a new turn from a completed reply's source, under current requester authorization.
It keeps the original denials from the reply presentation so that replaying text does not remove them.
It does not reuse the old reply's PR exception, approval decisions, or fulfillment of an owner option like `/goal`.
A rerun of a `/goal` prompt can create its own goal; a derived child does not inherit one.

## Why the records stay separate

| Durable owner | What belongs there, and why |
| --- | --- |
| `approval_continuations` | Exact origin and restrictions, including the bound exception, because the pause still holds the same pending sources. |
| `tool_jobs` | Owner identity, source provenance needed for continuation, and derived denials, because a job may outlive its parent turn. |
| `journal_events` (`job_follow_up`) | The union of the jobs' derived denials and the follow-up's own limits, because replay can run after those jobs were already collected. |
| `script_runs` | The launch's pinned owner/tool grant and derived denials, because each broker call must still belong to that run. |
| `workflow_runs` | Derived denials that may only tighten across attempts and takeovers; a new attempt does not get a new grant. |
| Reply presentation | Derived denials for reruns of a completed reply, which no longer owns pending sources. |
| Delegation records | Child routing, persona, and child-local continuation state, not an owner option from the parent; the execution boundary gets the parent's denials without its PR exception. |
| Script-check rule and checkpoint | The polling rule's owner and saved source identity, checked against the live room/thread before use; a poll is not the authoring turn. |

The stores have different lifetimes, update rules, and proofs of ownership.
A common persisted envelope would either retain authority past its lifetime or force each reader to know which fields to ignore.
`ToolRuntimeSupport.context_for_identity` only binds live collaborators to a saved room, session, and requester.
It must never infer a missing requester from the transport bot's identity.
The stores still check their own owner columns, grants, or rule identity and thread, and still recheck current access where required.
This is a turn-authority contract, not a substitute for [worker isolation](security-posture.md).

## Restriction wire contract

`TurnRestrictions` carries a set of capability strings, not an enumeration of the core toolkits.
Use a nonempty `denied` list and, only in a same-turn snapshot or trusted PR source, an optional `github_pr_scope`.
Trusted ingress may bind the exception to a per-fire thread root once.
A derived or rerun boundary strips the exception even if its destination happens to be the same thread.
Combining policies cannot remove a denial; an exception survives only when the automation denials agree on it.

`ALL_CAPABILITIES = "*"` means every capability is denied, including future plugin names; no capability verifier can grant an exception to that policy.
A wildcard policy cannot carry a PR exception.
Malformed data produces that wildcard plus explicit `automation:write` and `slack:write` denials so older binaries still enforce the built-in denials they understand.
Compare coverage semantically: any policy is covered by a wildcard, but a wildcard is not covered by a finite list.

Omission, JSON `null`, and SQL `NULL` are distinct:

- `allow_none=True` is reserved for three nullable JSON slots: `approval_continuations.context_json.origin.restrictions`, `tool_jobs` adapter `job_turn_restrictions`, and `job_follow_up` journal source `turn_restrictions`.
- A present `null` in one of those slots means no saved denials and prevents fallback to a legacy watch `hook_source`; absence may invoke that fallback, which recovers denials only.
- Trusted Matrix `com.mindroom.turn_restrictions` and reply presentation `turn_restrictions` omit the field when unrestricted; a present `null` is malformed, never an instruction to clear prior denials.
- Run stores use SQL `NULL` for no typed policy, allowing legacy fallback where applicable; JSON `null` inside a populated restriction column is malformed.
- Matrix metadata may impose restrictions only after the sender has passed the managed-sender trust check; arbitrary client content is not a policy input.

## Unattended authoring

Scheduled, hook, and trigger ingress, including trusted router relays with an automation origin, deny `script_check:write`.
Job follow-ups and script-check polling ticks start with that denial too, even without inherited denials.
Approval and job recovery restore the unattended denial from saved provenance even if a pre-upgrade policy was null.
This does not change the lifetime of a bound PR exception: exact approval may still keep it; a derived job may not.
Provenance can disappear on a Matrix relay or when a durable run rebinds its identity, so provenance checks alone cannot protect script-check authoring.
Check `script_check:write` alongside `automation:write` for `watch_script` before requesting approval.
Keep the source-kind and correlation checks as defense in depth.
Do not replace it with `automation:write`: ordinary schedules can still schedule work or create room and PR watches, and the exact PR watch exception must survive its own ingress.

## Extending authority without another schema

Before adding a `ToolRuntimeContext` field, classify it in the field ratchet in `tests/test_durable_turn_authority.py` and decide which lifecycle, if any, may restore it.

- **Live** collaborators are rebound from the serving runtime, never serialized.
- **Identity** and **routing** belong to an execution identity or their specific conversation, persona, or delegation owner.
- **Inherited** restrictions extend the `TurnRestrictions` JSON contract without a SQLite or PostgreSQL migration.
- **Provenance** describes how work arrived; it is not a substitute for inherited policy.
- **Turn-local** options belong to `turn_sources` or to session `runs.metadata` when they must survive their own attempt; do not copy them just because a child shares an execution process.

Keep new fields with the narrowest durable owner that can prove their lifetime.
Consider a separate `DerivedRunAuthority` column only if both `script_runs` and `workflow_runs` need a genuinely inherited object that is not a restriction.
