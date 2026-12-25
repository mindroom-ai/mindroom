# Durable turn authority

A recovered turn must never gain a capability because a process restarted, a record was incomplete, or a new turn did the work.
A resumed approval, a background job, and a rerun do not mean the same thing by “the turn”, so each keeps its own record of what it may do.
They share only the representation of restrictions, `TurnRestrictions`.
This is a turn-authority contract, not a substitute for [worker isolation](security-posture.md).

## Three lifecycles

**Exact same-turn resume** continues a paused attempt that still owns its pending sources.
An approval may keep the exact `GitHubPRScope`, the turn's one PR-watch exception, because the original subscriber, agent, room, and thread still own the operation.
Restoring that snapshot does not waive current requester access, source liveness, or claims on the paused reply.

**Derived execution** gives work a new execution boundary: a job, its follow-up, a standalone script, a workflow, or a delegate.
It may do less than the parent but never more: it inherits the parent's denials, adds any new ones, and drops the PR exception.
A follow-up must record the union of its jobs' denials before it can read those jobs.
A job that appears after that point waits if its denials are not already covered.

A saved script-check rule is not derived from the turn that authored it.
Each poll uses the rule's own owner and source conversation.

**Fresh rerun** starts a new turn from a completed reply's source, under current requester authorization.
It keeps the original denials, so replaying text does not remove them.
It does not reuse the old reply's PR exception, approval decisions, or fulfillment of an owner option like `/goal`.
A rerun of a `/goal` prompt can create its own goal; a delegate does not inherit one.

## Why the records stay separate

The stores have different lifetimes, update rules, and proofs of ownership.
A common persisted envelope would either retain authority past its lifetime or force each reader to know which fields to ignore.

| Durable owner | What belongs there, and why |
| --- | --- |
| `approval_continuations` | Exact origin and restrictions, including the PR exception, because the pause still holds the same pending sources. |
| `tool_jobs` | Owner identity, source provenance needed for continuation, and derived denials, because a job may outlive its parent turn. |
| `journal_events` (`job_follow_up`) | The union of the jobs' derived denials and the follow-up's own limits, because replay can run after those jobs were already collected. |
| `script_runs` | The launch's pinned owner/tool grant and derived denials, because each broker call must still belong to that run. |
| `workflow_runs` | Derived denials that may only tighten across attempts and takeovers, because a new attempt does not get a new grant. |
| Reply presentation | Derived denials for reruns of a completed reply, which no longer owns pending sources. |
| Delegation records | Child routing, persona, and child-local continuation state, but no owner option from the parent; the child's execution context carries the parent's denials. |
| Script-check rule and checkpoint | The rule's owner and saved source identity, checked against the live room and thread before use. |
| Contact requests made here, todo lists, and keyed message sends | Derived denials of the turns that wrote them, because they can publish to Matrix after those turns end. |
| Contact requests from another deployment | A wildcard denial, because no local turn wrote them. |
| Queued trigger firings | The event's denials, but never a PR exception, because an observed message must not carry one; dispatch grants it from the live rule and source. |

Matrix jobs, script and workflow runs, and script-check polls bind their saved identity through `ToolRuntimeSupport.context_for_identity`.
That binding proves nothing about ownership or current access.
Each store still checks its own owner columns, grants, or rule identity and thread, and rechecks current access where required.
A missing requester must fail the binding; inferring it from the transport bot would give the work the bot's own authority.

## Restriction wire contract

A policy denies capabilities by name, so a plugin can add a capability without a core change.
Two blanket denials exist, and neither replaces the other:

- `ALL_CAPABILITIES = "*"` in `denied` denies every capability, including future plugin names, and no capability verifier can waive it.
  On its own it does not block a call that requires no capability.
- `no_tools` refuses every tool call, whether or not the tool declares a capability.

Compare stored policies by meaning, and compare the two parts separately:

- A wildcard covers any `denied` list, but a finite list never covers a wildcard.
- Only `no_tools` covers `no_tools`, and `no_tools` alone does not cover named denials.

The payload always has a `denied` list, which may be empty only with `no_tools`.
It has a `github_pr_scope` only in a same-turn snapshot or from a trusted PR source.

- The exception needs an `automation:write` denial to relax, and cannot accompany a wildcard or `no_tools`.
- Trusted ingress may bind it once, to the thread the wake runs in.
- A derived or rerun boundary strips it even if the destination happens to be the same thread.
- Combining policies cannot remove a denial, and keeps the exception only when every policy that denies automation carries the same one.

Malformed data fails closed as a wildcard with `no_tools`.
It also names `automation:write` and `slack:write`, so older binaries still enforce the built-in denials they understand.

Omission, JSON `null`, and SQL `NULL` are distinct:

- A present `null` means no saved denials in only three JSON slots: `approval_continuations.context_json.origin.restrictions`, `tool_jobs` adapter `job_turn_restrictions`, and `job_follow_up` journal source `turn_restrictions`.
- In those slots, a present `null` prevents fallback to a legacy watch `hook_source`; absence may invoke that fallback, which recovers denials only.
- Every other JSON slot, including Matrix `com.mindroom.turn_restrictions` and reply presentation `turn_restrictions`, omits the field when unrestricted; a present `null` is malformed, never an instruction to clear prior denials.
- Run stores use SQL `NULL` for no typed policy, allowing legacy fallback where applicable; JSON `null` inside a populated restriction column is malformed.

Matrix metadata may impose restrictions only when MindRoom trusts its physical sender; arbitrary client content is not a policy input.
A current managed sender can carry the full policy.
A retired managed account, or the other deployment's agent in an active contact room, can carry denials but never the exception.

## Unattended authoring

Unattended turns deny `script_check:write`, so they cannot author polling scripts:

- Scheduled, hook, and trigger ingress, including trusted relays with an automation origin.
- Job follow-ups and script-check polls, even without inherited denials.
- Recovered approvals and jobs whose saved provenance is unattended, even if a pre-upgrade policy was null.

The denial must travel with the turn because provenance can disappear on a Matrix relay or when a durable run rebinds its identity.
Keep the source-kind and correlation checks as defense in depth.
Check `script_check:write` alongside `automation:write` before requesting approval, both for `watch_script` and for an `update` that replaces a script's source.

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
