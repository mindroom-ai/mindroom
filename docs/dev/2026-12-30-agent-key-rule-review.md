# Reviewing Agent Keys rule changes

A person should be able to add a second API path without handing the agent the saved key or re-entering it.
A rule edit can send that key to a new destination, so permission to run a tool, an earlier approval and a temporary grant are not consent to the edit.

## Decisions

Extend `edit_egress_service` with one targeted operation per proposal rather than asking a model to reproduce every rule, including unrelated authentication details.
Append on add, keep the position on update, and remove only the selected rule on removal.
Offer ordered, non-secret rule summaries to the authorized requester so the model can identify a rule without guessing.
Keep personal label and restriction edits separate from rule changes.
Support personal stores and the named shared agent's credential managers under the editor's authorization policy, not the global unscoped store.

Use the existing explicit managed-job confirmation and its human requester, never an agent-selected approver.
Show the service, scope, operation, normalized destination including port and path prefix, and how the key is sent before and after the change.
Call out broad matching, URL query exposure, shared use and replacing inherited preset rules when relevant.
Room members can read cards, so never include key material or unrelated rules.
Refuse a proposal that cannot be shown accurately and safely, directing the person to the editor rather than approving a redacted or truncated change.
Chat should show the complete literal edit before the decision controls instead of clamping it to the usual argument preview.
No new card protocol or approval endpoint is needed.

Recheck the human, management authority, store, authored definition, resolved rules, reviewed candidate and current editor policy at apply time.
Keep the service write under the existing consistency boundary and never read or rewrite the key value.
Reject a changed key file using non-secret file identity where available, without treating the file as an input to the rule edit.
No approval survives a changed proposal or grants future edits.
The broker still enforces operator restrictions, as described in [Security posture](../architecture/security-posture.md).

## Verification

Use invented personal and shared fixtures to check approval, rejection, denied or revoked authority, stale state, exact review and effective routing.
Check unchanged key bytes and modification time, including on refusal, and exercise the ordinary Chat card on a disposable Matrix stack.
