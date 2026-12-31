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
Require both the editor and broker’s published policy and the bot’s applied policy to authorize the operation, so neither a pending grant nor a pending revocation can bypass the other.
Require an exact entering list grant from a managed conversation before disclosing numbered rule summaries; leave ordinary credential status available without that grant.
Check the retained function’s configured grant, not whole-config equality, so unrelated changes and comment-only reloads do not block a valid edit.
Direct YAML edits change that authority at publication, not when file bytes change.
Acquire the bot's existing config update lock without waiting after approval, then keep it through the offloaded final check and write even if the tool is cancelled.
Under it, take the store, published API policy, and applicable roster locks in that order and read the bot policy only under the API lock.
If the bot lock is busy, refuse and direct the requester to the editor rather than blocking a reload that might be draining the job.
Hold no lock while waiting for approval.
Never read or rewrite the key value.
Reject a changed key file using non-secret file identity where available, without treating the file as an input to the rule edit.
No approval survives a changed proposal or grants future edits.
Describe the rule as a permission, not a promise of routing: operator restrictions may still deny matching requests, and a rule can change which paths other user-service restrictions permit in the same store.
Fall back to the editor if the old or new rule overlaps another active rule, or if the edit may change which host or port the store restricts where an operator rule can select a credential.
Leave routing decisions to the broker, as described in [Security posture](../architecture/security-posture.md).

## Verification

Use invented personal and shared fixtures to check approval, rejection, denied or revoked authority, stale state, exact review and effective routing.
Check unchanged key bytes and modification time, including on refusal, and exercise the ordinary Chat card on a disposable Matrix stack.
