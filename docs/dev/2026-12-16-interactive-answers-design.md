# Interactive answers bind to the rendered revision

A trusted plugin must be able to render and answer an interactive question without scraping the reply or racing its edits.
Matrix keeps a stable original event ID: an edit points to that original via `m.replace`, has its own event ID, and carries the replacement prompt in `m.new_content`.
Use the original event ID for the question and the actual Matrix-acknowledged event ID for the rendered revision; for an original message these are the same ID.
Expose the revision and decoded, detached prompt metadata to `message:after_response` observers from the same acknowledged delivery, not from prose, an outgoing draft, or a later lookup.

The trusted API requires `answer_interactive_question(question_event_id, option, *, revision_event_id, acting_user_id)` with a positive `int` (not a string or `bool`) addressing the prompt's explicit one-based numeric alias.
The plugin must keep both IDs with the displayed buttons and authenticate the human who clicks one.
Never infer the expected revision at click time: even a reused label or value can mean something different after regeneration.
The atomic journal claim compares the locked visible revision before checking whether it was answered or resolving the option; a mismatch returns `not_found` without consuming anything.
Existing authorization and retryable history-repair and projection boundaries still apply.
Only an authorized caller can initiate room-history repair; after waiting for it, verify the requester's access again before claiming.
An exhausted repair budget, a Classic completion retained before fresh sync (even if first admitted at restart), and an unobserved Sliding room can all leave a readable projection that missed a deletion.
In those cases a click, its pending turn, and its receipt need exact Matrix proof of the original and winning revision, even when no history gap was recorded.

Regression coverage must show that a stale click cannot choose a replacement with a reused value, the correct numbered button still works, and a hook sees the original and edited revision identities with their own prompt data.

## Publishing the committed winner

The owning agent publishes one `io.mindroom.interactive_answer` timeline event for a winning plugin answer outside contact rooms.
Its version-1 content has `m.relates_to: {rel_type: "m.reference", event_id: <original>}`, `revision_event_id`, `selection_key` (the exact numbered string), `answerer_user_id` (the authorized physical Matrix identity), and `io.mindroom.suppress_push: true`.
Clients only trust a matching revision and the question author's event, not an annotation or a mutable field on the prompt.
The receipt omits labels and values; a receipt must not reveal a prompt whose metadata a reader cannot see.

Enqueue the receipt in the winning claim's transaction and send it independently of the answer turn; retry from the same outbox row without replaying or settling the turn.
The normal outbox identity marker supports exact reconciliation when the device or send endpoint changes; retain unresolved receipt debt rather than guessing and publishing a duplicate.
Never send a receipt in plaintext if the room was already known to be encrypted, and freeze the actual send endpoint with the first attempt so recovery cannot repeat a plaintext send as an encrypted one.
