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

## Carry one displayed question across the boundary

Keep the stable question ID, the exact acknowledged revision ID, and the choices together from delivery to display and click.
Use the existing delivery outcome for the live and recovered FINAL paths: read the prompt from the acknowledged content (inside `m.new_content` for edits), never from a draft or the latest room state.
Keep the plugin API 1.72 call signatures and existing hook fields; the only new prompt data is optional ordering, exposed as an immutable tuple on the detached `InteractivePrompt`.
The UI likewise binds the original, displayed revision and decoded choices once, rather than selecting an edit again in the card or pairing independently parsed options with a receipt.

### Optional wire order

`io.mindroom.interactive.option_order` is a JSON array of exact reaction keys from the already ordered parsed choices, after reaction-key collisions are resolved.
Array position `i - 1` pairs that key with numeric alias `str(i)`; `options` and `option_labels` remain the only sources of values and labels.
Accept only a complete bijection between the nonnumeric option keys (each listed exactly once in the nonempty array) and the canonical aliases `"1"` through `"n"` (no extra aliases).
For each pair, require two equal string values in `options` and two equal string labels in `option_labels`.
Do not normalize keys or match by value or label alone: two choices with identical labels and values still have separate reaction keys and numbered aliases.
Leave an absent or invalid hint absent for hooks and use the legacy mapping in Chat; ordering never changes the maps, recommendation rules, or answer semantics.
The legacy mapping cannot recover the original pairing of indistinguishable choices if the homeserver reordered the keys; the new array supplies only that missing information.
Use the existing encoded-byte accounting and 8,000-byte budget: keep the base prompt and any recommendation that already fits, and omit `option_order` if it would overflow the remaining budget.
Do not revise already frozen payloads on retry, migrate stored prompts, or add the hint to claim identity or receipt content.

### Client display and send

Use the same revision-bound question for the card, Activity actions and pending signals, and search snapshots; keep the existing legacy fallback to original metadata where it applies.
Search snapshots, fork previews and passive cards cannot send; a search snapshot without proof of its original and displayed revision cannot show a winner.
An actionable detached Activity row must still resolve against current live evidence.
Before sending from a live surface, resolve the current revision and decode its options again; send only if the confirmed revision and displayed choice mapping still match, the chosen key is offered, and no answer already won.
Never retarget a stale click, even when the replacement reuses the same keys or labels, or report a losing Activity click as sent.
This is a pre-send check for Chat's existing Matrix reaction, not an atomic revision condition on the reaction; the plugin's journal claim is atomic.

The receipt remains a same-room `m.reference` from the trusted question author for the displayed revision, and its numbered alias wins over later reactions only while the original, revision and receipt are readable and intact.
Keep the ordinary reaction fallback and existing rules for edits, decryption, and redactions, including room-v11 `content.redacts`, Classic history restore, and encrypted relations that arrive before their parent.
Keep receipt recognition in Chat protocol code and use generic exact-ID lookup for the SDK relation child during redaction, including a separately held copy.
Prefer existing SDK lookups; do not broaden redaction into scans of unrelated relations.
Any lookup should refer to the relations the SDK already holds, with the same lifetime; do not add an answer cache or treat an unverified sync hint about a detached event as proof of redaction.

### Implementation and verification

1. **Backend delivery and wire codec** (`interactive*`, final delivery, response hooks and approval FINAL recovery): carry the existing acknowledged outcome to the hook and add the optional order without new journal state.
   Test original, edited and recovered FINAL delivery, immutable hook metadata, reordered maps with identical labels and values, omitted and malformed hints (duplicates, gaps, extra keys or mismatched pairs), and byte boundaries with an escaped emoji and a recommendation.
   In the real claim journey, an old click on a regenerated question with reused choices must fail, a positive integer must pick exactly its numbered choice, strings and booleans must fail, and competition with Matrix reactions or typed numbers must not run twice.
2. **Chat protocol and question consumers** (message card and shortcut, Activity, search, pending/fold readers, and the narrow SDK/Classic receipt path): reuse one displayed question and the existing live resolver and SDK relations.
   Test the same order and fallback cases, stale/live clicks and read-only snapshots, and a valid winner shown during the run, after a later losing reaction and after reopen.
   Exercise wrong author/revision and original/edit/receipt redactions through SDK placement and Classic reload, with both redaction wire layouts, rejected redactions, detached snapshot revalidation, and an encrypted detached receipt that decrypts late.
3. **Backend evidence parity** (`turns/plugin_answers.py`, approval argument reads and Matrix state helpers): share only equivalent parsing or pass-local evidence if it preserves source, freshness and strict malformed-state checks.
   Keep independent checks for live membership, historical access, send power and encryption where they establish different facts, and recheck runtime and access after repair or other awaited evidence reads before claiming or disclosing.
   Retain contact admission and owner attribution with no receipt, and exercise atomic claim, independent outbox replay and retry, and the frozen send endpoint without duplicate turns or receipts.
   Test loss of access during an await, malformed or newly encrypted state, and exact original/revision proof for a click, pending turn and receipt with truncated history or an unready Classic/Sliding projection.
   An authorized requester can still read a fresh pending approval after an unrelated exhausted gap; deleted, unverifiable or other users' cards disclose nothing, including on the attachment path.
   Even when sync is caught up, prove the exact approval card and the requester's current access before reading its arguments and again after attachment I/O.

Use journey fixtures around the real owning seams, not fewer assertions; show a meaningful red before green for new behavior and retain coverage of the recheck fixes on both branches.
The parent owns the paired live journey with a real out-of-Chat prompt and the integrated review.
Keep navigation (#1765, unsaved drafts and non-instant selections) and unread behavior out of scope.
Aim for net simplification apart from the hint; stop and explain if safe parity needs significantly more code or an additional owner.
