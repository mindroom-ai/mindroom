# Bind inline canvases to their original reply

An agent can interleave two live Canvas pages with explanation in one answer without leaving duplicate Canvas rows in the conversation.
The complete sandboxed `show_canvas` notices remain the only authority for the pages, requester, updates, sharing, and confirmation.

## Wire contract

- The delivery gateway stamps `io.mindroom.reply_id` on the original primary reply, including an initial placeholder or a collected final, after resolving the create versus edit decision and before sizing or freezing the payload.
- The value is the existing opaque reply UUID in hex, not a grant or a new identifier; replacements and split continuations do not stamp it.
- When a Matrix reply is available and its active scope matches the Canvas context, a new inline notice carries the same value as `io.mindroom.ui_action.reply_id`, beside `inline: true` and outside `canvas`.
- A Canvas edit inherits the notice's original binding and other authority fields, and neither binds an old notice nor returns a new placement.
- Only a successful bound creation returns `place`, a Markdown link with a plain label and individually encoded Matrix room and event components.
- The model copies `place` verbatim as its own paragraph between blank lines in the final answer.

## Reader and fallback

Chat treats only the first eligible top-level sole-link paragraph for each Canvas as a placement, after ordinary Markdown rendering and sanitization.
It must be in a trusted agent reply with a unique original primary anchor matching an accepted inline notice from the same sender, room, and thread.
Placement grants no access and never supplies or fetches executable content; the existing signed-in requester, sandbox, read-only, and sharing rules still apply (see [Security Posture](../architecture/security-posture.md)).
Chat may park a bound notice while its known owner is positively live, but restores a usable standalone notice when placement is absent, removed, or fails.
The renderer keys the Canvas by its original notice, keeps the answer mounted through work collapse and same-owner loading, and hands off to the panel using existing state without running two copies.
Legacy, detached, and panel notices retain their behavior, and old readers, other viewers, and unbound split continuations keep ordinary links or the existing Open fallback.

## Rejected options

Do not guess the owner from timing, addressed user, tool summaries, or visible prose, and do not use the acknowledgement-only `ReplyWrite.create` flag to decide where to stamp the anchor.
Do not embed Canvas payloads in replies, introduce another creation path, rewrite Markdown, or change tool traces, execution policy, or transport.

## Verification and delivery

Generate a shared fixture from real Canvas sends, their authority-preserving edits, and the formatted reply link, keeping the existing fixtures for legacy readers.
Test placeholder and collected delivery, replacements, splitting and sizing, detached and legacy tools, and safe links.
The paired browser proof exercises two placements, work collapse and later edits without focus or value loss, fallback, disabled and other viewers, reload, and one confirmed submission on a fresh paired stack.
Ship the Chat reader before the backend writer.
