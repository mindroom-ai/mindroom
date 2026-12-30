# Let the model inspect an authorized video

`view_file(path)` chooses a local video just as it chooses an image.
The same video can enter a request from Matrix or through `attachment(action="get", attachment_id=…, view=True)`.
Opening it must not change the source or replace a reusable attachment with a sample.

## Why this boundary

The [OpenAI client video protocol](https://developers.openai.com/api/docs/guides/tools-video-understanding#read-video-in-your-app) lets the model ask for metadata and then choose intervals, frames, crops, sizes or audio.
A live direct Responses probe accepted a client metadata call and an ordinary function in the same streamed response, requested nine frames of a synthetic clip, and identified their colors and the function's private test value.
The hosted variant rejected the combination with ordinary functions.
Uploading a second copy, choosing a sampling strategy in advance or duplicating these parameters on a MindRoom tool would each solve a different problem.

## Invariants

- The path tool retains its existing workspace, workdir and worker authority under the [security model](../architecture/security-posture.md).
  A worker can return bounded bytes, never a primary path or grant.
  Only the primary assigns reusable handles and only already authorized videos can satisfy native calls.
  A model-supplied ID selects a source in that request, never an attachment lookup, URL or path.
- Only direct OpenAI Responses with an eligible video offers the client tool and reference together.
  No model allowlist predicts support, and a compatible endpoint or a subscription login does not establish this contract.
  A real rejection named the video tool rather than an input index, so the normal media retry must retain ordinary tools and other media and learn only after success on the same fixed route.
- Native reads are part of provider input, not general-purpose functions with new authority.
  Keep ordinary functions on the normal execution and approval path, including mixed batches and resumed turns.
  Each completed native call needs a result tied to its call ID before another inference or compaction, without repeating an ordinary action.
  Account for each inference and bound or cancel further work even if the model requests only reads.
- A stored continuation sends only new results with the previous response ID when the exact effective prefix and route still match.
  If only the narrowly normalized prefix matches, replay the current history and the original ordered output and results explicitly rather than using the stored response ID.
  Normalization ignores only runtime-marked media-free queue notices and admitted one-shot unread-tool-result packets, never arbitrary ephemeral prompts or changed media.
  Explicit replay keeps valid encrypted reasoning with its required items and works even when the model returns no reasoning.
  Recheck source authority and stamps before replay, and keep extracted payloads out of durable history.
  The Responses replay planner also drives sizing and warm-cache identity, which binds live exchanges by opaque identity rather than by persisting or rehashing sample payloads.
  Only the portable tool resolver and its wire projection can translate a bound turn without rewriting its recorded wire items.
  Pending results defer compaction for delivery, while an already-delivered read only raises the discretionary screenshot budget to two cumulative batches; real context sizing and compaction keep running.
  Later replay without the source must not resurrect grants, orphan native calls or separate signed reasoning from required items.
- Both metadata and decoding operate on untrusted input.
  Use a restricted process with bounded input, work, output and lifetime, no credentials, no external media resolution and no model-supplied command or filename.
  Report an unavailable decoder or an invalid read honestly without exposing host details or learning that the model lacks video support.

## Acceptance

Verify real generated clips through direct ingress, path viewing, scoped reopening, byte-for-byte saving and cross-scope refusal.
Exercise mixed calls, approval, both continuation modes, cancellation, malformed input and selective rejection with sibling media.
Compare an unchanged text request, a compatible endpoint and a subscription route to their existing wire contracts.
