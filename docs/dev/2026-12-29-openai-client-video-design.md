# Keep OpenAI client video exchanges inside ResponsesAdapter

`view_file(path)`, scoped attachment viewing, and Matrix video ingress authorize original video bytes without exposing a new tool or granting access to any other source.
An authorized attachment remains reopenable and saveable byte for byte, including after approval when the original scope can be reestablished.
Worker, workdir, conversation and vetted fork boundaries apply to these reads just as they do to other primary-owned media access.

## Why adapter-only

The [OpenAI client video protocol](https://developers.openai.com/api/docs/guides/tools-video-understanding#read-video-in-your-app) lets the model choose what to read without uploading a separate copy or guessing what to sample.
A direct Astra probe passed six out of six paired adapter-only tasks: all four mixed batches reissued their deferred functions, and the model repeated reads after an ordinary function when it still needed the video.
Choose smaller ownership and occasional rereads over stored continuations, video-specific checkpoints, replay-prefix tracking, and optimizations that try to keep samples alive across ordinary tool turns.

## Wire and execution contract

Only eligible first-party Responses requests with authorized sources may offer native video references and the client video tool, alongside all the ordinary and hosted tools.
There is no model allowlist, no forced serialization and no change to compatible endpoints or subscription login routes.
The adapter uses stateless replay with `store: false` for these exchanges and follows the ordinary Responses wire contract rather than adding a second history planner.
A completed batch containing video calls is validated before any decode, replayed in order with its valid encrypted reasoning and compression, and answered by call ID.
Every ordinary function in such a batch receives a paired “Deferred, not run; call again separately without any video calls.” result, with no execution, approval, or user-visible tool event.
Only the final nonnative response releases normal text or ordinary functions with both canonical IDs and any namespace, never private provider data or hosted discovery.
A stateless Astra probe answered a deferred function result with the rebuilt call and its result alone, without replaying or repeating hosted search.
Keep offering deferred tools through hosted search rather than loading their schemas eagerly or retaining video-derived queries.
Intermediate visible output waits until the batch is classified, but progress, steering and cancellation remain active and each stream is closed.
A genuine unsupported-route rejection may retry selectively before committing work, preserving siblings and ordinary tools and learning only after verified success on the same route.

## Bounds and privacy

One adapter stream is one logical model request, with a single dispatch notification and separate admission and usage accounting for each physical POST.
The native video transport rechecks live route policy at dispatch and again when the transport first reads a private body, and never follows redirects.
Cumulative and interrupted usage reflects completed POSTs even if the next decode or response is interrupted, without implying a reusable cache or context anchor.
Original videos share the 64 MiB retained-media limit for direct file viewing, scoped attachment viewing, Matrix ingress, and decoder admission.
Ordinary video views also share a 128 MiB inline snapshot budget per model loop, separate from the adapter's private exchange budget.
Local viewers reserve bytes on the authorized open file before reading, and worker views count against the same budget before retention without changing their transfer cap.
The byte budget includes snapshots already in the run at approval resume and leaves headroom for the base64 and JSON copies made during persistence.
An over-budget view returns a short diagnostic without altering snapshots the run already admitted.
Completed replay keeps tool receipts and reusable attachment handles, but excludes inline tool video views before serialization so reading the run log does not accumulate copies of them.
Recovery checkpoints keep exact bytes for approval and source-identity checks; retained attachments and folded archival rows have their own storage costs.
Image, document, code-mode and worker transfer limits are unchanged.
The live run shares a numeric limit of 64 metadata or sample calls across ordinary handoffs, with at most 16 local calls per mixed batch and one final chance to finish after an exhaustion notice.
The private exchange has a separate 96 MiB accounted input budget and at most 64 MiB per decoder result.
Account for the rendered prefix and each retained call and result once, not once per POST, and discard this byte accounting at an ordinary handoff with the replay itself.
The byte budget counts inline URL bytes directly and estimates the rest of the input without serializing it just to measure it.
Limit raw images and complete audio data URLs to 50 MiB each and total decoded audio to 64 MiB, including ordinary inline siblings.
The smaller local budget also keeps inline image and audio URLs below OpenAI's strictly less than 512 MiB aggregate bound for each POST.
The first POST's optional, nonreplayed live screen is separately capped at 256 KiB raw and does not approach the upstream limits.
The 96 MiB ceiling leaves room in the 2 GiB backend for source snapshots, child memory, parsing and the SDK's transient request copies.
A synthetic native 4K read returned 54.36 MiB and replayed an 86.37 MiB body through the SDK with a mock transport; the separate parent and child RSS peaks were 549 MiB and 324 MiB on Linux.
Each process admits one file read and decode at a time, before loading stamped paths, rather than bringing several large sources into memory before acquiring a decoder slot.
Resume or restart can start a fresh budget but must recheck source authority and identity.
No native exchange, sample, raw error echo or dependent reasoning becomes durable history, a request log, a later turn, or another provider's projection.
Native video references and decoder results do not include source locators, but ordinary tools can still expose and use paths under their existing authorization.
Both metadata and decoding use an isolated, resource-bounded PyAV child without credentials, external media resolution or model-supplied executable arguments.
Retained-source checks and decoder launch live in `mindroom.attachments.video` beside its isolated child, while `mindroom.providers.openai.client_video` owns the wire protocol and passes in the upstream audio URL limit.
Source and output frames are limited to 16 million pixels, so common full-HD and 4K clips can be read at native size without redundant crop and resize copies.
A read may request up to 512 frame samples with no separate frame-rate ceiling.
The child has a 15-second CPU limit, with a 16-second hard stop on Linux, and a 24-second parent wall-clock deadline for pipe I/O.
Linux caps the child's address space at 768 MiB, while macOS caps growth at 768 MiB above the child's initial virtual size and refuses to decode if the OS does not enforce it.
On macOS, allocations served from already reserved malloc ranges do not count toward the growth limit.
These resource limits can end a read before its nominal sample or byte allowance; oversized results return a bounded diagnostic, not a partial media result.
