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
The run retains only numeric in-memory video spend across ordinary handoffs: eight reads and four MiB including metadata and diagnostics, at most sixteen calls per batch, and a bounded chance to finish after exhaustion.
Resume or restart can start a fresh budget but must recheck source authority and identity.
No native exchange, sample, raw error echo or dependent reasoning becomes durable history, a request log, a later turn, or another provider's projection.
Native video references and decoder results do not include source locators, but ordinary tools can still expose and use paths under their existing authorization.
Both metadata and decoding use an isolated, resource-bounded PyAV child without credentials, external media resolution or model-supplied executable arguments.
