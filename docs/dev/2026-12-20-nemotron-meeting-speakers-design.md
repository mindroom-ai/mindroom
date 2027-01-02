# Local post-meeting remote speakers with NVIDIA Nemotron 3

## Goal

Let an operator opt in to anonymous remote speaker labels in a completed external meeting without sending audio to another provider or making transcription depend on diarization.
This does not identify people, change live text, or apply to mic or native calls.

## Decisions

- Keep the existing STT request and only use word timestamps already present in a compatible response.
- Align to the original token text, and keep a word without a time with the speaker before it.
- Hold bounded remote audio in RAM for newly admitted opt-in calls only, and require coverage of the committed remote speech lines before trying once at settlement.
- Use a fixed, offline CPU child and stock hash-pinned Nemotron 3 weights supplied by the operator, with no executable setting and no identities or text in its input.
- Pack unique media in chronological order, keep real joins, and give no evidence credit to injected silence or repeated uploads.
- Keep detection separate from text reconstruction so a detector needs only audio and relative timing, and cannot rewrite words or depend on transcript or participant metadata.
- Any future networked detector requires explicit authorization for its own destination and handling of audio and timing data; the local opt-in does not extend to it.
- Give every timed word the most likely voice, and make changing voice cheaper after a pause.
  The first version left uncertain and overlapping words unlabeled, which split sentences and doubled speaker errors on ten held-out Zoom calls (30% instead of 15%).
- Commit the validated speaker-labeled lines atomically before notes and publication, retaining the same content on retries without retaining the audio.
- Limit the pass to one service slot and at most three additional minutes, leaving the ordinary transcript on any diarization failure.

## Alternatives

Live or incremental clustering would expose unstable labels and extend sensitive state across more lifecycle boundaries.
Chunk-level attribution, proportional text slicing, and provider-specific extra STT requests can misassign words or change transcription, cost, and timeout behavior.
Hosted diarization and automatic installation would introduce a new audio destination or model supply path.

## Delivery and validation

Prove word projection and the child protocol first, then test retention, cancellation, and publication through synthetic service flows.
The frozen feasibility run found missed overlap and grouping errors on public audio, so synthetic tests establish behavior, not accuracy or readiness to ship.
The separate public-audio evaluation and live verification remain release prerequisites.
