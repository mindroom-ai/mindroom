# Trusted voice transcript status in message hooks

## Goal and prior art

A `message:enrich` plugin needs to recognize a transcript without guessing from `MessageEnvelope.body` or the ingress source kind.
Voice readiness already checkpoints the distinction between a transcript and raw-audio fallback, and dispatch already carries that distinction in `DispatchPayloadMetadata.voice_transcript`, including across coalescing and authenticated stewards.

## Contract and delivery

Plugin API 1.77 adds `MessageEnvelope.voice_transcript: bool = False`, available to enrichment as `ctx.envelope.voice_transcript` on the first released host containing this change.
It is true when the selected turn includes at least one trusted voice transcript, even if it also includes typed text or an untranscribed recording.
A voice placeholder, with or without a caption, is not a transcript.
The dispatcher projects the existing fact through the envelope builder, and enrichment keeps it when copying the envelope.
A queued replacement must not inherit or accept a transcript marker for sender-authored text, and a responder must clear the envelope's fact when it selects a newer text revision instead of an authenticated route's prompt, including when that selection was already committed before replay.
An unchanged route retains the fact even without the optional transcript map; a non-text edit that does not replace its prompt does not clear it.
The envelope body, model input formatting, and completed edit regeneration are not changed by the new API.

Neither parsing the body nor re-reading Matrix wire content in the envelope or hook is an alternative source of truth.
A parallel hook field or persisted plugin flag would duplicate a fact the host already owns.

## Verification

Observe registered enrichment hooks for synthesized audio with stub transcription, fallback and untrusted text controls, a batch whose last contributor is typed text, and authenticated routes before and after text replacement.
Check the unchanged envelope bodies and API signature, and leave the dependent plugin and paired live verification to their owners.
