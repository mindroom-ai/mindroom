# External call transcript contract

MindRoom Chat PR 1578 uses standalone call transcripts, not a meeting-notes plugin or a MatrixRTC call.
The same client API works over direct HTTP with a client session or over authenticated Matrix client HTTP; there is no separate recording transport or plugin dependency.

- Chat supplies an exact candidate room ID to `GET /api/call-transcripts/v1/destination?roomId=…`; a successful preflight describes only that room, never picks a room or authorizes a start.
- Chat asks for consent to that destination before posting `source: "external"` and the optional app label, and sends `personalOnly: true` when consent is for a verified private assistant room.
- The backend independently verifies current room access and power; private consent additionally binds the authoritative personal-room record, its Matrix ownership and private audience, and the actual assistant that posts.
- Starting is exclusive, even for the same recorder; a heartbeat must carry the admitted `callId` and can neither create a call nor take over another call.
- Each upload identifies `self` or `remote`; clients cannot make speaker assignments.
- Remote lines and finished turns retain `speaker: "others"` and the authenticated recorder as `userId` or `sender`, so older readers keep displaying **Others**.
- Optional `remoteSpeaker` (live) and `remote_speaker` (finished) are integers `1`–`16` scoped to `(callId, recorder, remote role)`, not identities, enrollment records, or cross-call keys; they are absent for unknown speakers, self, gaps, and native calls.
- The built-in transcriber does not estimate speakers; if a backend supplies a split, it must cover all transcript words with nonoverlapping spans within the validated upload or fall back to the full **Others** line.
- The POST `line` acknowledges the first actual persisted row, not a combined transcript; poll from its ID to retrieve remaining rows in insertion order, while finished turns follow speech order.
- Join and heartbeat responses optionally advertise top-level `acceptedAudioTypes: ["audio/wav", "audio/ogg"]`. Absence means WAV-only; the destination response is unchanged. The backend setting `calls.transcripts.ogg_opus_uploads` defaults off and requires an STT endpoint that accepts Ogg/Opus.
- `audio/ogg` is the [standalone mono Ogg/Opus profile](../voice-calls.md#speech-upload-formats), not WebM or a continuation of a prior upload. Preserve `startedAt` and `source` if converting the same clip after the explicit pre-admission `415 unsupported-audio`. Timeout, transport failure, or an STT gap does not authorize WAV retry.
- Offline spool replay must use the original call ID and is subject to its presence, pause and finalization windows. It does not reopen a closed call or extend the 30-second post-end admission window. Requests have no idempotency key; losing the response does not prove the clip failed.
- A live pause refuses all uploads until resumed. After resume, external `self` and `remote` uploads are checked against completed pauses using `[said_at, said_at + seconds)`, with the server-adjusted start and validated duration. Native calls instead use `max(now, said_at + seconds)` as the upper bound to account for participant clock skew.
- The opt-in participant-name vocabulary is native-only. Neither source of external capture sends Matrix display names or other room metadata as generated STT hints, including in a private assistant destination.
- The recorder can pause or stop; `agentOnly=true` keeps the existing agent-call view independent of external capture.
- Unverifiable access fails closed, and confirmed eligibility loss revokes pending delivery without switching rooms or downgrading to shared consent; content already delivered to Matrix is not recalled.

See [Voice Calls](../voice-calls.md#recording-calls-from-another-app) for the wire fields and refusal codes.
