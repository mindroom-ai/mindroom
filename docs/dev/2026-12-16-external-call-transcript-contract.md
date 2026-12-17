# External call transcript contract

MindRoom Chat PR 1578 uses standalone call transcripts, not a meeting-notes plugin or a MatrixRTC call.
The same client API works over direct HTTP with a client session or over authenticated Matrix client HTTP; there is no separate recording transport or plugin dependency.

- Chat supplies an exact candidate room ID to `GET /api/call-transcripts/v1/destination?roomId=…`; a successful preflight describes only that room, never picks a room or authorizes a start.
- Chat asks for consent to that destination before posting `source: "external"` and the optional app label, and sends `personalOnly: true` when consent is for a verified private assistant room.
- The backend independently verifies current room access and power; private consent additionally binds the authoritative personal-room record, its Matrix ownership and private audience, and the actual assistant that posts.
- Starting is exclusive, even for the same recorder; a heartbeat must carry the admitted `callId` and can neither create a call nor take over another call.
- Each upload identifies `self` or `remote`; the latter is displayed as **Others**, not as another Matrix identity.
- The recorder can pause or stop; `agentOnly=true` keeps the existing agent-call view independent of external capture.
- Unverifiable access fails closed, and confirmed eligibility loss revokes pending delivery without switching rooms or downgrading to shared consent; content already delivered to Matrix is not recalled.

See [Voice Calls](../voice-calls.md#recording-calls-from-another-app) for the wire fields and refusal codes.
