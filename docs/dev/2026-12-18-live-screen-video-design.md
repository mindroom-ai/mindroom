# Native video in a private voice call

This design extends [private screen assistance](2026-12-16-desktop-copilot-design.md) so the speech model can follow an explicitly selected screen or camera over time without asking a second model to inspect stills.
The user should be able to ask the agent to watch a changing status and hear the result without speaking again.
It does not grant control, enable generic track subscription, capture system audio, or change the authority of the paired helper.

## Why a different transport

[GPT-Live 1.2 video](https://developers.openai.com/api/docs/guides/voice-webrtc?api=live#share-video) requires microphone audio and H.264 on the same WebRTC peer.
Changing the WebSocket model name or opening a second video-only peer cannot do this.
The pinned LiveKit Agents OpenAI plugin uses WebSockets, and its delegation and transcript behavior is part of the existing voice contract.
Keep that path for existing profiles and non-MatrixRTC transports rather than replacing it globally or patching the plugin's receive loop.

Use an explicit, default-off `native_video` option for a `live` profile configured with `gpt-live-1.2`.
MatrixRTC sessions using that opt-in advertise top-level `io.mindroom.native_video: true` and `io.mindroom.native_camera: true` on initial and refreshed `org.matrix.msc3401.call.member` events; these hints grant no permission to share.
Keep the media peer in the isolated audio process, using LiveKit's exported `DuplexModel` and `DuplexSession` extension point to retain `AgentSession`, authorized microphone selection, playout, and interruption handling.
The plugin hooks are provisional even though the base types are exported, so exercise them against the pinned SDK rather than assuming forward compatibility.
Map provider events and greetings explicitly, subscribing before startup rather than relying on the later agent entry hook to catch startup events.
Both the normal and the shortened voice instructions must distinguish a live view from a still-only delegate.
Negotiate duplex audio, send-only H.264 and the event channel in the initial offer, with no video samples until admission.
Use the official Live session endpoint with `store: false` and client delegation, wait for an accepted answer and `session.started`, and do not send a WebSocket start message.
A rejected video section must not result in a successful sharing indicator or an implicit fallback to stills.

A local two-peer test with aiortc 1.17.2, PyAV 19.0.2 and LiveKit Agents 1.8.11 on Python 3.13 and 3.14 decoded changing H.264 pictures and duplex Opus tones alongside event data.
It did not test OpenAI interoperability, provider sampling, billing, or end-to-end latency.
In the same test, detaching the sender did not cancel a pending read and releasing the read delivered one old picture after replacement.
Use a generation-bound latest-frame source, not a queue of old frames or a bare `replaceTrack(None)` call.
Invalidate the generation, clear pending pixels and cancel retired reads before awaiting cleanup, then check authority again immediately before giving a frame to the encoder.
Idle means no outgoing video samples, not a continuous stream of black frames.
A second local test negotiated a send-only video track once and suspended reads while idle instead of sending a slate.
Its video counters stayed at zero packets before approval and at eight packets throughout revocation while both audio streams continued.
One already-submitted frame appeared at the decoder after revocation, with a timestamp matching the last pre-revocation input.
A fresh grant delivered eight frames from the new source without any further old frames.

## Consent and first exposure

The existing still-only approval cannot be upgraded silently because continuous viewing sends pictures during silence and the speech model can react to them independently.
For live screen sharing, require physical approval in the protected Mac screen picker, with a separate choice that names OpenAI, explains the effect of Stop, and distinguishes viewing from control.
Carry the selected screen-sharing mode through the helper's selection result and Electron's typed readiness result, never inferring continuous consent from a legacy boolean.
For live camera sharing, require explicit confirmation naming OpenAI in the trusted client before it sends camera frames; neither camera availability nor a generic camera track can authorize a share.
Keep the warning about unencrypted media and the existing local exclusions and Stop control.
A new share requires fresh approval and a fresh share ID, including after an interruption.

Keep the strict `io.mindroom.screen_share.v1` and `io.mindroom.screen_share_ack.v1` messages unchanged for stills; a `source` field is invalid in v1.
For native video use `io.mindroom.screen_share.v2` and `io.mindroom.screen_share_ack.v2`, with `v: 2`, `mode: openai_live_video`, and the same room, sending device, share, publication and active fields as v1.
In v2 Start, Stop, Ready and Ack, omit `source` for a window or display and require `source: camera` for a camera; any other value is invalid.
Camera `share_id` values must be canonical UUIDv4 strings; screen shares keep accepting canonical UUID strings regardless of version.
Bind the source to the publication's video kind, exact SID and LiveKit source and name (`SOURCE_SCREENSHARE` with `mindroom.screen.v1:<share_id>` or `SOURCE_CAMERA` with `mindroom.camera.v1:<share_id>`).
Use one consent slot across both sources so a replacement retires the previous share before subscribing to another one.
As in v1, only Start and Stop for unencrypted media carry `media_e2ee: false` and the acknowledgement never negotiates media encryption.
Verify the event type, exact fields, pinned Olm sender, original membership and media mode, and require a matching active publication for positive admission.
Honor an authenticated Stop for the matching tuple even if the publisher has already unpublished or Start has not arrived, and do not depend on a live track to honor a rejection.
Keep the mode outside the paired helper's publication identity, but bind it to the consent lifetime and reject cross-mode acknowledgements and replays.
An old peer cannot confirm v2, and timeout or rejection stops publication without trying a less restrictive mode.
A generic screen track, track name, model capability or positive acknowledgement alone is not permission to send pixels.

Keep the ordinary Desktop and browser fence from the first authenticated Start, even if admission fails.
An older agent ignores v2 entirely and therefore cannot set that fence.
Keep the v2 publisher blank until the pinned device confirms capability and the fence with `io.mindroom.screen_share_ready.v2` using the positive acknowledgement fields.
This readiness message releases capture only, never the active sharing indicator, and the separate first-sample acknowledgement is still required.
Use the existing startup deadline, not a fresh timeout per stage.
On the first fresh sample, the audio child must wait for the parent to revalidate the exact grant and pin the sharing device for the logical call before releasing any sample to the speech provider.
The parent returns only a generation-bound admission, not pixels, and neither a delayed admission nor another share may revive retired work.
The agent's acknowledgement tells the publisher that a fresh sample was admitted, not that the model saw or understood it.
The sharing-device pin survives Stop, reconnect and provider replacement even if no delegation occurred.
Ending the transcript at the first shared frame was rejected because it lost the rest of the conversation without telling the caller, at the cost that spoken screen or camera details reach the origin room.

## Revocation and conversational context

Stop, protected capture, expired freshness, track or key loss, membership uncertainty and teardown revoke viewing without waiting for voice roster grace.
Do not replay a pending frame, commentary or action after a connection change.
Revocation cannot recall bytes already handed to the network or erase provider records.
Disabling storage is not a claim about provider retention.

Stop sharing ends the live view, not the conversation.
Keep the same speech session so the caller can ask about an earlier view without a pause or a recap.
The confirmation must explain that OpenAI can still use what it already saw during this conversation.
This applies to protected-window interruptions too, provided the voice call itself remains authorized.
Tell the model that earlier images are historical, never evidence of the current view, and synchronize the current viewing state after standby.
Only a new approved share may restore the view.
Do not add storage or replay to recreate visual context across sessions.
Replacing the provider session would interrupt speech and lose conversational context without recalling already transmitted data.

## Speech is not a new tool grant

The speech model can comment proactively, but [visual delegation](https://developers.openai.com/api/docs/guides/live-delegation#add-images-and-visual-context) can also start without speech.
Do not forward a model-written request, assistant transcript, visual text or buffered image as a caller instruction.
On a native-capable call, ordinary requests for research, memory or voice preferences use natural speech before sharing, while sharing, and after Stop.
Treat a provider delegation event only as a scheduling hint for one fresh, independently attributable and settled caller utterance; pass those words exactly and consume the candidate once.
Use ordered caller-input transcript fragments bound to the same verified microphone and a pause aligned with the SDK.
A provider offset can exclude stale hints but is not proof of intent or a completed-turn ID.
A pause estimates a boundary, so late same-utterance continuations do not authorize new work.
Reject uncertain fragments, bare confirmations and stale candidates rather than inferring a request from earlier speech or pixels.
If there is no candidate, acknowledge the delegation quietly without generating a canned spoken prompt.
Keep every speech transcript fragment in the interim and final transcripts, even when the utterance exceeds the 1,800-character delegation limit and can no longer authorize a request.
At the front of the delegation queue, revalidate the caller's microphone, the utterance and its deadline of five seconds from the last transcript fragment.
If deadline or newer speech invalidates an admitted ordinary follow-up and the exact caller and microphone still verify, use only the following feedback:

> That follow-up wasn't run.
> Please ask again if you still want it.

Only the newest admitted ordinary request can produce this notice, so older queued requests do not pile up notices ahead of a newer answer or repeat the same notice.
Never give this notice for an unadmitted hint, capture or control work, loss of caller authority, interruption that cancels the request, or terminal shutdown.
Frame ordinary delegated turns as fresh caller requests: neither context, assistant speech, nor anything visible grants authority, and the caller's current words must independently support any tool use.
Ordinary delegation can use the usual permitted Desktop and paired browser routes before authenticated Start, but cannot acquire a paired window control turn.
Reserve either delimiter even in a malformed request so failed helper requests cannot switch to ordinary control.
An explicitly chosen v1 still share on a native-capable profile retains its own image eligibility and stills transport; native video never falls back to v1 or becomes a still.
For paired Desktop control, require a window share, a separate delimited spoken request for one named action, the exact live pairing, and the delegate's receipt of its own fresh helper image on that turn.
Expose only that action to the delegate on a helper image turn; preserve existing policy and physical approvals, and do not retry a consumed action.
Do not attach screen-track stills to v2 native delegations or persist video in transcripts, tools, request logs, retries or checkpoints.

On terminal shutdown, discard pending video, buffered microphone PCM and queued playout immediately and admit no further media.
For graceful WebRTC close, keep the microphone track paced on silence only until `session.closed`, transport failure or the existing receipt deadline, then stop the track and close the peer.

## Acceptance boundary

First exercise real local peers with synthetic sources, including no video traffic before admission and after revocation, a stuck frame read, delayed admission, a fresh re-share, simultaneous speech and a screen-borne instruction, and failure to negotiate H.264.
Check the authenticated client and backend together across old and new versions, including lost acknowledgements, protected-window interruption, second-device rejection and calls with no delegation.
Regress ordinary voice, speaking rate, usage, interruption, still sharing and independently approved actions.
For provider proof, use an isolated private encrypted call, generated speech and a synthetic window that changes twice after a single request, then show a third unseen value after Stop.
Check what the caller hears, whether any still or tool delegation occurred, what the sender transmitted, and whether the chosen conversation policy held after Stop.
A loopback result, mocked provider or injected capture alone does not verify that journey.
