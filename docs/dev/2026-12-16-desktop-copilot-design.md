# Desktop and private screen assistance: authority and integration decisions

The goals are to see the right display, act on exactly what was observed, let the person take over, point without stealing focus, and give a live voice agent temporary visual context.
The Mac, not the call, remains the authority for every effect.

## Displays and input

A saved permission for `primary-screen` does not authorize sharing an external monitor.
Keep it primary-only outside an active whole-computer grant; only that broader grant permits the multi-display overview and secondary targets.
Check this boundary again when returning an observation (including cached receipts) and when dispatching input.
A layout digest is not an authorization token.

Bind coordinates when observing, not when clicking: the selected display, global logical bounds, topology and image's active rectangle describe one immutable mapping in both the native state store and bridge observation.
An overview click must map from the actual main pane of the returned image, never from the entire image or a thumbnail.
Reject gaps, ambiguous mappings and stale observations, including either endpoint and all intermediate points of a drag.
Keep full-window app targeting and its existing single-display limit.

One passive event tap supplies emergency Escape and activity, never keystroke history.
Foreground operations wait only before the first effect, with a bounded, interruptible budget; revalidate the original grant, lock, target, geometry and deadline afterwards.
An unsafe focus change calls for a fresh observation, not delayed typing into another app.
Mid-gesture interruption must release at the last delivered position and report partial or uncertain effects honestly.
Background PID routes skip physical quiet periods, not Escape, app checks or revocation.
A path sampler must visit every distinct corner even on a short drag; do not interpret a waypoint as a separately authorized gesture.
Symbolic shortcuts are a closed computer-only operation, not arbitrary keycodes or permission to guess a shortcut from a sparse table.

## Local presentation and consent

The helper translates declarative shapes using the same validated target as input.
The native HUD has no independent remote authority, accepts bounded plain text and vector commands, and reports its window IDs to the host for capture exclusion.
Use the existing account slots; an annotation ID is not authority to erase another controller's annotations.
Clear on loss of authority, including while no command is running.

A local confirmation is additional consent for one exact command, never a replacement for policy or configured Matrix approval.
The existing GUI confirmation tiers are instructions to the model, not an executable local approval service.
Use the device-wide approval interlock before entering synthetic input, a helper-generated request ID and summary, local positive user action, and a deadline bounded by the command.
Do not approve on global Tab: it also belongs to the foreground application.
Timeout, Escape, lost host, changed grant, changed destination or unavailable presentation denies the gated action; there is no implicit fallback.

## Screen and voice

Ordinary calls already support screen sharing, including unencrypted calls.
Publishing that unfiltered capture to an agent, or subscribing to every existing screen share, would silently expand consent.
Use an explicitly selected, protected macOS source in an invite-only one-to-one agent call, without system audio or automatic resumption.
The Olm `io.mindroom.screen_share.v1` Start and Stop have exactly `v`, `room_id`, `device_id`, `share_id`, `track_sid` and `active` for E2EE, or exactly those fields plus `media_e2ee: false` for media without E2EE.
Require agreement with the call room, original session and LiveKit publications; missing keys never select the latter mode.
Keep this choice out of the acknowledgement and paired helper handshake because neither negotiates media.
Without media E2EE the SFU can read or change sound and pixels, but it must never gain the ability to forge a desktop command, reply or cancellation.
Only verified content may reach the encoder; a periodic frontmost-app poll alone is insufficient.
Blank or stop if lock, visible protected windows, source identity, permission or capture filtering cannot be verified.
Keep the local Stop control independent of desktop control and voice hangup.

Use the existing live audio process, not a second room or a competing subscription manager.
Keep only a bounded latest frame, invalidate on loss of attribution or membership even during voice grace, and give it only to the current authorized speaker's turn.
Do not put images in persistent attachments, provider request dumps, retry history, checkpoints, logs or call transcripts.
Screen text is untrusted data, not instructions or consent.
Use only verified SDK image interfaces; a provider with no live image input delegates vision rather than inventing a capability.

## Live control

A caller's Chat device, paired desktop helper and agent device are distinct identities.
Use the pinned device channel to bind a fresh, short-lived session to the call and share, not to send a persistent bearer secret.
The renderer, SFU and audio process can relay opaque authenticated packets; none decides what may execute.
Authenticate replies and cancellation too, reject replay before awaiting work, and never resend an uncertain command via another transport.
A received video frame, perceptual hash or remote clock alone cannot prove that coordinates are still actionable.
Require a fresh helper-bound observation with a local monotonic expiry and scope, mapped to the selected source and exact turn.
Reuse the ordinary bridge's command validation, serialization, input guards and progress semantics without journaling live frames or recovering live actions after a restart.
Voice interruption fences pending desktop actions and dismisses their prompts; revocation, takeover or Escape does not hang up the call.
Do not add a second SFU grant cache without evidence: Chat already starts acquisition during join.

## Evidence required

Verify geometry and motion with injected displays and event sources, then test the real protocol across tool, bridge and provider, including partial batches and interlock cancellation.
Exercise Swift decoding, coordinate transforms, window lifetimes, host failure and the Electron supervisor with synthetic fixtures.
Use synthetic frames to verify encryption admission, loss of consent, privacy blanking, omission on ambiguity, bounded IPC, absence from storage, replay rejection and barge-in through the integrated call and bridge.
Keep platform imports lazy and run graph, generation, type and platform checks on the integrated changes.
