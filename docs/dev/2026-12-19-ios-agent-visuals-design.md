# Private iOS screen video in a live call

The caller can show GPT-Live just MindRoom or the entire iOS device without changing the microphone, sharing call keys with another device or granting control.
The broadcast extension must work outside the foreground web view, so a hidden canvas is not the transport.
The human broadcast path adds a MatrixRTC membership, which would change both the private roster and its key recipients.
Instead, preserve the two MatrixRTC members and accept one additional, explicitly bound LiveKit video sender only during the matching grant.

## Wire contract

Advertise `io.mindroom.native_ios_screen` alongside native live video.
Extend the authenticated v2 Start, Ready, Ack and Stop tuple with `source: ios_app` or `source: ios_screen`.
Use a fresh canonical UUIDv4 share ID and derive the additional LiveKit identity as `<caller user ID>:<caller device ID>-ios-<share ID>`.
Require exactly the named `mindroom.screen.v1:<share ID>` screen video and approved SID on that identity.
Keep all microphone, membership, authorization and reply routing bound to the authenticated parent, never the video sender.
Do not enable desktop actions for either iOS source.

Only encrypted iOS Start includes `parent_key_index`, the active caller key index as an integer in 0 through 255.
Use standard HKDF-SHA256 with the raw caller frame key as input, the canonical share ID as UTF-8 salt, `io.mindroom.ios-screen.v1` as UTF-8 info and 32 output bytes.
Install the result for the per-share sender at LiveKit GCM index zero.
Do not put new secrets in consent because durable sync can retain decrypted events.
Plain media retains explicit `media_e2ee: false` and has no key index.

## Verification and rollout

Ship backend acceptance before the capability-gated client.
Check both media modes, exact membership and track binding, late or changed keys, replay, Stop, continued parent speech, lost freshness and refusal of any extra publisher.
Verify generated media on a disposable call, keeping native device approval and background delivery separate from synthetic evidence.
