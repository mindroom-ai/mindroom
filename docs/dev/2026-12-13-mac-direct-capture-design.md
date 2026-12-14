# Mac direct capture check

**Goal.** Give someone enabling Mac GUI access a chance to respond to a macOS prompt while present.
Core Graphics preflight and Accessibility trust do not exercise the helper's ScreenCaptureKit path, and even a successful check cannot promise that a later capture will not prompt.

**Tradeoff.** Use the signed desktop helper's existing shareable-content query instead of a separate process, a test frame, or automatic probes.
The check is optional and creates no stored readiness or permission state; launch and status polling never run it.

**Local protocol.** On macOS 14 or later, native stdio status advertises optional `device.permissions.direct_capture_check_supported: true` based on platform/version alone.
The local, device-scoped `check_direct_capture` action accepts only `parameters: {}` and returns `{}` on success or a fixed safe native error, including on timeout.
It requires Accessibility trust and Screen Recording preflight, does not request either permission, and is not an agent action.
The bounded query runs without holding up setup, status, revoke, or shutdown.

**Privacy.** Discard the shareable-content result without reading, logging, saving, or returning window, app, or display metadata.
The check does not create a capture filter, read pixels or audio, fall back, or retry.

**Delivery.** Release the helper first, then pin a released helper in Chat before enabling the optional gesture-gated action there.
Older helpers omit the capability.

**Test plan.** Run focused Linux tests with synthetic frameworks and permissions for strict arguments, inert polling, preflight, success without capture or metadata, redacted errors, timeout, and lifecycle independence.
Actual prompt timing is OS-dependent and would require separate human testing on an authorized Mac.
