# Multi-computer Desktop (Option A)

Desktop pairing belongs to the **requester and agent**, not the room, worker, or dashboard.
A requester can pair multiple helpers with one agent, but there is no saved default computer.
A call without `computer` selects the sole row only; with multiple rows it fails with `computer_required` and lists choices.

## Roster and writes

The primary's `desktop` credential retains `REQUESTER_AGENT` placement under `private_oauth/`.
The v2 document has `v: 2`, `legacy_untargeted_ok`, and `devices`.
Each row contains the exact Matrix user ID, device ID, pinned Ed25519 key, an opaque `pairing_ref`, and pairing/update timestamps (milliseconds).
Display label, hostname, platform, and a timeout override are optional.
The identity key is the case-sensitive pair of Matrix user and device IDs.
Duplicate identities, duplicate refs, mixed formats and invalid versions or rows invalidate the entire document.
Duplicate JSON members are rejected before decoding can hide conflicting roster data.

Legacy documents without a complete pin remain unpaired and supply their saved timeout to the first pairing.
Legacy flat pins are readable without a write.
Their reference is derived from the identity, not its key, and unknown legacy timestamps are represented by zero.
The first mutation writes only v2.
Pairing a different identity appends; re-pairing refreshes the pin and ref in place and preserves the original timestamp and alias unless explicitly changed.
`/desktop rotate` binds the setup token to the chosen ref and replaces only that generation; a stale ref or an already paired replacement identity is refused.
A different Matrix identity does not inherit the retired device’s hostname or platform, so the old hostname cannot target it by default.
`rename` changes only display metadata.

Each mutation uses the same separate `.lock` inode beside the primary-owned credential (never in a workspace).
It covers reading the current state, checking exact targets, and publishing through the credential store's atomic replacement.
Confirmation validates and consumes its SQLite token under that lock just before publishing.
SQLite and the file are not a distributed transaction: if publication fails after token consumption, the old file stays intact and the requester starts setup again.
No Matrix or network I/O is performed under the roster lock.
Dashboard credential writes, API-key writes, deletes, and copies into `desktop` are blocked; ordinary read/list behavior is unchanged.

## Selectors and receipts

All Desktop, shell, desktop Browser, and `/desktop` targeting shares one resolver: `pair:<ref>` matches only the exact reference, while a bare selector matches a case-sensitive device ID or a case-insensitive whole label, hostname, or short hostname.
Bare selectors that match different computers across fields are ambiguous; ambiguous, missing, or blank explicit selectors never fall back.
Listing is local and never contacts a helper; `status` in `desktop_read` is a live request.
Desktop Browser can still use a configured standalone YAML pin when the scoped document is absent or is a valid legacy document without a complete pin.
An empty tombstone, unreadable or invalid document, or failed scoped selection never falls back to that pin.
Desktop and desktop-Browser replies identify the chosen computer with the canonical selector, and recovery calls use that same selector.
Shell reports it in metadata and errors, not in the stdout/stderr streams or saved output bytes.
In V1, Matrix-level timed approval grants are intentionally unavailable for paired-computer calls (`desktop_read`, `desktop_control`, `run_desktop_shell`, and desktop-targeted `browser_*`).
This prevents a timed grant from carrying over to a different computer or a rotated pairing.
Local per-controller shell approvals on each paired Mac are unchanged.

Sequence streams are independent for each exact Matrix pin.
A managed Desktop shell job records the selected pairing generation before sending its first request, so removing or replacing that computer cancels its work without affecting jobs on other computers.

## Olm compatibility

`setup_offer.v1` advertises `multi_computer: true`.
`pairing_claim.v1` (payload v2) accepts optional hostname, platform, and label.
`pairing_confirm.v1` adds a user-chosen alias, fallback device metadata for older helpers, and optional `multi_computer: true` to opt into additive pairing and targeted disconnect.
All other pairing fields, token binding, sender authentication, and replies are unchanged.
The requester-scoped RPCs are:

- `computers_request.v1` → `computers_result.v1` (public summaries, never keys).
- `disconnect_request.v2` → `disconnect_confirmed.v2` (exact `device_id` + `pairing_ref`, no effect on an old server that only knows the v1 event type).
- `device_update_request.v1` → `device_update_confirmed.v1` (same exact target, explicit label or null to clear).

A legacy client may use untargeted `disconnect_request.v1` while the scope has a single pairing and `legacy_untargeted_ok` is true.
As on `main`, a `pairing_confirm.v1` without `multi_computer: true` can replace the sole legacy row even if it was paired via the CLI or helper, preserving untargeted disconnect without overwriting a roster that has opted into multi-computer mode.
Explicit rotation of the sole legacy row also preserves untargeted disconnect unless the client opts into multi-computer mode.
Adding a different computer or removing a pairing disables untargeted disconnect for the remaining roster.
Removing the last device leaves an empty v2 tombstone with the flag false: the tool and revocation admission see **no pairing**.
An untargeted disconnect of an empty roster succeeds without changing it, and the first pairing onto an empty roster enables untargeted disconnect again unless the confirmation opts into multi-computer mode.
