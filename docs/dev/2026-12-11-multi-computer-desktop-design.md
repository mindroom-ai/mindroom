# Multi-computer Desktop (Option A)

Desktop pairing belongs to the **requester and agent**, not the room, worker,
or dashboard. A requester can pair multiple helpers with one agent, but there
is no saved default computer. A call without `computer` selects the sole row
only; with multiple rows it fails with `computer_required` and lists choices.

## Roster and writes

The primary's `desktop` credential retains `REQUESTER_AGENT` placement under
`primary_runtime_scoped_credentials/`. The v2 document has `v: 2`,
`legacy_untargeted_ok`, and `devices`. Each row contains the exact Matrix user
ID, device ID, pinned Ed25519 key, an opaque `pairing_ref`, and pairing/update
timestamps (milliseconds). Display label, hostname, platform, and a timeout
override are optional. The identity key is the case-sensitive pair of Matrix
user and device IDs. Duplicate identities, duplicate refs, mixed formats and
invalid versions or rows invalidate the entire document.
Duplicate JSON members are rejected before decoding can hide conflicting roster data.

Legacy settings-only documents remain unpaired and supply their saved timeout to the first pairing.
Legacy flat pins are readable without a write. Their reference is derived from
the identity, not its key, and unknown legacy timestamps are represented by
zero. The first mutation writes only v2. Pairing a different identity appends;
re-pairing refreshes the pin and ref in place and preserves the original timestamp
and alias unless explicitly changed. `/desktop rotate` binds the setup token to
the chosen ref and replaces only that generation; a stale ref or an already
paired replacement identity is refused.
A different Matrix identity does not inherit the retired device’s hostname or platform, so the old hostname cannot target it by default.
`rename` changes only display metadata.

Each mutation uses the same separate `.lock` inode beside the primary-owned
credential (never in a workspace). It covers reading the current state, checking
exact targets, and publishing through the credential store's atomic replacement.
Confirmation validates and consumes its SQLite token under that lock just before
publishing. SQLite and the file are not a distributed transaction: if publication
fails after token consumption, the old file stays intact and the requester starts
setup again. No Matrix or network I/O is performed under the roster lock.
Dashboard credential writes, API-key writes, deletes, and copies into `desktop`
are blocked; ordinary read/list behavior is unchanged.

## Selectors and receipts

All Desktop, shell, desktop Browser, and `/desktop` targeting shares one
resolver: exact `pair:<ref>`, then exact case-sensitive device ID, then
case-insensitive whole label or whole hostname (including its short name).
Ambiguous and explicit missing or blank selectors never fall back. Listing is
local and never contacts a helper; `status` in `desktop_read` is a live request.
Desktop Browser can still use a configured standalone YAML pin when the scoped document is absent or contains only valid legacy settings.
An empty tombstone, unreadable or invalid document, or failed scoped selection never falls back to that pin.
Desktop and desktop-Browser replies identify the chosen computer with the
canonical selector, and recovery calls use that same selector. Shell reports it
in metadata and errors, not in the stdout/stderr streams or saved output bytes.
Sequence streams are independent for each exact Matrix pin.
A shell approval presents and binds the exact `pair:<ref>` before it is granted; approval rules still evaluate the supplied arguments. Renaming a computer cannot redirect an approval, and removing or replacing its pairing requires a new call and approval.
A managed Desktop shell job records the selected pairing generation before sending its first request, so removing or replacing that computer cancels its work without affecting jobs on other computers.

## Olm compatibility

`setup_offer.v1` adds `multi_computer: true`. `pairing_claim.v1` (payload v2)
accepts optional hostname, platform, and label (and the helper can include its
local display name). `pairing_confirm.v1` adds a
user-chosen alias and fallback device metadata for older helpers. All other
pairing fields, token binding, sender authentication, and replies are unchanged.
The requester-scoped RPCs are:

- `computers_request.v1` → `computers_result.v1` (public summaries, never keys).
- `disconnect_request.v2` → `disconnect_confirmed.v2` (exact `device_id` +
  `pairing_ref`, no effect on an old server that only knows the v1 event type).
- `device_update_request.v1` → `device_update_confirmed.v1` (same exact target,
  explicit label or null to clear).

A legacy client may use untargeted `disconnect_request.v1` only while the scope
has a single never-replaced pairing and `legacy_untargeted_ok` is true. Adding a
second computer, replacing a pairing, or removing a device disables it
permanently. Removing the last device leaves an empty v2 tombstone with the flag
false: the tool and revocation admission see **no pairing**, and re-pairing cannot
restore untargeted disconnect.
