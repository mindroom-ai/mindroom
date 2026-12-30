> Plugins — Build plugin event sources. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Event sources

A plugin can feed normalized events into MindRoom's reactive trigger pipeline so agents and users can subscribe to them with `triggers_write(action="subscribe_event", source_id=..., ...)` and manage them in the Room Triggers UI (plugin API `1.38`).

Subclass `EventSource` from `mindroom.plugin_api` and register it from your plugin's `lifespan(lifecycle)` using `lifecycle.register_event_source(source)`.
Registration returns an `EventSourceEmitter` that stamps `source_type="external_event"` and `source_id` on emitted events:

```python
# lifecycle.py
from contextlib import asynccontextmanager

from mindroom.plugin_api import EventSource, EventSourceDescriptor, PluginLifecycle


class AlertsEventSource(EventSource):
    source_id = "my-plugin-alerts"
    description = "Incoming operational alerts from my-plugin."
    allowed_kinds = ("fired", "resolved")
    match_fields = ("severity",)
    default_once = False
    default_new_thread = True
    default_thread_key_from_event = True


@asynccontextmanager
async def lifespan(lifecycle: PluginLifecycle):
    emitter = lifecycle.register_event_source(AlertsEventSource())
    lifecycle.process_state["alerts_emitter"] = emitter
    yield
```

HTTP routes in `routes_module` can look up the active emitter for one of the plugin's own registered sources with `event_source_emitter(request, source_id)` from `mindroom.plugin_http`:

```python
# routes.py
from fastapi import APIRouter, Request

from mindroom.plugin_http import event_source_emitter

router = APIRouter()


@router.post("/webhook")
async def receive_alert(request: Request) -> dict[str, int]:
    # Verify the incoming provider signature or shared secret before emitting.
    verify_provider_signature(request)
    payload = await request.json()
    emitter = event_source_emitter(request, "my-plugin-alerts")
    enqueued = await emitter.emit(
        kind=payload["kind"],
        event_id=payload["id"],
        title=payload.get("title"),
        text=payload.get("body"),
        thread_key=payload.get("incident_id"),
        data={"severity": payload.get("severity", "info")},
    )
    return {"enqueued": enqueued}
```

Key contracts:

- **Namespace:** A plugin's `source_id` must match `^[A-Za-z0-9_-]{1,64}$` and equal the plugin's `name` or start with `<name>_` or `<name>-`. Collisions with built-in sources, YAML `triggers.event_sources`, or other plugins raise `ValueError`.
- **Reload safety:** Registrations are token-fenced. During hot reload, the new lifespan atomically replaces the plugin's registration; when the old lifespan exits, its teardown leaves the replacement intact, and any call to the old `EventSourceEmitter.emit(...)` fails closed with `EventSourceInactiveError`.
- **Access control & hooks on `EventSource`:** Override `describe_for_user(ctx) -> EventSourceDescriptor | None` to restrict which users can discover or subscribe to your source (returning `None` hides the source; otherwise any user with the `triggers` tool can subscribe). Always authenticate incoming webhook requests in your route before calling `event_source_emitter(...).emit(...)`. You can also override `validate_subscription(ctx, *, kind, match, existing_binding=None) -> ValidatedSubscription`, `matches_rule(rule, event, *, audience=None, has_thread_binding=False) -> bool`, `dry_run_audience(rule)`, `check_delivery_access(ctx, *, rule, event=None) -> EventSourceAccessDenial | None`, and `check_history_access(ctx, *, rule, event=None)` for per-user discovery, OAuth or room-privacy checks, ephemeral audience filtering, and private history gating. `EventSourceDescriptor.private_room_only` controls core listing visibility for non-owners, while plugins must enforce room and user access inside `validate_subscription`, `check_delivery_access` (returning `EventSourceAccessDenial`), and `check_history_access`. Returning `EventSourceAccessDenial(reason=..., retry=True)` retries the firing later, whereas `retry=False` (the default) skips it permanently.

### Wake-message limits

When MindRoom renders `<untrusted_event_data>` in a reactive wake message, it limits `title`, `summary`, and `text` to 8,000 characters each.
Longer values keep the first 8,000 characters followed by `[... <N> characters truncated ...]`, where `<N>` is the number omitted.

The same 8,000-character limit applies to the unindented JSON serialization of `data`.
If that JSON exceeds the limit, `data` becomes a string containing the first 8,000 characters of the JSON and the same truncation marker, so putting a long document in `data` does not preserve it verbatim.

When cheap triage (`triage_instructions`) is enabled, it evaluates a smaller excerpt: up to 2,000 UTF-8 bytes each for `title`, `summary`, `text`, and the unindented JSON serialization of `data`, and up to 10,000 UTF-8 bytes for the full pretty-printed payload inside `<untrusted_event_data>`.

If your agent needs a long document verbatim (such as an email or incident report), give it a separate way to read the original.
For example, emit an identifier or summary and let the agent retrieve the full document through a plugin tool or an external reference.

### Delivery receipts

`await emitter.delivery_receipts(owner_user_id=..., event_id=..., dedupe_key=..., trigger_id=..., room_id=...)` reconciles an emitted event against the retained firings for one owner and the emitter's source; `emit` itself returns only the number enqueued.
Provide `event_id`, `dedupe_key`, or both (both must match when supplied); optional `trigger_id` and `room_id` narrow the results.
When a custom dedupe key coalesces later events, looking up that key returns the originally enqueued event ID.
In an HTTP route, use `await event_source_delivery_receipts(request, user, source_id, ...)` from `mindroom.plugin_http` with the `ClientUser` returned by `require_client_user` or another authenticated dependency, not an owner ID supplied by the caller.
The HTTP helper answers 400 if neither `event_id` nor `dedupe_key` is supplied or if any supplied filter is blank or not a string.

`EventSourceDeliveryReceipts` reports `outcome="found"` with all matches, or `"unknown"` with no receipts; `"unknown"` is not proof that delivery failed or never happened.
Each `EventSourceDeliveryReceipt` contains the trigger, room, source event and dedupe IDs, timestamps, and firing status, but no event payload or trigger settings.
Its state is `pending` (queued or claimed), `delivered` (with a Matrix event ID), or `not_delivered`.
A `delivered` receipt confirms delivery of the rendered wake message, including any truncation applied at dispatch (see [wake-message limits](#wake-message-limits)).
A `not_delivered` receipt means MindRoom reached a terminal firing status (`triaged_no`, `failed`, or `skipped`) without recording a Matrix delivery, but the homeserver may still have accepted the send if its acknowledgment was lost before retries ran out or the rule expired.
Finished firings are eligible for pruning 30 days after their last update (`retention_seconds`); disabling or expiring a trigger does not erase its receipts, but deleting it does.
The lookup remains available while reactive delivery is disabled and does not recheck live delivery or payload access.
An inactive emitter raises `EventSourceInactiveError`, and an unavailable ledger raises `EventSourceReceiptReadError`; the HTTP helper answers 503 for either rather than reporting `"unknown"`.

### Idempotent notices

`await emitter.deliver_notice(owner_user_id=..., room_id=..., event_id=..., text=..., thread_id=None, content=None)` posts a plain-text `m.notice` and returns its Matrix event ID.
It uses the room's neutral MindRoom poster, including in encrypted rooms, and does not mention anyone or wake an agent.
It does not require a trigger subscription or enabled reactive triggers.
Optional `content` adds strict JSON metadata under namespaced keys, subject to the same Matrix, MindRoom, and other-plugin key restrictions as `RoomMessenger.notice`.
Metadata numbers must be integers from `-(2**53 - 1)` to `2**53 - 1`, including inside nested objects and arrays.
The text and metadata must fit in one Matrix event, including any room encryption overhead.
MindRoom does not upload an attachment or truncate an oversized notice.

The plugin owns enrollment and authorization: authenticate the incoming event and resolve the owner and destination from trusted enrollment, not from untrusted request data.
In a plugin route, obtain the emitter with `event_source_emitter(request, source_id)`.
`deliver_notice` does not call `check_delivery_access` or any subscription hook. Before each send or pending replay, MindRoom checks that the owner is a human who is still joined to the room.

Choose one stable `event_id` per logical notice.
The key is scoped to the source, its registering plugin (or built-in scope), the owner (including equivalent requester IDs), and the resolved room.
Retry with the same text, thread and extra content. A delivered key returns its saved Matrix event ID without contacting Matrix. A pending key reuses the frozen payload and the same Matrix transaction ID, sender and device.
This recovers an acceptance lost before the local receipt was written, without a second visible notice while the homeserver still recognizes the transaction ID.
If that sender or device is unavailable, delivery fails closed rather than switching accounts or devices.
If the room becomes encrypted while a plaintext delivery is pending, retrying fails closed and the receipt stays pending rather than risking a duplicate.
If the homeserver accepts a notice but the owner leaves the room before the receipt is recorded, retrying raises `owner_not_joined` (`retry=False`) and the receipt stays `pending`.

`await emitter.notice_receipt(owner_user_id=..., room_id=..., event_id=...)` reads one payload-free `EventSourceNoticeReceipt`: `pending` (delivery not yet confirmed), `delivered` (with the Matrix event ID), or `unknown` (no retained row, not proof that no notice was sent).
Delivered receipts become eligible for pruning 30 days after confirmation (`retention_seconds`). Pending rows survive pruning, but the homeserver's transaction replay window can be shorter; reconcile promptly rather than assuming an indefinite exactly-once guarantee.

Both methods raise `ValueError` for invalid arguments and `EventSourceInactiveError` if the emitter was revoked. An unreadable receipt ledger raises `EventSourceReceiptReadError`, not `unknown`.
Delivery refusals raise `EventSourceNoticeError` with `retry=False` and reason `owner_not_human`, `owner_not_joined`, `payload_conflict`, or `payload_too_large`.
For `payload_too_large`, a local inline size rejection creates no reservation, while a homeserver `M_TOO_LARGE` rejection leaves the notice `pending`.
Operational failures use the same exception with `retry=True` and reason `poster_unavailable`, `pinned_sender_unavailable`, `room_state_unreadable`, `store_unavailable`, or `send_failed`. Retry using the original key and payload.

On cold startup, plugin lifespans start before bots are created, and startup and reload holds close admission to new work.
A lifespan can read `notice_receipt(...)` before `yield` to reconcile, but should defer `deliver_notice(...)` to background work that retries once a poster is available and admission is open.
During reload, an in-flight send from the previous emitter can also cause `send_failed` until it settles.
