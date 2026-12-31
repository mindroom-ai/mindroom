---
icon: lucide/message-square
---

# Matrix Integration

This page records the Matrix contracts that MindRoom's code does not make obvious: one identity invariant, the custom key namespace, the room-level reply relation, the conversation-notice marker, and the room accounts list and model-selection wire protocol that external clients implement.
User-facing Matrix behavior is on [Matrix Integration](../matrix.md), event-journal decisions and homeserver behaviour are on [Matrix Event-Journal Contracts](matrix-event-journal-contracts.md), and invites and delivery epochs are on [Bot Runtime](bot-runtime.md#durable-dispatch-boundary).

## Identity Invariant

Code must resolve an entity's Matrix ID through the persisted identity registry, keyed by configured alias, and never derive it from the requested localpart, because the actual account can differ (see [Agent Users](../matrix.md#agent-users)).

## Custom Key Namespace

New custom Matrix event types, state event types, and content keys use the `io.mindroom.*` namespace.
Existing names under other prefixes, such as the `com.mindroom.*` keys, `org.mindroom.personal_room`, and `chat.mindroom.call_failure`, keep their names and are never migrated, because events already in room history, MindRoom Chat, and documented procedures use those names.

## Room-Level Reply Relation

A reply outside a thread, such as every reply in `thread_mode: room`, names its source as `m.relates_to: {"io.mindroom.in_reply_to": {"event_id": "<source>"}}` instead of `m.in_reply_to`, because clients render `m.in_reply_to` as a quote of the source above the answer.
The link stays inside `m.relates_to` rather than in a top-level content key because every path that handles an event's relation already carries or drops that object whole: nio copies it into the cleartext of an encrypted event, and long-message previews and segments, attachment-backed content, queued edits, and the room-level relation strip in dispatch treat it as one unit.
A top-level key would need its own handling in each of those paths, and the reply would stop counting as a relation, so it would become eligible as a thread root.
Clients, bridges, and homeservers treat a relation with neither `rel_type` nor `m.in_reply_to` as no relation, so the reply shows as a plain message.

## Conversation Notices

A notice that asks its reader to reply in its thread, such as a contact request asking its owner to accept or decline, carries `"io.mindroom.conversation": true` in its content, and in the `m.new_content` of any edit to it.
MindRoom Chat lists an agent's notice as a conversation, and lets it make its room unread, only when the notice carries this key or its thread has replies, so an unmarked notice that asks for a reply would leave its room looking read.
Informational notices stay unmarked.

## Room Accounts List

A room's steward, the MindRoom account with the highest power level there, triggers roster reconciliation at startup, after every config reload, and when one of its installation's accounts joins or leaves the room.
The account named by the `io.mindroom.router` binding normally publishes the roster, so clients can recognize agents and teams whose user names do not start with `mindroom_`.
The `io.mindroom.accounts` state event uses the publisher's own user ID as its state key and lists the sorted user IDs of the installation's joined owner, agent, and team accounts:

```json
{"accounts":["@alice.mind:example.org","@mindroom_research:example.org","@mindroom_router:example.org"],"owner_user_id":"@mindroom_router:example.org"}
```

The optional `owner_user_id` names the installation's owner account when it appears in `accounts`, regardless of which account publishes the roster, and is omitted when the owner is not joined.
For a state key that starts with `@`, Matrix requires the key to match the sender's user ID, but a permitted sender can also use a key without that prefix.
MindRoom Chat trusts only a roster whose sender and state key both match the account named in a trusted `io.mindroom.router` binding.
When no bound account is eligible, the steward publishes under its own key.
If the selected writer's roster read or roster write is forbidden, reconciliation stops without retrying or writing under another key.
A failed member read retries.
Each MindRoom installation in a room has its own steward, which reconciles only its own accounts.
The publisher can send the event only where the room's power levels allow it, which the rooms MindRoom creates do; managed rooms regain that power level at every startup, personal rooms regain it at startup while their owner is still in an onboarding room, other rooms keep the power levels they were created with, and a client that creates rooms should give the type power level 0 too.

## Model Selection Protocol

See [Model Overrides in Chat](../configuration/models.md#model-overrides-in-chat).

Discovery uses Olm-encrypted to-device events, including for unencrypted rooms, so it needs no room-state advertisement, state permissions, or external endpoint.
One MindRoom account per room answers discovery on its own device: the owner account where it is joined, else the joined agent or team with the lowest Matrix ID.
A room without the owner account therefore has a catalog, and a client sees one runtime per room.
The answering account authenticates the actual requesting device and requires the requester and itself to be currently joined, plus at least one configured, joined agent the requester may address.
An included thread must be a readable, unredacted root in that room, whether or not it is encrypted.
Replies go only to the authenticated device, and sending a catalog never verifies a previously untrusted device.
Blocked devices, malformed requests, and unauthorized room or thread scopes receive no response.

Send type `io.mindroom.models.request` with exact content:

```json
{"version":1,"request_id":"random-uuid","room_id":"!room:example.org","thread_id":"$root"}
```

Omit `thread_id` for room capability discovery; `null` is invalid.
Request IDs allow up to 128 characters; room/thread IDs allow up to 1024.
Do not add claimed sender or device fields.

The private reply type is `io.mindroom.models.response`:

```json
{
  "version": 1,
  "request_id": "random-uuid",
  "room_id": "!room:example.org",
  "thread_id": "$root",
  "capabilities": ["model_selection", "thread_model_on_root"],
  "agent_user_ids": ["@mindroom_helper:example.org"],
  "catalog_revision": "sha256-of-published-entries",
  "models": [{"key":"fast","display_name":"Quick helper","provider":"openai","id":"gpt-6.3-astra","icon_url":"mxc://example.org/image","reasoning_levels":["low","high"],"reasoning_default":"low"}],
  "selection": {"override":"fast","reasoning":"high","inherited":[{"entity":"helper","user_id":"@mindroom_helper:example.org","model":"fast","source":"agent"}]}
}
```

The response omits `thread_id` when the request did.
`selection.override` is always present and names a thread override only when every requester-visible joined responder has the same override and its key is in `models`.
Otherwise it is `null`, including after a policy change makes a saved shared override unselectable.
`inherited` lists requester-visible responding entities with their room-level model, ignoring thread overrides.
Each `inherited[].user_id` is that agent's or team's own Matrix account, and each `inherited[].source` names what chose that model: `room` for the room's `model` setting, `room_config` for the room's authored `room_models` entry, or `agent` for the entity's own configured model.
`reasoning_levels` and `reasoning_default` appear only on models with [reasoning levels](../configuration/models.md#reasoning-levels).
Each `inherited[].model` can name a model that is not selectable for the whole group and therefore absent from `models`.
When the chosen reference is `key@level`, a `reasoning` field beside `selection.override` or `inherited[].model` carries the level, and it is absent otherwise.
This explains what resetting the thread will use, including different defaults across agents and teams.

Each request reads current config.
`models` contains only the aliases allowed for chat across the requester-visible joined responders, sorted by stable key.
The SHA-256 revision covers only published entries, including labels and resolved Matrix icons.
Display names may repeat and fall back to the key.
Icons use Matrix `mxc://` URIs only; other local icon rules are on the [model configuration page](../configuration/models.md).

The answering account stops processing a request after 12 seconds, but a response already handed to nio is not retracted.
Admission caps queued/in-flight requests at eight, and at four per Matrix user across all of that user's devices, and accepts at most eight fresh requests per user in 12 seconds; concurrent duplicate requests share the active request.
Discovery checks the thread root, if provided, then reads joined membership once, not counting retries.
Both checks must succeed before discovery can upload local icons.
Before handing the response to nio, the answering account rechecks the config, its room poster role, and the requesting device without another network call.
Losing room access, responder permission or the thread root after those reads does not retract that one already-authorized catalog; model changes are authorized separately.
Clients must independently enforce current joined-agent eligibility and discard expired responses.

Clients register their response listener before sending, correlate request, room, thread, and actual authenticated runtime device, and independently check returned agent membership.
Candidate runtime accounts are hints; clients require an owner-signed runtime device.
Multiple runtime devices remain separate choices.
Refresh on picker opening; expire requests after 12 seconds and discard late results.

### Model Choice on a New Thread

A catalog advertising `thread_model_on_root` supports an optional pick on the requester's own opening `m.room.message`, including a media upload:

```json
{"io.mindroom.thread_model":{"version":1,"runtime_user_id":"@mindroom_helper:example.org","runtime_device_id":"DEVICE","model":"fast@high"}}
```

Use the account and device that answered authenticated discovery for `runtime_user_id` and `runtime_device_id`, and a catalog key or `key@level` for `model`.
The device must still be running in this runtime, but it need not still be the room's elected catalog poster.
The values must be nonempty, unpadded strings: up to 255 characters for the device ID and 1024 each for the account ID and model.
Omit the key to inherit the defaults; it is not a room-wide setting or a separate event.
For a coalesced opening turn, the latest direct source from the requester carrying the key supplies the choice.
Edits and runtime relays cannot supply or replace a choice.
The resolved thread root must be among that turn's source events and no more than seven days old, so ordinary replies and old replays cannot seed it.
A root timestamp more than five minutes in the future is ignored.
An opening pick uses the same sender rule as `!model`, including reply-authorized bridge accounts.
At opening, the pick must be allowed for chat by every joined responder the sender may address.
This check does not predict ad hoc teams: a team formed for the opening reply still checks the model against the tags all its members allow.
The pick applies to each responder the sender may address that is allowed to use the model and does not already have an explicit choice, even if that responder is not joined.
For those responders, the pick takes precedence over fork inheritance.
The opening pick is stored before `message:received` hooks, so a hook can suppress the reply without discarding the pick.
A handled `!model` set or reset consumes the opening pick for the entire thread, even if the reset found no override to remove.
While the thread's bounded record is retained, later handling does not reapply the pick, even after a reset or expanded access.
Known limit: more than 1,000 thread model records within the seven-day window can evict a consumed marker and let a still-eligible pick apply again on replay.
A `!model reset` handled before a fork's first turn does not stop that turn from inheriting the parent's models.
The pick applies when the opening turn is prepared, not when the opening event arrives: a reply in the new thread that an agent handles before that (for example while a voice opener is still being transcribed, or while all root-preparation slots are busy) uses the inherited model.
The opening reply and later replies can use the stored pick when their responder policy permits it.
If the runtime cannot save an opening pick, it logs a warning and the reply uses the inherited model without a separate acknowledgement.
Invalid, unauthorized, or policy-disallowed picks are ignored without an acknowledgement, and the reply uses the inherited model.
The key has the same visibility as the message it travels in.

### Thread Changes and Acknowledgements

Mutations use the ordinary `m.room.message` / `m.text` path with readable body `!model fast` or `!model reset`, carrying this additional content:

```json
{"io.mindroom.model_selection":{"version":1,"runtime_user_id":"@mindroom_router:example.org","runtime_device_id":"ROUTER_DEVICE","operation":"set","model":"fast"}}
```

`operation` is `set` or `reset`; reset omits `model`.
`model` is a catalog key or `key@level` for one of the key's `reasoning_levels`, and the result's `override` echoes it as sent.
Explicit set permits keys such as `default`, `reset`, or `list`.
The required runtime device ID comes from authenticated discovery, routes the command to the account that answered that discovery, and grants no authority.
Actual room and canonical thread come from Matrix event routing.
Malformed structured metadata is rejected without falling back to text parsing; unrelated runtime users/devices ignore targeted commands.
Existing authorization, command policy, and durable deduplication still apply.
A submitted key is checked against current scope and chat policy before it is saved, even if an older catalog offered it.

The normal command reply carries the persisted result alongside readable text:

```json
{"io.mindroom.model_selection_result":{"version":1,"command_event_id":"$command","room_id":"!room:example.org","thread_id":"$root","runtime_user_id":"@mindroom_router:example.org","runtime_device_id":"ROUTER_DEVICE","operation":"set","model":"fast","status":"applied","override":"fast"}}
```

Applied reset omits `model` and has `override:null`.
Rejection has `status:"rejected"`, no `override`, and may include a readable `error`.
The reply to a typed `!model <key>` or `!model reset` that was applied carries the same result, with the answering account's own Matrix ID and device as `runtime_user_id` and `runtime_device_id`, so a client can pair any applied change with its command event and show both as one line.
A typed listing or refusal, and a typed reset that found no override to remove, carry no result and stay ordinary text.
The picker's own reset is acknowledged as applied either way, since its result answers the operation.
The result is room-visible, so it names only what the command itself named: the selected key and level.
It must never carry a previous model, an inherited default, a display name, or which agents changed, because those come from the requester-scoped discovery reply and other room members may not be allowed to see them.
Clients therefore show a change's new model only, and cannot show the model it replaced.
Uncertain crash recovery may omit result metadata; clients refresh after timeout rather than infer success from sending.
Accept an acknowledgement only for the client's current pending command event, exact room/thread, runtime user/device, operation, and model.
Encrypted events additionally authenticate the sender device.
In plaintext rooms, Matrix authenticates the sender account; device metadata only correlates the result.
Serialize pending changes per runtime/thread and prevent earlier discovery results from replacing later confirmed changes.
Other clients and text commands become visible on refresh; there is no global selection revision.
