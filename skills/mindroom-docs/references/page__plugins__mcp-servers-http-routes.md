> Plugins — MCP servers & HTTP routes. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## MCP servers

Configure MCP servers under `mcp_servers:` in `config.yaml` as described in [MCP](https://docs.mindroom.chat/mcp/).

## HTTP routes

A plugin serves HTTP routes from the module its manifest names as `routes_module`, which must define a module-level `router`, a FastAPI `APIRouter`.
MindRoom serves that router under `/api/plugins/<name>/` on its API, where `<name>` is the manifest `name`, so this route answers `GET /api/plugins/my-plugin/rooms/<room_id>/hello`:

```python
# routes.py
from typing import Annotated

from fastapi import APIRouter, Depends

from mindroom.plugin_http import ClientUser, require_room_member

router = APIRouter()


@router.get("/rooms/{room_id}/hello")
async def hello(user: Annotated[ClientUser, Depends(require_room_member)]) -> dict[str, str]:
    return {"hello": user.user_id}
```

!!! warning "Plugin routes share the dashboard's origin"
    MindRoom serves plugin routes from the same origin as its dashboard, so script in a page a plugin route returns would run with the dashboard's signed-in session.
    Never return `text/html`, or any other content a browser would render, such as SVG, built from untrusted input such as Matrix messages, room names, or request parameters.
    Return JSON, and serve pages from [origins of your own](#origins-of-your-own).
    MindRoom answers direct HTTP requests under `/api/plugins/` with `X-Content-Type-Options: nosniff` and `Content-Security-Policy: sandbox; default-src 'none'`, whatever the route sets, so a browser neither guesses another type nor runs script or loads anything in a page a route returns; that is a backstop, not a licence to return pages.

MindRoom builds each plugin's app from its router as the plugin loads, and a reload builds a new one.
A routes module that raises as it loads, has no `router` (`Plugin routes module must define router: APIRouter`), or has a router FastAPI refuses to serve (`Plugin router cannot be served: ...`), such as one with a route at `""` rather than `"/"`, costs the plugin only its routes: MindRoom logs `Plugin routes failed to load; serving none` with the reason, its paths answer 404, and its tools and hooks keep working, after a reload too.
Only `mindroom plugins check` fails on such a routes module; `mindroom config validate` and `mindroom doctor` import it too, but only log it and still pass the config.
Routes follow plugin reloads, so the next request after a reload runs the new code.
Every plugin reload, and every config reload that changes `plugins:`, closes each open plugin websocket with code 1012 (service restart), so its client reconnects to the new code; a reload that fails leaves them open.
A request for a plugin that is not loaded or has no routes, or for a path its router does not define, answers 404.
A route that raises answers 500 with no detail of the error, and the other routes keep serving.
A route that uses its [plugin context](#plugin-context) after a config reload disabled or removed its plugin answers 503 instead.
Only the primary serves plugin routes, and workers never import a routes module, so it may import packages that workers lack.
That holds only while the routes module is its own file that the tools and hooks modules do not import, because workers load those.
MindRoom adds no authentication of its own to direct HTTP requests, so a route with no authentication of its own is public.
Over Olm-encrypted Matrix HTTP, HTTP routes work automatically when their FastAPI dependencies include `require_client_user`, `require_room_member`, `require_room_reader`, or `require_room_messenger`, including router-level guards and dependencies that compose them with `Depends`.
The verified Matrix user replaces the bearer session; the room checks still run. No manifest setting is needed.
Routes whose dependency tree includes [`require_platform_administrator`](#people-agents-and-administrators) or dashboard `verify_user` are excluded even if they also require a client user.
Unauthenticated or custom-auth-only routes, WebSockets, mounts, and plugin origin apps are not exposed over Matrix HTTP. Excluded routes return `404 Not Found`.
Use the exact route path, including any trailing slash, because plugin routes do not redirect slash variants over Matrix HTTP.

Each plugin's router runs in that FastAPI app of its own, served under `/api/plugins/<name>/`:

- The router's `lifespan` and `on_event` startup and shutdown handlers never run; put such code in the plugin's [lifespan](#plugin-lifecycle).
- A `GET` route answers `HEAD` with 405, as in any FastAPI app; list both in `@router.api_route(path, methods=["GET", "HEAD"])` if a client needs `HEAD`.
- The `dependency_overrides` of MindRoom's main app do not reach plugin routes, so a test that overrides a dependency there does not change a plugin route.
- `request.url_for` finds only the plugin's own route names, and `request.base_url` is the plugin's `/api/plugins/<name>/`.
  Over Matrix HTTP, return `request.url_for(...).path` for Matrix links; the generated host is an internal placeholder, not a direct HTTPS or WebSocket endpoint.

A plugin route that serves a Matrix web client authenticates its caller with `require_client_user` from `mindroom.plugin_http`, as a FastAPI dependency: `user: ClientUser = Depends(require_client_user)`.
`ClientUser.user_id` is the caller's Matrix user ID.
For direct HTTPS, the client signs in by posting a Matrix OpenID token to `POST /api/client-sessions`, which returns `session_token`, `user_id`, and `expires_at` in Unix seconds, and then sends `Authorization: Bearer <session_token>`.
Sign-in needs a homeserver that binds OpenID tokens to this deployment, MindRoom's Tuwunel fork with `mindroom_openid_audience` on (see [Token Binding](https://docs.mindroom.chat/connections-portal/#token-binding)); on any other homeserver `POST /api/client-sessions` answers 403, with no setting to allow it, because another backend the user opens could replay their token here.
Sessions last one hour, and the route answers 401 for a missing, unknown, or expired token; the client then signs in again.
To end its session at once, as at sign-out, the client sends `DELETE /api/client-sessions` with the same header, which answers 204; from then on that token answers 401 like an expired one.
A response a route is already streaming continues after its session expires or is revoked; a [websocket](#websocket-routes) instead closes.
Browser origins that may call these routes and `/api/client-sessions` come from `MINDROOM_COMPUTER_ALLOWED_ORIGINS`, the same list that lets MindRoom Chat open [worker computers](https://docs.mindroom.chat/tools/worker-computer/); there is no separate setting for plugin routes.
Every response under `/api/plugins/` carries `Cache-Control: no-store`, whatever the route sets. Over direct HTTPS it also carries the two browser security headers above, and of the headers beyond those every browser lets pages read, such as `Content-Type`, other origins can read only `WWW-Authenticate`, so a client on another origin cannot read `ETag`, `Content-Disposition`, or `Retry-After`.
A route that acts on one room depends on `require_room_member` instead, as in the example above: `user: ClientUser = Depends(require_room_member)`.
It authenticates the caller as `require_client_user` does and takes the room from the route's `{room_id}` path parameter, and it returns the same `ClientUser` once that user is joined to the room.
It never takes the room from the query string: as a dependency of a route without `{room_id}` in its path, it answers 422.
A route that finds its room some other way awaits `require_room_member(request, room_id)` itself.
Either way the user is always the session's own: no parameter of the request can name another.
It reads live membership through the Matrix client of a running MindRoom bot in the room, and answers 403 unless the user is joined.
It answers 503 when membership is unavailable: `No running MindRoom bot is in this room.` lasts until a bot joins the room, `Room membership lookup failed; try again.` means the Matrix call failed or timed out, and `Room membership is unavailable.` means the API is served without MindRoom's bots, as outside `mindroom run` or while it stops.

### Guarding queued HTTP writes

On the direct HTTP request's loop, call `client_session_guard(request, user_id=user.user_id)` from `mindroom.plugin_http` with the authenticated user returned by `require_client_user` or another authenticated dependency.
It returns a synchronous `Callable[[], bool]` tied to the exact bearer session and answers 401 for an invalid, expired, or mismatched session or an internal Matrix request.
Call the guard after any queue or lock wait, immediately before authorizing the write; it is safe to call in a worker thread and does not retain the bearer token.
The guard is false once the session expires, is revoked, or is evicted, even if the same user signs in again.
It does not authorize the write, verify room access, stop an existing HTTP stream, or cancel a write already handed off.
Plugins using it declare `"mindroom_plugin_api": "1.73"`.

### Reading a room

A route that shows a room's people, checks their power, reads or changes the room's modes, or shows what happened in the room depends on `require_room_reader` instead.
It checks the caller exactly as `require_room_member` does, with the same answers, before it reads anything else of the room, and then returns a `RoomReader`:

```python
from fastapi import HTTPException

from mindroom.plugin_http import RoomReader, require_room_reader


@router.get("/rooms/{room_id}/roster")
async def roster(reader: Annotated[RoomReader, Depends(require_room_reader)]) -> dict[str, str]:
    power = await reader.power()
    if not power.is_admin(reader.user.user_id):
        raise HTTPException(403, "Only room admins see the roster.")
    return {user_id: name or user_id for user_id, name in reader.members.items()}
```

| Member | Value |
|--------|-------|
| `user` | The caller's `ClientUser` |
| `members` | A read-only mapping from each joined user's ID to their display name in the room, or `None` when they have none, from the lookup that checked the caller |
| `human_members()` | The same roster filtered to people eligible for [`RoomMessenger.notify_members()`](#posting-to-a-room), as a read-only `Mapping[str, str \| None]` that includes the caller when eligible; answers 503 without a running agent in the room |
| `await power()` | A `RoomPower` read from the room's power levels at that moment |
| `await is_direct()` | Whether MindRoom's agents treat the room as a direct message: the bot's direct-message list names it, it is an unnamed room of two without a topic, or a member joined it as direct; show it, but never grant anything by it |
| `await agents()` | An `AgentWorkspace` for each agent joined to the room that the caller may use there, in config order |
| `await agent(agent_user_id)` | The `AgentWorkspace` of the agent whose Matrix user ID is `agent_user_id`, once the caller may use it there |
| `await terminals(workspace, *, create=False)` | The agent's terminals for an `AgentWorkspace` that `agents()` or `agent()` returned, or `None` while its `terminal` is `none`; see [An agent's terminals](#an-agents-terminals) |
| `modes()` | A `RoomModes` with the room's [thread mode](https://docs.mindroom.chat/configuration/threads/#thread_mode) override `thread` and [reply mode](https://docs.mindroom.chat/configuration/threads/#reply_mode) override `reply` (the room's `thread_mode` and `reply_mode` [settings](https://docs.mindroom.chat/configuration/threads/#room-settings) as the runtime last read them), each `None` while the room follows the config, and `reply_in_effect`, the reply mode the room uses |
| `await set_modes(*, thread=..., reply=...)` | Changes the room's overrides as `!thread_mode` and `!reply_mode` do |
| `await history()` | A `RoomHistory` read at that moment: the room's history visibility and where the caller's view of its history begins |

`RoomPower.level(user_id)` is the user's power level, `math.inf` for a creator of a room version 12 room, which JSON cannot carry, so a route turns it into a value of its own before returning it.
`is_admin(user_id)` is true at level 100 or more and for such a creator.
`may_send(user_id, event_type)` tells whether that level lets the user send message events of the type, which needs the type's level in the power levels' `events`, else their `events_default`, and in an encrypted room also the level of `m.room.encrypted`, the type messages go out as.
`RoomPower` also carries the `power_levels` content it read, the room's `creators`, and whether it is `encrypted`.

`RoomHistory.visibility` is the room's `m.room.history_visibility`, `shared` when it has none.
`since(recorded_under=None)` returns where the caller's view of the room's history begins, in milliseconds since the epoch, or `None` when they may see all of it: `None` under `shared` or `world_readable`, the invite their current membership came from (else their join) under `invited`, and their join under `joined` or any value Matrix does not define.
A route that shows records it kept of a room, such as notes, keeps with each one the `visibility` the room had then and passes it as `recorded_under`, and the stricter of it and the visibility now applies, so making a room's history stricter also hides the records kept before, unlike its messages:

```python
@router.get("/rooms/{room_id}/notes")
async def notes(room_id: str, reader: Annotated[RoomReader, Depends(require_room_reader)]) -> list[dict[str, object]]:
    history = await reader.history()
    return [
        note
        for note in NOTES.get(room_id, [])
        if (since := history.since(note["visibility"])) is None or note["at_ms"] > since
    ]
```

The start is that of the caller's current membership: a display name or avatar change keeps it, but leaving and joining again starts it anew.
An invite sent from another homeserver carries that homeserver's clock, so under `invited` it counts no further than the join.
The start falls later, so the caller sees less, never more, when MindRoom cannot read back to their join or invite: after about 20 profile changes, or past an event from before its bot joined the room.

Each call to `power()` or `history()` reads again, and `members` is read anew for each request, so a changed name, power level, or history visibility shows on the next one.
`power()`, `is_direct()`, and `history()` pick their bot as membership does and answer 503 with `No running MindRoom bot is in this room.` once none is in the room.
`power()` answers 503 rather than `False` with `Room state read failed; try again.` when its read fails or times out.
`await reader.plaintext_power() -> RoomPower | None` reads the room's power levels afresh for operations that require a room without Matrix encryption.
It returns `None` when the room reports encryption, including at a nonstandard state key, and answers 503 when it cannot verify the relevant room state.
It neither rechecks membership nor grants permission: use `reader.user.user_id` with the returned `RoomPower` to check the session user's power, not the bot's.
Verified reads accept integer strings as power levels only in Matrix room versions 1–9.
Plugins using this method declare `"mindroom_plugin_api": "1.69"`.
`history()` reads the caller's membership again and answers 403 like `require_room_member` once they are no longer joined, and 503 with `Room history read failed; try again.` when its read fails or times out.
`is_direct()` keeps its answer for a few minutes; it answers 503 with `Direct message lookup failed; try again.` when the bot's direct-message list or the room's state cannot be read and nothing else marks the room as direct, or when the lookup raises or times out.

`set_modes()` takes `thread` as `"thread"` or `"room"` and `reply` as `"auto"` or `"mentions"`; `None` clears that override, and one left out stays.
Before it changes anything, it answers 403 with `Only room admins change the room's modes.` unless the caller holds room admin power by a `power()` read, and 503 when that read fails or no running MindRoom bot is in the room.
The room's steward writes both modes, the reply mode first.
When the room refuses the reply mode for lack of power, `set_modes()` answers 403 with `I need moderator rights in this room to change the reply mode.`.
When the room does not take the reply mode for another reason, it answers 503 with `The room did not take its reply mode; nothing was changed.`.
Both answers come before the thread mode is touched, so neither mode changes.
A thread mode the room refuses for lack of power answers 403 with `I need moderator rights in this room to change the thread mode.`, and one it does not take for another reason 503 with `The room did not take its thread mode; try again.`; the thread mode stays as it was.
As with `!thread_mode`, MindRoom then updates the room's [`io.mindroom.thread_mode`](https://docs.mindroom.chat/configuration/threads/#thread-mode-resolution) state, which clients choose the room's view by, before `set_modes()` returns.
When the room refuses that update for lack of power, `set_modes()` answers 403 with `I need moderator rights in this room to show clients this room's thread mode.`
When the update fails for another reason, as when the homeserver cannot be reached, it answers 503 with `The modes were saved, but the room's thread mode is not published yet; try again.`
Either way the thread mode stays set, and calling `set_modes()` again retries the update.
A reply mode given in the same call is already changed when the thread mode answers 403 or 503.

```python
from typing import Literal

from pydantic import BaseModel

from mindroom.plugin_http import RoomModes


class ModesChange(BaseModel):
    thread: Literal["thread", "room"] | None = None
    reply: Literal["auto", "mentions"] | None = None


@router.put("/rooms/{room_id}/modes")
async def change_modes(
    change: ModesChange,
    reader: Annotated[RoomReader, Depends(require_room_reader)],
) -> RoomModes:
    # A field the request leaves out stays as it is; one sent as null clears that override.
    await reader.set_modes(**change.model_dump(exclude_unset=True))
    return reader.modes()
```

`agents()` and `agent()` check what the [worker Computer](https://docs.mindroom.chat/tools/worker-computer/) checks before it opens: the agent is a current agent, it and the caller are both joined to the room, and its [access rules](https://docs.mindroom.chat/authorization/#responder-access) let the caller use it there.
`agent()` answers 403 with `The selected user is not a current agent.`, `Requester and agent must both be joined to this room.`, or `Requester cannot use this agent.`, and 503 with `Agent identities are not ready.` while the ID matches no ready agent and some agent's Matrix account is not ready, or `Responder membership policy is unresolved.` until MindRoom can decide.
`agents()` leaves out each agent that fails, and also, logging `room_agent_left_out`, one whose Matrix account is not ready, whose room grants Matrix has not confirmed, or whose contacts or stored tool settings cannot be read; it answers 503 with `Responder membership policy is unresolved.` only while MindRoom cannot list its bots' rooms and an agent's access waits on them.
Both answer 503 with `Agent access is unavailable; try again.` while no MindRoom bot is running or MindRoom has not yet applied a saved config that adds or removes an agent or team or changes an `access.current_room_members` or `access.members_of_rooms` rule.
An agent's workspace opens only while that agent's own bot runs and, by the config it runs, lets the caller use the agent: until then `agents()` leaves the agent out and `agent()` answers that 503.
A contact room opens no agent: `agents()` leaves out its agent, and `agent()` answers 403 with `No workspace opens through a contact room.`.
Each answer follows the config the API serves when the request arrives, so a saved change to an agent's access shows on the next request.
An `AgentWorkspace` holds the agent's `name`, `user_id`, `display_name`, whether it is `private`, the `config` it was resolved under, and what the caller may do there:

| Field | Value |
|-------|-------|
| `root` | The folder the agent's tools work in when this caller talks to it in this room: one folder for every caller of a shared agent, each caller's own for a private one; it may not exist before the agent's first turn for them |
| `files` | `none`, `read`, or `write`, as [Who may open and change a workspace](https://docs.mindroom.chat/workspace-files/#who-may-open-and-change-a-workspace) describes, from each toolkit's [`workspace_writers`](#decorator-fields) |
| `worker_target` | The worker the agent's turns for this caller use, which [`worker_relay`](#reaching-the-agents-worker) and [`ensure_worker_service`](#worker-services) take |
| `terminal` | `none` when the agent's [`terminals`](https://docs.mindroom.chat/configuration/agents/) setting is `none`, its default, or the agent has no [`shell`](https://docs.mindroom.chat/tools/execution-and-coding/#shell) that offers `run_shell_command`, or that shell runs in the primary process, where no [terminal](https://docs.mindroom.chat/tools/execution-and-coding/#terminal) runs. `type` when the setting is `type`, the shell runs in a worker that mounts the agent's workspace, a dedicated Docker or Kubernetes worker or a `static_runner` [that mounts the agents' storage](https://docs.mindroom.chat/deployment/sandbox-proxy/#filesystem-isolation-and-agent-data), and the caller may post messages in the room. Else `watch` |

`agents()` and `agent()` read the room's power levels for `files` and `terminal` as `power()` does, with its answers.
MindRoom resolves `root` itself, never from the request; a route that opens files there uses `resolve_agent_file` and `write_agent_file` (see [Agent files](#agent-files)) with `file_access="workspace"`, which refuse a path or link that leaves it, since code the agent runs can plant links in its workspace.

`await client_rooms(request, candidates)` returns those of the room IDs in `candidates` that the session's user is joined to now, in their order.
It checks each room as `require_room_member` does and leaves out a room whose check fails, and it answers 401 without a live session and 503 with `Room membership is unavailable.` outside `mindroom run`.
A plugin that uses `require_room_reader` or `client_rooms` states `"mindroom_plugin_api": "1.7"` in its manifest, one that uses `modes()` or `set_modes()` states `"1.9"`, one that calls `history()` states `"1.11"`, one that uses `agents()` or `agent()` states `"1.13"`, one that relies on `terminal` being `none` for a shell in the primary process, or `watch` for a `static_runner` that does not mount the agents' storage, states `"1.18"`, and one that relies on `files` being `read` for writing toolkits on such a `static_runner` states `"1.19"`.
A plugin that calls `human_members()` states `"mindroom_plugin_api": "1.65"`.

`await runtime_room_reader(runtime_paths, user, room_id, expected_config=config)` from `mindroom.plugin_http` opens a fresh `RoomReader` for trusted background work without an HTTP request or WebSocket connection.
Pass the runtime and `ClientUser` from server-owned state, never from an unauthenticated request.
It checks room membership and workspace admission just as a client request does, and answers 503 if the embedded room API or its config is unavailable or if the live config no longer matches `expected_config`.
Open a fresh reader for each background check because it keeps its opening roster and config snapshot, and expect 503 during startup, shutdown, or config reload.
Plugins using this helper declare `"mindroom_plugin_api": "1.70"`.

### Verifying a message and reading room state

In a direct client route, use `await verified_message_room_state(request, room_id, event_id=event_id, revision_event_id=revision_event_id, sender_id=sender_id, thread_id=thread_id, event_types=("org.example.policy",))` from `mindroom.plugin_http` to verify an exact message revision and get state for your own access checks.
Pass the original event ID and the acknowledged revision ID, which are the same for an unedited message; a streamed reply uses its final replacement ID.
`thread_id` is the thread on the original message, or `None` for a room-level send.
The function authenticates the request itself (401 without a live session) and requires the caller to still be joined and allowed to see the message under the room's history policy.
It returns one snapshot with `RoomStateEvent` entries keyed by type and state key, including `m.room.member` and an empty mapping for each requested type with no entries.
It returns `None` if it cannot prove the message and state, including for unfinished replies and replies since replaced or redacted.
The reader is the joined responder named by `sender_id`; another room reader cannot substitute.
Optionally pass both `source_event_id` and `source_timestamp_ms` to also require the exact unedited, unredacted `m.text` source from the authenticated human in that conversation.
The source may be the thread root or a message in the reply's thread.
Both the caller and the responder must be allowed to read the original, the winning edit, and the optional source under room history rules.

Without `revision_proof`, only plaintext rooms are supported.
In encrypted rooms, derive `revision_proof` from the `io.mindroom.event_nonce` values at the top level of the decrypted original and winning revision, not from cleartext metadata or `m.new_content`.
For an unedited reply, use the original nonce for both fields.
The proof is unpadded base64url of SHA-256 of the UTF-8 strings `mindroom.e2ee.revision.v1`, `room_id`, `event_id`, `revision_event_id`, `sender_id`, `authenticated_user_id`, `original_nonce`, `winning_revision_nonce`, joined in that order by one NUL with no trailing NUL.
Send the proof in a request body, not a URL or logs; never send the nonces back to the plugin.
Older messages without nonces, plaintext events in an encrypted room, and missing responder keys cannot be verified.

For interoperability, this Node.js vector also matches the real encrypted responder self-read test:

```javascript
import { createHash } from "node:crypto";

const fields = [
  "mindroom.e2ee.revision.v1", "!room:example.org", "$message", "$final",
  "@agent:example.org", "@alice:example.org",
  "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
  "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE",
];
const revisionProof = createHash("sha256").update(fields.join("\0"), "utf8").digest("base64url");
// 4BejdWqoRevUh96uI_UoWAyEAKWnqMgLwARLQVJORco
```

This does not return message content, authorize the plugin's action, or make a later write conditional on the message and state staying unchanged.
Plugins using this helper declare `"mindroom_plugin_api": "1.72"`.

### Finding an acknowledged authored reply

An owed final reply can reach Matrix after the live `message:after_response` callback has been skipped.
Save `AuthoredTurn.span_id` from the live authored offer and pass it to `await acknowledged_authored_reply(request, room_id, sender_id=sender_id, source_event_id=source_event_id, source_timestamp_ms=source_timestamp_ms, span_id=span_id, thread_id=thread_id, expected_body=expected_body)` from `mindroom.plugin_http` in an authenticated plugin route.
Use the original turn's responder, source event, server timestamp, and thread, not a turn ID in place of the span ID.
The caller must authenticate as the source author, and the exact responder must still be joined in the same room membership.
The lookup returns `(event_id, revision_event_id)` for the latest completed reply to that exact source when its non-placeholder final write is acknowledged as one Matrix event.
`expected_body` is optional and, if given, must exactly match the wording in that frozen final write.
It returns `None` when the proof is unavailable, including a pending or split delivery or when the human event is only a steward discovery source.
It can also return `None` temporarily while the responder's owned sync session has retained batches waiting to be consumed, even if those batches concern other rooms.
Retry after sync catches up; a reply from an earlier room membership still returns `None`.
Recovery does not replay any live hook, and this lookup neither sends a message nor returns any content or journal records.
Use [`verified_message_room_state`](#verifying-a-message-and-reading-room-state) independently to verify the live revision, source, history access, and room state before releasing any content.
Plugins using this helper declare `"mindroom_plugin_api": "1.72"`.

### Posting to a room

A route that posts to a room depends on `require_room_messenger`.
It checks the caller exactly as `require_room_member` does, with the same answers, and returns a `RoomMessenger`, which posts as a MindRoom account, never from the caller's account:

```python
from pydantic import BaseModel

from mindroom.plugin_http import RoomMessenger, require_room_messenger


class Ask(BaseModel):
    agent_user_id: str
    question: str


@router.post("/rooms/{room_id}/ask")
async def ask(body: Ask, messenger: Annotated[RoomMessenger, Depends(require_room_messenger)]) -> dict[str, str]:
    return {"event_id": await messenger.relay(body.question, mentions=[body.agent_user_id])}
```

| Member | Value |
|--------|-------|
| `user` | The caller's `ClientUser` |
| `await notice(text, *, thread_id=None, content=None)` | Posts `text` as an `m.notice` from a MindRoom account in the room, which mentions no one, acts for no one, and no agent answers; it checks no power level, so the route decides who may have MindRoom post |
| `await relay(text, *, mentions, thread_id=None, content=None)` | Posts `text` for the caller as the first agent or team in `mentions`, below a line `Sent for <their Matrix ID>:`, mentioning exactly the agents and teams whose Matrix IDs `mentions` lists; each one, the one that posts included, answers the caller, and only if its access rules admit the caller |
| `await notify_members(text, *, mentions, thread_id=None, content=None)` | Posts a push-capable `m.text` from a MindRoom account in the room, with `m.mentions.user_ids` set to exactly the named people; it neither attributes the message to the caller (`com.mindroom.original_sender`) nor adds a `Sent for` prefix |

All three return the message's event ID, and post in the thread `thread_id` names, else in the room's timeline.
`content` adds namespaced keys of the plugin's own to the message, such as a card under one of its [reserved namespaces](#reserved-namespaces).
It answers 400 and sends nothing when `content` sets a key of Matrix's own, one without a namespace such as `body` or `msgtype` or one under `m.` or `org.matrix.`, or, anywhere in it, a key under `com.mindroom.`, `io.mindroom.`, MindRoom Chat's `chat.mindroom.`, or a namespace another loaded plugin reserves and the posting plugin does not, so a route may pass a client's content through without letting it change the text, edit another message, forge another plugin's card, or claim to be someone else.
Plugins that reserve the same namespace, such as a family of plugins sharing one, can each post keys in it, but a narrower namespace another plugin reserves inside it, such as `com.example.cards.` inside `com.example.`, stays refused.
`relay()` answers 400 unless `mentions` names at least one agent or team and only agents and teams joined to the room, never a person or the owner account.
`notify_members()` answers 400 unless `mentions` contains Matrix IDs for 1–32 distinct joined people, which may include the caller; duplicates count once.
It excludes bots MindRoom knows about: agents, teams, the router, configured bot accounts, the service user, retired managed accounts, and admitted remote agents in the room.
Use [`RoomReader.human_members()`](#reading-a-room) to list eligible recipients; `notify_members()` checks the selected IDs again before sending.
Names and `@room` in the text do not add any mentions or notify the room.
Client push settings and room encryption determine whether and how a named person receives an alert.
Oversized bodies use MindRoom's standard sidecar transport, with `m.mentions` preserved on the `m.file` preview.
The message does not wake any agent, listener, or router, even in a single-responder room, in a continuing thread, under unmentioned-message judgment, or with an `include_bots` reactive trigger.
It does not reopen resolved threads and stays visible to models and summaries without making the posting bot a thread participant.
Before sending, `relay()` and `notify_members()` check the caller again: 401 without a live session, 403 if the caller is not joined or cannot send `m.room.message`, and 503 if membership or power levels cannot be read.
All three answer 503 with `No MindRoom agent is running; try again.` while none runs, with `No MindRoom agent is in this room.` in a room none has joined, or for `relay()` while the first one it mentions is not running there, and with `The message could not be sent; try again.` when Matrix refuses the message or the posting bot stops before it is sent.
A plugin that uses `require_room_messenger` states `"mindroom_plugin_api": "1.12"` in its manifest, and `"1.15"` when it posts keys in a namespace another plugin also reserves.
A plugin that calls `notify_members()` states `"mindroom_plugin_api": "1.64"`.

A signed-in client asks which plugins the server serves with `GET /api/plugins`, with the same `Authorization` header and from the same browser origins, and a missing, unknown, or expired session answers 401.
The answer's `plugin_api_version` is this MindRoom's [plugin API version](#plugin-api-versions) as `"MAJOR.MINOR"`, and `plugins` lists each enabled plugin that loaded, in config order, with its manifest `name` and `mindroom_plugin_api`, which is `null` when the manifest leaves it out:

```json
{"plugin_api_version": "1.0", "plugins": [{"name": "my-plugin", "mindroom_plugin_api": "1.0"}]}
```

### An agent's terminals

`await terminals(workspace, *, create=False)` returns a `WorkerTerminals` for the agent's [terminals](https://docs.mindroom.chat/tools/execution-and-coding/#terminal), those the chat's Terminal tab shows the caller for that agent in this room, or `None` while `workspace.terminal` is `none`.
It checks nothing beyond what `agent()` checked, so the route enforces what the caller may do, as MindRoom's own terminal routes do: opening, closing, and typing in a terminal require `workspace.terminal == "type"`, and listing and watching require `watch` or `type`.
Pass `create=True` before opening a terminal, so the agent's workspace exists, as its first turn would make it.

| Call | Effect |
|------|--------|
| `await terminals.open(*, cols=80, rows=24, cwd=None)` | Starts a terminal in `cwd`, a folder of the workspace given relative to it, by default the workspace itself, starting the agent's worker as a shell call would, and returns its `id`, `cols`, `rows`, `alive`, `exit_code`, and `created_at` |
| `await terminals.sessions()` | The workspace's terminals, oldest first, each described as `open()` describes it |
| `await terminals.close(session_id)` | Ends a terminal |
| `async with terminals.attach(session_id) as terminal` | Attaches to a terminal; `await terminal.send_input(data)` types `data`, at most 16384 characters at once |

A refused call raises `TerminalError`, from `mindroom.plugin_http`, whose `status_code` and `detail` a route answers with, such as 404 for a terminal the workspace does not have, 413 for longer input, or 503 while the agent's worker is unavailable.
This route types a command its caller confirmed into a new terminal, where the chat's Terminal tab shows it run, and refuses a command too long to type at once before it opens one:

```python
# routes.py
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException

from mindroom.plugin_http import RoomReader, TerminalError, require_room_reader

router = APIRouter()


@router.post("/rooms/{room_id}/agents/{agent_user_id}/run")
async def run(
    agent_user_id: str,
    command: Annotated[str, Body(embed=True, max_length=16383)],
    room: RoomReader = Depends(require_room_reader),
) -> dict[str, str]:
    workspace = await room.agent(agent_user_id)
    if workspace.terminal != "type":
        raise HTTPException(403, "You may not type in this agent's terminals.")
    terminals = await room.terminals(workspace, create=True)
    if terminals is None:
        raise HTTPException(403, "This agent has no terminals.")
    try:
        info = await terminals.open()
        async with terminals.attach(info.id) as terminal:
            await terminal.send_input(f"{command}\r")
    except TerminalError as error:
        raise HTTPException(error.status_code, error.detail) from None
    return {"terminal_id": info.id}
```

A plugin that uses `terminals()` states `"mindroom_plugin_api": "1.27"` in its manifest.

### The caller's own connections

A route that acts in a service as its caller, such as reading a file from their cloud drive, gets an access token of the caller's own connection with `await client_user_oauth_access_token(request, user, provider_id, agent_name)` from `mindroom.plugin_http`.
It returns a current token of the connection to the [OAuth provider](#oauth-providers) `provider_id` that the tools of the agent `agent_name` use for that person, refreshing one about to expire first, so `provider_id` must be the `auth_provider` of one of the agent's tools, initial or deferred, its own or from `defaults.tools`.
Pass as `user` the `ClientUser` a dependency such as `require_client_user` or `require_room_member` returned, never one built from request data, which would let a caller read someone else's connection.
Use the token in the route itself, and never return it to the client or log it.

It answers only a caller who may use the agent by its [access rules](https://docs.mindroom.chat/authorization/#responder-access) and connect its accounts, as the Connections portal and the agent's connect links require, so a caller an operator removed from the agent no longer gets a token there, though their connection stays stored.
Like the Connections portal, it decides on the room grants as MindRoom holds them and reads no room itself, so right after MindRoom starts or an agent's room grants change, a caller the agent admits only as a member of a room is refused with `PermissionError` until MindRoom has read that room; a route may tell such a caller to try again shortly.
It also answers only for an agent that keeps each person's connections apart, one whose [worker scope](https://docs.mindroom.chat/deployment/sandbox-proxy/#worker-scopes) is `user` or `user_agent`, as a private agent's always is.
For any other caller or agent it raises `PermissionError` before reading anything, because the connection of a `shared` agent, or of an agent without a worker scope, serves everyone who uses that agent.
It also raises `PermissionError` for a provider whose tools act as a service account, such as Google's while `GOOGLE_SERVICE_ACCOUNT_FILE` is set, for which the Connections portal offers no personal connection.
It answers 503 with `Room membership is unavailable.` while the API is served without MindRoom's bots, as outside `mindroom run`.
It raises `LookupError` for a provider or agent the config does not have, and when the agent has no tool that uses this provider, as the agent's reset links and the Connections portal do; so the connection a caller is sent to connect is one the portal lists under that agent, where they can disconnect or reset it.
While the caller has no usable connection, such as before they connect, after they disconnect, or once the provider refused to refresh it, it raises `OAuthConnectionRequired` from `mindroom.plugin_api`, whose `connect_url` signs the caller in for this agent.
Its `connect_url` is `None` when the stored connection cannot be read: the caller first resets it with **Reset connection** on that service in the [Connections portal](https://docs.mindroom.chat/connections-portal/#what-the-portal-shows), or through the reset link the agent gives when it has [`oauth_connections`](https://docs.mindroom.chat/oauth-framework/#oauth_connections), and then connects again.
Whether a caller can open the portal depends on how the deployment signs people in there, from MindRoom Chat or a trusted upstream (see [Open It From MindRoom Chat](https://docs.mindroom.chat/connections-portal/#open-it-from-mindroom-chat)).
A refresh that fails for another reason, such as an unreachable provider, raises `OAuthProviderError` from `mindroom.plugin_api`, the base class of `OAuthConnectionRequired`, so a route that catches both catches `OAuthConnectionRequired` first; uncaught, it answers 500, and the next call tries again.
A grant the caller revoked at the provider itself still returns its stored token until that token expires, so a route handles the provider's own refusal, such as a 401, as the example does.

```python
# routes.py
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.plugin_api import OAuthConnectionRequired, OAuthProviderError
from mindroom.plugin_http import ClientUser, client_user_oauth_access_token, require_client_user

router = APIRouter()


@router.get("/files/{file_id}")
async def file_name(
    request: Request,
    file_id: str,
    user: Annotated[ClientUser, Depends(require_client_user)],
) -> dict[str, str]:
    try:
        # One of the assistant's tools is registered with auth_provider="acme_drive".
        token = await client_user_oauth_access_token(request, user, "acme_drive", "assistant")
    except OAuthConnectionRequired as needed:
        if needed.connect_url is None:
            # The stored connection cannot be read, so no link can replace it until the caller resets it.
            return {"reset_required": "Reset your Acme Drive connection in MindRoom's Connections page, then try again."}
        # The client opens the link, the caller signs in, and the client asks again.
        return {"connect_url": needed.connect_url}
    except OAuthProviderError:
        # The refresh failed for a reason a retry may fix, such as an unreachable provider.
        raise HTTPException(503, "Acme Drive is unavailable; try again shortly.") from None
    except PermissionError:
        # The caller may not use the agent, or the agent shares its connections.
        raise HTTPException(403, "You cannot use Acme Drive through this agent.") from None
    except LookupError:
        # The agent or the provider is not configured, or no tool of the agent uses Acme Drive.
        raise HTTPException(404, "This agent offers no Acme Drive connection.") from None
    async with httpx.AsyncClient() as client:
        answer = await client.get(
            "https://api.acme.example/files",
            params={"id": file_id},
            headers={"Authorization": f"Bearer {token}"},
        )
    if answer.status_code in (401, 403):
        # Acme Drive refused the token, as it does once the caller revoked access there.
        raise HTTPException(502, "Acme Drive refused the request.")
    answer.raise_for_status()
    return {"name": answer.json()["name"]}
```

A plugin that uses `client_user_oauth_access_token`, `OAuthConnectionRequired`, or `OAuthProviderError` states `"mindroom_plugin_api": "1.30"` in its manifest.

### Websocket routes

A browser cannot set a websocket's `Authorization` header, so a websocket route signs its caller in with `client_stream` from `mindroom.plugin_http` instead:

```python
# routes.py
from fastapi import APIRouter, WebSocket

from mindroom.plugin_http import client_stream

router = APIRouter()


@router.websocket("/rooms/{room_id}/echo")
async def echo(websocket: WebSocket, room_id: str) -> None:
    async with client_stream(websocket, room_id) as user:
        async for text in websocket.iter_text():
            await websocket.send_text(f"{user.user_id}: {text}")
```

The client offers two subprotocols, `mindroom-session` and `mindroom-session.<session_token>`, as in `new WebSocket(url, ["mindroom-session", "mindroom-session." + sessionToken])`, and the server accepts with `mindroom-session`, never echoing the token.
By default, `client_stream` accepts the websocket only from an origin `MINDROOM_COMPUTER_ALLOWED_ORIGINS` lists, for a live session, and, given `room_id`, for a user joined to that room, checked as `require_room_member` checks it; leave `room_id` out for a stream that serves no room.
It refuses any other handshake with an HTTP answer before accepting, as `require_room_member` answers: 401 for a missing, unknown, or expired session, 403 for an unlisted origin or a non-member, and 503 when membership is unavailable; a browser reports only a failed connection.
A native-only credential flow is available to routes that pass `allow_native_bearer=True`: a live `Authorization: Bearer <session_token>` header is accepted with no negotiated subprotocol, but never together with an Origin, Cookie, session credential subprotocol, or token query parameter.
Once accepted, the websocket closes with code 4401 as soon as its session ends: it expires, the client revokes it, or the same user's ninth session replaces it, since MindRoom keeps eight per user; the client then signs in again.
Each user may hold 16 open streams at once across every route on `client_stream`, MindRoom's own included, whatever their sessions; past that, a handshake that passed every other check and the route's `admit` below is refused with 503 and `This user has too many open streams; close one and try again.` until one of them closes.
Given `room_id`, it rechecks membership every 60 seconds, closing with 1008 once the user has left the room and with 1013 when membership is unavailable, with the same reason `require_room_member` gives for its 503, which the client may retry.
Pass `on_invalidation`, a synchronous callback with no arguments, to distinguish these forced closes from a normal hangup: it runs before `client_stream` cancels the block and closes the socket. This option requires plugin API 1.53.
Closing cancels the `async with` block where it waits, and the route runs on after the block.
A client that leaves ends the block only once the route reads or sends on the websocket, so a route that only waits to send also reads it in a task beside its sends; otherwise each stream a client left keeps its place among the user's 16 until its next send or the session's end.

A route with an admission rule of its own, such as a tighter cap on each user's streams on that route, passes it as `admit`: a function, plain or `async`, that gets the signed-in `ClientUser` once the checks above pass and returns whether to accept.
A plain function runs on the server's event loop, so it must not block.
When it returns false, `client_stream` refuses the handshake with 503 and `The route refused this stream; try again later.`, so the client never sees the stream open, as it would if the route closed it after accepting.
A check that raises `HTTPException` refuses with that answer instead, and one that raises anything else answers 500, as a route that raises does.

```python
# routes.py
from collections import Counter

from fastapi import APIRouter, WebSocket

from mindroom.plugin_http import ClientUser, client_stream

router = APIRouter()
open_streams: Counter[str] = Counter()


def under_cap(user: ClientUser) -> bool:
    return open_streams[user.user_id] < 4


@router.websocket("/feed")
async def feed(websocket: WebSocket) -> None:
    async with client_stream(websocket, admit=under_cap) as user:
        open_streams[user.user_id] += 1
        try:
            async for text in websocket.iter_text():
                await websocket.send_text(text)
        finally:
            open_streams[user.user_id] -= 1
```

A plugin that uses `client_stream` states `"mindroom_plugin_api": "1.6"` in its manifest, and one that passes `admit` states `"1.14"`.
Browsers apply no CORS to websockets, so a websocket route without `client_stream` is public and accepts any origin.

Inside the block, `await stream_room_reader(websocket, user, room_id)` returns the `RoomReader` a route gets from `require_room_reader`, for the user `client_stream` yields.
It raises `HTTPException`, with 409 when MindRoom now serves another runtime and otherwise as `require_room_member` answers when it checks membership again, and its `agents()` and `agent()` answer under the config MindRoom serves at that moment.
The websocket is already accepted then, so the route catches the exception and closes the websocket itself, for example with 1008 for a refusal and 1013 for a check it cannot answer.
A stream that keeps checking what its caller may do, such as whether they may still type, calls it again for each check.
A plugin that uses `stream_room_reader` states `"mindroom_plugin_api": "1.18"` in its manifest.
