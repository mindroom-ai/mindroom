> Plugins — Run services on workers. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`


## Worker services

A worker service is a long-lived program of a plugin, such as a web server, that runs inside an agent's dedicated worker and never in the process that runs the agents.
Declare it once with `WorkerService` from `mindroom.plugin_api`, and start it from a tool with `requires_primary_runtime=True`, which has the plugin's [context](#plugin-context) and the agent's worker target:

```python
# tools.py
from mindroom.plugin_api import WorkerService, current_plugin_context, ensure_worker_service, get_tool_runtime_context

HELLO = WorkerService("hello", "hello_service.py", idle_timeout_seconds=600)


async def open_hello() -> str:
    runtime = get_tool_runtime_context()
    state = await ensure_worker_service(current_plugin_context("my-plugin"), HELLO, runtime.resolve_worker_target())
    return f"{state.state} on port {state.port}"
```

The program is a Python file in the plugin's folder that the worker runs with its own Python and environment.
Every process in the worker, including code the agent runs, can reach the service's port, so the worker hands each start a fresh secret on the first line of its stdin, and the program must refuse every request whose `X-MindRoom-Service-Secret` header does not carry it:

```python
# hello_service.py
import hmac
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SECRET = sys.stdin.readline().strip()


class Hello(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if not hmac.compare_digest(self.headers.get("X-MindRoom-Service-Secret", ""), SECRET):
            self.send_error(403)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"hello")


ThreadingHTTPServer(("127.0.0.1", int(os.environ["MINDROOM_WORKER_SERVICE_PORT"])), Hello).serve_forever()
```

| Call | Effect |
|------|--------|
| `ensure_worker_service(context, service, target)` | Starts the service in the worker `target` names, starting that worker as a tool call does, unless the service already runs there, and returns a `WorkerServiceState` |
| `stop_worker_service(context, service, target)` | Stops the service; a stopped worker is not started |

`target` is the worker an agent's turns use for one requester: in a tool call, `get_tool_runtime_context().resolve_worker_target()`.
Neither call checks who may use the agent, so check that before you start a service for someone.
`WorkerService(name, module, idle_timeout_seconds=600.0)` takes a `name` of 1-64 lowercase letters, digits, `-`, or `_`, starting with a letter or digit, a `module` path relative to the plugin's folder, and a positive, finite `idle_timeout_seconds`.
`WorkerServiceState` has `state`, `port`, and `exit_code`.
`state` is `running` once the program, or a process it started in the program's process group, listens on its port and no other process does, `starting` when it has not within 10 seconds, so ensure it again, and `exited` once it ended, with its `exit_code`.
Each worker runs one instance of a service, so ensuring a running service returns the same port.
A service that exited stays reported as exited, and starts again only after `stop_worker_service` or its idle timeout, or when its program file changed.
The program's output goes to the worker's log.
The program runs in the worker's own workspace folder, not in the agent's workspace where its shell and file tools work, so a file it writes by a relative path is not in the agent's workspace.
It finds its port in `MINDROOM_WORKER_SERVICE_PORT` and the loopback address of the worker's runner in `MINDROOM_WORKER_SERVICE_RUNNER_URL`.
The port normally lies between 12000 and 14999, so a server the agent starts on a fixed port in that range can find it taken.

A service stops when `idle_timeout_seconds` pass without an ensure or a [relayed](#reaching-the-agents-worker) request, though never while a relayed answer or WebSocket to it is open, when it is stopped, when its worker stops, and when MindRoom reloads plugins or stops.
A service that replaced plugin code starts during a reload keeps running until its idle timeout.
Without a dedicated worker backend, set by `MINDROOM_WORKER_BACKEND` as `docker` or `kubernetes`, both calls raise `WorkerServiceError`, as they do when the worker is unavailable or refuses, with the reason.
A plugin with worker services states `"mindroom_plugin_api": "1.20"` in its manifest.

### The agent's browser

A worker service can watch the page of its agent's browser and, while it holds the Computer's control, act on it, for example to show and steer that page in a plugin's own panel.
This needs a worker that runs the [Computer](https://docs.mindroom.chat/tools/worker-computer/) and an agent that browses with the built-in `browser` tool; `browser_mcp` runs its browser in another process, which offers no page.
The service finds the bridge's WebSocket address in `MINDROOM_AGENT_BROWSER_URL` and opens it with its secret in the `X-MindRoom-Service-Secret` header.
The worker refuses a connection without the running instance's own secret, and every connection in a worker without a Computer.
Opening the bridge starts the Computer's display when it is stopped.
Each connection is a CDP session of its own on the agent's current page, so open one per viewer.

The bridge speaks the JSON of the [Chrome DevTools Protocol](https://chromedevtools.github.io/devtools-protocol/): send `{"id": 1, "method": "Page.startScreencast", "params": {}}` and read `{"id": 1, "result": {}}` or `{"id": 1, "error": {"code": -32000, "message": "..."}}`.
Commands run side by side and each answers when it completes, so a navigation waiting on a slow server holds up no other command.

| Methods | Allowed |
|---------|---------|
| `Page.startScreencast`, `Page.stopScreencast`, `Page.screencastFrameAck`, `Page.enable`, `Page.getNavigationHistory`, `Page.getLayoutMetrics`, `Target.getTargetInfo` | Always |
| `Input.dispatchMouseEvent`, `Input.dispatchKeyEvent`, `Input.insertText`, `Page.navigate`, `Page.navigateToHistoryEntry`, `Page.reload`, `Page.stopLoading`, `Emulation.setDeviceMetricsOverride`, `Emulation.clearDeviceMetricsOverride` | While this connection holds control |
| `MindRoom.takeControl`, `MindRoom.releaseControl` | Always: take or release the Computer's control |

Every other method, such as `Runtime.evaluate`, answers an error and does nothing, and so do `Page.reload` with `scriptToEvaluateOnLoad`, `Target.getTargetInfo` with a `targetId`, a number JSON cannot carry, such as `NaN`, and any command while the agent's browser shows no page.
`Page.navigate` opens only `http` and `https` addresses and `about:blank`, and the browser then checks every request as it does the agent's.
The bridge passes on its session's `Page.screencastFrame`, `Page.screencastVisibilityChanged`, `Page.frameNavigated`, `Page.navigatedWithinDocument`, `Page.frameStartedLoading`, and `Page.frameStoppedLoading` events; all but the first two need `Page.enable`.
Two events are the bridge's own:

| Event | Sent |
|-------|------|
| `{"method": "MindRoom.page", "params": {"page": true}}` | On connect and whenever the agent's browser shows another page or none (`false`); each page has a new session, so start the screencast and `Page.enable` again |
| `{"method": "MindRoom.control", "params": {"held": true}}` | When this connection takes control, and with `false` when it loses it: by releasing it, or when the Computer stops or restarts |

Control is the Computer's own, shared with the viewers of its desktop: one holder at a time, and while it is held the agent's browser calls fail with `Computer is under user control; resume the agent first.`
`MindRoom.takeControl` answers an error while someone else holds control or the Computer is stopped, and works while the agent's browser shows no page, so a service that shows a browser of its own can gate it by the same control.
Releasing control or leaving releases every key and mouse button the connection still holds, and a viewport override lasts until the service clears it or leaves.

The worker trusts every service it runs, so check the person in your plugin's route: admit a viewer with `RoomReader.agent()`, the Computer's own check, before you relay them to the service, and never offer the bridge's control to a viewer your route did not admit.
A service that keeps the newest frame of the agent's page in `frame.jpg`:

```python
# page_service.py
import asyncio
import base64
import json
import os
import sys
from pathlib import Path

from websockets.asyncio.client import connect

SECRET = sys.stdin.readline().strip()


async def main() -> None:
    # The worker reports a service as running once it accepts connections on its port.
    port = int(os.environ["MINDROOM_WORKER_SERVICE_PORT"])
    server = await asyncio.start_server(lambda _reader, writer: writer.close(), "127.0.0.1", port)
    headers = {"X-MindRoom-Service-Secret": SECRET}
    async with server, connect(os.environ["MINDROOM_AGENT_BROWSER_URL"], additional_headers=headers, max_size=None) as bridge:
        async for raw in bridge:
            message = json.loads(raw)
            if message.get("method") == "MindRoom.page" and message["params"]["page"]:
                await bridge.send(json.dumps({"id": 1, "method": "Page.startScreencast", "params": {"format": "jpeg"}}))
            elif message.get("method") == "Page.screencastFrame":
                frame = message["params"]
                Path("frame.jpg").write_bytes(base64.b64decode(frame["data"]))
                ack = {"id": 2, "method": "Page.screencastFrameAck", "params": {"sessionId": frame["sessionId"]}}
                await bridge.send(json.dumps(ack))


asyncio.run(main())
```

A plugin that uses the bridge states `"mindroom_plugin_api": "1.21"` in its manifest.

### Reaching the agent's worker

A route reaches a worker service of its own plugin, or a server the agent runs in its worker, such as a web app it started from its shell, through `await worker_relay(connection, target)` from `mindroom.plugin_http`.
`target` is the `worker_target` of an `AgentWorkspace` that `agent()` or `agents()` returned, so the caller's room and agent checks have run, or one a tool of the plugin recorded, also [across restarts](#keeping-a-target-across-restarts).
An `AgentWorkspace` obtained by room and agent reaches the normal worker.
To relay to a server started in a [thread worker](https://docs.mindroom.chat/deployment/sandbox-proxy/#thread-workers), use the target captured by a tool in that turn rather than rebuilding it from the room and agent.
A tool with `requires_primary_runtime=True` passes its plugin's [context](#plugin-context) instead of `connection`, and only its own agent's `resolve_worker_target()`, since the relay checks no caller.
It never starts the worker: it answers 503 with `The agent's worker is not running.` until the agent's first tool call there or an `ensure_worker_service` starts it, and after idle cleanup stops it, and 503 without a dedicated worker backend.

A WebSocket service greets each message it gets, and like every service refuses a connection without its secret:

```python
# greeter_service.py
import asyncio
import hmac
import os
import sys

from websockets.asyncio.server import serve

SECRET = sys.stdin.readline().strip()


def check_secret(connection, request):
    if not hmac.compare_digest(request.headers.get("X-MindRoom-Service-Secret", ""), SECRET):
        return connection.respond(403, "Forbidden\n")
    return None


async def greet(websocket) -> None:
    async for message in websocket:
        await websocket.send(f"hello {message}")


async def main() -> None:
    port = int(os.environ["MINDROOM_WORKER_SERVICE_PORT"])
    async with serve(greet, "127.0.0.1", port, process_request=check_secret) as server:
        await server.serve_forever()


asyncio.run(main())
```

This websocket route lets a room member who may use the agent talk to it, refusing anyone else at the handshake:

```python
# routes.py
from fastapi import APIRouter, WebSocket

from mindroom.plugin_api import WorkerService, ensure_worker_service, stop_worker_service
from mindroom.plugin_http import AgentWorkspace, ClientUser, client_stream, plugin_context, stream_room_reader, worker_relay

GREETER = WorkerService("greeter", "greeter_service.py")
router = APIRouter()


@router.websocket("/rooms/{room_id}/agents/{agent_user_id}/greeter")
async def greeter(websocket: WebSocket, room_id: str, agent_user_id: str) -> None:
    agents: list[AgentWorkspace] = []

    async def may_use_agent(user: ClientUser) -> bool:
        agents.append(await (await stream_room_reader(websocket, user, room_id)).agent(agent_user_id))
        return True

    async with client_stream(websocket, room_id, admit=may_use_agent):
        target = agents[0].worker_target
        context = plugin_context(websocket)
        state = await ensure_worker_service(context, GREETER, target)
        if state.state == "exited":
            await stop_worker_service(context, GREETER, target)
            state = await ensure_worker_service(context, GREETER, target)
        if state.state != "running":
            await websocket.close(1013, f"The greeter is {state.state}.")
            return
        relay = await worker_relay(websocket, target)
        async with relay.websocket("/", service="greeter") as upstream:
            await relay.relay_messages(websocket, upstream)
```

The route starts an `exited` service again, and relays only once the ensure reports `running`, since a `starting` service does not listen yet.
The relay ends with the client's stream, which `client_stream` closes when the session ends or the caller leaves the room, with its own close code; a route that must also notice the agent's access rules changing calls `stream_room_reader(...).agent()` again as often as it needs.
Plugin routes answer JSON, never pages for a browser, so this HTTP route reads the status a server the agent started on port 5173 reports:

```python
# routes.py
from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.plugin_http import RoomReader, require_room_reader, worker_relay

router = APIRouter()


@router.get("/rooms/{room_id}/agents/{agent_user_id}/build-status")
async def build_status(request: Request, agent_user_id: str, room: RoomReader = Depends(require_room_reader)) -> object:
    relay = await worker_relay(request, (await room.agent(agent_user_id)).worker_target)
    async with relay.http("GET", "/status.json", port=5173) as answer:
        if answer.status != 200:
            raise HTTPException(502, "The agent's app did not answer.")
        return await answer.json()
```

| Call | Effect |
|------|--------|
| `async with relay.http(method, path, *, service=None, port=None, headers=(), body=None) as answer` | Sends one request, with `body` as `bytes` or streamed from an async iterator of `bytes`, and yields the answer, an `aiohttp.ClientResponse`, as it streams in |
| `async with relay.websocket(path, *, service=None, port=None, protocols=(), headers=()) as upstream` | Opens a WebSocket, its handshake carrying `headers`, and yields it, an `aiohttp.ClientWebSocketResponse`; a refused handshake raises `aiohttp.WSServerHandshakeError` with the status and headers |
| `await relay.relay_messages(websocket, upstream)` | Passes messages both ways between the route's accepted websocket and `upstream` until either side closes, then closes both with the code that ended it |
| `await relay.ports()` | The ports the relay reaches: those that servers the worker's own processes run listen on at its loopback; a refusal raises `HTTPException` with the relay's answer |

Each call names exactly one of `service`, the name of one of the calling plugin's own worker services, or `port`, a port on the worker's loopback, and raises `ValueError` otherwise.
`path` is percent-encoded and may carry a query; it always stays below the service or port, `..` included.
`http()` never follows redirects or decompresses, and the relay keeps no cookies, so a route can pass an answer through as it came.
`websocket()` never follows a redirect either: a handshake the app redirects raises `aiohttp.WSServerHandshakeError` with the app's status and headers, `Location` included.
The relay sends only the `headers` and `protocols` the route passes: never pass on the client's `Authorization` header or its `mindroom-session.<session_token>` subprotocol, which carry its MindRoom session.
A route on MindRoom's API origin passes the app only the cookies and headers it needs, never the browser's whole `Cookie` header, which there carries MindRoom's own sign-in cookies.
Of the `headers` a WebSocket's handshake carries, the app gets only `Accept-Language`, `Authorization`, `Cookie`, `Origin`, and `User-Agent`.
A route on a [plugin host](#origins-of-your-own) may pass the browser's `Origin` and the app's own cookies, which carry no MindRoom session there, but never its own gate cookie.
A service gets its secret from the relay, and never one the route sends.
The relay refuses with its own answer, marked with the `x-mindroom-relay-refused` header, so a route tells it from the app's: 403 for a port it never reaches, such as the worker runner's own or one a process outside the worker holds, 502 when nothing answers there, and 503 for a service that is not running: ensure it, and stop it first when the ensure reports it `exited`.
The marked 502 also answers a relay to a service that is still `starting`: ensure it again instead of stopping it.
A marked 403 answers a relay to a service whose port a process other than the service's own holds: such a service cannot start on that port, so stop it and ensure it again.
While an answer or WebSocket is open, idle cleanup leaves the worker running.
Without an answer from the worker, the calls raise `aiohttp.ClientError`.
A plugin that uses `worker_relay` or `worker_target` states `"mindroom_plugin_api": "1.22"` in its manifest, one that passes `headers` to `websocket()` states `"1.24"`, and one whose tool calls `worker_relay` states `"1.25"`.

This tool tells the agent whether its app on port 5173 answers yet, and once it does, returns the URL of the plugin's host `demo`, which serves nothing until the plugin's origin module decides who may open it and relays to the app, as in [A gate for an agent's app](#a-gate-for-an-agents-app):

```python
# tools.py
from fastapi import HTTPException

from mindroom.plugin_api import current_plugin_context, get_tool_runtime_context
from mindroom.plugin_http import plugin_origin_url, worker_relay


async def share_app() -> str:
    context = current_plugin_context("my-plugin")
    try:
        relay = await worker_relay(context, get_tool_runtime_context().resolve_worker_target())
    except HTTPException as refused:
        return refused.detail
    async with relay.http("GET", "/", port=5173) as answer:
        if "x-mindroom-relay-refused" in answer.headers:
            return "Nothing answers on port 5173 yet." if answer.status == 502 else (await answer.json())["detail"]
    url = plugin_origin_url(context, "demo")
    return f"The app is at {url}" if url is not None else "Plugin origins are off."
```

### Keeping a target across restarts

A target lives only in memory, so a plugin that lets people come back to something an agent started in its worker, such as a web app it shared, stores the target to reach that worker again after MindRoom restarts.
`dump_worker_target(target)` from `mindroom.plugin_api` returns a JSON-safe `dict`, and `load_worker_target(data)` returns the target again.
A tool that stores one, like `share_app` below, sets [`requires_primary_runtime=True`](#decorator-fields), since it reads its plugin's context and the call's runtime context.
`load_worker_target` raises `ValueError` for data it does not know, such as data a later MindRoom stored, and for a target whose worker is not the one its own agent and requester resolve to.
A loaded target reaches the agent's worker for the requester whose turn recorded it, for a private agent that requester's own, whoever calls the route later.
A target that `resolve_worker_target()` returned in the turn of a delegated subagent with a worker of its own reaches that subagent's worker, in memory and once loaded; a plugin that relies on this states `"mindroom_plugin_api": "1.28"` in its manifest.
So store a target with what it belongs to in the plugin's [state directory](https://docs.mindroom.chat/hooks/#plugin-state), load only what the plugin stored there itself, never a target a client sends, and before relaying a caller check that the record belongs to the room and agent the route serves and that the caller may use that agent there:

```python
# tools.py
import json
import secrets

from mindroom.plugin_api import current_plugin_context, dump_worker_target, get_tool_runtime_context


async def share_app() -> str:
    runtime = get_tool_runtime_context()
    app_id = secrets.token_hex(8)
    record = {"room_id": runtime.room_id, "agent": runtime.agent_name, "target": dump_worker_target(runtime.resolve_worker_target())}
    (current_plugin_context("my-plugin").state_root / f"app-{app_id}.json").write_text(json.dumps(record))
    return f"Shared app {app_id}."
```

```python
# routes.py
import json
import re

from fastapi import APIRouter, Depends, HTTPException, Request

from mindroom.plugin_api import load_worker_target
from mindroom.plugin_http import RoomReader, plugin_context, require_room_reader, worker_relay

router = APIRouter()


@router.get("/rooms/{room_id}/agents/{agent_user_id}/apps/{app_id}/status")
async def app_status(
    request: Request, room_id: str, agent_user_id: str, app_id: str, room: RoomReader = Depends(require_room_reader)
) -> object:
    path = plugin_context(request).state_root / f"app-{app_id}.json"
    if not re.fullmatch(r"[0-9a-f]{16}", app_id) or not path.is_file():
        raise HTTPException(404, "No such app.")
    record = json.loads(path.read_text())
    agent = await room.agent(agent_user_id)
    if (record["room_id"], record["agent"]) != (room_id, agent.name):
        raise HTTPException(404, "No such app.")
    relay = await worker_relay(request, load_worker_target(record["target"]))
    async with relay.http("GET", "/status.json", port=5173) as answer:
        return await answer.json()
```

A plugin that uses `dump_worker_target` or `load_worker_target` states `"mindroom_plugin_api": "1.26"` in its manifest.
