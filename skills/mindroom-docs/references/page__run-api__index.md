# Run API

Use the Run API to start one agent without a Matrix room and follow its work from a separate connection.
If you do not have a Matrix server, follow [API without Matrix](https://docs.mindroom.chat/cli/#api-without-matrix).
Use the same [bearer keys and requester mappings](https://docs.mindroom.chat/openai-api/) as for chat completions.
Choose an agent offered by `/v1/models`; teams and `auto` are not supported.

| Request | What it does |
| --- | --- |
| `POST /v1/runs` with `{"agent":"mind","input":"Review this change"}` | Starts the run and returns it with `202 Accepted`. |
| `GET /v1/runs/{id}` | Returns the state, pending `approvals`, answer or error, known cost in USD, restart count, and last event number. |
| `GET /v1/runs/{id}/events` | Replays stored events and follows new ones until the run ends. |
| `POST /v1/runs/{id}/cancel` | Stops further work on the run; repeating it is safe and does not change an ended run. |

Supply `Idempotency-Key` on submit to retry safely: the same caller, key, agent, and input return the original run with `200 OK`, even after a restart, and reusing the key with different input or agent returns `409 Conflict`.
Keys longer than 255 characters return `400 Bad Request`.
A caller is the mapped requester when there is one, otherwise the key itself; other callers' runs return `404 Not Found`.
A run is `running` or `waiting` for tool approval, then ends as `completed`, `failed`, or `cancelled`.
An ended run's `cost_usd` includes recorded usage across attempts and the cost of subagent results it received, and is `null` if a complete price cannot be determined from that evidence.
Submission is unavailable while the runtime starts or stops.
Ended runs are kept for 30 days, then removed when another run is submitted, but the agent's conversation stays in its session store.
An `Idempotency-Key` stops matching 30 days after its run ended, so a retry after that starts a new run.
Removing a bearer key does not stop the runs it started; cancel them first.

## Approve a tool call

A key mapped to a human requester can [approve required tool calls](https://docs.mindroom.chat/tool-approval/) for that requester's runs while they still have access to the agent.
Gated tools stay hidden from runs started with unmapped keys and from subagents started by a run.
Anyone holding the key can approve, so do not give it to the agent or its worker.
Each entry in `approvals` (empty when nothing is waiting) and each `approval_requested` event has `approval_id`, `tool`, `agent`, redacted `arguments`, and `expires_at`.
If `arguments` is `null`, the call cannot be reviewed in full and can only be denied.
Send `POST /v1/runs/{id}/approvals/{approval_id}` with `{"decision":"approved"}` or `{"decision":"denied","reason":"Not today"}`.
`reason` is optional.
The endpoint returns the run with `200 OK`, including on a retry of the same decision.
A new decision returns `409 Conflict` after expiry, cancellation, or a different answer.
An `approval_decided` event reports the `approval_id`, `decision` (`approved`, `denied`, or `expired`), and `reason`.
Background shell commands the agent left running stop when the run starts waiting for an answer.
Pending requests and saved decisions survive restarts.
If the server dies while executing approved calls, the agent may ask again for any approved call that had not started instead of running it automatically.

## Follow events

The server-sent event stream uses consecutive IDs for `tool_started`, `tool_finished`, `approval_requested`, `approval_decided`, `message`, `restarted`, and `ended` events.
Reconnect with `?after=N` or `Last-Event-ID: N` to resume after the last stored event you received.
Unfinished prose arrives as `text` events without IDs, starting with the full unfinished text for a new follower; the next `message` replaces that text.
Closing the connection does not stop the run.
If the server stops, the stream can close without an `ended` event; reconnect from the last numbered event you received.

## After a restart

MindRoom continues an interrupted run without automatically repeating tool calls and keeps an answer that had already finished.
A call cut off while it ran may have worked: `restarted` and the run's `unknown_calls` identify those calls, and the agent decides whether to check the result or do more work.
Cancellation does not undo effects that already happened.
The run fails after more than five consecutive restarts in which no tool call finished, or if its agent or access is no longer available.
