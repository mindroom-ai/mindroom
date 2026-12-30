> CLI Reference — check-active-responses. Public page: https://docs.mindroom.chat/cli/ · Task map: `page__cli__index.md`


## check-active-responses

Check whether a restart would interrupt live work in the running MindRoom: Matrix responses, OpenAI-compatible requests, voice calls, and background script runs.
Run it before restarting, upgrading, or reloading a configuration that restarts agents.

```bash
mindroom check-active-responses
mindroom check-active-responses --json
mindroom check-active-responses --details
mindroom check-active-responses --wait 1800
```

| Exit code | Meaning |
| --- | --- |
| `0` | Runtime ready, admission open, and no active Matrix work, OpenAI requests, voice calls, or interruptible script runs. |
| `1` | Matrix work, OpenAI-compatible requests, voice calls, or interruptible script runs are active. |
| `2` | Status unavailable, including startup, replacement, connection failure, or an incompatible server. |

The snapshot reports these counts:

| Field | Counts |
| --- | --- |
| `active_matrix_operations` | Admitted Matrix work, including planning and waits for a response lock; nested work counts separately, so this is not a count of unique responses. |
| `active_openai_requests` | OpenAI-compatible chat completions until their response body finishes, plus active [Run API](https://docs.mindroom.chat/run-api/) tasks. |
| `active_calls` | [Voice calls](https://docs.mindroom.chat/voice-calls/) an agent has joined or is joining; a restart, or a reload that restarts the call agent, drops the agent from the call. |
| `interruptible_script_runs` | Unfinished [background script runs](https://docs.mindroom.chat/tools/background-scripts/) that a restart would interrupt. |
| `recoverable_script_runs` | Script runs that survive a restart; they do not make the runtime busy, but treat them as busy before a change that [interrupts them](https://docs.mindroom.chat/tools/background-scripts/#lifecycle-and-failure-semantics). |

Persisted approval waits, unadmitted queued messages, and unrelated background jobs are not counted.
The result is a point-in-time observation, not a restart lock, so new work can start right afterward.
The check needs the bundled API running inside `mindroom run`; with multiple processes, check each one.

`--details` adds one row per active response or call with `channel` (`matrix`, `openai`, or `call`), `responder` (the agent or `team/<team-name>`), and `requester_id`, plus `script_runs` rows with `run_id`, `responder`, `requester_id`, and `recoverable`.
Unknown identities are `null` in JSON and shown as unknown in text.
Detail rows need not match `active_matrix_operations`, because work can be busy before a response identity exists.
`--details` requires `MINDROOM_API_KEY` in the selected runtime environment, including when browser proxy authentication is enabled; a missing or rejected key exits `2`.
Aggregate output never includes identities.

`--wait SECONDS` polls every 5 seconds while busy and exits as soon as the runtime is idle.
If work is still active at the deadline, it exits `1` with the last busy snapshot, and an unavailable result ends the wait immediately with exit `2`.
A request that times out is retried until the deadline and exits `2` only if the last request also times out.
Only the final snapshot is printed, and the total runtime can exceed `--wait` by up to one request timeout.

The CLI reads the unauthenticated `GET /api/responses/activity` endpoint, or `GET /api/responses/activity/details` with a bearer token for `--details`.
The URL comes from `--url`, then `MINDROOM_URL` from the selected environment, then `http://127.0.0.1:8765`.
`--config` selects the environment and `--timeout` sets each request's timeout (10 seconds by default).
`MINDROOM_API_KEY` is sent only over HTTPS or loopback HTTP, and redirects are not followed.
