> CLI Reference — headless. Public page: https://docs.mindroom.chat/cli/ · Task map: `page__cli__index.md`


## headless

Run a MindRoom agent or team from a script or terminal without Matrix or a running daemon.
`mindroom headless` requires POSIX (Linux or macOS).
The commands never prompt interactively, and stdout defaults to JSON even on a terminal.

```bash
mindroom headless run --model ollama:llama3:8b 'Explain what a checksum is.'
cat changes.diff | mindroom headless run -a reviewer --stdin 'Review this diff.'
mindroom headless run --resume latest 'Summarize the earlier findings.'
mindroom headless run -a reviewer --schema review.schema.json 'List the biggest risks.'
mindroom headless run -a reviewer --local-tools -C ./project 'Summarize the project files.'
```

Use `-a NAME` for a configured agent or `-t NAME` for a configured team.
Without a target, `-m` takes a config model alias, `name@level`, or `provider:id`; omit `-m` to use a discovered `models.default`.
For an ad-hoc agent, `-T` accepts repeated or comma-separated tool names, and `--instructions` sets its instructions.
`-c PATH` or a nonempty `MINDROOM_CONFIG_PATH` selects a file and fails if it is missing; `-c` takes precedence.
Otherwise the CLI checks `./config.yaml` and then `~/.mindroom/config.yaml`.
A standalone `-m provider:id` run skips this implicit discovery and reads provider API keys from the process environment.
`--resume` keeps the original target, workdir, and other session settings, and warns when the saved config or an included file has changed.
`--schema` accepts a JSON Schema object inline or a file path and returns the validated value in `parsed`.

Each turn normally blocks until done; `--detach` returns the session ID after the worker passes startup checks.

```bash
session_id=$(mindroom headless run -a reviewer --detach 'Review the release notes.' | jq -r .session_id)
mindroom headless list --limit 5 --format text
mindroom headless status "$session_id"
mindroom headless wait "$session_id" --timeout 30
mindroom headless cancel "$session_id"  # Only if you want to stop the turn.
```

`run --timeout SEC` stops a turn; `wait --timeout SEC` only stops waiting and leaves the turn running.
`--resume`, `status`, `wait`, and `cancel` accept a full session ID, a unique prefix of at least 8 lowercase hex digits (with or without `headless:`), or `latest` for the session whose turn started most recently.
`list` shows up to 20 persistent sessions by default, newest turn first; use `--limit` (`-n`) to change the count.
`list` returns a JSON object with a `sessions` array of snapshots, or one line per session with `--format text`.
For other commands, `--format text` puts the answer on stdout and the session ID and diagnostics on stderr.
`run --format ndjson` streams `run_started`, text and tool events, and a final `result`; it cannot be combined with `--detach`.
Persistent runs keep a separate `events-turn-N.ndjson` for each turn, linked by `events_path`.
`--ephemeral` discards state at exit, returns a null `session_id`, and cannot be detached or resumed.

JSON snapshots use `schema: "mindroom.headless/v1"`; the NDJSON `result` adds `type: "result"` to the same fields.

| Fields | Active (`starting` or `running`) | Terminal (`finished`, `rejected`, or `lost`) |
| --- | --- | --- |
| `session_id`, `events_path`, `turn`, `target`, `pid` | Session and event file, turn number, target `{kind, name}`, and owner PID once known. | Same fields; session and event file are `null` for ephemeral runs or errors without a session, and target and PID are `null` if not known. |
| `ok`, `stop_reason`, `error`, `started_at`, `duration_seconds` | Start timestamp only; the other fields are `null`. | `ok` is a boolean and `stop_reason` explains the outcome; `error` is `null` or an object with `type` and `message`, and duration is `null` if not recorded. |
| `text`, `parsed`, `model`, `model_calls`, `tool_calls` | Empty text, `null` parsed output and model, and zero counters; use events for live output. | Final or partial text, parsed JSON if validated, model name if recorded, and recorded counters. |
| `usage`, `cost_usd`, `cost_unknown` | `null`, `null`, and `false`. | Usage is `null` if no metrics were recorded. Cost includes recorded delegated subagent and workflow spend, or is `null` when no cost was recorded. `cost_unknown: true` means some or all cost could not be determined, including when a model was called but no cost was recorded. |
| `warnings` | Array of warnings, possibly empty. | Same field. |

Use `-s DIR` or `MINDROOM_HEADLESS_STORAGE_PATH` on all five commands to override `~/.mindroom/headless/`.
Headless sessions use private SQLite storage, never the live runtime's storage or configured PostgreSQL databases.
`--local-tools` opts configured agents and teams into running their tools directly on this machine, without a sandbox worker; `-C DIR` selects their working directory.
For an ad-hoc agent, `-T shell` opts into running shell commands locally.
Only use local tools with code and inputs you trust.
See [Headless Runs](https://docs.mindroom.chat/headless/#terminal-and-ci) for feature limits.

| Exit | Meaning |
| --- | --- |
| `0` | Turn completed, detached launch accepted, `list` succeeded, or `status` found the session (even if failed or lost). |
| `1` | Turn failed, reached a limit, or the worker was lost. |
| `2` | Usage or preflight rejection, unsupported platform, session not found, or ambiguous session prefix. |
| `3` | Session busy on resume, `wait --timeout` expired, or the turn is still active after `cancel`'s bounded wait. |
| `130` | Turn interrupted by a signal, cancellation, or `run --timeout`. |

`wait` and `cancel` return the settled turn's exit code once it stops, including `0` if it completed before cancellation took effect.
If cancellation is still pending, exit `3` includes the current snapshot; use `wait` to get the final result.
A turn timeout reports `stop_reason: "timeout"`; a signal or cancellation reports `"interrupted"`.
