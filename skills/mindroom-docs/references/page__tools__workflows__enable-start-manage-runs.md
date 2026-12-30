> Workflows — Enable, start & manage runs. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`

# Workflows

The `workflow` tool lets an agent run a Python script in the background that runs agents, calls the agent's tools, and returns one report.
The script defines `def main(args):`, and MindRoom calls it.
Every `agent()`, `tool()` and `shell()` call of the script is saved with its result as a node of the run.

A run that stopped or failed can be resumed: its saved calls are reused, and only what changed or failed runs again.
A run that a MindRoom restart interrupts is resumed the same way on its own.
See [Choose The Right Python Mode](https://docs.mindroom.chat/tools/code-mode/#choose-the-right-python-mode) if you need a live process, scheduled check, sandboxed computation, or inline tool batch instead.

Treat `workflow` as trusted arbitrary code with authority comparable to `shell`.
The script is ordinary Python, so nothing restricts its imports, file access, subprocesses, or network clients.
Enabling `workflow` also lets the agent run the other agents of its room; see [Agents](#agents).
Everything workflow agents say or send each other is visible to the room, so run workflows in a private room for private work.

## Enable The Tool

The `mindroom config init` starter gives Mind the `workflow` tool with `defer: true`.
Local execution without a worker requires Linux; on macOS, use a dedicated worker.
Hosted instances do not support `workflow` because it cannot run on their shared `static_runner` sidecar.
Add `workflow` to other agents, together with the toolkits their scripts call.

```yaml
agents:
  builder:
    display_name: Builder
    role: Run checks over a repository and report the result.
    model: default
    rooms: [engineering]
    tools:
      - workflow:
          max_concurrent_runs: 8
          max_tool_calls_per_minute: 600
      - shell
      - file

background_tool_jobs:
  enabled: true
```

| Option | Default | Meaning |
|--------|---------|---------|
| `max_concurrent_runs` | `8` | Unfinished top-level runs one requester may have with one agent; a run inside another run does not count |
| `max_runtime_hours` | `72` | Working time one run may use, `0` for no limit; see [Working time](#working-time) |
| `max_tool_calls_per_minute` | `600` | New `tool()` and `shell()` calls per minute for one run; a call above the rate waits for the minute to have room, it does not fail |
| `max_concurrent_agents` | none | Ceiling for the `max_concurrent` a call asks for: a start that asks for more gets this many |
| `large_run_notice_usd` | `10` | Projected cost at which a run is marked as large, `0` for never by cost; see [Cost Limit](#cost-limit) |

In a room, a run is a background job, so `workflow_write(action="start", ...)` needs `background_tool_jobs.enabled: true` and `workflow` must not be in `background_tool_jobs.exclude_toolkits`.
Otherwise a call from the agent's own reply fails with `Workflows need background tool jobs. Set background_tool_jobs.enabled: true and do not exclude workflow.`
An operator [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rule for `workflow_write` asks before anything starts, as for any other call (timed grants are scoped per `action`).
A plugin's `tool:before_call` or `tool:environment` hook that declines `workflow_write` (`action="start"` or `action="resume"`) also starts nothing, and `tool:after_call` hooks receive the run's report when it ends.
A restart of MindRoom while the run is unfinished is the exception: the continued job delivers the report to the conversation, and the `tool:after_call` hooks of the call that started it do not run.
Do not rely on an after-call hook running exactly once for a workflow call.

### Headless turns

In a standard [headless turn](https://docs.mindroom.chat/headless/#let-an-agent-run-a-workflow) with managed workflows enabled, `workflow_write(action="start")` and `action="resume"` create session-owned background jobs. By default, they return a handle as soon as the run binds. If a positive `background_after` wait expires or steering releases the call before binding, the handle has a `job_id` but no `run_id` yet. Use `job(action="list")` to check the binding, `job(action="wait", job_id=...)` to await a result, or `job(action="collect")` to read ended results.

`workflow_write(action="cancel", run_id=...)` cancels and drains just that run's job; `job(action="cancel", job_id=...)` does the same by job ID, even before binding. Ending, interrupting, or cancelling the send cancels and drains **all** its active jobs. Ended jobs remain accessible in the same open session, so wait or collect before answering if you need an active job's result.

Minimal and nested headless calls stay inline: they wait for `{run_id, status, report}` (or `error`), and cancelling the task awaiting an inline call stops its live run. Headless workflows need local process supervision on Linux or macOS. Only the owning headless conversation can inspect, save, resume, or cancel its runs. Workflow nodes and Code Mode cannot call the workflow toolkit.

## Functions

Workflow operations are split into read-only `workflow_read(action=...)` and mutating `workflow_write(action=...)`:

```text
workflow_read(action="help")
workflow_read(action="list")
workflow_read(action="get", run_id=..., nodes="active", messages=False, include_source=False)
workflow_read(action="node", run_id=..., node_id="n4")
workflow_write(action="start", source=None, path=None, name=None, args=None, title=None, description=None, max_concurrent=16, resource_profile=None, max_cost_usd=None)
workflow_write(action="cancel", run_id=...)
workflow_write(action="steer", run_id=..., message=...)
workflow_write(action="amend", run_id=..., source=None, path=None, reason=...)
workflow_write(action="skip", run_id=..., node_id="n10", reason=..., attempt=None)
workflow_write(action="resume", run_id=..., source=None, path=None, rerun=None, max_cost_usd=None)
workflow_write(action="save", run_id=..., name=..., description=None)
```

- `action="start"` takes exactly one of `source` (inline Python), `path` (a file in the agent's workspace), or `name` (a saved workflow under `workflows/<name>.py`) and by default returns `{job_id, run_id, status, title, progress_revision}` for a room run.
  `description` explains the goal on the run card and defaults to the first non-empty line of the script's module docstring.
  The report reaches the agent through the [background job](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) of the run, in full; a failed run delivers the last 4 KiB of the script's output and traceback.
  `max_cost_usd` limits when the run can start new work; see [Cost Limit](#cost-limit).
  Start and edited resume compile the resolved Python before changing a run or launching a worker, reporting syntax errors and obvious `main(args)` mistakes without executing the script.
- `action="help"` returns the `mindroom.workflow` SDK guide and the available agents, models, and saved workflows.
- `action="get"` returns status, attempt, timestamps, cost limit, remaining working time, usage, waiting and failed calls, and the calls `nodes` selects: `active`, `failed`, or `all`.
  The `logs` field holds the current attempt's last 20 log entries, including script `log()` messages and engine warnings.
  Each returned node includes its phase, attempt, generation and cache status, plus a short result preview when available.
  Pass `include_source=True` to see the run's current script.
  Pass `messages=True` to include the full, uncapped peer message history (`messages`) and shared state (`shared_state`).
  The `amendments` field, when present, gives recent proposal receipts with their author, reason, source digests, and decision, without returning the proposed source.
  For a run that has ended it also returns `result`: the report, or why the run has none.
  See [Cost](#cost) for `usage`.
- `action="node"` inspects a single call by its display ID and returns its state, request, result or error, and links.
  Oversized requests, results, and error messages are returned as text previews ending in `... [truncated]`.
  Pass `mindroom_output_path` to save the complete, untruncated detail as typed JSON instead of returning a preview.
  Use the request and links to check the effects of an `indeterminate` call before naming it in `rerun`.
- `action="cancel"` stops the run's script and ends the run `cancelled`; its finished calls stay saved.
  Cancelling the run's job, for example with `!cancel_job`, does the same.
  A call of a run, its script's or one of its agents', cannot cancel that run or a run it is inside: it is refused with `A call of a run cannot cancel that run or one it is inside. Return from main() or raise to end the script.`
  The plain `script` tool's `script_read` and `script_write(action="cancel")` neither list nor stop a run's script.
- `action="resume"` starts the next attempt of a run that has ended and returns the same handle, with the ID of a new job; see [Resume A Run](#resume-a-run).
- `action="list"` returns this conversation's recent runs for the calling agent and requester, plus the saved workflows in the agent's workspace (`name`, `description`, `args`).
- `action="save"` saves an owned run's script to `workflows/<name>.py` so `workflow_write(action="start", name=...)` or `run(name, args)` can run it again; see [Saved Workflows](#saved-workflows).

Each node returned by `get` or `node` includes `started_at`, `ended_at`, and `duration_seconds`.
The duration is wall-clock submit-to-settle time in seconds, rounded to three decimal places, or `null` while unsettled or if the timestamps are missing or invalid.
It includes queueing and waits; parallel calls overlap, so do not sum their durations to measure the run.
Cached nodes keep the timestamps from the attempt that produced them.

A run belongs to the agent and the requester that started it.
Another requester, or another agent, gets `No workflow run <id> in your runs.` for its ID, exactly as for an ID that does not exist.

Where a call cannot become a background job, such as inside a subagent or a minimal-mode agent, `workflow_write(action="start", ...)` and `workflow_write(action="resume", ...)` wait for the run and return the report themselves.
Cancelling that call cancels its run, unless another call still waits for the same run.
The same call delivered again finds its own run: it waits for it, or returns the report the run ended with, and runs nothing a second time.
A run that another call resumed since belongs to that call: the earlier one neither cancels it nor returns its report, and ends with `Run <id> was resumed by another call.`

## Steer Or Amend A Live Run

The original requester can intervene in a root run through the owning agent's own Matrix bot in the exact room and thread, with current direct workflow tool access and the usual approval and hook policy.
Calls through a team, including an ad hoc team, cannot use live controls, and a direct turn cannot control a run started through a team's bot or another agent's bot.
An interactive approval card for a live control can expose the submitted arguments to the room, even though the workflow progress card does not.
These calls return inline; omit `background_after`.
Headless sessions, unattended or indirect calls, delegated children, and restricted turns cannot use them.

- `steer` delivers `message` to the script's ordinary `inbox()` with `origin="owner"` without interrupting the script or changing earlier reads.
  Only the script inbox receives this owner mail, including saved code called inline with `run()`, not an agent or session named `script`.
  The delivery receipt does not mean that the script read or acted on the instruction.
- `amend` queues a complete replacement script (`source` or workspace `path`) and a short `reason`, without editing the original file.
  There can be one pending proposal per run, and `queued` is not acceptance.
  An automatic follow-up tells the original owning agent in the original thread when the proposal settles, provided the agent and requester still have access there.
  To verify an outcome if no feedback arrives, use `workflow_read(action="get", run_id=...)` and match the proposal ID in `amendments` for `applied`, `rejected`, or `overtaken`.
  This list shows only the ten most recent proposals.

For example, queue a replacement that inserts a benchmark before review while the existing tests run.
Keep the code that leads to the test and all other completed calls the same.
No checkpoint is needed: validation starts before the next new top-level durable call or a successful return from `main`, never partway through a call, parallel group, or nested workflow.
An outstanding peer or human wait can delay that boundary indefinitely.

The same worker runs the replacement against the saved outcomes, including failures and uncached calls, without dispatching those calls again.
An omitted or changed call, extra work inside a finished group, or unavailable evidence rejects the proposal and leaves the original script running.
On acceptance only the replacement can issue new workflow calls or report, under the same run, attempt, limits, and job.
An automatic restart does not repeat settled calls while an amendment is pending or in its accepted prefix.
On restart, the original script must also reproduce its protected SDK calls, even if an amendment is only queued.
Unlike ordinary replay, a moving deadline such as `sleep_until(datetime.now(UTC) + timedelta(minutes=5))` can stop protected recovery instead of rearming the timer.
That is a failure to recover the original, not a validation rejection that leaves the original running.
Prefer `sleep(300)`, a fixed timestamp, or `sleep_until()` with a deadline derived from the recorded workflow `now()`.
A restarted script that reaches a still-waiting `inbox()` resumes the wait for its configured interval, and a pending amendment cannot be offered until that protected call joins.
If MindRoom restarts during validation, it rejects the interrupted proposal and asks you to resubmit.
The replacement cannot take over if past calls cannot be verified, for example on older runs or with opaque Python inputs.
The replacement runs on a separate thread, so avoid Python features that require the main thread, such as installing signal handlers.
An explicit [resume](#resume-a-run) remains the way to rerun past calls deliberately.
These guarantees cover recorded workflow SDK calls, not file writes, subprocesses, or other side effects done directly in Python.


### Skip a running reviewer

Find the running standalone `agent()` call with `workflow_read(action="get", run_id=...)`, then use `action="node"` to read its `branch.group_id` and zero-based `branch.index` in `parallel()` or `foreach()`.
This also works when a fan-out item calls the reviewer through an inline saved `run()`.
If the current script handles the intended skip, request it directly; otherwise **first** queue a complete `amend` that wraps the identical group or its enclosing saved `run()` with a handler like this, using the reported index:

```python
from mindroom.workflow import AgentError, PartialFailure

try:
    results = run_reviews()  # Keep the same parallel() or foreach() calls.
except PartialFailure as exc:
    error = exc.errors.get(9)
    if set(exc.errors) != {9} or not isinstance(error, AgentError) or error.kind != "skipped":
        raise
    results = exc.results
```

For nested fan-outs, follow the recorded branch indexes through each enclosing `PartialFailure` before accepting the innermost skip.
**Then** call `workflow_write(action="skip", run_id=..., node_id="n10", reason="Nine reviews suffice")` without waiting for the amendment to apply, supplying the observed `attempt` if it is not the first attempt.
This targets one currently running reviewer, not sessions, proxy calls, or a structured answer's correction turn.
Older workflow workers refuse the skip without stopping the reviewer.
A `requested` receipt is not proof of a skip.
The original owning agent gets an automatic follow-up on the reviewer's outcome, subject to the same access checks as amendment feedback.
If no feedback arrives, inspect `workflow_read(action="node", run_id=..., node_id=...)` and confirm the current retained node is from the requested attempt.
These reads are not a complete audit log.
An answer that won the race is kept, and the pending amendment can still apply at an ordinary cut.
A stop with unknown effects is not a clean skip or an undo.
If a reviewer may need to be skipped, give it the review material upfront or use known read-only tools.
Even `git diff` through a general shell tool can count as a possible write and prevent a clean skip.
The skip-specific cut opens only after the group has settled and the original would fail from the skip alone.
An uncaught failure without an accepted replacement still fails the run, with the other results retained at their original positions.
Ordinary resume of the same call reuses a clean skip; use explicit `rerun` to retry it deliberately.
Keep a skip-capable backend when recovering or resuming workflows with recorded skips, including runs that have already ended.
An older backend can dispatch the same reviewer again on ordinary resume or lose a queued amendment during recovery after interruption.
