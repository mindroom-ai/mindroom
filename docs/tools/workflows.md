---
icon: lucide/network
---

# Workflows

The `workflow` tool lets an agent run a Python script in the background that runs agents, calls the agent's tools, and returns one report.
The script defines `def main(args):`, and MindRoom calls it.
Every `agent()`, `tool()` and `shell()` call of the script is saved with its result as a node of the run.

A run that stopped or failed can be resumed: its saved calls are reused, and only what changed or failed runs again.
A run that a MindRoom restart interrupts is resumed the same way on its own.
See [Choose The Right Python Mode](code-mode.md#choose-the-right-python-mode) if you need a live process, scheduled check, sandboxed computation, or inline tool batch instead.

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
An operator [`tool_approval`](../tool-approval.md) rule for `workflow_write` asks before anything starts, as for any other call (timed grants are scoped per `action`).
A plugin's `tool:before_call` or `tool:environment` hook that declines `workflow_write` (`action="start"` or `action="resume"`) also starts nothing, and `tool:after_call` hooks receive the run's report when it ends.
A restart of MindRoom while the run is unfinished is the exception: the continued job delivers the report to the conversation, and the `tool:after_call` hooks of the call that started it do not run.
Do not rely on an after-call hook running exactly once for a workflow call.

### Headless turns

In a standard [headless turn](../headless.md#let-an-agent-run-a-workflow) with managed workflows enabled, `workflow_write(action="start")` and `action="resume"` create session-owned background jobs. By default, they return a handle as soon as the run binds. If a positive `background_after` wait expires or steering releases the call before binding, the handle has a `job_id` but no `run_id` yet. Use `job(action="list")` to check the binding, `job(action="wait", job_id=...)` to await a result, or `job(action="collect")` to read ended results.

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
  The report reaches the agent through the [background job](agent-orchestration.md#background-jobs) of the run, in full; a failed run delivers the last 4 KiB of the script's output and traceback.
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

## What The Script Can Call

```python
from mindroom.workflow import (
    PartialFailure,
    agent,
    ask_user,
    foreach,
    inbox,
    log,
    now,
    parallel,
    phase,
    random,
    run,
    send,
    shell,
    sleep,
    sleep_until,
    spawn,
    state,
    tool,
)

def main(args):
    phase("Test")
    tests = shell("pytest -q")
    log(f"tests exited with {tests.exit_code}")
    if not tests.ok:
        return agent("Explain these test failures in five lines:\n\n" + tests.output)
    return tool("filesystem.read_file", path="CHANGELOG.md")
```

- `agent(task)` runs one agent turn and returns its answer as text, or as parsed JSON with `schema`; see [Agents](#agents).
- `spawn(name, **options)` creates an agent that keeps its conversation across `s.ask(message)` turns; see [Sessions](#sessions).
- `ask_user(question, options=None)` asks the run's requester in the thread and returns the answer; see [Questions](#questions).
- `send(to, text)`, `inbox(wait_seconds=0)`, `state.get(key, default=None)` and `state.set(key, value)` exchange messages and shared state with the run's agents; see [Peer Messages And Shared State](#peer-messages-and-shared-state).
- `shell(command)` runs a command with the agent's `shell` tool and returns `.ok`, `.exit_code`, and `.output`.
  `.output` is combined formatted text: stdout then `Stderr:` on exit 0, `Exit code N` then `Output:` and `Stderr:` sections on non-zero exit, or `Stopped after Ns.` followed by any output sections on timeout.
  Empty streams are omitted, and tail notices may appear.
  Redirect stderr in the command (`2>/tmp/err.log` or `2>/dev/null`) when you need clean stdout on success.
  Pass `workdir` to change the command's starting directory without changing the workspace.
  The default inline limit is 50 KiB per stream (stdout and stderr separately); redirect to a file and read it for more.
- `tool("fn", **arguments)` calls an unambiguous exact function of the agent and returns its result; qualify it as `tool("kit.fn", **arguments)` or `tool("kit", "fn", **arguments)` when needed.
  Bare names use static tool declarations and published MCP catalogs.
  Qualify calls to Apify, Composio, uncached MCP servers, and plugins without declared function names; these can also make an unrelated bare name ambiguous.
  Name the toolkit as it is registered: another name of it, such as `file` for `filesystem`, is refused as a tool the run does not have.
  `tool("delegate", "run_subagent", ...)` and `tool("workflow", "workflow_write", action="start", ...)` start an agent and a run; see [Runs Inside Runs](#runs-inside-runs).
- `foreach(items, fn)`, `parallel(fn1, fn2)`, and `parallel([fn1, fn2])` run calls in parallel; see [Fan-Out](#fan-out).
- `sleep(seconds)` pauses only the calling branch for a finite, nonnegative duration in seconds and preserves its deadline across restarts.
- `sleep_until(when)` pauses only the calling branch until a timezone-aware `datetime` or an ISO 8601 timestamp with a timezone.
  Use a fixed timestamp or derive it from workflow `now()` so the deadline does not move on replay.
- `phase(title)` groups the calls that follow, and `log(text)` adds a progress line to the run.
- `status(text)` replaces the progress text on the live run card without adding a log entry; `status(None)` or `status("")` clears it.
- `run(name, args=None)` executes the saved workflow `workflows/<name>.py` inline inside the current run and returns what its `main(args)` returns; see [Saved Workflows](#saved-workflows).
- `now()` returns the current UTC time and `random()` a float in `[0, 1)`; both are saved, so a resumed run gets the same values again.
- `shell(..., cached=False)` and `tool(..., cached=False)` run again on every resume; use it for a check of something outside the run.

The script calls the tools the agent has at the time of each call, with the same hooks, approval rules, worker routing, and audit trail as a call from a reply.
A run that a subagent with a narrowed tool list started has only the tools on that list, checked at every call, and never the rest of its agent's tools.
A run that such a run's script starts or resumes has no more than that run, and a resume by a subagent with a shorter list leaves the run only what both lists hold; a later resume never gives tools back.
A turn that is limited to some of its agent's tools in another way, such as a listening turn, starts and resumes no run: `A turn that is limited to some of its agent's tools cannot start or resume a workflow.`
A plain script of the `script` tool cannot call the `workflow` tool.
`compact_context`, `dynamic_tools`, `slack`, and functions that stop the agent's current model step are never available to a script.
Do writes (files, git, HTTP) through `shell()`, `tool()` or an agent, never with plain Python: those calls are saved with their results, and the Python between them is not.
A call whose tool was started and that did not return its result ends `indeterminate` and is never run again on its own.
That holds whatever came between: the tool raised, a plugin's check withheld its result, the answer was lost on the way from a worker, or MindRoom stopped.
The error still starts with what the tool said.
Only a call that provably never reached its tool fails as safe to run again: a hook or an approval refused it, the shell tool refused the command before running it, a worker refused the request in its own words, or the call was never sent to its worker.

## Agents

```python
agent(task, *, agent_name=None, title=None, name=None, model=None, system_prompt=None, schema=None,
      tools=None, skills=None, knowledge=None, profile=None, minimal=False, timeout=None, output_path=None,
      dedicated_worker=None, resource_profile=None, sandbox=None, mount_dir=None, mount_read_only=None,
      include_stop_reason=False)
```

`agent(task)` runs a fresh copy of the run's agent with its tools and no memory of the conversation, so the task must hold everything the turn needs.
Pass the task as the first argument or as `task=`.
The turn runs as a [subagent](agent-orchestration.md) of the run's agent, with the same rules as `run_subagent`: its tools, hooks, approval rules, budgets, and the limit on nested subagents.

Pass `include_stop_reason=True` to get `AgentResult(answer, stop_reason)` instead of just the answer.
Its `.answer` is the same text or parsed JSON you would otherwise get.
For example, `.stop_reason` can be `'cost_limit'` when the agent wraps up at its budget.
`None` means no persisted stop reason is available, not a guarantee of exhaustive completion.
Return the fields you need in a JSON report, not the `AgentResult` itself.

| Option | Meaning |
|--------|---------|
| `schema` | A JSON Schema; the call returns the parsed JSON value that matches it instead of text. See [Structured Output](#structured-output) |
| `agent_name` | Run that configured agent, with its own tools, instead of a copy of the run's agent |
| `title` | Display label only; it does not address a peer or change which result is reused on resume |
| `name` | Peer address and fallback display label; it does not select the configured agent |
| `model` | Any configured model name, such as `haiku` or `opus@high` |
| `system_prompt`, `tools`, `skills`, `knowledge`, `profile` | Shape a copy of the run's agent, as the same arguments of `run_subagent` do. `tools`, `skills` and `knowledge` narrow the copy only together with `system_prompt`, and an empty list gives it none |
| `minimal` | Run the turn in minimal mode |
| `timeout` | Seconds of work, after which the turn is cancelled and the call raises with kind `timeout`. Time spent waiting for an approval does not count, and the work before an approval or a restart does. The turn is stopped on time also between two attempts of the run; the time MindRoom itself is down counts as work |
| `output_path` | Also write the answer to this workspace file; not together with `schema` |
| `dedicated_worker`, `resource_profile`, `sandbox`, `mount_dir`, `mount_read_only` | Those of `run_subagent` |

You can pass both `name="be"` for peer messages and `title="Backend API"` for display.
An unnamed call without a title uses the branch label or the first line of the task.
Labels are redacted and cut to 80 characters, ending in `... [truncated]` when cut.

A run may name itself, every agent in its agent's `delegate_to`, and every other agent whose bot is in the run's room and that may reply to the requester there.
So an agent with `workflow` can run the agents of its room without a `delegate_to` entry for them.
`workflow_read(action="help")` lists the `delegate_to` agents and the agents configured for the room.
That list is read from the configuration alone; whether a listed agent's bot is in the room and may reply to the requester is checked when the call starts.
While the bot of a room's agent has not finished starting, for example right after a restart, or the requester's access to that agent is still loading, the call is not refused: it waits and starts once both are known.
An agent whose bot failed to start for good is waited for in the same way, until the run is stopped or its working time ends.
A run that a member of a configured team started while it answered in that team is the team's: the team's bot must be in the room, and the requester's access to the team is what counts.
A run that an agent started while another agent ran it as its child is served by the calling agent's bot, and the requester must still reach both agents: the calling agent's bot grants nothing the child's own access does not.
Every call of a run takes the same check before it is saved or sent: the run's saved tool list, then the access of the run's agent as it is now, and the serving bot's place in the run's room.
That holds for `tool()`, for an agent behind `tool("delegate", ...)`, for `agent()`, and for each attempt.
A call made while that access cannot be answered yet, for example while the bot is restarting, waits and is asked again.

A turn that fails raises `AgentError`, whose `kind` says how: `failed`, `cancelled`, `skipped`, `timeout`, `schema`, `refused`, `interrupted`, or `indeterminate`.
A turn that may not start, for example because the model name is unknown or the agent may not reply to the requester, is `refused` with the sentence `run_subagent` gives.
`tools`, `skills` or `knowledge` without `system_prompt` is refused with `tools, skills and knowledge narrow a copy only together with system_prompt=.`
If `name="reviewer"` is a configured agent but `agent_name` is omitted, the run logs `name="reviewer" only labels or addresses the node; it does not select an agent. Use agent_name="reviewer" to run that agent.`
Stopping one agent from the Sub-agents panel fails only that call with kind `cancelled`; the run goes on.
A [reviewer skip](#skip-a-running-reviewer) that proves a clean stop raises `AgentError(kind="skipped")`, even if the reviewer had completed a read-only call.
A failed, timed-out, or stopped turn that may have written ends `indeterminate` instead; this also applies to a requested skip when the outcome or effects are unknown.
On an indeterminate agent call, `exc.cause == "timeout"` explains that the turn ran out of time; `exc.cause` is otherwise `None`.
`exc.kind` still governs replay safety: `indeterminate` means check for side effects before retrying, regardless of `exc.cause`.
No resume runs it again without `rerun`.
A turn proved not to have written keeps its failure kind; a clean skip stays skipped instead of running again on ordinary resume.
A Stop while background jobs are off cannot read an agent's turn, so an agent that was given a job ends `indeterminate` then too.
A Stop of the run asks all its agents to end at once and waits up to 30 seconds for them together, then reads what each agent did.

While an agent's tool call waits for an approval, the agent's call shows `waiting`, and so does the run when no other call of it is working.
Time the run spends `waiting` is not charged to its [working time](#working-time).
A denied card, and one that expired after `tool_approval.timeout_days`, denies that one tool call, and the agent goes on with its turn.
A `tool()` or `shell()` call of the script that needs an approval shows `waiting` in the same way, and a denial raises `ToolError` with kind `denied`.

An agent of a run acts in the room and the thread the run was started in, for the run's requester.
Use `workflow_peers.send_peer_message(to="script", text=...)` to report back to the script.
`matrix_message(action="send")` refuses the inherited conversation; an agent can still read it, start a new thread with `new_thread=True`, or send to another thread or room it can access.

The agents of a run are not listed among the conversation's background jobs: the run reports them, and `workflow_read(action="get", ...)` shows each as a node whose `links` hold the IDs of its job and subagent and the agent and model it ran as.
An agent keeps running when the attempt that asked for it ends, and the next attempt waits for the same turn instead of starting another.
Cancelling the run stops its agents, and a call whose prompt or options changed stops the agent of the old call.

### Structured Output

```python
check = agent("List factual problems in this report.\n\n" + draft,
              schema={"type": "object", "required": ["problems"],
                      "properties": {"problems": {"type": "array", "items": {"type": "string"}}}})
if not check["problems"]:
    ...
```

With `schema`, a JSON Schema as a dict, `agent()` returns the parsed JSON value instead of text; JSON `null` is a value like any other.
It needs no special tool, so it works with every model, in standard and in minimal mode.

- The schema is checked first.
  One that is no valid JSON Schema fails the call with kind `schema` and `schema is not valid JSON Schema: <path>: <reason>.` before any agent starts.
  A `$ref` or `$dynamicRef` must point inside the schema, as `#/$defs/name` does.
  One that names a URL or a file, or nothing in the schema, fails the call the same way, and nothing is ever fetched.
- The agent gets the prompt, then `End your answer with one fenced json block that matches this JSON Schema:` and the schema.
- The value is the last fenced `json` block of the answer, or the whole answer when it has none.
- An answer without a JSON value, or with one that does not match, is corrected by the same agent in a further turn: `Your answer did not match the schema: <error>. Reply with only the corrected fenced json block.`
  The agent keeps its conversation, each turn is a job and a [cost](#cost) entry of its own, and the turns share the call's `timeout`.
- After 5 turns the call raises `AgentError` with kind `schema`: `Agent '<name>' did not return JSON matching the schema after 5 attempts. Last error: <error>.`
  A resume runs it again unless a tool call in any turn may have written, in which case it is `indeterminate` and must be named in `rerun` to run again.
  A recorded read-only tool call does not by itself prevent replay.
  The same holds when a further turn fails, is cancelled, times out or is cut off by a restart: what an earlier turn did still counts.
- `schema` and `output_path` cannot be used together, since the file would hold an answer before it is checked.
  Such a call fails with kind `schema` before any agent starts.
- The schema is part of what the call is, so a resume with another schema runs the call again.

To persist validated JSON, get the value from `agent()` and save it with a separate replay-safe `tool()` call:

```python
import json

from mindroom.workflow import agent, tool

value = agent("Summarize the report.\n\n" + draft, schema={"type": "string"})
receipt = tool("filesystem.write_file", path="summary.json", content=json.dumps(value, indent=2))
if not isinstance(receipt, str) or not receipt.startswith("Wrote "):
    raise RuntimeError(receipt)
```

Avoid script-level `open()` for writes: the script runs again on replay.
Check for the `Wrote …` confirmation because `filesystem.write_file` returns errors as text.
The write requires the owning agent's `filesystem` toolkit; if it is unavailable, use `shell()` for the write instead.
The full node request, including the encoded content, must fit within 1 MiB; for larger data, have `shell()` work with workspace files rather than embedding the data in its request.
Like any cached `tool()` node, a resume reuses the saved receipt rather than rewriting a manually deleted file unless you rerun that node.

## Sessions

```python
s = spawn(name, **options)
answer = s.ask(message, *, schema=None, timeout=None, include_stop_reason=False)
```

Pass `name` positionally or by keyword; it is the session's label and peer address.
The agent, persona, output, and worker options match [`agent()`](#agents).
Supply the task as `message` to `s.ask()`, with optional `schema` and `timeout`; each call runs one turn and returns the answer as text or, with `schema`, parsed JSON.
As with `agent()`, pass `include_stop_reason=True` to get an `AgentResult`.

```python
from mindroom.workflow import shell, spawn

def review_loop(task, test_command):
    dev = spawn("dev")
    reviewer = spawn("reviewer", system_prompt="Review diffs. Reply APPROVE or list problems.")
    dev.ask(f"Implement and commit: {task}")
    for _ in range(5):
        tests, review = shell(test_command), reviewer.ask("Review `git diff main`.")
        if tests.ok and review.startswith("APPROVE"):
            return review
        dev.ask(f"Fix and commit.\n\nTests:\n{tests.output}\n\nReview:\n{review}")
    return "Not approved after 5 rounds:\n" + review
```

- Turn 1 launches a fresh child named after the session; later turns continue that same child with `continue_subagent` semantics (same child session, conversation history, model, and persona).
- Each turn is its own background job and usage entry, and the graph shows turn nodes linked to their session node with a turn count.
- A session handles one turn at a time: calling `s.ask(...)` while `s` is already in a turn fails with `Session '<name>' is already in a turn. Wait for it or spawn another agent.`.
- Different sessions can run concurrently, for example `parallel([lambda: a.ask(x), lambda: b.ask(y)])`.
- On resume, a turn whose message and earlier session history match its saved turn is reused from cache.
  A new turn after the last saved turn continues the saved child.
  If an earlier turn changed or reran as a new generation (in any lane), later turns of that session miss too.
  The first changed turn after saved turns starts a fresh child with an `Earlier conversation:` transcript for ordinary sessions or the verified message history for forks.
- Peer messages queued for a session between turns are placed in front of its next `s.ask(...)` message under `Messages received since your last turn:`.

### Branch a conversation

```python
from mindroom.workflow import parallel, spawn


def main(args):
    researcher = spawn("researcher")
    researcher.ask("Investigate the cause of the slow build.")
    a = researcher.fork("quick-fix")
    b = researcher.fork("long-term-fix")
    researcher.ask("Write a short status update for the team.")
    return parallel([lambda: a.ask("Propose a quick fix."), lambda: b.ask("Propose a long-term fix.")])
```

`fork(name=None)` branches the conversation through the source's latest `ask()`, including stored tool calls and results, without calling the model or running those tools again.
Every `ask()` through that point must have succeeded; a fork cannot skip a failed ask.
An ordinary session can finish a turn after resuming under a different policy or switching to a newly granted, already configured model mid-turn, but that turn cannot be included in a fork.
A pinned branch instead fails to resume after approval if its policy changed and refuses mid-turn switches to newly granted models.
You can fork before the first `ask()` or fork an existing branch.
The branch registers under its own peer name, but regular named `spawn()` and `agent()` calls can still share a name and receive the same peer messages.
The branch retains the source's agent options except `output_path` and does not see later turns in the source or other branches.
Normal history limits still apply.
Wait for a busy session to finish before forking: a fork needs a settled history that can still be replayed, and refuses rather than substituting a transcript if history was lost or compacted.
The source rows must still be available until the branch's first successful `ask()`.
Once a branch `ask()` succeeds, even rerunning its first `ask()` uses the branch's own inherited rows instead of rereading the source.
A rerun cannot restore inherited history that was pruned or compacted in the branch.
Continue a branch with its workflow's `ask()`, not `continue_subagent`.
A branch needs a compatible agent, model, persona, tool, and worker policy to do new work.
The model check covers settings authored in config, such as a saved Ollama `host`, not the primary operator's routing, credentials, network, or environment settings such as `OPENAI_BASE_URL`.
For MCP, fork policy compatibility covers function filters, not endpoints or credentials.
For files in scratch space, the branch can replay a stored receipt but does not copy the file bytes.

## Questions

```python
when = ask_user("When shall the report go out?")
if ask_user("Deploy to production?", ["Yes", "No"]) == "Yes":
    shell("make deploy")
```

`ask_user(question, options=None)` shows the question in the run's thread and returns the answer of the run's requester.
With `options`, a list of strings, the answer is one of them; without, it is free text.
Only the branch that asks waits: the other items of a `foreach` or `parallel` keep running, and the question holds none of the run's `max_concurrent` places.
The run shows `waiting` once nothing else of it works, and that time is not charged to its [working time](#working-time).

- The question is one card in the thread, a notice from the run's agent that carries `io.mindroom.workflow_question` with `run`, `node`, `question_id`, `requester`, `text`, `options`, `free_text`, `status` and `answer`.
  `status` is `open`, `answered` or `cancelled`, and the card is edited when it changes.
- Its text for other clients is `Question q3fa91c: <text> 1. Yes 2. No. Answer with !answer q3fa91c <number or text>.`
- `!answer q3fa91c 2` answers with an option's number or its text, and `!answer q3fa91c after lunch` with free text.
  Without the ID, `!answer` answers the requester's only open question in the thread; with several open it asks for the ID shown on the card and answers none.
  An ID without an answer answers nothing, and neither does an ID that two open questions happen to share: answer that one on its card.
- MindRoom Chat answers with the event `io.mindroom.workflow_answer`, `{"run", "node", "option"}` or `{"run", "node", "text"}`, sent in the run's thread as a reply to the card.
- An answer counts only from the run's requester, in the run's room and thread, for the card as it is now, and only while the requester still has access to the run's agent there.
  A question whose card could not be posted yet takes no answer.
  Any other answer event changes nothing and gets `io.mindroom.workflow_answer_rejected` with `{"run", "node", "reason"}` as a reply: `not_for_you`, `wrong_place`, `no_longer_open`, `already_answered` or `not_an_option`.
- The ID is `q` and six hex characters made from the run, the call and how often the call was asked, so two runs in one thread never share one, and neither do a question and the question that replaced it.
- The question waits as long as it takes.
  It stays open across a restart of MindRoom, the card is posted once, and an answer that comes while the script is not running is saved and returned when it runs again.
- The answer is saved as the call's result, so a resume does not ask again.
  A call whose question or options changed asks again, and the old card shows `cancelled`.
- A run that ends closes its open questions: their cards show `cancelled`, and a cancelled `ask_user` raises `WorkflowError` with kind `cancelled`.
- Options that are not a list of non-empty strings fail in the script with `options must be a list of strings, such as ['Yes', 'No'].`
- A question takes at most 20 options of at most 200 bytes each, since an answer is an option's own text and the card must be one event.
  More, or longer ones, fail the call with `A question takes at most 20 options of at most 200 bytes each.` before anything waits.
- The card shows the first 2,000 characters of a long question, or fewer if the card would not be one event, and the first 500 of a long answer, each ending in `... [truncated]`.
  The script gets the whole answer.
- A card that could not be posted is posted again when the script asks again, and every ten seconds by the run itself.
- Agents inside a workflow run can also ask the requester directly through `workflow_peers.ask_user(question, options=None)`.
  It posts the same question card, releases the agent's concurrency slot while waiting, marks the agent `waiting` on `user` (with its job `awaiting_approval`), and returns the stored answer immediately if the same question is asked again after a restart.

## Peer Messages And Shared State

Every agent running inside a workflow automatically receives the run-scoped `workflow_peers` toolkit, which always resolves the run from the child agent's own binding:

```text
send_peer_message(to, text)        send to an agent's name, "*" (all unfinished agents), or "script"
read_peer_messages(wait_seconds=0) return unread {messages: [{from, text, sent_at}], note?}; wait if wait_seconds > 0
list_peers()                       return id, name, status and label of every current agent and session in the run
get_shared_state(key=None)         read one key with its version, or all keys as {key: value}
set_shared_state(key, value, expected_version=None)  write a JSON value, optionally requiring a version match
ask_user(question, options=None)   ask the run's requester with the same question card as the script
```

The script participates under the name `script` with `send(to, text)` and `inbox(wait_seconds=0)` (returns `{messages: [{from, text, sent_at}], note?}`).

```python
from mindroom.workflow import agent, parallel

def main(args):
    fe, be = parallel([
        lambda: agent(
            "Message 'backend' to agree on the API contract. If their reply hasn't arrived, "
            "wait with read_peer_messages(wait_seconds=20). Then build the frontend.",
            name="frontend",
        ),
        lambda: agent(
            "Agree on the API contract with 'frontend'. If you haven't received their proposal, "
            "wait with read_peer_messages(wait_seconds=20). Then build the backend.",
            name="backend",
        ),
    ])
    return f"Frontend:\n{fe}\n\nBackend:\n{be}"
```

- **Addressing.** Mailboxes belong to names, not individual nodes.
  A message sent to a name that no agent holds yet is held (`held: true`) and delivered when an agent with that name starts, so parallel start order does not matter.
  When multiple agents share a name, each gets its own copy, and `"*"` reaches every unfinished agent other than the sender.
  Sending to a name whose agents have all finished fails with `'<name>' has finished and will not read this. Use spawn() to keep an agent you want to talk to.`
- **Delivery.** Running agents that can read peer mail without approval receive unread messages before their next model step without polling.
  Messages are delivered in order and acknowledged when the model answers. Mail that does not fit in the request stays unread.
  Mail that arrives during a final reply can prompt one extra step if it fits and the agent has requests left.
  `read_peer_messages()` only returns mail the agent has not already received; use `wait_seconds` when it needs to wait for new mail.
  Between `spawn()` turns, waiting mail is added to the next `session.send()` prompt and marked read before the model answers, without the next-step delivery checks.
- **Exactly once.** Peer sends, explicit inbox reads, and shared-state operations run in transactions keyed by their operation IDs.
  A provider retry of the same tool call returns the saved result without repeating the operation; a reused call ID in a continued turn or with different arguments is a new operation.
  Script `send`, `inbox`, `state.get` and `state.set` calls are saved as run nodes and replayed on resume like other SDK calls.
- **Reruns.** When an agent runs again as a new generation, unread outgoing messages from its earlier generation are withdrawn, and the new generation starts its read cursor at 0 so it sees what its predecessor saw.
- **Waiting.** `read_peer_messages(wait_seconds)` and `inbox(wait_seconds)` wake on the first message and end when mail arrives or after `wait_seconds`.
  While waiting, the node releases its concurrency slot and shows `waiting` on `peer` (which does not mark the run as waiting for a person).
  When `wait_seconds` runs out with no mail, both return `{"messages": [], "note": "No message arrived within <N> s."}`.
  To avoid long idle waits, use a sensible `wait_seconds` and the run's own limits.
- **Size limit.** A message or shared-state value over 1 MiB is refused with `Too large (<n> bytes, limit 1 MiB). Write it to a workspace file and send the path.`
- **Visibility.** Everything workflow agents say or send each other is visible to the room, so run workflows in a private room for private work.
  Graph frames and the finished run card carry message-count `edges` (`{"from", "to", "kind": "message", "count"}`) and bounded, redacted peer message previews (`messages`), plus bounded, redacted result `preview` text on completed `agent`, `turn` and `tool` nodes; `shared_state` never enters the workflow graph or run card.
  Peer tool calls and results appear in the room's Sub-agents feed like any tool call (redacted and capped), and `workflow_read(action="get", run_id=..., messages=True)` returns the full uncapped message history and shared state to the run's owner.

### Updating a key that peers can also write

In a script, `state.get(key, default=None)` returns the value or the default if absent.
Use `state.get_versioned(key)` for `{found, value, version}` or `get_shared_state(key)` in a child agent for the same fields plus `key`.
A missing key has `found: false`, `value: null`, and `version: 0`; a key that stores JSON `null` still has `found: true`.

Both `state.set(key, value, expected_version=...)` and `set_shared_state` accept `0` to create only if absent or a positive integer to update only on a match.
Pass the JSON value directly, not a `json.dumps` string.
A successful write reports `{key, saved: true, version}` with the new version: `1` for a new key, or one higher for an update.
On conflict, nothing is overwritten and you receive `{key, saved: false, conflict: true, version}`.
Before retrying, read the key again with `state.get_versioned(key)` or `get_shared_state(key)` and recompute the update from the returned value and version.
Omit `expected_version` for last-write-wins, in which case `state.set` still returns `None`.

## Runs Inside Runs

An agent of a run has the `workflow` tool of its agent, so it can call `workflow_write(action="start", ...)` itself.
That call waits for the new run and returns its report to the agent.

- The new run is a run inside the agent's run: it names that run and the agent's call, and the outer run shows it as a group under that call.
- It has its own `max_concurrent`, so an outer run that works on one call at a time does not wait for itself.
- It does not count toward `max_concurrent_runs`.
- Cancelling the outer run, or stopping the agent, cancels it.
- Its cost is part of the outer run's cost, once; see [Cost](#cost).
- It is found by the call it was made in, its script and its `args`, and not by the ID of the model's tool call.
  So an agent that makes the same call again in the same turn waits for the same run, or gets the report that run ended with, and starts no second one.
  To run the same script twice from one agent call, give it different `args`.
- The agents a run starts are one level deeper than the agent that started the run, and the limit is 3 levels.
  At the limit `agent()` is refused with `Cannot delegate: the maximum delegation depth was reached.`

A script can start agents and runs through `tool()` as well.

- `tool("delegate", "run_subagent", task=..., agent_name=..., system_prompt=...)` shows an agent call with its own job and returns only the agent's answer.
  To also get the stop reason, use `agent(..., include_stop_reason=True)` instead.
- `tool("workflow", "workflow_write", action="start", source=...)` starts a run inside the script's run and returns its report.
  Its agents are as deep as the script's own.
- Both first pass what every `tool()` call passes: the tool must still be the agent's, the hooks run, and the operator's approval rule for `run_subagent` or `workflow_write` applies.
  While the call waits for an approval it shows `waiting`, nothing is started before the decision, and a denial raises `ToolError` with kind `denied`.
- `tool("delegate", "continue_subagent", ...)` is refused with `A workflow script cannot call delegate.continue_subagent yet. Start a fresh agent with agent() or tool("delegate", "run_subagent", ...).`

## Cost

`workflow_read(action="get", ...)` returns `usage` with `input_tokens`, `output_tokens`, `tool_calls`, `cost_usd`, `attempt_cost_usd` and `cost_unknown`.

- `cost_usd` is what the run cost so far, over every attempt, and `attempt_cost_usd` is what the current attempt cost.
  After a resume the second number shows what the resume itself spent.
- Every model turn is counted once, however often MindRoom restarted while it ran.
  What an agent spent before a restart that it was continued after is counted for the attempt before that restart, not for the one that followed.
- A call that runs again is paid again, and the run keeps what its earlier turn cost.
- A saved answer that a resume reuses adds nothing.
- What the subagents of a run's agent cost is counted beside the agent's own turn, once, as cost only: their tokens are not in the token counts.
- A run inside the run is in both sums, once, and it is part of the attempt it was started in.
  It is kept for as long as the run around it, so that run's sums never shrink.
- A turn on a model without a price in the configuration adds its tokens and sets `cost_unknown`; `cost_usd` is then a lower bound.
  So does a subagent of a run's agent whose cost is not known, whatever the agent's other subagents cost.
- An agent whose turn had ended before a restart is counted for the attempt that started it, not for the one that read its answer.
- Each call that asked a model shows its own `usage` in `nodes`.

`breakdown` covers the whole run, regardless of the `nodes` filter.

- `by_phase` shows usage, call counts by state, and wall-clock timing; the end and duration stay `null` while any call or child run in the phase is active.
- `by_model` groups usage by each workflow call's configured model name, including any `@effort` suffix;
  `null` means the model was not recorded.
  `nested` rolls up child runs' usage, and its `calls` counts child runs with usage rather than their individual calls.
- `earlier attempts` holds usage from previous generations of rerun calls and from calls no longer shown.
  In `by_phase`, it also includes child runs no longer shown or started by a previous generation of a rerun call.
  Other child runs contribute usage and timing to their phase without adding to its call count.
- Each grouping shows up to 20 buckets by cost and folds the rest into `other`, preserving the run-wide usage totals.
  `top_nodes` shows up to five current calls with usage, highest cost first.

### Cost Limit

Set a run's cost limit with `workflow_write(action="start", ..., max_cost_usd=5)`.

- When `cost_usd`, the sum over every attempt and every run inside the run, reaches the limit, no new work or blocking wait can start.
  In-flight model requests can finish, but active nodes cannot start another paid request at the limit.
  If all calls settled successfully, the script can still format and return its report.
  If a call was refused at the limit or the calls did not all settle successfully, the run ends `interrupted` once its active calls have finished, with `Stopped at the cost limit ($X of $Y).` on its card and in its delivered report.
  An amount under a cent is written with up to six decimal places.
- A nested run is under its ancestors' limits too: before starting new work, it checks every ancestor run that has a `max_cost_usd`.
  At an ancestor's limit, a nested run whose calls all settled successfully can still return its report to the parent, but neither can start more work under that limit.
- To continue a run stopped at its cost limit, call `workflow_write(action="resume", run_id=..., max_cost_usd=...)` with a limit above what the run has spent, or click Resume on the run's card.
  [Resume replays from stored results](#resume-a-run); saved answers cost nothing, while calls that run again add to `cost_usd`, and an interrupted nested child continues under the parent's raised limit.
  Calling `workflow_write(action="resume", ...)` on a run that has reached its limit without a higher `max_cost_usd` is refused with `Run <id> has already spent $<spent> (limit $<limit>). Pass max_cost_usd above $<spent> to resume it.`
  A card Resume control (`io.mindroom.workflow_control`) without `max_cost_usd` on a run stopped at its limit raises `max_cost_usd` to `spent + max_cost_usd` (one more allowance of the same size).
- A turn on a model without a price adds nothing to `cost_usd`, so a limit cannot stop a run of unpriced models.
- `agent(..., max_cost_usd=...)` caps spending for that node, including descendants and schema corrections.
  `spawn(..., max_cost_usd=...)` applies that cap separately to each `ask()` node.
  Below a cap, an agent near the limit can get one tool-free synthesis request; at the cap it stops.
- The limit is checked before starting new work, between model requests, and when a call ends. Work already in flight can overshoot it.
  A further turn of a [`schema`](#structured-output) call is new spending too: at the limit it does not start, and the run ends `interrupted`.
  The check reads what the run has spent from the store, so it holds after a resume and after a restart of MindRoom.

A run is marked `large` once it has more than 25 agent calls, or once its projected cost passes the `large_run_notice_usd` of the agent's `workflow` tool entry (10 by default, 0 turns the cost test off).
The mark is advisory: the run's log says `Large run: <n> agents, about $<projected> projected.`, its card is edited at once, and nothing is paused.

## The Run In The Room

A run that started shows one card in its thread: a notice from the run's agent that MindRoom edits as the run goes on.
A run inside a run has no card; it is a group in the graph of the run around it.

- The card's text starts with `Workflow "<title>" <status>:` and shows `<n> done`, plus `, <n> running, <n> waiting` while live.
  If nonzero, the sum of the failed and indeterminate counts appears as `, <m> failed`.
  `Stop it with !cancel_job <job id>.` follows only for live runs with a job.
- Its content carries `io.mindroom.workflow_run` with `run`, `job_id`, `requester`, `title`, `status`, `counts`, `usage`, `phases`, `attempt`, `started_at`, `ended_at`, `error` and `large`.
  `counts` has `queued`, `running`, `waiting`, `completed`, `failed`, `indeterminate` and `cached`; a cancelled call counts as failed, and `cached` counts the completed calls whose saved result this attempt reused.
  `usage` is that of [Cost](#cost) plus `projected_cost_usd`: what the run will have cost if every agent still to end costs what a finished turn cost on average.
  `error` is the last line of what a run that did not complete ended with.
  Every cost on the card, in `usage` and in the rows of `graph`, is a decimal string such as `"0.12"`, with six decimal places at most: a homeserver signs the card, and what it signs holds no float.
  The frames below carry the same costs as numbers.
- The card is edited at once when the run's status, its list of phases, or whether a call waits for a person changes, and when the run is marked large.
  While only numbers change it is edited every ten minutes at most.
- The last edit of an ended run adds `graph`: the run's calls, groups, phases, message edges and previews, and last log lines, cut down to what one event holds, with the counts of what was left out in `omitted`.
- The card is posted once: a restart of MindRoom finds it again and edits it.
- A card that could not be sent is sent again with the run's next view, every ten seconds while the run works.
  The edit that says how the run ended is sent until the room took it, after 20 seconds, 40 seconds and so on up to every ten minutes, and again after a restart of MindRoom.
- A row of a call whose agent still runs has no usage yet: its `run` names the sub-agent run whose own frames show what it used so far.

While the run works, clients that show live updates get its graph as `io.mindroom.workflow` frames, see [Live Updates](../streaming.md#live-updates).
A frame is `{v, run, sid, seq, meta, snapshot}` or `{v, run, sid, seq, meta, delta}`.
`meta` holds the run's agent, thread, title, status, attempt, times, `max_concurrent`, `max_cost_usd`, `large`, `counts` and `usage`.
A snapshot holds `phases`, `groups`, `nodes`, `edges`, `messages`, `omitted` and `log`, and a delta the rows that changed since the frame before it (`nodes`, `groups`, `edges`, `log_append`, `messages_append`).
Each row of `edges` is `{"from", "to", "kind": "message", "count"}`, and each row of `messages` is a bounded, redacted preview (`{"seq", "from", "from_name", "to", "to_name", "text", "sent_at"}`); `shared_state` never enters the workflow graph or run card.
A snapshot is sent first, every ten seconds, at the run's end, and whenever a row left the graph.
A graph too large for one event keeps the calls that wait for a person first, then failed, running and queued ones, then the newest completed ones, and counts the rest in `omitted`.
Room state lists the run as one job, with its IDs only: no title, label or phase is written there, and the jobs of the run's agents are not listed.

MindRoom Chat's Resume button sends `io.mindroom.workflow_control` with `{"run": "<run id>", "action": "resume"}` (and optionally `"max_cost_usd"`) in the run's thread.
It resumes the run as `workflow_write(action="resume", run_id=..., max_cost_usd=...)` does, with a new job, when the run's requester sent it in the run's room and thread.
For a run stopped at its cost limit, a Resume control without `max_cost_usd` raises the limit to `spent + current max_cost_usd` (one more allowance of the same size); an explicit `max_cost_usd` that is not above what the run spent changes nothing.
The report of that job is delivered in the thread when the run ends, as the report of any job nobody waits for.
The bot that posts a run's cards also takes these events and the answers to its questions: for a run that a team's member started in the team, that is the team's bot.
Anything else, such as another person's event, another action, or a run that has not ended, changes nothing.
A Stop that names the job of one agent of a run cancels that agent only; the script gets `AgentError` with kind `cancelled` for it.

## Fan-Out

```python
from mindroom.workflow import PartialFailure, agent, foreach, parallel

def main(args):
    try:
        notes = foreach(args["topics"], lambda topic: agent(f"Research {topic}. Cite sources."))
    except PartialFailure as failure:
        notes = failure.ok
    summary, critique = parallel([
        lambda: agent("Summarize these notes:\n\n" + "\n\n".join(notes)),
        lambda: agent("List what these notes leave open:\n\n" + "\n\n".join(notes)),
    ])
    return summary + "\n\nOpen points:\n" + critique
```

- `foreach(items, fn)` calls `fn(item)` for every item in parallel and returns the results in the order of the items.
- `parallel(fn1, fn2)` and `parallel([fn1, fn2])` call zero-argument functions in parallel and return results in the order of the functions.
  Use `parallel(fn1)` for a single function.
  For a loop over items use `foreach`: `parallel([lambda: agent(p) for p in prompts])` is refused with `These functions capture the same loop variable, so each would see its last value. Use foreach(prompts, lambda p: agent(p)).`
  `parallel([agent(a), agent(b)])` is refused with `parallel() takes functions. Write parallel([lambda: agent(a), lambda: agent(b)]) or use foreach(items, fn).`
- A function may make several calls, one after the other, and may itself call `foreach` or `parallel`.
- There is no limit on the number of items.
  The run's `max_concurrent`, 16 unless `workflow_write(action="start", ...)` was given another number, is how many agent and tool calls of the run work at the same time; the others wait `queued` and start in the order they were made.
  A call that waits for an approval keeps its concurrency place until it finishes, so queued calls wait for a free place.
  Cancelling a run does not dispatch its queued calls.
  An agent that kept working over a restart goes on at once, so for that time the run may work on more calls than its limit.
  `foreach(items, fn, max_concurrent=4)` and `parallel(fns, max_concurrent=4)` hold one fan-out to fewer.
  The script itself works on at most 256 items of one fan-out at a time, whatever the limit.
- When calls fail, the others still finish, and then the fan-out raises `PartialFailure`.
  Its `.ok` holds the results that succeeded, in input order.
  `.results` has one entry per position, with `None` where the call failed; since `None` can also be a successful result, check `i in e.errors` to identify failures.
  `.errors` is a `dict[int, BaseException]` keyed by 0-based position for failures only; iterate `for i, exc in e.errors.items()`, not `zip(e.items, e.errors)`.
  `.items` is the original `foreach()` input list in input order, including failed positions, or `None` for `parallel()`.
  Its message names the failures, for example `2 of 5 calls failed: [1] AgentError(failed): ...; [3] KeyError: 'x'`.
  A `PartialFailure` that the script does not catch fails the run.
- An exception of the script's own code inside a function, such as a `KeyError`, fails only that item, and the run shows it as a failed call of kind `error` where it happened.
- A run that completed although calls failed says so in the first line of its report: `3 calls failed, handled by script (n4, n9, n12); workflow_read(action="get", run_id=..., nodes="failed") shows them.`

On a resume each item is matched by its value, not by its position, so adding, removing, or reordering items reuses the saved calls of the items that stayed.
Of two equal items the first and the second are told apart by their order.
An item that is not a JSON value, such as an object of the script's own class, is matched by its position.
The functions of `parallel` are matched by position.
An item whose calls all completed is not run again, and one whose call failed before it started any tool is: such an agent in a fan-out of 500 reruns that one agent.
What follows the fan-out in the script then runs again too, because it may depend on the item that ran again.

### Agents That Edit The Same Repository

Agents that run in parallel share the agent's workspace, so two of them editing one checkout would overwrite each other.
Give each item its own git worktree and branch, and merge the branches in one step afterwards.

```python
def fix(issue):
    path = f"../wt-{issue['id']}"
    shell(f"git worktree add {path} -b fix/{issue['id']}")
    agent(f"Work only in {path}. Fix and commit: {issue['text']}")
    return f"fix/{issue['id']}"

def main(args):
    branches = foreach(args["issues"], fix)
    return agent(f"Merge these branches into the current branch one by one and resolve conflicts: {branches}")
```

`agent(..., dedicated_worker=True)` gives an agent its own container when files outside git must not collide either.

## Resume A Run

`workflow_write(action="resume", run_id=...)` works on a run that ended in any state: `failed`, `cancelled`, `interrupted`, or `completed`.
A run that has not ended is refused with `Run <id> is still running. Cancel it first.`
Switching into or out of [off-cluster scratch mode](../deployment/kubernetes.md#off-cluster-scratch-workers) requires starting a new run instead of resuming an existing one, even with `rerun`.
The next attempt runs the script from the top, and each call gets its saved result instead of running again.
Resume retries failed or cancelled calls whose records rule out writes, except intentional skips.
A call that may have written is `indeterminate`: check its effect, then name it in `rerun`.

- A call that completed with the same arguments returns its saved result at once.
- A failed or cancelled call ordinarily runs again when its record rules out writes.
- An intentionally skipped reviewer with the same call identity raises the recorded `AgentError(kind="skipped")` again, even when an earlier result changes.
  An explicit `rerun` or changing the review prompt allows a new review.
- In each sequence of calls, the first call that runs again makes later calls run again too, apart from retained skips and indeterminate calls.
  Each item of a `foreach` and each function of a `parallel` is a sequence of its own, so one item that runs again leaves the other items alone; the calls after that fan-out run again.
- A `tool()` or `shell()` call with `cached=False` always runs again; the calls after it are reused when it returns the same result as before, compared whole and as JSON, so `1` and `1.0` differ.
  That also holds when the call's arguments were edited, as long as no call before it ran again and `rerun` does not name it.
- A call that ended `indeterminate` raises a `WorkflowError` with `kind="indeterminate"` on every attempt, whatever its arguments are now (`AgentError` for agent turns, `ToolError` for tools).
  Check its effect, then name it in `rerun`, for example `workflow_write(action="resume", run_id=..., rerun=["n4"])`, to run it again; `workflow_read(action="get", run_id=..., nodes="failed")` lists the IDs.
  Only an ID exactly as listed names a call; any other is refused with `Run <id> has no call x1.` and nothing changes.
- `source` or `path` replaces the script before the attempt starts; give at most one.
- `max_cost_usd` sets the run's cost limit for the next attempt; when the run stopped at its [cost limit](#cost-limit), it must exceed what the run has spent.
- A call named in `rerun`, and the calls after one that ran again, stay marked until they have run, also when an interruption ends the attempt first.
- Every attempt runs in the room and thread the run was started in, also when `workflow_write(action="resume", ...)` is called from another one by the same requester; the report goes to where it was called.

One resume takes a run, and it takes it in one step: the run, its new script and the calls named in `rerun` change together or not at all.
Of two calls made at the same time, the second ends `failed` with `Run <id> was resumed by another call.` and changes nothing, also when the first one took the run and its attempt could not start.
A resume that is cancelled or refused before it took the run leaves the run, its report and its saved calls as they were.
That includes a resume while the run's own conversation is closed to the requester, from that conversation or from another room or thread: it is refused with `The requester no longer has access.` or `The run's agent is not ready in the run's room yet. Try again in a moment.`
When that access can no longer be checked after the resume was accepted as a job, for example across a restart of MindRoom, the job waits until it can.
Before it took the run it changes nothing while it waits; after that the run waits `starting` with it. Access that is gone ends the job, and a run it had taken ends `interrupted`.
While the job of the last attempt has not ended and saved its report, a resume is refused with `Run <id> is still delivering its report. Try again in a moment.`, so each report reaches one job.
A resumed run counts as a run in progress again: at the limit of `max_concurrent_runs` the resume's job ends `failed` with `You have 8 workflow runs in progress, the limit. Wait for one to end or cancel one.` and the run stays as it ended.
The accepted script and `rerun` list are saved with the job, so a restart of MindRoom before the attempt starts loses neither.

Only the calls are saved.
The Python between them, imports, and reads of files or the network run again on every attempt, and a write made with plain Python is repeated.
A call whose arguments contain the time or a random value never matches its saved result and runs again; take such values from `now()` and `random()`.
When a call changed although the script did not, the run's log says `Call n17 changed between attempts without a script edit. It probably contains the time or a random value; use now() or random() from mindroom.workflow.`

## Restarts And Interruptions

A restart of MindRoom, a plugin reload, a worker configuration change, or a lost supervisor stops the script's process, not the run.
The run's job stays `running`, and within about a minute of the interruption, or of MindRoom's start, the run gets its next attempt, which replays the script as a resume does.
A write that finished before the interruption is not made again, and neither is a write whose end is unknown: that call is `indeterminate`, as described above.
A run whose script had already returned its report ends with that report and gets no new attempt.

The rules below describe ordinary recovery, which can retry queued calls.
When a live amendment protects earlier calls, the next attempt retries a queued call only if it can prove the work did not start and queueing the call had no effect.
If queueing drained session mail, withdrew unread mail from the call it replaced, or may have had an effect, the next attempt keeps the `interrupted` outcome instead of rerunning the call.

- The next attempt starts once the requester's access to the agent in the run's room is confirmed; while MindRoom cannot check it yet, for example because the agent's bot has not synced or room membership is still loading after a start, the run waits `starting`.
  Every attempt is checked in this way when it starts, the first one of a run and one that `workflow_write(action="resume", ...)` asked for included.
  When the access is gone, or the bot is no longer in the run's room, the run ends `interrupted` with `The requester no longer has access.`
- While the run's job is unfinished, only that job starts the run's attempts, so a Stop or a cancel of the job always reaches whatever could start one.
  After a restart of MindRoom, the job is first checked again as every background job that a restart stopped is, and only then does the next attempt start.
  A Stop or a cancel ends the run and starts nothing, also while the Stop is still being carried out, and an attempt that started at the same moment is stopped with it.
- While MindRoom cannot tell how the run's job stands, for example because background jobs are turned off, the run gets no attempt and its reservation stays.
- A script process that cannot start yet because MindRoom is still cleaning up after its own start leaves the run `starting`; it starts within about a minute.
- What the interrupted attempt left is settled at once: a report it had returned ends the run without waiting for any of the above.
- An agent that was working when MindRoom stopped is not started again: its job is continued as the same subagent, as a [subagent job](agent-orchestration.md#background-jobs) is, and the next attempt waits for it.
  The continued agent is sent the whole prompt of its call again, with an account of the tool calls it had made.
  The call's usage is what the turn used before and after the restart together.
- An agent that cannot be continued, for example after three restarts in a row or because its session is gone, ends its call.
  When it had started no tool call, the call fails with kind `interrupted` and the next attempt runs it again as a new agent.
  When it had, the call is `indeterminate` and is never run again on its own.
  A call whose record of tool calls cannot be read, or is not there, is `indeterminate` too: after a crash before the turn saved anything, nothing shows that it called no tool.
  So is a call whose ended agent the requester may no longer read.
- An agent of a run whose own job was stopped is not continued.
- An agent that was waiting for an approval when MindRoom stopped keeps waiting: its job is not ended, its card stays open with the expiry it had, and a decision that was already given on another card of the same turn stands.
  Once MindRoom runs again the agent's paused turn is resumed with those decisions, so the agent is not sent its task again, no tool call it had finished is made again, and no call gets a second card.
  This holds for an orderly restart and for a killed process alike, and however many restarts the wait lasts.
- When that paused turn cannot be resumed, for example because its saved paused run or approval metadata cannot be loaded, no follow-up turn is synthesized for it.
  Instead, the call ends as that of an agent that cannot be continued does: `indeterminate` if its record is unreadable or it had started another tool call, or `failed` with kind `interrupted` if its record proves no tool call started (a call still waiting for its decision counts as not started), in which case the next attempt runs it again.
- A `tool()` or `shell()` call of the script that was waiting for an approval when MindRoom stopped never ran: the next attempt asks again with a new card.
- After 5 attempts in a row that finish no call, the run ends `interrupted` with `Stopped resuming after 5 attempts that finished nothing. Fix the script and call workflow_write(action="resume", run_id=...).`
- A run with no job, which is one that `workflow_write(action="start", ...)` waited for inside a subagent, is resumed in the same way, under the agent and requester it was started for.
  When the call that waited for it is gone, nothing delivers the report; `workflow_read(action="get", run_id=...)` returns it in `result`.
- A run inside a run goes on by itself after a restart, as the same run.
  The agent that was inside its `workflow_write(action="start", ...)` call when MindRoom stopped is continued as any interrupted agent turn is, with its prompt and an account of its tool calls (including that `workflow_write` was cut short).
  Because the nested run is keyed by its parent call, script digest, and arguments rather than a tool call ID, when the continued agent calls `workflow_write(action="start", ...)` again with the same script and arguments it attaches to the live nested run or receives its stored report immediately without starting a second run.
  Stopping the agent while it waits, or cancelling the outer run, cancels the nested run.
- When the agent cannot be continued, for example after three restarts in a row or because its session is gone, its call ends `indeterminate`, the nested run stays under that call with its report in `workflow_read(action="get", ...)` of that run, and cancelling the outer run cancels it.
  A script's own `tool("workflow", "workflow_write", action="start", ...)` call that a restart cut short ends `indeterminate` too.
- A run that MindRoom stopped while its script process was starting stays `starting`, and the next start launches it.
- A run whose job was stopped gets no further attempt, and `workflow_write(action="resume", ...)` continues it.
  After a Stop the run ends `cancelled`; when the job was stopped because the requester's access is gone, the run ends `interrupted` with `The requester no longer has access.`
  A job that ended in any other way only fails to deliver the report: the run goes on, and `workflow_read(action="get", run_id=...)` returns the report in `result`.
- A reservation whose job was never admitted when MindRoom stopped is deleted at the next start.
- The report of a run stays saved until its job has delivered it, however long ago the run ended.
- Removing the `workflow` tool or the agent, or revoking the requester's access, ends the run `interrupted`; it is not resumed on its own.
  That holds when MindRoom was stopped at the time: the next start finds the tool or the agent gone and ends the run with `The requester no longer has access.`
- MindRoom stops a leftover script process; late results cannot change a finished run or a newer attempt.

## Working Time

A run may work for `max_runtime_hours` of the agent's `workflow` entry, 72 by default.
Only time in which the run is `running` counts, up to the moment its script ended.
At the limit the run ends `interrupted` with `The run used its 72 hours of working time. workflow_write(action="resume", run_id=...) continues it.`, and `workflow_write(action="resume", ...)` gives it the full time again.
An attempt that MindRoom starts on its own after an interruption keeps the time the run had left, and a run with none left gets no such attempt: it ends `interrupted` with the same sentence.
The time a run waits for its next attempt after an interruption is not counted.
With `max_runtime_hours: 0` a run has no limit.
One script process runs for at most 30 days; a run with working time left then continues in a new attempt.

## Where The Script Runs

- With a worker backend (Docker or Kubernetes), each run's script runs in a dedicated worker of its own, as a [background script](background-scripts.md#worker-and-network-requirements) does, and never falls back to the host when that backend is down.
- Without a worker backend, the script runs as a child process of MindRoom on Linux, only when `defaults.allow_shell_without_worker` is `true` or `MINDROOM_SANDBOX_EXECUTION_MODE` selects [local execution](background-scripts.md#local-execution).
  Otherwise `workflow_write(action="start", ...)` fails with `Workflows run code. Route this agent to a worker, or set defaults.allow_shell_without_worker: true to run it on this machine.`
- The script never runs inside the MindRoom process itself.

## Saved Workflows

A saved workflow is a Python file at `workflows/<name>.py` in the agent's workspace, where `<name>` matches `[a-z0-9][a-z0-9_-]{0,63}`.
Its description is the first non-empty line of its module docstring, and an optional top-level literal `ARGS = {"base": "Branch to compare against"}` documents its arguments.
Listing a saved workflow does not run it.

- `workflow_write(action="save", run_id=..., name=..., description=None)` writes an owned run's script to `workflows/<name>.py`.
  If the script has no module docstring, MindRoom adds one from the explicit `description` or, when omitted, the run's description.
  Saving the exact same content again succeeds; if the file already exists with different content, it refuses with `workflows/<name>.py already exists with different content. Pick another name or edit the file.`
- Store scripts as regular files inside the workspace, with no symlinks in the path, including the `workflows/` directory.
  `workflow_write(action="start", name=...)` snapshots `workflows/<name>.py` at start, so later edits do not affect a running attempt.
- Inside a script, `run(name, args=None)` executes a saved workflow inside a child lane under a `group` node that records the source's SHA-256.
  MindRoom snapshots the file on first use.
  Resume and restart replay use the group's recorded snapshot, even if the file was edited or deleted.
  To pick up an edit, name the `run(name)` group's node ID in `workflow_write(action="resume", ..., rerun=["n4"])`.
  This refreshes the targeted group's source without changing the source pinned by other groups that call the same workflow.
  Before resuming, check what can repeat: plain Python side effects inside the refreshed workflow and [calls after the group](#resume-a-run), even if those calls already succeeded.
  Rerunning an upstream or inner call does not refresh the group's source.
  `run(name, args)` is an inline call inside the current run and adds no delegation depth.
- `!workflows` (or `/workflows`) lists your recent runs in this conversation and saved workflows from workflow-enabled agents you can address in the room.
  If the runtime cannot run workflows, it replies `Workflows are not running here.`
- Saved workflows are workspace code, like skills: anyone who can make that agent write workspace files can create or edit them, and agents that share a workspace share its `workflows/` directory.
  MindRoom writes no run results into the workspace; stored run records and reports stay in MindRoom's workflow store behind the per-requester owner check.

## Moving From Dynamic Workflows

The Dynamic Workflows YAML engine was removed, and configs that still list `dynamic_workflow` fail to load with migration guidance.
Remove the old entry and explicitly add `workflow` only if you intend to let the agent execute arbitrary Python.
The legacy `allowed_tools` setting no longer applies because a workflow inherits its caller's tools.
Rewrite any YAML workflows you want to keep as Python scripts with `def main(args):` under `workflows/<name>.py`, and review your `tool_approval` rules for `workflow_read` and `workflow_write`.

- Old Dynamic Workflow runs and revisions are no longer queryable, while previously published public report links remain usable if their artifacts still exist.
