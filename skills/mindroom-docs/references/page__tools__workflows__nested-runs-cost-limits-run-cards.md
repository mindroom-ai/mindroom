> Workflows — Nested runs, cost limits & run cards. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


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

While the run works, clients that show live updates get its graph as `io.mindroom.workflow` frames, see [Live Updates](https://docs.mindroom.chat/streaming/#live-updates).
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
