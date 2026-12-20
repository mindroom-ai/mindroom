> Workflows — Resume, interruptions & working time. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


## Resume A Run

`workflow_write(action="resume", run_id=...)` works on a run that ended in any state: `failed`, `cancelled`, `interrupted`, or `completed`.
A run that has not ended is refused with `Run <id> is still running. Cancel it first.`
Switching into or out of [off-cluster scratch mode](https://docs.mindroom.chat/deployment/kubernetes/#off-cluster-scratch-workers) requires starting a new run instead of resuming an existing one, even with `rerun`.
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
- An agent that was working when MindRoom stopped is not started again: its job is continued as the same subagent, as a [subagent job](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) is, and the next attempt waits for it.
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
