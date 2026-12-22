# Headless Runs

A headless run answers a prompt with a MindRoom agent or team from the terminal or another Python program, with no Matrix homeserver and no `mindroom run`.
Use it for scripts and CI jobs that hand an agent a task, for evaluation harnesses that compare agents and models on the same tasks, and for embedding an agent in another application.
The agent runs with its configured instructions, model, tools, memory, and subagents.
SDK runs and blocking CLI runs stay in the calling process, while `mindroom headless run --detach` starts a worker subprocess.

## Terminal and CI

Use [`mindroom headless`](https://docs.mindroom.chat/cli/#headless) to run an agent or team from the terminal with JSON output and optional session continuation.
The CLI requires POSIX (Linux or macOS).
For example, `mindroom headless run -a reviewer --timeout 60 'Review the release notes.'` runs a configured agent and reports a turn timeout as `stop_reason: "timeout"` with exit `130`.
Add `--detach` to run in the background, then use `status`, `wait`, or `cancel` with the returned session ID.
Use [`mindroom headless list`](https://docs.mindroom.chat/cli/#headless) to find persistent sessions.
`--resume`, `status`, `wait`, and `cancel` also accept a unique prefix of at least eight lowercase hex digits or `latest` for the session whose turn started most recently.
`cancel` returns the settled turn's exit code (`0` for success, `130` for interruption or timeout, `1` for failure or loss), or `3` with the current snapshot if the turn is still active after a bounded wait.
`--local-tools` opts a configured agent or team into executing tools on the host instead of in a worker, but does not remove [features that require a running daemon](#what-headless-runs-refuse).
Ad-hoc agents run shell commands locally when given `-T shell`.
The CLI's `cost_usd` includes recorded spend from delegated subagents and workflows.
Teams accept structured schemas and model-call limits, but do not accept `--model`, `--minimal`, or `--max-cost-usd`.

## Example

With `OPENAI_API_KEY` in your environment, run an agent without a config file:

```python
import asyncio

from mindroom.headless import run_agent

print(asyncio.run(run_agent("Explain what a checksum is in one sentence.", model="gpt-6.2-sol")).text)
```

Use `run_turn()` when you want to run a configured agent:

```python
import asyncio

from mindroom.headless import run_turn

config = {
    "administrators": ["@me:localhost"],
    "models": {"default": {"provider": "openai", "id": "gpt-6.2-sol"}},
    "memory": {"backend": "none"},
    "defaults": {"allow_shell_without_worker": True},
    "agents": {"coder": {"display_name": "Coder", "tools": ["shell", "filesystem"], "delegate_to": ["coder"]}},
}
result = asyncio.run(
    run_turn(config, agent="coder", prompt="Run the tests and summarize failures.", storage="~/.cache/mindroom-runs", workdir="."),
)
print(result.text)
```

## API

`mindroom.headless.run_turn(config, *, agent, prompt, ...)` starts a new conversation with a configured agent and returns a `HeadlessResult`.

| Argument | Meaning |
|---|---|
| `config` | A mapping with what `config.yaml` holds, validated as MindRoom validates `config.yaml`. |
| `agent` | The configured agent that answers. |
| `prompt` | The message it answers. |
| `storage` | Directory for history, outputs, and workspaces. Omit it or pass `None` to use temporary storage. |
| `config_dir` | The directory for relative plugin paths and `.env`, defaulting to `storage`; no `config.yaml` is needed unless a tool reads or edits it. |
| `toolkits`, `hooks` | In-process [toolkit grants and hook callbacks](#in-process-tools-and-hooks) for this invocation only. |
| `workdir` | The existing directory where `shell` runs and `filesystem` resolves paths, for the agent and its subagents; without it they work in the agent's workspace under `storage`. |
| `requester_id` | The Matrix user ID the agent answers; it must be in `administrators`, and defaults to the first of them. |
| `minimal` | Run the lead agent in [minimal mode](https://docs.mindroom.chat/tools/agent-cli/) instead of standard mode. |
| `goal` | Set `True` to run the turn in [goal mode](#goal-mode); defaults to `False`. |
| `max_model_calls` | Cap the lead agent's logical model requests per turn. Use an integer of at least `1` (not a boolean), or `None` to use the agent's configured [`max_model_calls_per_turn`](https://docs.mindroom.chat/configuration/agents/#configuration-options), which is unlimited by default. |
| `request_headers` | A function that takes a `HeadlessRun` and returns the headers that run's model requests carry; see [Request headers](#request-headers). |

Provider API keys come from the process environment, or from `.env` in `config_dir`.
Give headless runs a storage of their own: `mindroom run` with its default password accounts cannot start on a storage a headless run used.
[Budgets](https://docs.mindroom.chat/budgets/) do not count a headless run's spend, so only a `monthly_limit_usd` of `0` switches a priced model to the `fallback_model`.
Temporary storage lasts through the whole call or open session and is removed after its resources close, including on error or cancellation.
Pass `storage` explicitly if you need to keep history or workspace files, or use a caller-owned `workdir` for files you want to keep.
`run_workflow()` always requires explicit storage.

`HeadlessResult` has these fields:

| Field | Meaning |
|---|---|
| `text` | The reply, without tool calls. |
| `completed` | Whether the turn ended without an error, including budget stops and interrupts. It is false while the reply waits for approval. |
| `failed` | Whether `stop_reason` is `"error"`. For invalid structured output, `text` is still the original reply. |
| `tool_calls` | How many tool calls the lead and, for `run_team()`, the configured members made in the final attempt; delegated subagents' calls are not counted. |
| `run_metadata` | The run metadata MindRoom stores with a reply, including the model, usage, and cost. |
| `stop_reason` | `"completed"`, `"max_model_calls"`, `"max_tool_calls"`, `"max_cost_usd"`, `"interrupted"`, `"pending_approval"`, or `"error"`. |
| `model_calls` | The number of lead model requests started, including requests that were interrupted or failed. Provider retries or fallbacks, subagents, and compaction do not count. |
| `error` | A `HeadlessError` with a classified `type` and user-facing `message`, or `None`. |
| `undelivered_steers` | A tuple of steering notes the turn did not send to the model, in enqueue order. |
| `pending_approvals` | The calls that wait for a decision when `stop_reason` is [`"pending_approval"`](#pause-for-approval-and-resume-later), otherwise empty. |
| `parsed` | The validated JSON value or Pydantic instance when `schema` is supplied and the reply matches; otherwise `None`. |

The model budget applies across retries and continuations of the same turn. A reply that finishes on the last allowed request is still `"completed"`; the reason is `"max_model_calls"` when the budget prevents another request. Budget stops and interrupts preserve settled text and tool calls, even if the turn has no final text. They are completed results, not errors.

Cancelling the call, directly or through `asyncio.timeout`, stops the turn, its subagents, and any shell command still running before the cancellation reaches the caller.

`mindroom.headless.validate_config(config, *, agent, storage=None, config_dir=None, toolkits=(), hooks=(), workdir=None, requester_id=None, minimal=False, workflow=False)` returns the validated config without opening a listener, discovering MCP tools, running hooks, or calling a model.
Use `workflow=True` to check workflow requirements.
It cannot be combined with `minimal=True`: workflow scripts select the mode of each agent node.

## Run an agent without a config

For multiple turns without a config, use `HeadlessSession.from_agent()` to [keep the conversation open](#keep-a-conversation-open).
`model` is a provider model ID (passed verbatim, including any colons) with `provider="openai"` by default, or a model config mapping like `{"provider": "anthropic", "id": "..."}`.
Pass `instructions` as a string or a sequence of strings and grant only the `tools` or in-process `toolkits` the agent needs.
Memory and default tools are disabled, and local shell execution is not opted in.

## Goal mode

Pass `goal=True` to `run_turn()`, `run_agent()`, `HeadlessSession(...)`, or `HeadlessSession.from_agent()` for a task that needs work across multiple model requests.
Progress text does not end the turn: the agent should call `complete_goal` when it achieves the goal or is genuinely blocked, then give its final response.
`complete_goal` accepts an optional `status` of `"achieved"`, `"partial"`, or `"blocked"`; omit it to leave the outcome unspecified.
It returns a receipt with elapsed time, spend, and active jobs when available.
Each goal turn needs its own completion, even when it reuses a conversation.
If `max_model_calls` prevents another request, `stop_reason` is `"max_model_calls"`; if the tool budget leaves no room for another goal step after a text reply, the turn ends as `"completed"` even without `complete_goal`.
`run_workflow()` is separate and does not accept `goal`.

## Stream events and validate the answer

`run_turn()`, `run_agent()`, `run_team()`, and `session.send()` take an optional `on_event` callback.
It receives `HeadlessTextDelta`, `HeadlessToolStarted`, `HeadlessToolProgress`, and `HeadlessToolCompleted` events as they happen, plus `HeadlessReasoningDelta` and `HeadlessReasoningReset` when you opt in with `include_reasoning=True`.
On a `HeadlessReasoningReset`, discard the reasoning from the abandoned attempt for that event's member.
Callbacks may be synchronous or asynchronous and run in order; the next event waits for the current callback.
Tool argument dictionaries are detached copies, and raising in an event callback stops the turn and propagates the exception.
Do not call `send()` or `close()` on the same session from a callback.
Await the result for the terminal text and status; there are no terminal stream events.

Pass `schema=` as a JSON Schema mapping or a Pydantic `BaseModel` subclass to validate the final answer.
If the reply contains prose before the JSON (such as goal progress), it must end with a fenced `json` block.
MindRoom checks the schema before starting the turn, keeps the original prompt in history, and streams only raw events, never partial parsed values.
For a completed answer that does not match, `error.type` is `"invalid_structured_output"`; the raw text and usage remain available and no retry is made.
Budget stops, interruptions, and provider errors are not validated.

```python
from pydantic import BaseModel

from mindroom.headless import HeadlessTextDelta, run_agent


class Summary(BaseModel):
    title: str
    takeaways: list[str]


def show(event):
    if isinstance(event, HeadlessTextDelta):
        print(event.text, end="", flush=True)


async def summarize(text: str):
    return await run_agent(f"Summarize this text:\n\n{text}", model="gpt-6.2-sol", schema=Summary, on_event=show)
```

## Run a configured team

`run_team()` runs one configured team turn and returns the leader's answer, with member usage included in the metadata.
Pass a name from `teams` in `team=`, not in `run_turn(agent=...)`.
In streamed events `member` is the member's configured agent name, or `None` for the leader.

```python
from mindroom.headless import HeadlessEvent, HeadlessTextDelta, run_team


def show(event: HeadlessEvent) -> None:
    if isinstance(event, HeadlessTextDelta):
        print(f"{event.member or 'leader'}: {event.text}")


async def review(config, proposal: str):
    return await run_team(config, team="reviewers", prompt=f"Review this proposal:\n\n{proposal}", on_event=show)
```

The request limit and structured schema apply to the leader, and shared `request_headers` callbacks identify the team, not individual roster members.
With `run_team(..., goal=True)`, only the leader gets goal instructions and `complete_goal`; members run normally.
Configured workflow tools are not exposed inside headless team runs.
Use explicit storage and `session_id` to reopen a team's conversation.

## Decide tool approvals inline

Pass `on_approval` to `HeadlessSession`, `from_agent()`, `run_turn()`, `run_agent()`, or `run_team()` to decide gated tool calls in process.
The sync or async callback receives a `HeadlessApprovalRequest` containing the tool, its detached arguments, and the current agent and requester.
Return `True` to approve that call only, `False` to deny, or `HeadlessApprovalDecision(False, "Reason for denying")` to give the agent a reason.
The callback applies only to foreground native tool calls from a standard agent or configured team member; it does not grant approvals inside Code Mode, delegated subagents, or workflow jobs.
It cannot be used with `minimal=True`.
To decide later or in another process, [pause the reply](#pause-for-approval-and-resume-later) instead.
Without a callback gated calls remain hidden or refused.

Set `approval_timeout` in positive seconds to cap the wait; a shorter rule timeout takes precedence, and if neither is set, `tool_approval.timeout_days` applies.
Keep sync callbacks short and use async callbacks that respond promptly to cancellation for waits or I/O.
Denials, timeouts, and callback or policy failures do not execute the gated call, and the model can continue with a refusal.
Interrupting a pending approval abandons the entire not-yet-dispatched batch.

This example assumes `coder` has the `filesystem` toolkit and a [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rule requires approval for `read_file`.

```python
from mindroom.headless import HeadlessApprovalDecision, HeadlessApprovalRequest, run_turn


def approve(request: HeadlessApprovalRequest) -> bool | HeadlessApprovalDecision:
    if request.agent == "coder" and request.tool_name == "read_file" and request.arguments.get("path") == "README.md":
        return True
    return HeadlessApprovalDecision(False, "Only reading README.md is approved.")


async def summarize_readme(config):
    return await run_turn(
        config,
        agent="coder",
        prompt="Read README.md and summarize it.",
        workdir=".",
        on_approval=approve,
        approval_timeout=30,
    )
```

## Pause for approval and resume later

Pass `pause_for_approval=True` to `HeadlessSession` or `from_agent()` to end the reply at a gated call and finish it after a person decides, even if the process has exited.
It needs an explicit `storage`, and cannot be combined with `on_approval`, `approval_timeout`, or `minimal=True`.

```python
from mindroom.headless import HeadlessSession

OPTIONS = {"agent": "archivist", "storage": "~/.cache/archive", "requester_id": "@robin:localhost", "pause_for_approval": True}


async def ask(config):
    async with HeadlessSession(config, **OPTIONS) as session:
        result = await session.send("Tidy up the drafts folder.")
        return session.session_id, result.pending_approvals


# Show those requests to the person, then pass {request.approval_id: True or False} for the ones they saw.
async def decide(config, session_id, decisions: dict[str, bool]):
    async with HeadlessSession(config, session_id=session_id, **OPTIONS) as session:
        return await session.resume(decisions)
```

When a call needs a person, `send()` returns `stop_reason="pending_approval"` with the text so far and one `HeadlessApprovalRequest` per waiting call.
`await session.pending_approvals()` reads the same requests from storage.
`await session.resume(decisions, *, on_event=None, include_reasoning=False)` takes `True`, `False`, or a `HeadlessApprovalDecision` for every pending `approval_id`, and its result covers the whole reply.
The resumed reply can pause again.
Decide with the `approval_id`s of the requests the person saw instead of reading them again after the answer, because by then another call may be waiting.
A paused result reports `tool_calls` as 0, and the resumed result counts the calls of the whole reply.

- Only the requester whose message paused can decide; `resume()` from anyone else raises `PermissionError`, or `RuntimeError` for a private agent, where they have their own conversation with nothing to decide.
- Missing or unknown approval IDs raise `ValueError`, and nothing runs; an `approval_id` from an earlier pause of the reply is unknown too, so sending a decision twice never approves a later call.
- While any call waits, `send()` raises `RuntimeError` for everyone and names the calls; it works again once every waiting call is decided or has expired.
- A call expires after the `timeout_days` of its [approval rule](https://docs.mindroom.chat/tool-approval/) and then counts as denied, so a late approval does not run it.
- An approved call runs at most once, only with the stored arguments, from the same toolkit and in the same `workdir`; if any of them changed, `resume()` raises `RuntimeError` and the call stays pending.
- If the process dies while `resume()` is still checking the calls, they keep waiting and `resume()` works again.
- If it dies after that, the calls may have run: they never run again, `resume()` raises `RuntimeError`, and the next `send()` tells the agent that the outcome is unknown.
- Do not call `send()` from another process while `resume()` is still running, because the conversation would then record the call's outcome as unknown.
- The reply keeps the cost and model-call limits it started with, and everything it spent before the pause counts, subagents included; a `max_cost_usd` on the reopened session also applies and counts the same reply.
- A `schema` passed to `send()` does not validate the resumed reply.

Gated calls inside Code Mode, delegated subagents, and workflow jobs cannot pause and stay hidden or refused.

## Keep a conversation open

`HeadlessSession(config, *, agent, storage=None, ...)` takes the connection, approval, and turn-default options from `run_turn()`, plus an optional `session_id`.
It reuses the conversation history, plugins, MCP connections, and model connection lease across sends.
Each open session has its own `session_id` and only supports one active `send()` at a time, on the event loop that opened it.

```python
from mindroom.headless import HeadlessSession


async def converse(config):
    async with HeadlessSession(config, agent="coder", storage="~/.cache/mindroom-runs", max_model_calls=5) as session:
        first = await session.send("Suggest three names for this project.")
        follow_up = await session.send("Explain why you picked the second one.", max_model_calls=2)
        return first, follow_up
```

`send(prompt, *, goal=None, max_model_calls=None, max_cost_usd=None, child_budget_fraction=None, request_headers=None, schema=None, on_event=None, include_reasoning=False)` returns a `HeadlessResult`.
`goal=None` inherits the session default; `goal=True` or `goal=False` overrides it for that send only.
Passing `max_model_calls` or `request_headers` overrides the session default for that send only.
The model-call limit uses the send override first, then the session default, then the agent's configured limit.
`HeadlessSession(max_cost_usd=...)` caps known spend across its sends, including subagents and workflow nodes.
`child_budget_fraction` (greater than 0 and at most 1, default `0.75`) is the share available for child work; the rest is reserved for the lead.
An individual `send(max_cost_usd=..., child_budget_fraction=...)` can apply its own cap and child share without replenishing the session budget.
Cost limits are checked between model requests using known prices, so an in-flight request can overshoot and unpriced requests do not count toward the limit.

To reopen a saved conversation, keep `session.session_id` and pass it to `HeadlessSession(..., session_id=saved_id)` with the same storage and agent.
Any administrator can continue a shared agent's conversation under their own `requester_id`; a [private agent](https://docs.mindroom.chat/configuration/agents/) keeps each person's conversations apart.
It accepts only `headless:` followed by 32 lowercase hexadecimal characters; an invalid ID raises `ValueError`.
Reopening restores the saved history, including prompts and settled output from budget-stopped or interrupted turns.
The next `send()` starts a new turn with a fresh budget.
Close the original session before reopening it: only one session for a given session database and ID can be open in a process.
Omit `session_id` for a fresh conversation; `run_turn()` always starts one.

`HeadlessSession` and `run_team()` accept `config_path` to tell tools which file the mapping came from and default `config_dir` to the resolved config file's parent.

Call `session.steer("Focus on short names")` from another task on the same loop **while a send is active**. Steering joins the next request as a user message. If the model is about to finish with text, queued steering can cause another request if the budget permits. Blank notes, notes longer than 4,000 characters after trimming, and notes that exceed the channel limit raise `ValueError`. Notes already included in a started request remain in the persisted conversation if the turn is interrupted. Unread notes are returned in `undelivered_steers` and are not carried into the next send.

Call `session.interrupt()` to stop an active send cleanly. It can stop a stream before output commits. Otherwise the turn keeps committed prose and lets any already-admitted tool batch settle, without starting another batch. It returns `True` if it signalled an active send, or `False` while idle or closed. Await the same `send()` for the `"interrupted"` result before sending again. Calling `await session.close()` or exiting the session while a send is active cancels the task awaiting `send()` and waits for the send to finish cleanup before releasing session resources. Unlike cancelling the task, interrupting returns a result and leaves the conversation ready for the next prompt.

## Let an agent run a workflow

`run_turn()` and `HeadlessSession.send()` offer the [workflow tool](https://docs.mindroom.chat/tools/workflows/) to agents with a `workflow` grant, including subagents in minimal mode.
To enable the tool, opt in to local execution (for example, `defaults.allow_shell_without_worker: true`), use Linux or macOS process supervision, and keep control state under `storage`. A turn can still run without the tool when those requirements aren’t met.
**Grant `workflow` only to trusted agents:** their Python scripts run with local process access.

In a standard agent turn with managed workflows enabled, `workflow_write(action="start")` and `action="resume"` return a job handle after the run is reserved. Omit `background_after` or pass `null` or `0` to get the handle as soon as the run binds. Pass a positive number to wait up to that many seconds for the report (after job admission, any remaining budget waits for binding and completion). If that wait expires or steering releases the call before binding, the handle has a `job_id` but no `run_id` yet; use `job(action="list")` to check its binding. Nested workflow calls stay inline. Set `background_tool_jobs.enabled: false` or exclude `workflow` to refuse managed starts and resumes.

Use `job(action="wait", job_id=...)` for the result, `after_revision` to wake the wait when another node settles, or `job(action="collect")` to read ended results. The model can do other work while the workflow runs. It receives a coalesced notice when work finishes, but MindRoom never starts an extra model turn to deliver one.

Active jobs are cancelled and drained when the send ends, is interrupted, or is cancelled.
Wait or collect before answering if you need the result.
`workflow_write(action="cancel", run_id=...)` and `job(action="cancel", job_id=...)` stop the owning job.
Ended jobs remain accessible to subsequent sends in the same open session.
The in-memory job journal is discarded when the session closes.
Pass persistent `storage` to keep workflow records after close; with the default `storage=None`, the temporary storage root and its workflow records are removed.
Only the same agent and requester in the same conversation can inspect, save, or resume a run. Starting or resuming a workflow frees slots left by crashed hosts across that agent and requester’s conversations, without stopping live runs or granting access to other conversations’ runs.
A subagent's runs belong to its own conversation, not the lead's.
The workflow toolkit is not exposed to workflow nodes or Code Mode, and there are no human approvals or `ask_user` calls.

## Run a Python workflow

`mindroom.headless.run_workflow(config, *, agent, storage, config_dir=None, toolkits=(), hooks=(), source=None, name=None, args=None, workdir=None, requester_id=None, request_headers=None, max_concurrent=16, max_cost_usd=None, max_wall_seconds=None)` runs a [workflow](https://docs.mindroom.chat/tools/workflows/) to completion without Matrix.

Give the owner the `workflow` tool and opt in to local execution (for example, `defaults.allow_shell_without_worker: true`). Workflows need Linux or macOS process supervision, and cannot run in workers or sandboxes. **Run only trusted workflow Python:** the script can access the host just as other local Python programs can. Its private loopback gateway serves only that invocation's script, workflow, and (when needed) agent CLI capabilities.

Pass either inline `source` or `name`, which loads `workflows/<name>.py` from the owner's MindRoom workspace, not from `workdir`. `args` is a JSON object with finite numbers and defaults to `{}`. `workdir` changes the base for file and shell tools, not the script's workspace. A node can run the owner or an authorized `delegate_to` agent, and can select minimal mode with `agent(..., minimal=True)`. Peer messages and shared state work without a room; `ask_user`, human approvals, and room-only tools are unavailable.

```python
import asyncio
from pathlib import Path

from mindroom.headless import run_workflow

# Use the config above, with "workflow" added to coder's tools.
result = asyncio.run(run_workflow(
    config,
    agent="coder",
    storage=Path("~/.cache/mindroom-runs"),
    source="""\
from mindroom.workflow import agent, parallel

def main(args):
    return parallel([lambda topic=topic: agent(f"Review {topic}") for topic in args["topics"]])
""",
    args={"topics": ["the parser", "the tests"]},
    max_wall_seconds=120,
))
print(result.state, result.result)
```

`HeadlessWorkflowResult` contains `run_id`, terminal `state`, the script's JSON `result` or `error`, current `nodes` in sequence order, and `usage`. Each `HeadlessWorkflowNode` has its display `id`, SDK `key`, `kind`, `label`, `name`, `state`, `generation`, and `cached` flag. `HeadlessWorkflowUsage` reports input and output tokens, tool calls recorded in agent turns (not Python `tool()` nodes), total and attempt costs, and `cost_unknown` when the recorded cost is only a lower bound.

`max_concurrent` respects the configured workflow ceilings. `max_cost_usd` controls admission based on recorded usage: in-flight calls may overshoot, and some calls may not have a known price. `max_wall_seconds` includes setup. If the budget runs out before launch, the script does not start; otherwise an unfinished run is interrupted. Cleanup can take longer than the deadline. Caller cancellation instead stops the script and agent jobs, closes the listener, and re-raises `CancelledError`. Durable records remain in `storage`. If a caller crashes, the next standalone `run_workflow()` using that storage marks abandoned headless runs interrupted without replaying their scripts, even if it runs as a different agent.

## Request headers

`request_headers` adds headers to model requests per run, for LLM gateways and proxies that attribute or limit spend per run, such as LiteLLM, Portkey, or Helicone.
The lead agent and each subagent are separate runs, and a `continue_subagent` follow-up belongs to the run it continues.
MindRoom calls the function with the `HeadlessRun` sending a model request, compaction summaries included, as it sends that request; it runs on the event loop, so keep it quick and free of blocking calls.
The headers it returns win over headers of the same name that the model's config sets, subject to SDK-managed authentication.
Only the agents' own model requests carry them; media downloads for the model, embeddings, the model calls [Mem0](https://docs.mindroom.chat/memory/) makes to store a memory, and requests that tools make do not.
Custom non-authentication headers reach generation on both the Gemini API and Vertex AI. An `Authorization` override works on the Gemini API (`vertexai: false`); when Vertex AI uses Application Default Credentials (ADC), the Google SDK supplies its own `Authorization` bearer token instead. Gemini Files API uploads do not carry request headers.
Ollama does not support request headers; to use a gateway in front of it, configure an `openai` model with the gateway's `base_url` instead.

```python
from mindroom.headless import HeadlessRun


def request_headers(run: HeadlessRun) -> dict[str, str]:
    return {"x-run-id": f"task-42/{run.subagent_id or 'lead'}", "x-agent": run.agent_name}
```

| `HeadlessRun` field | Meaning |
|---|---|
| `agent_name` | The agent whose run sends the request. |
| `subagent_id` | The subagent's ID; `None` for the lead agent. |
| `parent_subagent_id` | The ID of the subagent that started this one; `None` for the lead agent and the lead's own subagents. |
| `depth` | `0` for the lead agent, `1` for its subagents or a workflow agent node, and one more for each nested level. |
| `workflow_run_id`, `workflow_node_key`, `workflow_node_label`, `workflow_node_name` | The root and exact node for a workflow model request, including requests from that node's nested subagents. All four are `None` outside workflows. |

## What headless runs refuse

`run_turn`, `run_team`, `run_workflow`, and `validate_config` raise `HeadlessConfigError` before the model is called when the config needs a Matrix room or a running MindRoom.
Its `problems` attribute lists every reason, and each names the setting to change.
The checks cover the agent or team roster and every agent they can reach through `delegate_to`.

| Refused | Why |
|---|---|
| A team as `agent` | Use `run_team(team=...)` instead. |
| Tools that run in a worker, through `worker_tools` or the sandbox settings | Tools run in the process executing the turn, without a sandbox worker. |
| `shell` without `defaults.allow_shell_without_worker: true` | Without it, every command the agent runs returns an error. |
| OAuth-backed [MCP](https://docs.mindroom.chat/mcp/) servers | A running MindRoom manages their OAuth connections. |
| [`knowledge_bases`](https://docs.mindroom.chat/knowledge/), semantic file `memory_search`, and the [knowledge graph](https://docs.mindroom.chat/knowledge-graph/) | A running MindRoom indexes them. |
| A requester who is not in `administrators`, or no administrators | Without a room, only administrators pass every shared agent's responder access, which delegation checks. |
| A `storage` holding Matrix account credentials, such as one `mindroom run` set up | Headless runs record accounts without credentials, which would stop that instance from starting. |

Headless turns recall [Mem0](https://docs.mindroom.chat/memory/) memories and read file memory as in Matrix; set `memory: none` to run without memory.
[`HeadlessSession`](#keep-a-conversation-open) retains session history across turns, but automatic Mem0 extraction and skill review run only on Matrix turns.
As in the [OpenAI-compatible API](https://docs.mindroom.chat/openai-api/#limitations), tools that need a Matrix room, such as `scheduler`, are hidden from the agent.

## MCP servers

Headless turns can use non-OAuth [MCP](https://docs.mindroom.chat/mcp/) servers over `stdio`, `sse`, or `streamable-http`.
MindRoom connects only to enabled servers used by the agent or team roster and their reachable subagents.
One-shot runs disconnect on exit, including on cancellation. `HeadlessSession` reuses its MCP connections across `send()` calls and closes them when the session exits.
If discovery fails for one of those servers, `required: true` raises an `MCPConnectionError` before the first model request; optional servers contribute no tools while unavailable.
`validate_config` checks the settings without connecting to any server.

## Plugins

`run_turn` and `run_workflow` load enabled [plugins](https://docs.mindroom.chat/plugins/) for their tools, skills, and tool hooks (`tool:before_call`, `tool:after_call`, `tool:result_transform`, and `tool:environment`), with settings and storage available through `current_plugin_context()`.
Provider-issued tool batches in `run_turn` also run [`tool:before_batch`](https://docs.mindroom.chat/hooks/#planning-tool-batches); concurrent calls from `run_workflow` do not.
If a `required: true` plugin fails to load, `validate_config`, `run_turn`, and `run_workflow` raise `PluginValidationError`; optional plugins log a warning and contribute no tools while unavailable.
Plugin routes (`routes_module`), origins (`origin_module`), lifespans (`lifecycle_module`), OAuth flows, automations, worker services, and Matrix or daemon hooks such as `message:enrich` and `system:enrich` do not run headlessly.
Plugins stay loaded in the calling process and reload when an entry module's modification time changes; editing only an imported helper may not trigger a reload.
Headless runs with enabled plugins cannot run in a process that already runs MindRoom-managed plugins; run them in a separate process (otherwise `run_turn` and `run_workflow` raise `HeadlessConfigError`).
`validate_config` checks plugin manifests and tool placement without publishing the plugins.

## In-process tools and hooks

Pass `toolkits=[toolkit]` to grant a [`Toolkit`](https://docs.mindroom.chat/plugins/#tools-module) instance to the lead and its self-copies (all configured members for `run_team()`), or use `toolkits={"coder": [toolkit], "reviewer": [other_toolkit]}` for specific agents.
The grant does not need a matching config `tools` entry, but an entry can set function filters or defer the toolkit to Code Mode.
Different agents may have different instances with the same name, but a grant cannot reuse a built-in, plugin, or MCP toolkit's name.
These functions are available to standard and minimal agents, Code Mode, and workflow `tool()` calls under the usual tool restrictions.
They run in the calling process with its permissions, and MindRoom does not connect or close them; toolkits with `requires_connect=True` are not supported.

Pass `hooks=[callback]` with async functions decorated with [`@hook`](https://docs.mindroom.chat/hooks/) to add tool hooks without installing a plugin.
Each callback follows its decorator's priority and filters alongside configured plugin hooks. Its context remains active until the owning `run_turn()`, `run_workflow()`, or `HeadlessSession` exits. For a session, the lifetime spans all `send()` calls even though callbacks run only during a send.

## Subagents

An agent's `run_subagent` and `continue_subagent` work as in Matrix, following its `delegate_to` ([Agent Orchestration](https://docs.mindroom.chat/tools/agent-orchestration/)), which may name the agent itself to run copies of it.
Subagents run inside the turn and share its `workdir`, and several `run_subagent` calls in one model response run at the same time.
Use `run_subagent(..., minimal=True)` to run an eligible child in minimal mode, whether the lead uses standard or minimal mode.

## Minimal mode

With `minimal=True`, the lead uses `mindroom-agent` inside Bash to call its tools over a private loopback listener.
It sees only Bash directly, plus `complete_goal` when `goal=True`.
The lead and any minimal subagent each need a local `shell` with `run_shell_command` enabled and `defaults.allow_shell_without_worker: true`.
An OS-sandboxed or approval-gated shell cannot run in headless minimal mode.

## Files

With a `workdir`, the files that `shell` and `filesystem` write land there, and MindRoom's own files stay under `storage`.
`file_access: workspace` confines `filesystem` to the `workdir` instead of the workspace.
An agent with the [`attachments`](https://docs.mindroom.chat/attachments/#viewing-content) tool sees images in the `workdir` through `view_file`, which `file_access: workspace` confines to the `workdir` too.
Tool outputs saved to a file, because they are over `defaults.tool_output_auto_save_threshold_bytes` or the call set `mindroom_output_path`, go to `mindroom_tool_outputs/` in the agent's workspace, and the agent gets their absolute path.
`filesystem` can read that directory under `file_access: workspace`, but not write it, as long as `storage` is outside the `workdir`.
Other tools that work on files, such as `file_generation`, `visualization`, `gmail` attachments, and `google_drive` downloads, keep the agent's workspace under `storage`, so under `file_access: workspace` they cannot reach files in the `workdir`.
The agent's skills, subagent profiles, and delegation records stay in its workspace too, which its system prompt names by absolute path; while `storage` is outside the `workdir`, `filesystem` under `file_access: workspace` cannot reach them, so an agent that writes its own profiles or skills there needs `file_access: unrestricted`, or `shell` given absolute paths.
In `shell` commands, `$MINDROOM_AGENT_WORKSPACE` holds the agent's workspace, not the `workdir`.

All tools run with the calling process's permissions, and `shell` can reach anything that process can, whatever `file_access` says; see [Security Model](https://docs.mindroom.chat/architecture/security-posture/).

## Logging

Headless runs send MindRoom's log records to Python's `logging` module, under the `mindroom` logger, instead of printing them to stdout.
Until your program configures `logging`, Python prints only warnings and errors, on stderr.
To see more, configure it, for example with `logging.basicConfig(level=logging.INFO)`; `DEBUG` records include the full prompts sent to the model.
Your program's structlog configuration applies to its own records, not to MindRoom's.
