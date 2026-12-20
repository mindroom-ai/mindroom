> Workflows — Script calls, agents & sessions. Public page: https://docs.mindroom.chat/tools/workflows/ · Task map: `page__tools__workflows__index.md`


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
The turn runs as a [subagent](https://docs.mindroom.chat/tools/agent-orchestration/) of the run's agent, with the same rules as `run_subagent`: its tools, hooks, approval rules, budgets, and the limit on nested subagents.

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
