# Code Mode

MindRoom's **code mode** uses Python to batch tool calls and filter results before they reach the model.
Run `mindroom-agent python` in an eligible [standard-mode or minimal-mode](#standard-mode-and-minimal-mode) shell, or enable the [Monty `code_mode` toolkit](https://docs.mindroom.chat/tools/execution-and-coding/#code_mode) to call tools without a shell.

## Choose The Right Python Mode

| Mode | Tool or command | Calls MindRoom tools | Lifetime and replay | Use when |
| --- | --- | --- | --- | --- |
| Code mode (inline Python) | `mindroom-agent python` in `shell` | Yes, through the current shell's CLI grant | Lives with the shell command; no durable replay | Batch and filter tool results for the current reply |
| [Code mode (Monty sandbox)](https://docs.mindroom.chat/tools/execution-and-coding/#code_mode) | `code_mode` | Yes, eligible non-shell, non-approval tools offered in the current native run | In-memory Python namespace persists within the turn; 30s Python compute limit per call | Batch and filter tool results in one reply without shell access |
| [Sandboxed Python](https://docs.mindroom.chat/tools/execution-and-coding/#python_sandbox) | `python_sandbox` | No | Fresh sandbox per call; no saved state | Parse or compute on data already in hand without shell access |
| [Scheduled Python checks](https://docs.mindroom.chat/external-triggers/#scheduled-python-checks-actionwatch_script) | `triggers_write(action="watch_script")` | Yes, through the check's permitted tools | Fresh `check()` each tick; JSON `state` persists across ticks and restarts | Poll on a schedule and wake an agent only when needed |
| [Durable workflows](https://docs.mindroom.chat/tools/workflows/) | `workflow` | Yes, including agent calls through the workflow SDK | Resumes after interruption and reuses saved calls | Orchestrate multiple steps or agents without repeating saved calls |
| [Background Python scripts](https://docs.mindroom.chat/tools/background-scripts/) | `script` | Yes, through the script's tool grants | Process outlives the reply; no automatic relaunch or replay | Keep a stream, socket, or tight polling loop alive |

Prefer a [shared event source or webhook](https://docs.mindroom.chat/external-triggers/#shared-external-event-sources) when the external system can push notifications instead of being polled.

## How Code Mode Works

### Batch calls and return a summary

This example uses the `website` toolkit to compare free-threading coverage across Python release notes and guides.
`foreach()` runs the same function for every URL, while `parallel()` runs a fixed list of independent functions with no arguments.
The website tool returns a JSON string with chunks from the requested page and any same-host pages it follows.
The script filters chunks by their actual page URL in `meta_data["url"]`, then prints only the count of matching chunks and one short excerpt per requested page.
A `null` count means the crawl returned no chunks under that exact URL, for example after a redirect.

```bash
mindroom-agent python - <<'PYTHON'
import json
import re


def summarize(url, term):
    chunks = json.loads(tool("website", "website_read_url", url=url))
    page_text = [chunk["content"] for chunk in chunks if chunk["meta_data"]["url"] == url]
    if not page_text:
        return {"url": url, "matching_chunks": None, "sample": None}

    hits = 0
    sample = None
    for text in page_text:
        match = re.search(re.escape(term), text, re.IGNORECASE)
        if match:
            hits += 1
            if sample is None:
                sample = text[max(0, match.start() - 40):match.end() + 80]
    return {"url": url, "matching_chunks": hits, "sample": sample}


release_notes = [
    "https://docs.python.org/3.13/whatsnew/3.13.html",
    "https://docs.python.org/3.14/whatsnew/3.14.html",
]
notes = foreach(release_notes, lambda url: summarize(url, "free-thread"), max_concurrent=2)
guides = parallel([
    lambda: summarize("https://docs.python.org/3/howto/free-threading-python.html", "GIL"),
    lambda: summarize("https://docs.python.org/3/howto/free-threading-extensions.html", "Py_GIL_DISABLED"),
])
{"release_notes": notes, "guides": guides}
PYTHON
```

Use `list_tools()`, `list_tools("website")` to filter by toolkit, or `search_tools("website")` to find a function the current grant allows.
`describe_tool("website.website_read_url")` reads one function's schema; passing only the toolkit returns a descriptor for a single-function toolkit or a list of descriptors for a multi-function toolkit.
Search prefers exact names and uses BM25 scoring for text matches.
`describe_tool()` returns `input_schema` and includes `output_schema` and `returns` when the tool declares them.

```bash
mindroom-agent python -c 'describe_tool("website.website_read_url")'
```

### Choose how to pass Python code

| Form | Source | `sys.argv[0]` |
| --- | --- | --- |
| `mindroom-agent python -c CODE [ARG ...]` | Inline snippet | `-c` |
| `mindroom-agent python - [ARG ...]` or `mindroom-agent python` | Standard input | `-` |
| `mindroom-agent python FILE [ARG ...]` | Python file | `FILE` as passed |

Arguments after `CODE`, `-`, or `FILE` pass through unchanged as `sys.argv[1:]`.
The snippet and stdin forms print a non-`None` trailing expression as JSON when possible, otherwise as Python `repr()`.
The file form does not echo a trailing expression, so use `print()` for the summary.
Run `mindroom-agent python --help` for usage.

Pass `--max-output BYTES` before the source to cap Python text stdout in UTF-8 bytes, including the echoed expression.
The default is `0` (no runner cap); the outer shell's limits still apply.
On overflow, the runner saves up to 8 MiB of stdout in `.mindroom/ptc/` in the workspace and reports the spill path on stderr if it could save the file.
The cap does not cover subprocess output or direct writes to the stdout file descriptor.
If the script exits nonzero with recorded tool calls, stderr reports totals by status and the IDs of calls not marked `completed`.

Use `mindroom-agent python` to run with MindRoom's installed SDK, the shell's CLI grant, and the helpers already imported.
Bare `python3` does not pre-import the helpers and may not have the SDK installed.

### Keep raw results out of model context

`tool()` returns the tool's raw JSON-compatible value to Python, not the formatted preview from `mindroom-agent tools call` or a result inserted into the model's context.
For MCP and plugin tools that provide structured content, `tool()` returns Python values such as dicts or lists directly.
Text results remain strings; use `json.loads(...)` if a tool returns JSON as a string.
Only the shell window that requested a raw result can read it.
Raw results count against the [live-turn size limit](#limits-approvals-and-security) until the shell window closes.
For results delivered by reference, Python releases that space earlier by acknowledging the result after decoding it.

When tool traces are shown in a streamed reply, each CLI tool call gets its own entry.
For a tool that returns media, Python receives `{"content": ..., "attachments": [...]}` with attachment references rather than media bytes.
The media itself attaches to the shell result even if the program prints no summary.
If a completed call's result cannot be delivered, for example because it exceeded the size limit, `tool()` raises `ToolError` with `kind="indeterminate"` and `status="completed"`.
Check the original call's effects before retrying, because an unavailable result does not undo what the tool did.

## Standard Mode And Minimal Mode

A standard-mode agent gets code mode automatically in `run_shell_command` when replying or running as a subagent in a Matrix conversation, provided its shell meets the [deployment requirements](https://docs.mindroom.chat/tools/agent-cli/#deployment-requirements).
MindRoom mentions `mindroom-agent` in the agent's instructions when this access is available.
The agent keeps all its normal tools, so it can call them directly or batch the eligible ones from Python.
Tools that may require approval, delegate, manage background jobs, or end the turn stay direct-only in standard mode.
Standard-mode CLI access is unavailable when `run_shell_command` is configured to pause the reply for approval or after the reply has paused for any approval.
A shell approval handled by a managed background job does not by itself disable CLI access.
Standard-mode CLI access is not available to workflow children, agents running as team members, call agents, silent listening turns, OpenAI-compatible API requests, or local OS-sandboxed shells (`local_sandbox != "off"`).
A [sandboxed named worker](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers) (`sandbox=True` or `mount_dir=...`) also receives no CLI grant, so code mode cannot call tools there.

Minimal mode normally replaces the full prompt and tool schemas with a short prompt and one Bash tool.
Use `!mode <agent> minimal` in a Matrix conversation, `run_subagent(minimal=True)` for an eligible child, or `minimal=True` for a [headless run](https://docs.mindroom.chat/headless/#minimal-mode).
With CLI access, the agent uses `mindroom-agent`, including `mindroom-agent python`, to discover and call its other tools.
A sandboxed minimal child (`run_subagent(..., minimal=True, sandbox=True)`) gets Bash and, when offered, direct `read_tool_output` access for pruned inline output from its own conversation.
It receives no CLI grant and cannot use code mode to call tools.
See [Minimal Agent Mode](https://docs.mindroom.chat/tools/agent-cli/) for `!mode`, `minimal_instructions`, and the CLI subcommands.

Add `shell` and the toolkits your code will call to the agent's configuration:

```yaml
agents:
  researcher:
    display_name: Researcher
    tools: [shell, website]
```

For Matrix replies, keep the MindRoom API server enabled regardless of where the shell runs.
Route `shell` through a worker, or set `defaults.allow_shell_without_worker: true` if you explicitly trust the agent to run commands in MindRoom's own process.
See [deployment requirements](https://docs.mindroom.chat/tools/agent-cli/#deployment-requirements) for worker connectivity, authentication, and the headless setup.

## Shared Python SDK

`mindroom-agent python` pre-imports shared helpers and error types from `mindroom.workflow`, plus the CLI-only `shape()` helper.
Background scripts and durable workflows import the shared helpers they use explicitly.
`mindroom-agent python` cannot execute code inside a background script.

| Helper | CLI Code Mode (`mindroom-agent python`) | Background Scripts (`script`) | Durable Workflows (`workflow`) |
| --- | --- | --- | --- |
| `tool(toolkit, function, **arguments)` | Concurrent calls with the [raw-result cap](#limits-approvals-and-security) | Calls serialize per script; result cap about 64 KiB | Saves and reuses completed calls by default; `cached=False` runs them again on resume |
| `shell(command, ...)` | `ShellResult(ok, exit_code, output)` | Same result type | Same result type with `cached=` replay control |
| `foreach(items, fn, max_concurrent=None)` and `parallel(fns, max_concurrent=None)` | 16 threads by default, capped at 32 per batch | Same thread limit; tool calls still serialize | Up to 256 active replayable lanes per batch |
| `list_tools()`, `search_tools(query, ...)`, `describe_tool(toolkit, function=None)` | Lists, searches, or reads descriptions and schemas | No | No |
| `shape(value, max_depth=3)` | Previews dict keys, types, list lengths, and a sample item when depth allows; also recognizes JSON objects and arrays in strings | No | No |
| `agent()`, `spawn()`, `ask_user()`, `sleep()`, `sleep_until()`, `phase()`, `log()`, `now()`, `random()`, `send()`, `inbox()`, `state`, `run()` | No | No | Yes, see the [workflow helper reference](https://docs.mindroom.chat/tools/workflows/#what-the-script-can-call) |
| Error classes | `ToolError`, `PartialFailure`, `WorkflowError` | Same | Same, plus `AgentError` for agent calls |

Use `tool("function", **arguments)` with an unambiguous exact function name, or qualify it as `tool("toolkit.function", **arguments)` or `tool(toolkit, function, **arguments)` in any mode.
In CLI Code Mode only, a bare toolkit name is shorthand when it has a single function and the name is unambiguous.
See the [Agent CLI](https://docs.mindroom.chat/tools/agent-cli/#discover-and-call-tools) and [workflow helper reference](https://docs.mindroom.chat/tools/workflows/#what-the-script-can-call) for when a function name needs qualification.
The `cached=` keyword controls durable replay; pass a literal tool parameter named `cached` in a third positional mapping, as in `tool(toolkit, function, {"cached": False})`.
For inline tool errors, `ToolError.call_id` and `ToolError.status` identify the call and its execution status when known, not whether the result was delivered.
`shell()` returns a command's final nonzero exit code without raising for that exit, but can raise `ToolError` if the shell call fails or does not report a final exit status.
The default is `tail=2000` with up to 50 KiB of inline output per stream (stdout and stderr separately); redirect to a file if you need the full output.
Both fan-out helpers take `max_concurrent` by keyword and return results in input order.
If an item fails, the other items finish before the helper raises `PartialFailure`, whose `.results` and `.errors` identify the results and exceptions by position.
`describe_tool()` accepts an exact function name, `TOOLKIT`, `TOOLKIT, FUNCTION`, or `TOOLKIT.FUNCTION`, and describes the toolkit when a bare name matches both.
Scheduled `watch_script` checks use pre-bound `tool()` and `state` in `def check():` instead of this SDK, and `python_sandbox` has no MindRoom tool bridge.

## Limits, Approvals, And Security

MindRoom limits raw results to 8 MiB per call and 32 MiB of retained results across the turn's open shell windows.
Raw results do not survive a MindRoom restart.

The CLI grant gives code the tools available to that agent for that reply and does not bypass [tool approval](https://docs.mindroom.chat/tool-approval/).
CLI Code Mode runs with `shell` authority, not with the restrictions of `python_sandbox`; use a worker to isolate code from the primary runtime as described in the [security posture](https://docs.mindroom.chat/architecture/security-posture/).
For shared CLI call budgets, receipt limits, and shell lifetimes, see [Approvals, shells, and limits](https://docs.mindroom.chat/tools/agent-cli/#approvals-shells-and-limits).

## Shell-Free Code Mode (`code_mode`)

Unlike `mindroom-agent python`, [`code_mode(code, reset_state=False)`](https://docs.mindroom.chat/tools/execution-and-coding/#code_mode) runs snippets in a Monty sandbox without a shell grant.
The snippet has no direct OS access, including shell, filesystem, network, environment, or subprocess access.
The guest catalog excludes `shell`, code-execution tools (but not sandbox inspection tools), approval-gated tools, jobs, run controls, delegation, recursive Code Mode calls, and tools that wait for human input.
If the agent has `filesystem`, the snippet can call its ungated functions under the agent's [`file_access` rules](https://docs.mindroom.chat/architecture/security-posture/#file-access).

Discover callable tools with `list_tools(limit=100, offset=0, toolkit=None)` or `search_tools(query="", toolkit=None, limit=100)`.
`describe_tool("toolkit")` lists its callable descriptors even for a single-function toolkit, and a toolkit name takes precedence over a matching exact function name.
For one descriptor, use `describe_tool("function")` when no toolkit shares that name, or qualify it as `describe_tool("toolkit.function")` or `describe_tool(toolkit, function)`.
Each descriptor shows compact `parameters` and includes `output_schema` and `returns` when declared, omitting empty or unconstrained object output schemas.
Use `tool("function", **arguments)` with an unambiguous exact function name, or qualify it as `tool("toolkit.function", **arguments)` or `tool(toolkit, function, **arguments)`.
Tools may return structured dicts or lists, or JSON strings you can parse with `json.loads(...)` when needed.

```python
import json

first = json.loads(tool("calculate", action="multiply", a=6, b=7))
second = json.loads(tool("calculator.calculate", action="add", a=first["result"], b=1))
second["result"]  # 43
```

Use `batch(calls, max_concurrent=8)` to run independent calls concurrently, mixing `(selector, kwargs)` pairs with bare or dotted selectors and `(toolkit, function, kwargs)` triples.
It caps concurrency at 8 and returns one result or error per item in input order.
A failed `tool()` call raises `RuntimeError` in the script.
The tool returns bounded printed output, the final expression's value if not `None`, and a call summary.
Intermediate results and derived tool arguments stay out of the model context, reply recovery records, and `tool_calls.jsonl` unless the script prints them, returns them, or raises an uncaught exception containing them.
Individual tools may still write to their own application logs.
Nested calls leave summaries in history, not their arguments or raw results.
Media returned by successful inner tool calls attaches natively to the result in call order, deduplicated and capped at 8 items (10 MiB per item, 20 MiB total, retaining the newest items).

The sandbox has a 30-second Python compute limit.
Time spent waiting for guest tool calls does not count; any timeout set by the called tool still applies.
Each snippet can make up to 64 tool calls within the remaining turn budget.
Concurrent `code_mode` calls within a turn run one at a time.
Variables, functions, imports, and a pre-initialized `state` dict persist across calls within the turn, up to a 2 MiB in-memory snapshot.
The namespace resets when the turn finishes or pauses for approval and is never written to disk or storage.
Pass `reset_state=True` to start a call with a fresh namespace and an empty `state` dict.
If a cell fails or its snapshot cannot be saved, the previous namespace is retained even with `reset_state=True`, and completed tool calls are not undone.
If a cell completes but its snapshot exceeds 2 MiB, it still returns its output normally with a note that the previous namespace was retained.

### Keep Toolkit Schemas Out Of Standard Requests

Set [`defer: "code_mode"`](https://docs.mindroom.chat/tools/dynamic-tools/#configuration) on a toolkit to keep it out of standard-mode requests and both kinds of tool search, including `call_tool`.
For example, `tools: [code_mode, {calculator: {defer: "code_mode"}}]` lets the agent discover and call `calculator` inside a Code Mode snippet without a top-level `calculate` tool.
With an eligible standard-mode shell or in CLI-enabled minimal mode, `mindroom-agent` can also discover and call these toolkits.
Both routes apply their own eligibility and approval rules; if neither route can reach the toolkit, the agent cannot use it in that turn.
Voice calls, sandboxed subagents, and turns with an explicit tool list do not expose these toolkits directly.
[Contact turns](https://docs.mindroom.chat/agent-contacts/) require direct `matrix_message` access, so set `defer: false` or `defer: true` on that agent's `matrix_message` entry instead of `defer: "code_mode"`.
Use this setting to reduce request size, not to restrict access.
