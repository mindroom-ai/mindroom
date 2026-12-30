# Minimal Agent Mode

Minimal mode gives an existing agent a short prompt and one Bash tool instead of its full system prompt and tool schemas, so each request carries far fewer tokens.
With CLI access, the agent uses `mindroom-agent` in that Bash to discover and call its other tools.
Its identity, model, workspace, memory, history, and tool permissions stay the same, and switching modes does not create a second workspace or memory store.
Standard mode is the default.

You can use minimal mode with `!mode` in a Matrix conversation, `run_subagent(minimal=True)` for an eligible child, or `minimal=True` for a [headless run](https://docs.mindroom.chat/headless/#minimal-mode).
[Code Mode](https://docs.mindroom.chat/tools/code-mode/) uses `mindroom-agent python` for programmatic tool calling in either minimal mode or an eligible standard-mode shell.
See the [deployment requirements](#deployment-requirements) for CLI access in either mode.

## Conversation mode

### `!mode`

Switch one agent's tool interface for its next Matrix responses in the current conversation:

```text
!mode helper minimal
!mode helper show
!mode helper standard
!mode helper reset
```

`standard` pins standard mode for the conversation.
`reset` removes the pin so the agent uses its normal per-turn mode selection.
You must be authorized to use the named agent.
For agents using threads, run the command inside an existing thread and keep talking to the agent in that thread.
For agents using `thread_mode: room`, the choice applies to the whole room, including commands sent from a thread.
Private agents store the choice separately for each requester.
The choice survives restarts without changing `config.yaml`, and other agents and conversations are unaffected.
Teams and OpenAI-compatible API requests do not use this selection.
A response already in progress keeps the mode it started with.

Selecting minimal mode does not grant shell access or add tools.
If the agent or deployment cannot support minimal mode, the reply lists every missing requirement with its fix, names the `.env` file for deployment settings, and links to the [deployment requirements](#deployment-requirements), without saving the choice.
If shell permissions or deployment settings change after minimal mode was selected, minimal responses fail instead of running; run `!mode helper standard` in the same conversation to return to standard mode.

### Prompt and `minimal_instructions`

When CLI access is available, the minimal prompt identifies the agent, lists its loaded workspace context files, and names the toolkits available through `mindroom-agent`.
When the agent has skills, it names them; `mindroom-agent context read skill:<name>` shows each skill's instructions, supporting files, and directory if Bash can reach it.
When `agent.skill` is available, pass the listed skill-relative path to read a supporting file, including a script, without running it:

```bash
mindroom-agent tools call agent.skill --json '{"name": "deploy-check", "path": "checklist.md"}'
```

With file memory, it also names the workspace-relative `MEMORY.md` and `memory/` locations.
When the agent may run [named workers](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers), it names [`mindroom-agent workers run`](#run-commands-in-named-workers), because Bash itself takes no `worker`.
File contents, the role, ordinary instructions, and tool guidance are not in the prompt; the agent reads them through `mindroom-agent context` when it needs them.

`minimal_instructions` (list of strings, default `[]`) is appended to the prompt for ordinary minimal requests, but not for authored or sandboxed minimal subagents:

```yaml
agents:
  helper:
    display_name: Helper
    tools: [shell]
    minimal_instructions:
      - Read the project instructions before changing files.
```

Because guidance moved out of the prompt is seen only when the agent looks it up, put short guidance that must apply on every request in `minimal_instructions`, and keep durable notes in the agent's memory.

## Minimal subagents

A caller with the [`delegate`](https://docs.mindroom.chat/tools/agent-orchestration/#delegate) tool can pass `minimal=True` to `run_subagent` to run that child in minimal mode, and `continue_subagent` keeps the child's mode.
Use it for self-contained tasks where the child does not need its role, instructions, and tool guidance up front; a child with CLI access can read them with `mindroom-agent context`.
The option is available in Matrix conversations and [headless runs](https://docs.mindroom.chat/headless/#subagents) for allowed subagents with `shell` whose shell commands do not require approval.
CLI-enabled children must meet the [deployment requirements](#deployment-requirements); see [Code Mode](https://docs.mindroom.chat/tools/code-mode/#standard-mode-and-minimal-mode) for the sandboxed exception.
A minimal subagent cannot pause for approval, so approval-gated tools are hidden from it.
A listed child whose shell permissions still rule out minimal mode fails with the reason and a hint to start a new subagent without minimal.
A minimal [authored subagent](https://docs.mindroom.chat/tools/agent-orchestration/#authored-subagents) uses its authored prompt in place of the minimal prompt's identity line, keeps its workspace and any `mindroom-agent` lines, and an explicit `tools` list for it must include `shell` or `shell.run_shell_command`.
When the child has CLI access, its `mindroom-agent context` documents hold its own prompt, runtime guidance, and the skills it keeps, not the caller's configured role or instructions.

## Standard mode

Eligible standard-mode agents can use `mindroom-agent` inside `shell` without replacing their ordinary tools.
See [Code Mode](https://docs.mindroom.chat/tools/code-mode/#standard-mode-and-minimal-mode) for when CLI access is available and which tools stay direct-only.
With [background jobs](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) enabled, a shell command that continues as a managed job keeps the CLI until the job ends or the 24-hour grant limit is reached, even if the response has already finished.
A [background script](https://docs.mindroom.chat/tools/background-scripts/#calling-agent-tools-from-a-script) can run `mindroom-agent tools call` with the script's own tool access, which outlives any response.

## Discover and call tools

```bash
mindroom-agent --help
mindroom-agent tools list [TOOLKIT]
mindroom-agent tools search calendar
mindroom-agent tools describe TOOLKIT [FUNCTION]
mindroom-agent tools call TOOLKIT [FUNCTION] --json '{"argument":"value"}'
mindroom-agent calls get CALL_ID
mindroom-agent calls wait CALL_ID
mindroom-agent context list
mindroom-agent context read NAME --offset 0 --limit 8000
mindroom-agent workers run NAME -- COMMAND
```

Tool names are qualified by toolkit, and `TOOLKIT.FUNCTION` works anywhere `TOOLKIT FUNCTION` does.
`tools describe` accepts an exact function name or a toolkit name; when they overlap, it describes the toolkit.
`tools describe TOOLKIT` returns one descriptor for a single-function toolkit or a `functions` list for a toolkit with multiple functions.
`tools call` accepts the exact function name alone when unambiguous, including in background scripts.
In minimal mode, qualify functions of toolkits that have not been opened yet.
If an unopened toolkit could also own a prepared function name, qualify the call even if that function is already listed.
Outside background scripts, an unambiguous single-function toolkit name also works.
A toolkit keeps its own tool name when a preset or another tool brings it in, so with `matrix_message` or `openclaw_compat` configured, attachments are listed with `attachments.attachment` (`{"action": "list"}`).
Discovery and calls use the current agent's permissions and requester context.
Use command-specific `--help` for arguments and options.

`tools call` submits a tool call, waits for it to finish, and prints its receipt: call ID, status, and outcome.
`calls wait CALL_ID` waits for an existing call to finish and prints its receipt.
Use `--timeout SECONDS` to limit how long either command waits; if the call is still pending when that limit expires, the CLI prints the current receipt and exits with code `3` without cancelling the call.
With `--timeout 0`, `tools call` prints the submission receipt without polling, and `calls wait` fetches the current receipt once.
Waiting pauses that shell command and its response; other conversations continue.

Arguments come from `--json`, a final positional argument (`tools call TOOLKIT FUNCTION '{...}'`), `--json-file arguments.json`, or `--json-stdin`.
Use only one of these; the value must be a JSON object, and omitting all of them sends an empty object.
Use `--call-id UUID` to fix the call ID before submission; reusing an ID with the same tool and arguments joins the existing call, and different arguments are rejected.

| Command | Options |
| --- | --- |
| `tools list [TOOLKIT]` | `--toolkit` (alternative to `TOOLKIT`), `--cursor`, `--limit` (default 100) |
| `tools search QUERY` | `--toolkit`, `--limit` (default 20) |
| `tools describe TOOLKIT [FUNCTION]` | None |
| `tools call TOOLKIT [FUNCTION] [JSON]` | `--call-id`, `--json`, `--json-file`, `--json-stdin`, `--timeout` |
| `calls get CALL_ID` | None |
| `calls wait CALL_ID` | `--timeout` |
| `context list` | `--cursor`, `--limit` (default 100) |
| `context read NAME` | `--offset` (default 0), `--limit` (default 8000) |

`context read` accepts only names returned by `context list` or by other commands, not filesystem paths.
Large schemas return a context name for paged reading.
Large tool results return a preview and a workspace file path holding the full output.
Images, audio, and files are handled like ordinary response attachments.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Discovery succeeded or the call completed |
| `1` | Call failed or was cancelled |
| `2` | Invalid input or rejected request |
| `3` | Call remains queued, running, or waiting |
| `4` | Authority or transport unavailable; submission outcome may be unknown |

Scripts using `set -e` must handle exit code `3` explicitly.
After exit code `4`, check the original call ID before retrying, because submitting with a fresh ID may repeat a side effect.
For program exit status and CLI failures, see [inline Python](#run-inline-python) and [named workers](#run-commands-in-named-workers).

## Run inline Python

Run `mindroom-agent python` inside minimal-mode Bash or a standard-mode shell with CLI access to batch tool calls and summarize their results in Python.
See [Code Mode](https://docs.mindroom.chat/tools/code-mode/) for invocation forms, examples, the Python SDK, and comparisons with the other Python modes.

## Run commands in named workers

`workers run` runs one command in a [named worker](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers) of the current run, so one shell script can spread work over several workers.
It calls the agent's `run_worker_command` with the same eligibility and approval rules.
Background scripts cannot run commands in named workers.
Use `workers list-environments` to see the available software aliases and `workers run NAME --environment ALIAS -- COMMAND` to choose one.
Repeat `--input PATH` or `--output PATH` for [explicit workspace files](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers); those files travel separately from stdin, stdout, and stderr.
For an empty off-cluster or auxiliary scratch worker, repeat `--env NAME` to [send selected exported variables](https://docs.mindroom.chat/tools/execution-and-coding/#named-workers) from the calling shell for that command only.
Only the names go in tool arguments and approval cards.
If the calling shell is lost while waiting for approval, the saved call cannot recover its exports; submit a fresh command from a shell that has them.

With `--output`, the CLI reports a zero command exit only after all requested files reach the workspace; a nonzero command exit does not publish them.
If collecting or publishing a file fails after a successful command exit, `workers run` exits with `255` and reports `Command ended, but file transfer failed:` with the reason and call ID on stderr.
If publication fails partway through, the diagnostic lists the paths already published, and those files remain in the workspace.
The CLI does not automatically rerun the command or retry delivery; check the workspace and reconcile any command side effects before retrying.

```bash
mindroom-agent workers run NAME [--resource-profile small|standard|large] [--sandbox] [--mount-dir DIR] [--mount-read-only] [--environment ALIAS] [--input PATH]... [--output PATH]... [--env NAME]... [--timeout SECONDS] [--tail LINES] -- COMMAND [ARG...]
```

The command is everything after `--`. Multiple arguments run as the exact argument list. A single argument runs as an executable unless it contains whitespace or shell syntax, in which case Bash interprets it as a command line.
For shell builtins or syntax, pass Bash explicitly, for example `mindroom-agent workers run build -- bash -c 'cd src && pwd'`.
`workers run` streams the command's output while it runs: the command's stdout arrives on the CLI's stdout byte for byte, and its stderr on the CLI's stderr, with no header or exit line around either. Binary output passes through unchanged, and no size limit applies, so `mindroom-agent workers run build -- tar c dist | tar x` and `... > full.log` receive everything the command wrote. Output is not kept for a second reader: when its reader is slow, the command waits on its own write.
The CLI's piped or redirected stdin is the command's stdin, sent in order as it arrives and ended when it ends, so `tar c src | mindroom-agent workers run build -- tar x` works; a command that reads slowly slows the sender down, and a chunk whose connection breaks on the way, or that gets a passing answer (`408`, `429`, `5xx`), is sent again and written once. A chunk that is refused for good cancels the command, which would otherwise wait for it, and `workers run` exits with `255` with the reason on stderr; the cancel is sent, and the output stream closed, before the reason is written. When stdin is a terminal, or is closed, the command's stdin is at its end from the start.
`--tail` is still accepted and is ignored, because the whole output is streamed; pipe into `tail` to shorten it. It stays an argument of the call, so approval rules and the audit record see the call they saw before. The record of the call that the conversation keeps holds only the exit status and the byte counts, never the output.
Tool hooks and secret masking apply to the outer shell call that runs `mindroom-agent`, not to the streamed bytes.
All CLI-originated messages go to stderr as `mindroom-agent:` lines, never stdout, so they share stderr with the command's own: cold-start warm-up progress (rewritten in place when stderr is a TTY and ended with a newline before any other CLI line or command output, one line per update otherwise), `mindroom-agent: started worker NAME` when the call started a new worker, `mindroom-agent: stopped after Ns` on timeout, cancellation notices, and error reasons. With stderr closed (`2>&-`) or failing its writes, these messages and the command's stderr are dropped; the command's stdout and the exit code stay the same.
When the CLI's stdout is closed or its reader has left (`... | head -1`), `workers run` cancels the command and exits with `141`, as a program `SIGPIPE` stopped does. A stdout that fails a write for another reason, such as a full disk, is named on stderr, cancels the command, and exits with `1`.
`--timeout` (default 3600 seconds) stops the command, and `--resource-profile` sizes the worker when its name is first used.
`--sandbox`, `--mount-dir DIR`, and `--mount-read-only` isolate the worker on its first call (`--mount-dir` implies `--sandbox`, and `--mount-read-only` requires `--mount-dir`); omit them on follow-up commands to reuse the worker's locked sandbox settings.
The command has ended once its own process exited and its stdout and stderr closed, so a process it left behind that still writes to them is part of it; one that keeps them open without writing is not waited for. `--timeout` runs until then, and both it and a cancel stop every process in the command's process group, also after the command's own process has exited. What the command wrote before `--timeout` stopped it still arrives in full, also for a slow reader, before `workers run` exits with `124`. Output that a process outside the command's process group still writes after the stop is not waited for.
If the CLI loses the submission response or cannot reach the command's output stream, it retries reaching the stream for up to a minute. It never submits the command twice. Once output has started arriving, a stream that breaks is not read again, because the missing bytes are gone: `workers run` exits with `255`, and MindRoom cancels a command whose reader left. A stream whose reply's grant expired or was revoked ends the same way. A command whose stream is not opened within a minute of its submission is cancelled too.
Sending `SIGINT`, `SIGTERM`, or `SIGHUP` to `workers run` while it submits the command or waits for it asks MindRoom to cancel the command and its process tree, and `workers run` exits with `128 + signal`. The cancel waits up to 8 seconds; a signal that arrives before the submission has returned takes effect once it returns, and cancels nothing if the submission was refused. A second signal ends `workers run` at once, without waiting for the cancel. If it arrives while the command is still being submitted, `workers run` ends before it can send the cancel and prints no call ID, so a command MindRoom admitted keeps running until it ends or reaches `--timeout`. The cancel is sent before the CLI writes anything more to the terminal, so a paused terminal cannot hold it up. When the worker confirms that it stopped the command and that none of its processes is left, stderr says `mindroom-agent: cancelled by SIGNAL; stopped the command in worker NAME`. When cancelled before the command was dispatched to the worker (while queued or during worker start-up), stderr says `mindroom-agent: cancelled by SIGNAL; the command never ran in worker NAME`. Otherwise stderr says the command may still be running, with its call ID, unless the call was refused as a named-worker refusal (it never ran), was waiting for approval (it has not run), or had already ended. A command whose exit had reached the CLI ended with all of its output written, so `workers run` exits with the command's own exit code and prints nothing extra; one that ended while the cancel was on its way is reported as ended with the rest of its output unread.
Cancelling a command that is waiting for approval does not withdraw its approval card: the card stays until it is decided or the reply ends, and approving it runs nothing. If the reply itself pauses for that approval, before or right after it is decided (for example because its grant expires while the approval is checked), the approved command runs when the reply resumes, as it would without the cancel.
`workers run` prints its closing lines, such as the notice after a cancel, with its signal handling back to what it started with, so a signal then stops the CLI like any other program.

| Code | Meaning |
| --- | --- |
| The command's exit code | The command ran in the named worker; a command a signal killed exits with 128 plus the signal's number, such as `137` |
| `124` | The command was stopped at `--timeout`; `mindroom-agent: stopped after Ns` is on stderr |
| `125` | Refused before any command ran: the CLI could not send the command (it runs in a background script, or has no MindRoom authority in its environment), the submission was answered with any `4xx` (also a `408` or `429` from a proxy in front of MindRoom), or the call was a named-worker refusal (a limit, scope, or size conflict, a call without a live shell grant, or an agent that named workers are not offered to); the reason is on stderr |
| `126` | The command's program is in the named worker but may not be executed (no execute bit, or a directory), or its path goes through a file; stderr says `PROGRAM: Permission denied` or `PROGRAM: Not a directory` |
| `127` | The command's program was not found in the named worker, or a file it needs to start, such as a script's interpreter, is missing; stderr says `NAME: command not found`, `PATH: No such file or directory`, or `PROGRAM: cannot execute: required file not found` |
| `255` | Output delivery failed after the command ended, or the command's outcome may be unknown after submission (for example, a failed or cancelled receipt, projection failure, or lost output stream); the reason and call ID are on stderr |
| `141` | The CLI's stdout was closed or its reader left; the command was cancelled |
| `1` | The CLI's stdout failed a write for another reason, such as a full disk; the reason and call ID are on stderr, and the command was cancelled |
| `128 + signal` | `workers run` itself was stopped by `SIGINT` (`130`), `SIGTERM` (`143`), or `SIGHUP` (`129`) after asking MindRoom to cancel the command; the notice is on stderr, with the call ID unless the command never ran or was confirmed stopped |
| `2` | Invalid CLI arguments (reported on stderr only) |

The exit code alone does not distinguish delivery or transport failures from a program that itself exits with `255`; check the stderr diagnostic and any call ID.
A transport failure can leave it unknown whether the command ran or any files reached the workspace.

Run this script from the shared workspace. It runs eight shards at once and fails if any shard fails.
Each shard's stdout and stderr stream back in full, so the script writes one complete log per shard; CLI diagnostics are `mindroom-agent:` lines on the same stderr.

```bash
out="runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
pids=()
for i in $(seq 0 7); do
  mindroom-agent workers run "shard-$i" --resource-profile large -- \
    bash ci/shard.sh "$i" 8 > "$out/$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
```

Run such a script as a [background job](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) or with a `kill_after` that covers it, because a script stopped at its time limit no longer collects its workers' results.

## Approvals, shells, and limits

CLI calls follow the agent's existing approval rules and interactive questions, and an approval applies to the exact tool and arguments shown.
In a minimal conversation, subagents started through the CLI run inside their call and are not offered tools that need approval.
Each Bash command starts a fresh shell: workspace files persist, but shell variables and directory changes do not carry over.
Use `bash(command=..., workdir=...)` to change directories for one call; relative paths start at the default command directory, as with [`run_shell_command`](https://docs.mindroom.chat/tools/execution-and-coding/#shell).
Omit `tail` to let large output spill to a file when storage is writable.
Omit `kill_after` unless the command may hang: it stops the command, not just the wait.
A minimal-mode Bash command still running after 120 seconds moves to the background with a live `.mindroom/shell/` log and stops when `kill_after` expires or when the turn ends.
To keep work running past the end of the turn, start it detached (`nohup cmd > out.log 2>&1 &`) and read its log in later commands.
Shell commands can run in parallel, and each keeps its own calls and media.
A command can submit new `mindroom-agent` calls only while its Bash call is running or its earlier calls are finishing; when a Bash command moves to the background, any already-admitted `mindroom-agent` calls still settle before the Bash call returns, and no new CLI calls are admitted after handoff (later submissions are rejected rather than queued).
A command's `kill_after` stops the command, not the calls it started: its Bash call returns once they finish, including a call that waits for an approval.
`calls wait` on earlier receipts works until the response and its background jobs end.

In standard mode, `max_tool_calls_per_turn` counts CLI tool calls separately from direct tool calls.
In minimal mode, each Bash call counts against the same budget as the CLI tool calls it makes.
A CLI tool call over its budget returns a failed receipt without running.
One response keeps at most 1024 CLI call receipts and runs at most 64 CLI operations at once, rejecting new submissions that exceed either limit.
CLI call receipts do not survive a MindRoom restart.
A pending approval still resumes after a restart once it is decided, but MindRoom does not rerun the Bash script that requested it; when the approval was for the Bash command itself, the agent is told the command did not run and can issue it again.

## Deployment requirements

Minimal Bash runs where the agent's ordinary shell runs.
CLI access needs the `shell` tool with `run_shell_command` enabled.
In Matrix conversations, the CLI requires MindRoom running with its API server, not `--no-api`.
[Headless minimal runs](https://docs.mindroom.chat/headless/#minimal-mode) use a private loopback listener instead and do not require Matrix or a running MindRoom API server.

`!mode <agent> minimal` lists every missing requirement at once.
Set environment settings in the runtime's `.env` and restart MindRoom.

### Shell in MindRoom itself

When the agent's shell runs in the MindRoom process, which is the default without a worker backend, set [`defaults.allow_shell_without_worker: true`](https://docs.mindroom.chat/configuration/agents/#defaults), because the shell refuses commands there otherwise.
Such an agent is already fully trusted, as described in [the security posture](https://docs.mindroom.chat/architecture/security-posture/).

### Shell in a worker

When the agent's shell runs in a worker, Bash runs in that same worker, which must use an image from the same MindRoom release.
Worker shells also provide `apply_patch`, a separate command from `mindroom-agent` that accepts one Codex-format patch argument or reads the patch from standard input.
Use the `*** Begin Patch` and `*** End Patch` format below, not a unified diff.

```bash
apply_patch <<'PATCH'
*** Begin Patch
*** Add File: notes.txt
+Remember to update the examples.
*** End Patch
PATCH
```

Worker shells can reach MindRoom's API, so the API must be locked down:

- Set `MINDROOM_API_KEY`; `mindroom run` adds a generated key to `.env` when Docker or Kubernetes workers are configured and the dashboard has no credential, while an explicitly empty `MINDROOM_API_KEY=` in `.env` keeps open access and leaves minimal mode unavailable.
- Unset `OPENAI_COMPAT_ALLOW_UNAUTHENTICATED`.

Workers call MindRoom at `MINDROOM_AGENT_CLI_PRIMARY_URL`, a plain `http(s)://host:port` origin, when it is set.
Otherwise, with `MINDROOM_SCRIPT_GATEWAY_ISOLATED=true` and `MINDROOM_SCRIPT_GATEWAY_PORT` set, they call the origin of a `MINDROOM_SCRIPT_GATEWAY_URL` whose path is `/api/script-gateway`, because that [gateway-only listener](https://docs.mindroom.chat/tools/background-scripts/#kubernetes) also serves the CLI routes and keeps workers off the general API port.
The runtime chart's `scriptGateway.enabled` sets this up.
Otherwise MindRoom uses its own API address; with Docker workers and the default API bind on every interface, workers reach it through `host.docker.internal`.
Kubernetes workers and shared static runners need one of these settings unless the API listens on a specific non-loopback address.
An API that listens only on loopback cannot be reached from workers, and a host firewall may drop connections from Docker networks; a `mindroom-agent` call that cannot connect names the address it tried.
Without the gateway-only listener and with the runtime chart's worker egress policy, allow the API through `egressProxy.networkPolicy.extraEgress`, and admit workers in `networkPolicy.apiIngressFrom` when that list is set, because `mindroom-agent` connects directly rather than through the egress proxy.

The shell receives a grant scoped to its own active response, not provider or administrator credentials, and provider credentials stay where the tools already run.
The grant cannot select another agent, requester, or conversation, and it stops working when the response and its background jobs end, or 24 hours after the response started, whichever comes first.
Other code in the same worker can read the grant while the response runs, and anything that copies it can use the same permissions from any host that reaches MindRoom's API until then; agents and requesters that share a worker already share its trust.
The external MCP gateway keeps its own authentication and tool restrictions; minimal mode does not widen them.

## Compare modes

A smaller initial prompt alone does not establish lower total cost or better task quality.
To evaluate minimal mode, run the same tasks with the same agent, model, tool configuration, and starting workspace in both modes, including tool-heavy work, approval waits, and tasks that depend on long instructions.
Compare task success, input and output tokens, elapsed time, editing failures, and discovery calls, and record the model and configuration versions.
[Headless runs](https://docs.mindroom.chat/headless/) can compare standard and minimal mode from a script; pass `minimal=True` for the minimal run.
