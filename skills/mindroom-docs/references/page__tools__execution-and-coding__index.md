# Execution & Coding

Use these tools to inspect and edit files, run shell commands or Python, manage Docker resources, do exact arithmetic, and generate files and charts.

<video controls playsinline preload="metadata" aria-label="An agent writes a script, the run is approved, and the Matplotlib figure lands in the thread" style="width: 100%" poster="https://github.com/user-attachments/assets/f4172263-80bd-48fa-a3ad-a13f31e6c78c">
  <source src="https://github.com/user-attachments/assets/f7af909c-de8b-4569-972c-7e3de7c7dc48" type="video/mp4">
</video>

## Tools On This Page

- [`filesystem`] - Line-numbered reads, precise edits, writes, grep, file discovery, directory listing, and opt-in deletes; `file` and `coding` are other names for it.
- [`shell`] - Shell commands with time limits, environment passthrough, and PATH prepends.
- [`terminal`] - Persistent terminals beside the agent's shell commands, which people in the room can watch and type in when the agent's config allows it.
- [`temporary_secrets`] - Ask the user for a password, token, or code that the agent's shell commands receive and the agent never sees.
- [`shared_directories`] - Directories an agent creates and shares with other agents, read-only or with write access.
- [`docker`] - Docker container, image, volume, and network management.
- [`calculator`] - Exact arithmetic without code execution.
- [`code_mode`] - Compose an agent's tools in sandboxed Python without shell access.
- [`python_sandbox`] - Sandboxed Python for in-memory calculations, data parsing, dates, and text processing.
- [`reasoning`] - `think` and `analyze` scratchpad steps.
- [`file_generation`] - JSON, CSV, PDF, DOCX, HTML, text, and source-code file exports.
- [`visualization`] - Matplotlib charts.
- [`sleep`] - Intentional pauses.

## Common Setup Notes

None of these tools needs credentials or dashboard setup; `docker` needs Docker daemon access in the runtime that runs it.
`docker`, `file_generation`, and `visualization` depend on the `docker`, `reportlab` and `python-docx`, and `matplotlib` packages, which install on first use unless [automatic dependency installation](https://docs.mindroom.chat/tools/#automatic-dependency-installation) is disabled.
`code_mode` and `python_sandbox` need `pydantic-monty`. Install the corresponding extra: `mindroom[code_mode]` or `mindroom[python_sandbox]`.

### Where these tools run

`filesystem`, `shell` and `docker` run in a worker by default when a worker backend or sandbox proxy is configured, and `reasoning` always runs in the primary process.
`python_sandbox` runs in the primary runtime by default and does not require a worker or `allow_shell_without_worker`.
Whether the other tools here also run in a worker depends on the [execution mode](https://docs.mindroom.chat/deployment/sandbox-proxy/#execution-modes).
Change this with `defaults.worker_tools` or `agents.<name>.worker_tools`, as described in [Worker Routing](https://docs.mindroom.chat/deployment/sandbox-proxy/#worker-routing).
`worker_scope` decides how worker runtimes are shared between agents and users; see [Worker scopes](https://docs.mindroom.chat/deployment/sandbox-proxy/#worker-scopes).
With [Agent Keys](https://docs.mindroom.chat/deployment/egress-broker/) on, `shell` calls of an agent with the [`egress_credentials` tool](https://docs.mindroom.chat/deployment/egress-broker/#agent-tool) can use stored API keys and connected accounts that the worker never sees.
Only a worker isolates `shell` and `docker`, because they execute code and are never confined by the agent's [`file_access`](https://docs.mindroom.chat/architecture/security-posture/#file-access) setting.

### Workspace and tool output files

Every agent has a workspace: `agents/<agent>/workspace/` in the storage directory, or the requester's private root for a [`private`](https://docs.mindroom.chat/configuration/agents/#private-instances) agent.
It is the working directory (`base_dir`) of `filesystem` and `shell`, and generated files and charts are saved inside it.
`base_dir` is managed by MindRoom and cannot be set inline in `config.yaml`; a [headless run](https://docs.mindroom.chat/headless/#files) can point it at a directory the caller chooses.

Supported tools also take an optional `mindroom_output_path` argument.
Set it to a workspace-relative file path to save the tool's full output to that file and return a short receipt to the model instead.
The path must name a file inside the workspace; absolute paths, `..`, paths that start with `~` or contain `$` or `%`, symlinks, and paths inside a `.git` directory are refused.
Failures reported as tool errors stay inline unless oversized, in which case they auto-save without writing to `mindroom_output_path`; a shell command that exits nonzero still saves its output to the requested path.
Without `mindroom_output_path`, outputs larger than `defaults.tool_output_auto_save_threshold_bytes` (integer, at least 1, default `51200`, which is 50 KiB) are saved under `mindroom_tool_outputs/` in the workspace, and the model receives the path, size, format, a preview, and a note to read the file in parts, because reading it whole would only save it again.
Later auto-saves sweep generated files in `mindroom_tool_outputs/` older than 24 hours and normally retain at most 128; use `mindroom_output_path` for files you need to keep.
`MINDROOM_TOOL_OUTPUT_REDIRECT_MAX_BYTES` sets the largest output either kind of save writes (default 64 MiB).

```yaml
defaults:
  tool_output_auto_save_threshold_bytes: 51200

agents:
  code:
    display_name: Code
    role: Edit code, run local checks, and export artifacts
    model: sonnet
    tools:
      - filesystem
      - shell:
          extra_env_passthrough:
            - GITHUB_TOKEN
          shell_path_prepend:
            - /opt/custom/bin
      - file_generation:
          output_directory: exports
      - visualization:
          output_dir: charts
```

Here `file_generation` saves into `exports` and `visualization` into `charts`, both inside the agent workspace.

## [`filesystem`]


`filesystem` provides `read_file()`, `edit_file()`, `write_file()`, `grep()`, `find_files()`, and `ls()`, and `delete_file()` when `enable_delete_file` is on.
The tool names `file` and `coding` select it too wherever a tool name is written anew, such as `tools`, `worker_tools`, `MINDROOM_SANDBOX_PROXY_TOOLS`, a new contact's tools, and subagent tools, and config saved through the dashboard or API writes `filesystem`.
An agent's `tools` and the `defaults.tools` it takes may name it by more than one of the three names only when none of those entries has settings and their `defer` and `initial` flags agree; it then stands where the first one stood, and otherwise the config fails to load, naming both entries.
What was saved under `file` or `coding` before the two became one toolkit is not carried over; see [Upgrading to the `filesystem` toolkit](https://docs.mindroom.chat/deployment/upgrades/#upgrading-to-the-filesystem-toolkit).
`read_file()` returns line-numbered output with pagination hints when a file is truncated, and names an image it cannot decode instead of returning its bytes, pointing to `view_file()` when the agent has it.
`edit_file()` applies a list of `edits` to one file, each an `old_text` copied from the file and its `new_text`.
Every `old_text` matches the file as it was before the call, not the results of the other edits, and must match exactly one place unless its edit sets `replace_all`, which replaces every non-overlapping match from left to right, as Python's `str.replace` does; when it has no exact match, a match that differs only in whitespace and quotes is used.
Edits must not overlap, so an edit must not also target text that a `replace_all` edit's `old_text` matches.
When an edit fails validation, none is written: the error names the edit, lists the lines of an `old_text` that matches several places, and, for one that matches none, shows up to three distinct lines that come close, if any do.
A failure while writing the file is reported as a write error instead.
On success it returns the lines each edit changed in the new file, numbered as `read_file()` numbers them, not a diff; a match whose `new_text` equals the text it replaces is left out of those lines, though the edit still counts.
In a file whose lines all end in CRLF, `old_text` and `new_text` may use LF or CRLF and the file keeps CRLF, unless the file or an edit holds a lone CR; then, as with mixed endings, the file is matched and edited with its line endings as they are.
A byte order mark stays in the file once, also when an edit that starts at it copies it into `old_text` or `new_text`; any other U+FEFF is ordinary text.
In the primary, `edit_file()`, `write_file()`, and `delete_file()` calls on the same resolved path run one after another, so they never interleave; a later `write_file()` still replaces the whole file, an earlier edit included.
In a worker, calls serialize only when they lock the same stable, readable directory; one that waits too long for that lock returns a busy error without changing the file, and a directory the agent may enter but not read cannot hold the lock, so calls there run unlocked.
Primary and worker calls do not serialize with each other, with another primary, or with other writers such as shell commands.
`grep()` and `find_files()` skip gitignored paths and hidden paths below the directory they search, so naming a dot directory as the path searches it, and `grep()` still searches a file named directly as its path; `ls()` shows dotfiles and marks directories with `/`.
Under `file_access: workspace`, `grep()` skips a file over 64 MiB, which `read_file()` refuses to read.
`delete_file()` removes a file or an empty directory.
Paths follow the agent's [`file_access`](https://docs.mindroom.chat/architecture/security-posture/#file-access): `workspace` (the default) rejects paths outside the workspace and the agent's [shared directories](#shared_directories), and `unrestricted` allows any path the tool's process can reach.
`write_file()`, `edit_file()`, and `delete_file()` refuse paths inside a `.git` directory.

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `enable_delete_file` | `boolean` | `no` | `false` | Offer `delete_file()`; deletion is opt-in. |

Turn functions off with the toolkit filters every tool takes, for example `exclude_tools: [write_file, edit_file]` for an agent that only reads.

### Example

```yaml
agents:
  code:
    tools:
      - filesystem
  editor:
    tools:
      - filesystem:
          enable_delete_file: true
```

```python
read_file("src/app.py", offset=1, limit=120)
grep("TODO", path="src")
find_files("**/*.md", path="docs")
edit_file(
    "docs/example.md",
    edits=[
        {"old_text": "old text", "new_text": "new text"},
        {"old_text": "draft", "new_text": "final", "replace_all": True},
    ],
)
write_file("scratch/todo.txt", "first line\nsecond line\n")
ls("src")
delete_file("scratch/todo.txt")
```

## [`shell`]

`shell` provides `run_shell_command()`, which accepts a shell command string or a list of argv strings.
It runs commands only in a worker unless [`defaults.allow_shell_without_worker: true`](https://docs.mindroom.chat/configuration/agents/#defaults) lets them run in the MindRoom process; otherwise each call there is refused.
Eligible agents can run `mindroom-agent python` inside `shell` to batch tool calls in [Code Mode](https://docs.mindroom.chat/tools/code-mode/).
Command strings run through non-login `bash -c`; pass `["bash", "-lc", "command"]` when login-shell startup files are needed, and use a multi-item argv list when exact argument boundaries matter.
The tool returns stdout, then any stderr under `Stderr:`.
Without `tail`, foreground output above 50 KiB (the default byte threshold) or 2,000 lines combined is saved to `mindroom_tool_outputs/` when a writable workspace is available.
Set `tail=N` to request the last `N` lines of each stream; earlier lines alone do not trigger a save if the requested tail fits inline.
Failed or timed-out commands still show all retained stderr.
An auto-save returns the file path and a bounded tail preview; use `read_file` with `offset` and `limit`, or search the file for what you need.
Shell buffers at most 256 KiB per stream for inline output.
Stdout and stderr share the saved-output byte limit, and the receipt reports if only the first part was saved.
When `tail` or the cap leaves lines out of a successful result, it starts with a notice for each stream that lost lines, such as `[Showing the last 100 of 230 lines. Pass a larger tail, or narrow the command.]` or `[Showing the last 100 of 230 stderr lines. ...]`.
Blank lines count as lines in a notice and in the tail; output shown whole loses only its trailing newlines, and stderr of only blank lines still gets its `Stderr:` heading.
A result that leads with a status line keeps it first and puts the notice at the start of the stream it describes: `Exit code <code>` on a failure, `Stopped after <N>s.` at the timeout, and `Status: FINISHED` or `Status: RUNNING` when a background command is checked.
By default, the command starts in the agent's workspace or its configured workdir.
Pass `workdir` to start a single call in a different existing directory: relative paths start from the default directory, absolute paths may be outside the workspace, and `~` or `~/...` uses the command's `HOME`.
With `mindroom_output_path`, the complete output is saved to that file instead, and the receipt includes `exit_code` whenever the command exits non-zero or is killed, such as by the OOM killer, even when no file is saved; a command stopped at its `kill_after` limit reports the stop instead.
A successful command saves its stdout alone, and when it also printed to stderr, the receipt gives its size as `stderr_bytes`; add `2>&1` to the command to save that text too.

`kill_after` stops the command and its process group after N seconds and returns output so far after `Stopped after <N>s.`.
For managed jobs or for turn-scoped calls outside the [local sandbox](#workers-vs-local-os-sandbox), omit `kill_after` unless the command may hang.
A [managed job](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) that is still running when `background_after` elapses (120 seconds by default) returns a job handle and continues until completion, `kill_after`, or cancellation.
Outside a managed job or local sandbox, a turn-scoped shell call still running at 120 seconds moves to the background if `kill_after` is omitted or above 120 seconds.
The handoff returns the PID and a path to the bounded live log of both streams, normally under `.mindroom/shell/`; the command stops when `kill_after` expires or the turn ends.
The returned `Wait:` command waits up to 110 seconds for the background process, then prints the last 200 lines of its log, even from a different `workdir`.
With neither a turn scope nor an enclosing managed job, there is no handoff and omitting `kill_after` stops the command at 120 seconds; set `kill_after` above 120 seconds for longer commands.
A managed top-level job still saves `mindroom_output_path` when it completes; a command stopped at its `kill_after` limit or backgrounded in the current turn does not save an explicit redirect.
An inline timeout can still auto-save large output captured before the stop.
While a job's command runs, `job(action="list")` shows the last lines of its output, and cancelling the job stops the command.
A command that exits non-zero or stops at its `kill_after` limit returns an error result, so its job ends `failed`; its summary in `job(action="list")`, the first 500 characters of that result, includes the `Exit code <code>` or `Stopped after <N>s.` line (or an output-file receipt), and `job(action="wait")` / `job(action="collect")` still deliver that full output.
In an unmanaged shell call outside the local sandbox, a process started with `nohup cmd > out.log 2>&1 &` keeps running after its command ends on its own, but not after a stop; without `MINDROOM_SHELL_SYSTEMD_SLICE`, only a process started in its own session, such as with `setsid`, survives a stop (with `MINDROOM_SHELL_SYSTEMD_SLICE`, stopping kills the command's entire systemd scope, including `setsid` children).
For how stopping a response and worker restarts affect running commands, see [Stopping and background commands](https://docs.mindroom.chat/deployment/sandbox-proxy/#stopping-and-background-commands).

Non-interactive commands default to `NO_COLOR=1`, `TERM=dumb`, `PAGER=cat`, and `GIT_PAGER=cat` unless explicitly overridden.
Local commands do not inherit unlisted values from the config's `.env` or ambient proxies with credentials.
`extra_env_passthrough` can opt in to specific `.env` values locally; exported process values win when both sources provide the same name.
`MINDROOM_CONFIG_PATH` and `MINDROOM_STORAGE_PATH` remain available to local commands so the `mindroom` CLI finds the active config and storage.
Worker-routed `shell` sees only a small default environment; which variables pass by default and which `extra_env_passthrough` never passes are listed in [Shell environment and PATH](https://docs.mindroom.chat/deployment/sandbox-proxy/#shell-environment-and-path).

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `enable_run_shell_command` | `boolean` | `no` | `true` | Enable `run_shell_command()`. |
| `all` | `boolean` | `no` | `false` | Enable all shell functions. |
| `extra_env_passthrough` | `text` or `string[]` | `no` | `null` | Additional environment variable names or glob patterns passed to shell commands; comma- or newline-separated in text form. Matches process exports and, for local commands only, the config's `.env`. MindRoom control variables are excluded even with wildcard patterns. |
| `shell_path_prepend` | `text` or `string[]` | `no` | `null` | Directories prepended to `PATH` for shell commands only, with duplicates removed; comma- or newline-separated in text form. |
| `local_sandbox` | `select` | `no` | `"off"` | On a local shell, `read_only` makes the workspace and thread workdir read-only; `workspace_write` permits writes there. Shared directories keep their configured access. |
| `local_sandbox_network` | `select` | `no` | `"off"` | `"off"` blocks IP networking, `broker_only` permits only the local egress broker, and `full` enables IP networking. A non-off value requires `local_sandbox` to be enabled. |

Local sandboxing requires standard mode, `defaults.allow_shell_without_worker: true`, and working `bwrap` on Linux or `/usr/bin/sandbox-exec` on macOS.
It does not change worker-routed shells, and a missing or denied backend refuses execution rather than falling back to the host.
For `broker_only`, enable the egress broker and give the agent `egress_credentials`.
Sandboxed commands do not inherit the agent CLI grant, plugin environment changes, or temporary secrets; explicitly allowed `extra_env_passthrough` variables come from the exported process environment, not `.env`.
`full` allows loopback connections, including to the local MindRoom API port: the shell does not receive `MINDROOM_API_KEY` but can still reach unauthenticated endpoints on an open-access deployment.
On Linux, `full` shares the host network namespace.
On macOS there is no kernel PID namespace, so detached children can outlive the command but remain inside Seatbelt.
On macOS, write scratch files under the private `$TMPDIR`; literal `/tmp` is not remapped.
Local sandboxed commands stay in the foreground of their tool call and should not be detached.
Without a managed job, or inside a delegated subagent, they stop at `kill_after` or after 120 seconds if it is omitted, so set `kill_after` above 120 seconds when a command needs longer.
A Git worktree whose `.git` file points outside the sandbox's readable paths cannot use that external gitdir.
Host files in read-only system paths such as `/etc` may still be readable if they are outside MindRoom's config and storage and are not referenced by its file-backed credential settings.
If a sandbox root is refused because it contains a configured credential file, move the credential outside the workspace, thread workdir, and shared directories.
When an exact command genuinely needs host access, `run_unsandboxed_shell_command` asks for separate approval with a justification, even during an auto-approve window.
Review any executable inputs from a writable workspace, such as `.git/hooks`, before approving host execution.

### Local directory-sandboxed subagents

On a non-Kubernetes Linux primary with Bubblewrap, share one directory with a shell-only subagent using `run_subagent(agent_name="helper", task="…", title="…", mount_dir="project")`.
Omit `agent_name` to start a shell-only copy of the caller, which does not get the caller's configured role or instructions.
Naming the caller itself as `agent_name` starts the same copy with the same prompt.
The caller must be allowed to delegate to the target, and both agents must have `file_access: unrestricted` and an allowed, non-approval-gated local shell with `local_sandbox: off`.
A different target agent uses its own configured model by default and runs in its own [AI trust zone](https://docs.mindroom.chat/ai-policy/#agent-trust-zones-allow_ai_tags).
That agent keeps its own identity, configured role, and instructions.
The role and instructions go to the model, including text loaded by `!include_text`, so do not put secrets in them.
Either kind of child gets only the confined shell, with no preloaded workspace context, skills, knowledge, or memory.
This mode requires Bubblewrap with `--bind-fd` and `--ro-bind-fd` support.
Relative paths start at the caller's workspace; `mount_read_only=true` prevents writes to the selected directory.
The child shares the host kernel, gets a fresh temporary `HOME` per command, and sees neither the parent's tools nor its shell credentials.
Python versions installed by uv are mounted read-only, so existing project environments keep working.
A directory that contains them, or the Python environment that runs MindRoom, is refused.
Mount one repository rather than a parent directory of several repositories, because only existing Git metadata at the mount root is protected.
Git metadata is read-only and Git configuration is hidden, so the child can inspect changes but should leave commits to the parent; SSH Git is unsupported.
Git's submodule metadata is hidden, so `git status` can fail when a repository has initialized submodules.
Git LFS files can show as modified because the child does not inherit your Git configuration.
By default the child reaches the public internet through the HTTP/HTTPS egress proxy without Agent Keys, so anything in the mounted directory can be sent out.
The requester's host and path rules apply, but private network destinations remain blocked.
When unmatched hosts are allowed, HTTPS to those hosts is tunnelled without inspection.
Use `network=false` to disable internet access or when the broker is unavailable.
A filesystem Unix socket in the mounted directory can still reach its host peer even with `network=false`.
Give the child only the files it needs and review its changes before executing them on the host.
Follow-ups reuse the mount and recheck permissions.
Forks, workflow script calls, and workflow follow-ups cannot use this mode, but an agent running in a workflow can start an ordinary directory-sandboxed child.

### Workers vs. Local OS Sandbox

Use Docker or Kubernetes workers for multi-user deployments or untrusted workloads: worker-routed tools and terminals run in containers, away from the MindRoom runtime.
Use the local OS sandbox on a trusted, single-user Mac or Linux host without containers: it confines only shell commands, using Bubblewrap on Linux and Seatbelt on macOS.
With neither, an allowed local shell runs with MindRoom's host permissions, which suits only a trusted agent that needs host access.

| What to sandbox | Local OS sandbox | Worker containers |
| --- | --- | --- |
| An agent's own shell | Set [`local_sandbox`](#shell); IP networking is off unless `local_sandbox_network` allows it. | Run `shell` in a [Docker or Kubernetes worker](https://docs.mindroom.chat/deployment/sandbox-proxy/). |
| One subagent | Linux only: [`run_subagent(mount_dir="…")`](#local-directory-sandboxed-subagents) from an agent whose own `local_sandbox` is off; public internet is on unless `network=false`. | Kubernetes only: a [dedicated worker](https://docs.mindroom.chat/tools/agent-orchestration/#dedicated-workers) with `sandbox=true` or `mount_dir`; in [off-cluster scratch mode](https://docs.mindroom.chat/deployment/kubernetes/#off-cluster-scratch-workers), `dedicated_worker=true` alone is enough. |
| One command | Not available. | Kubernetes only: [`run_worker_command`](#named-workers) with `sandbox=true` or `mount_dir`; scratch workers are always sandboxed and accept neither. |

[`python_sandbox`](#python_sandbox), [`e2b`](https://docs.mindroom.chat/tools/automation-and-platforms/#e2b), and [`daytona`](https://docs.mindroom.chat/tools/automation-and-platforms/#daytona) are separate tools that run code in their own sandboxes and do not change where `shell` runs.

### Example

```yaml
agents:
  ops:
    tools:
      - shell:
          extra_env_passthrough:
            - GITHUB_TOKEN
            - INTERNAL_API_*
          shell_path_prepend:
            - /run/wrappers/bin
            - /opt/custom/bin
```

```python
run_shell_command("git status --short", tail=50, workdir="projects/site")
run_shell_command(["git", "status", "--short"], tail=50)
run_shell_command(["bash", "-lc", "make test"])
```

For a development server that should stay running, use a [managed service](https://docs.mindroom.chat/tools/agent-orchestration/#keeping-a-service-running) and run it in the foreground of the call.

```python
run_shell_command("npm run dev", service=True)
```

### Linux resource isolation

On Linux, MindRoom starts shell commands at `SCHED_IDLE` CPU priority (`chrt -i 0`, falling back to moving the process tree after spawn) and idle disk I/O priority (`ionice -c 3`, which takes effect when the disk scheduler honors I/O priorities such as BFQ, and fails open when unavailable).

Deployments that route `shell` to Docker or Kubernetes workers already isolate commands in their worker containers.
When running `shell` directly in the MindRoom process on a Linux systemd host (`defaults.allow_shell_without_worker: true`), spawned commands inherit MindRoom's own service cgroup by default, so heavy builds or test suites can compete with MindRoom for RAM and swap.

To move local shell commands into their own bounded cgroup, set `MINDROOM_SHELL_SYSTEMD_SLICE` to a systemd user slice name ending in `.slice` (for example `mindroom-shells.slice`).
This requires a working systemd user manager and a systemd version that supports disabling argument expansion for user scopes.
Commands can run without slice isolation if the user manager is unavailable, stopping, or times out during the check, or if systemd is too old.
Slice isolation resumes automatically once the user manager recovers.
With isolation active, all processes in a command's scope are terminated if you stop the command or if the slice's memory limit triggers an out-of-memory (OOM) kill.
MindRoom uses a fixed scope description so raw command arguments are not written to the systemd user journal.

Minimal systemd setup for a MindRoom system service running as `<user>` (uid `<uid>`):

1. Enable lingering so `user@<uid>.service` starts at boot (`sudo loginctl enable-linger <user>`), and delegate controllers to it (for example in `/etc/systemd/system/user@<uid>.service.d/delegate.conf`):

   ```ini
   [Service]
   Delegate=cpu cpuset io memory pids
   ```

2. Create the user slice (`~/.config/systemd/user/mindroom-shells.slice`) with a hard `MemoryMax` sized from host or container RAM minus peak non-shell usage and headroom, plus `MemorySwapMax=0` (or bounded swap):

   ```ini
   [Unit]
   Description=MindRoom agent shell subprocesses

   [Slice]
   MemoryMax=60%
   MemorySwapMax=0
   CPUWeight=1
   IOWeight=1
   ```

   You can also set `AllowedCPUs=` to reserve dedicated threads for MindRoom and the host.

3. Point MindRoom's service at the user manager and slice, and tear the slice down on service stop so detached shells do not outlive a restart:

   ```ini
   [Unit]
   After=user@<uid>.service
   Wants=user@<uid>.service

   [Service]
   Environment=XDG_RUNTIME_DIR=/run/user/<uid>
   Environment=MINDROOM_SHELL_SYSTEMD_SLICE=mindroom-shells.slice
   ExecStopPost=-/usr/bin/systemctl --user stop mindroom-shells.slice
   MemoryMin=4G
   MemoryLow=6G
   ```

   In cgroup v2, `MemoryMin` and `MemoryLow` are bounded by ancestor cgroups, so set matching values on `system.slice` (and on the container cgroup when running inside LXC/Incus).

!!! warning "Do not set `MemoryHigh` on a shared shell slice without an active userspace OOM killer"
    Avoid setting `MemoryHigh` on a shared shell slice unless an active userspace OOM killer (such as `systemd-oomd`) is managing it.
    In cgroup v2, once any job holds anonymous memory above `MemoryHigh` (below `MemoryMax`), the kernel throttles *every* new scope in the slice in `__mem_cgroup_handle_over_high` without firing OOM.

### Named workers

In [off-cluster scratch mode](https://docs.mindroom.chat/deployment/kubernetes/#off-cluster-scratch-workers) or with [scratch shells beside Docker](https://docs.mindroom.chat/deployment/kubernetes/#explicit-scratch-shells-beside-a-docker-primary), an already trusted local shell keeps `run_shell_command(args="pwd")` on the primary, while `run_worker_command(worker="build", resource_profile="large", args="echo abc > mark")` starts an empty remote workspace that `run_worker_command(worker="build", args="cat mark")` can reuse in the same run.
The remote call cannot mount a workspace, opt out of sandboxing, or use `mindroom_output_path`; capture stdout or request explicit output files instead.
A remote failure does not run the command locally.
In this mode, use `service=True` only for local commands; a named scratch call can still use `background_after` to run as a work job.
Beside Docker, this opt-in follows the agent's trusted local shell grant, including in job follow-ups, subagents, workflows, relays, and scheduled or triggered turns.
[Background scripts](https://docs.mindroom.chat/tools/background-scripts/) cannot name a worker, and the MCP gateway does not offer auxiliary scratch.
An [OpenAI-compatible API](https://docs.mindroom.chat/openai-api/) request can use auxiliary scratch only with a key mapped to a requester.
The worker starts without a copy of the primary workspace, credentials, Agent Keys, or environment.
Starting empty is a default, not a security boundary: any shell can send text it can read.

On the Kubernetes worker backend, an agent's shell commands can run in extra workers that the agent names, so one reply or job runs several isolated environments side by side, such as end-to-end test stacks that listen on the same ports, or the shards of a test suite or a build.
Set [`named_workers`](https://docs.mindroom.chat/configuration/agents/#configuration-options) on the agent to the most named workers it may have at once for one requester; use `run_worker_command` with a name and optionally a `resource_profile` to select one.
Realtime voice calls do not offer `run_worker_command`.
Workspace-backed primary Kubernetes also offers `sandbox`, `mount_dir`, and `mount_read_only` to control isolation and mounting; scratch calls are always sandboxed and do not accept mount options.
When Kubernetes is the primary backend, the agent's workers must be per requester and agent: set `worker_scope: user_agent`, or make it a [private agent](https://docs.mindroom.chat/configuration/agents/#private-instances) with `private.per: user_agent`.
When Kubernetes is the primary backend, the runtime must also enable idle-worker cleanup, as for [dedicated subagent workers](https://docs.mindroom.chat/tools/agent-orchestration/#dedicated-workers).

This example uses workspace-backed Kubernetes so both named workers can run scripts from the agent's existing checkout.

```yaml
agents:
  code:
    display_name: Code
    tools: [shell]
    worker_tools: [shell]
    worker_scope: user_agent
    named_workers: 8
```

```python
run_worker_command("e2e-0", "bash e2e/shard.sh 0 2", resource_profile="large", background_after=0)
run_worker_command("e2e-1", "bash e2e/shard.sh 1 2", resource_profile="large", background_after=0)
```

- `worker` is a name of 1 to 32 lowercase letters, digits, or hyphens that starts with a letter or digit.
  The first call with a name starts a worker, and later calls of the same run with that name, including its [background tool calls](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) and its [`mindroom-agent`](https://docs.mindroom.chat/tools/agent-cli/#run-commands-in-named-workers) calls, reuse it.
  A separate run, such as a subagent or job follow-up, gets its own worker even with the same name.
  A standard-mode shell can use the CLI for this tool only if no approval rule can gate it, even if the rule matches only certain worker names.
  The `named_workers` limit counts all of one requester's workers for the same agent, and each run's workers retire when that run ends or is cancelled.
- `resource_profile` is `small`, `standard`, or `large`, the [background script profiles](https://docs.mindroom.chat/deployment/kubernetes/#worker-settings), and sizes the worker when its name is first used; omitting it gives the worker the normal worker resources.
  A later call that asks for another size fails.
  Commands in Kubernetes workers (not Docker workers) get the `sandbox-runner` container's CPU limit in `MINDROOM_WORKER_CPUS` and derived `OMP_NUM_THREADS`, `PYTHON_CPU_COUNT`, and `PYTEST_XDIST_AUTO_NUM_WORKERS` so GNU `nproc` (BusyBox `nproc` ignores `OMP_NUM_THREADS`) and parallel tools match the worker container; `free` still reports the host node, so read `MINDROOM_WORKER_MEMORY_BYTES` or cgroup v2 `/sys/fs/cgroup/memory.max` for the container memory limit.
- Select an operator-provided software `environment` on the first use of a name, or omit it to inherit the worker's choice (the normal image for a new worker).
- `inputs` stages files before execution without overwriting worker files, and `outputs` brings them back on success without overwriting agent workspace files.
  Transfers require an authorized Matrix workspace.
  Use fresh paths for updated inputs and outputs, or use a new worker to stage inputs at the same paths.
  An approved scheduled call can transfer files when the live tool still offers them and can authorize that exact call.
- Use literal paths relative to the workspace, not `workdir`, without symlinks in the path or linked files.
  Inputs may be hidden (for example, `.env`); outputs may not.
  Each direction allows up to eight files, 10 MiB per file and 20 MiB total.
- In off-cluster and auxiliary scratch, `pass_env: ["BUILD_TOKEN"]` sends a named variable from the trusted local shell for this command only.
  `pass_env` is unavailable while the local OS sandbox is active.
  The worker keeps its own `MINDROOM_KUBERNETES_POD_CPU_LIMIT` and `MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES` values rather than importing them from the local shell.
  If the shell does not have the variable or the runner does not support scratch exports, the call is refused without running the command.
  Use variable names rather than putting values in a command; approvals bind the names, not the values.
- Selecting an environment or transferring explicit files requires an isolated scratch worker without mounts; use a new name if an existing worker shares the workspace.
- If the configured image changes the worker placement while approval is pending, retry the call for a new approval.
- If output transfer fails or the call is cancelled, check the reported files and the command's effects before trying again.
  Cancellation can prevent output publication, but does not undo work already performed or remove files already published.
- The result starts with `[worker: <name>]`, or `[worker: <name>, started]` on the first call to a Deployment or a start MindRoom recorded.
  Kubernetes may replace a pod or restart its container without changing the Deployment.
  The marker does not report those restarts.
- A named worker has its own processes, network ports, and `/tmp`.
  An unsandboxed, workspace-backed named worker sees the same workspace, shared directories, and knowledge as the agent's normal worker, with the same leased tool settings and shared credentials, but not the packages installed into the normal worker's environment or its package caches.
- When workers share a workspace, give each one its own output directory and its own git worktree when it changes a checkout, and prepare shared build inputs before starting them.
- On workspace-backed Kubernetes, set `sandbox=true` (empty ephemeral scratch directory only) or `mount_dir` (one existing workspace-relative subdirectory without symlinks, optionally with `mount_read_only=true`; the workspace root `"."` and dot-prefixed segments such as `.mindroom`, `.config`, or `.git` are refused) on the first call for a name to isolate that worker.
  `mount_dir` always enables sandbox mode.
  A sandboxed named worker mounts no other workspace files, no shared directories, no additional knowledge bases, and no ordinary-worker `extra_containers` or `extra_volumes`; does not source `.mindroom/worker-env.sh`; and omits mirrored shared credentials, credential leases, Agent Keys broker variables, per-call environment secrets and `extra_env_passthrough`, primary manifest secrets, and `MINDROOM_AGENT_CLI_TOKEN`.
  Its pod and Deployment carry the label `mindroom.ai/worker-sandbox: "true"` for optional Kubernetes `NetworkPolicy` egress rules.
  Note that a writable `mount_dir` still allows repo-local files such as `.git/hooks` to be modified if the normal worker later runs `git` there; use `mount_read_only=true` or empty-scratch `sandbox=true` for untrusted code.
  `mount_dir` requires an inode-preserving container runtime and storage driver and is refused when `workers.kubernetes.runtimeClassName` is set unless the operator enables [`workers.kubernetes.runtimeClassPreservesInodes`](https://docs.mindroom.chat/deployment/kubernetes/#worker-settings).
  Runtimes such as gVisor do not preserve host inode numbers for mount verification.
  Empty-scratch `sandbox=true` without `mount_dir` works with any `runtimeClassName`.
  Its `HOME` and `XDG_*_HOME` stay on the writable worker state root while `cwd` and `MINDROOM_AGENT_WORKSPACE` point to the mounted directory (or ephemeral scratch).
  Explicit `mindroom_output_path` is not supported in sandboxed named workers; auto-saved output on a writable `mount_dir` returns an agent-workspace-relative path (`<mount_dir>/...`).
  Sandbox settings lock on the first admitted call alongside `resource_profile`; follow-up calls omitting them reuse the locked sandbox and still strip all credentials, secrets, and CLI grants, while conflicting sandbox options fail.

Named workers are removed, with their processes and package caches, when their owning job ends or when their owning reply and its background jobs end.
A named worker in which no command has run for 10 minutes is removed sooner, and every named worker is removed 4 hours after it started, whatever runs in it; [worker settings](https://docs.mindroom.chat/deployment/kubernetes/#worker-settings) lists both limits.
Run long work as the call's own command rather than detached with `nohup`.
If the worker has a writable workspace or mount, keep files you need there rather than in the worker's temporary directory.
For scratch, return the results you need as command output before idle cleanup, maximum age, a pod restart, or the end of the owning run.
Stopping the reply or cancelling a job stops its command in the named worker, as in the normal worker.
A MindRoom restart ends a reply or job's use of its named workers: the first cleanup pass after the restart removes them, and a later run starts new ones.
If a named worker crashes, the call that ran in it fails, and the next call with its name starts a new one.
A top-level reply that pauses for a [tool approval](https://docs.mindroom.chat/tool-approval/) gives up its named workers unless one of its background jobs still runs.
A subagent or workflow agent keeps its named workers through approval pauses in the same job and releases them when that job ends.

A named worker counts against `named_workers` for its requester, and against `MINDROOM_KUBERNETES_NAMED_WORKERS_MAX` for the whole deployment, from the call that starts it until it is removed, so also while it starts, sits idle, or has failed.
Set `MINDROOM_KUBERNETES_NAMED_WORKERS_MAX=0` to disable named workers for the whole deployment.
A call that would start one more than either limit allows fails instead of waiting.
Reusing a worker this run started does not recheck the limits while the worker is starting or its Kubernetes Deployment exists and is not being removed.
If idle cleanup removes it, starting it again is subject to both limits.
[Approved egress](https://docs.mindroom.chat/deployment/approved-egress/#requesting-access) grants do not reach named workers.

Errors:

- `Named workers are off for this agent; named_workers in its config allows them.` - set `named_workers` on the agent.
- `Named workers need an agent whose workers are per requester and agent: worker_scope: user_agent, or private.per: user_agent.` - set one of the two on the agent.
- `Named workers need the kubernetes worker backend and idle-worker cleanup, which the API server runs when MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS is above 0.` - use the Kubernetes worker backend, run the API server, and set the cleanup interval.
- `Auxiliary scratch named shells require idle-worker cleanup to be running in the API server.` - run the Docker primary with the API server enabled and [auxiliary scratch selected](https://docs.mindroom.chat/deployment/kubernetes/#explicit-scratch-shells-beside-a-docker-primary).
- `Cannot start worker '<name>': this agent already has <n> of the <n> named workers it may have for you.` - run the command in a worker this run started, wait until an idle one is removed, or raise `named_workers`.
- `Cannot start worker '<name>': this deployment already has its limit of <n> named workers.` - try again later, or raise `MINDROOM_KUBERNETES_NAMED_WORKERS_MAX`.
- `Worker '<name>' was started with resource_profile <profile> in this run; omit resource_profile, or name another worker.` - a name keeps the size its first call gave it.
- `A named worker needs a live reply or job; this call has no active owner.` - the call has no live run to own the worker, for example, when a detached background script tries to name a worker.

### Per-workspace environment

An agent can set its own environment variables for worker-routed `shell`, such as `PATH` entries, npm prefixes, or package indexes, by exporting them from `.mindroom/worker-env.sh` in its workspace.
The hook's behavior, limits, and the variables it cannot override are described in [Workspace env hook](https://docs.mindroom.chat/deployment/sandbox-proxy/#workspace-env-hook-mindroomworker-envsh).

```bash
mkdir -p .mindroom .local/bin .cache/npm
cat > .mindroom/worker-env.sh <<'EOF'
export NPM_CONFIG_PREFIX="$PWD/.local"
export NPM_CONFIG_CACHE="$PWD/.cache/npm"
export PATH="$PWD/.local/bin:$PATH"
EOF
```

## [`terminal`]

`terminal` gives an agent persistent terminals: interactive Bash shells in its workspace that keep running between calls, which people in the room can watch live and type in from a chat client that shows terminals, as far as the agent's [`terminals`](https://docs.mindroom.chat/configuration/agents/) setting allows.
Use it for work people should see or that keeps state between commands, such as a dev server, a REPL, an interactive program, or a long build.

- `terminal_write(action="open", cwd=...)` opens a terminal in `cwd`, a folder of the workspace, by default the workspace itself.
- `terminal_write(action="run", session_id=..., command=..., timeout_s=...)` types one command line while the shell waits at an empty prompt, waits up to `timeout_s` seconds (default 30, at most 600) for its next prompt, and returns the output and exit status; a command still running then keeps running.
- `terminal_write(action="send", session_id=..., keys=...)` types verbatim text and named keys, such as `<enter>`, `<tab>`, `<up>`, and `<ctrl-c>`, without waiting for a command; `<ctrl-c>` goes on its own, since the terminal may drop keys typed right after it.
- `terminal_read(action="read", session_id=...)` returns the terminal's recent output as text.
- `terminal_read(action="list")` lists the workspace's terminals, including the ones people opened.

An agent has terminals only when it also has [`shell`] with `run_shell_command` and that shell runs in a worker; otherwise it is offered none of these functions.
A terminal runs in that worker with the environment and workspace of the agent's shell commands, except that it never gets the response's `mindroom-agent` CLI access, because it outlives the response.
It also starts with `INPUTRC=/dev/null`, so it and the readline programs started in it keep their built-in key bindings and read no readline settings, such as a `~/.inputrc` in the workspace.
Everyone whose turns reach the same agent workspace in the same worker shares its terminals.
With [`terminals: type`](https://docs.mindroom.chat/configuration/agents/), people who may post messages in the room type in them where the worker mounts the agent's workspace, a dedicated Docker or Kubernetes worker or a `static_runner` with [`MINDROOM_STATIC_RUNNER_AGENT_STORAGE`](https://docs.mindroom.chat/deployment/sandbox-proxy/#filesystem-isolation-and-agent-data); everyone else who may use the agent watches.
After keys typed while a command runs, such as an answer to its prompt, `terminal_write(action="run")` refuses until the agent sends `<ctrl-c>` at the prompt that follows, and inside a shell started in the terminal, such as `bash` or `nix-shell`, it refuses until that shell exits, so the agent types into it with `terminal_write(action="send")`.
A terminal ends 30 minutes after its last input while nobody watches, and when its worker stops.

An agent types in terminals only while its `run_shell_command` calls never ask for approval: the first [approval rule](https://docs.mindroom.chat/tool-approval/) that matches `run_shell_command` is `auto_approve`, or no rule matches and `tool_approval.default` is `auto_approve`; a rule with an approval script counts as one that may ask.
Otherwise the agent is offered only `terminal_read` (`list` and `read`), and its instructions tell it to run commands with `run_shell_command`; people the agent's `terminals` setting lets type still type in the terminals.
The rules can't judge typing into a terminal, because what a line runs there depends on what ran in it before, such as aliases, functions, shell options, and programs reading the keys.

```yaml
agents:
  ops:
    tools:
      - shell
      - terminal
    terminals: type
```

## [`temporary_secrets`]

`temporary_secrets` lets an agent ask for a secret that a shell command needs and that the agent must not see, such as a `sudo` password, a token for a host without an [Agent Keys](https://docs.mindroom.chat/deployment/egress-broker/) service, a passphrase, or a pairing code.
It provides `request_temporary_secret(name, reason)`, where `name` is the environment variable the commands should receive and `reason` is what the user reads on the card.
The agent can also give a `label` that says what the secret is, the `url` of a page where the user gets or creates it, and a `placeholder` for the empty field.

- MindRoom Chat shows the requester a card with the reason, the variable, and a masked field.
  Other people in the thread see who the card waits for.
- A `label` becomes the card's title and a `placeholder` the hint in the empty field, each cut to one line of 80 characters.
  A `url` becomes a button that names the page's host and opens it in the browser, and it must be an `http` or `https` link with a host, no `user:password@` part, and no spaces.
  The agent chooses the link, so the user should check the host on the button before signing in there.
- The requester chooses how long MindRoom keeps the value: 15 minutes in the memory of the MindRoom process, which is the default, or 24 hours, for which MindRoom also writes it to a file that only its own account can read, under `temporary_secrets/` in the storage directory.
  A restart forgets a value kept in memory and reads back one kept in a file.
  The file is deleted at the first tool call or answer after the value expired.
- Chat sends the value to this MindRoom's API over direct HTTPS or encrypted inline Matrix HTTP to the verified asking device; it never appears in a Matrix room message or the model.
- While it is kept, the value is the environment variable `name` of that agent's `shell` commands (`run_shell_command`) in the same room and thread, in turns of the same requester, whether they run in the MindRoom process or in a worker.
  MindRoom gives it to no other agent, conversation, or person's turn, and not to a [`terminal`], whose shell would keep it past its lifetime.
  In a worker that several people's turns share, another person's command can still read the environment of a command while it runs, and a process that a command leaves running keeps the variable for as long as it runs.
- The tool returns `provided` with the minutes the variable stays set, `declined`, or `expired` when no answer came in 15 minutes.
  It waits, stops, and continues as a [background job](https://docs.mindroom.chat/tools/agent-orchestration/#background-jobs) the way [`request_secret`](https://docs.mindroom.chat/deployment/egress-broker/#asking-in-chat) does, and needs the same access for Chat: its origin in `MINDROOM_COMPUTER_ALLOWED_ORIGINS` and a homeserver that binds OpenID tokens to this deployment.

Unlike an Agent Keys key, a temporary secret reaches the agent's commands, so a command can print it or send it elsewhere.
MindRoom tells the agent to use the variable only inside the command that needs it, and replaces exact copies of the value in tool results and in the output a running command shows, before the model or the room reads them, but neither stops an agent that works around them.
What a command prints can also end up in the agent's workspace, in a file the command writes or in the file MindRoom saves a large result or a `mindroom_output_path` result to; those files hold the output as the command printed it.
Give the tool to agents you would trust with the secret, and prefer an [Agent Keys](https://docs.mindroom.chat/deployment/egress-broker/) service for an API key that a service's hosts take in a header.

```yaml
agents:
  ops:
    tools:
      - shell
      - temporary_secrets
```

## [`shared_directories`]

`shared_directories` lets an agent create a directory, write files into it, and invite other agents to read them or to edit them too.
It provides `shared_directories_read()` and `shared_directories_write(action, name, agent_name=None, owner=None, access=None)` (actions: `create`, `invite`, `accept`, `decline`, `remove`, `delete`), and has no configuration fields.

### Setup

1. Run tools in dedicated Docker or Kubernetes workers.
   Set the environment variable `MINDROOM_WORKER_BACKEND=docker` as in [dedicated Docker workers](https://docs.mindroom.chat/deployment/sandbox-proxy/#host-machine-dedicated-docker-workers-mindroom_worker_backenddocker), or the runtime chart's Helm value `workers.backend: kubernetes` as in [Kubernetes dedicated worker mode](https://docs.mindroom.chat/deployment/kubernetes/#dedicated-worker-mode).
   Sharing also works without workers and with the Kubernetes `static_runner` sidecar, with weaker limits; see [Access by deployment](#access-by-deployment).
2. Give the sharing agent `shared_directories` and a tool that writes files, such as `shell` or `filesystem`.
3. Give each invited agent `shell` or `filesystem`.
   It also needs `shared_directories` to accept invitations from users who cannot use it, as in [Sharing between personal agents](#sharing-between-personal-agents).
4. When the user who asks for the invitation can use the invited agent outside the current room, the invitation applies at once, as described under [Rules](#rules); in the example below, every member of `lobby` can.

```yaml
agents:
  researcher:
    display_name: Researcher
    rooms: [lobby]
    tools:
      - shell
      - shared_directories
  writer:
    display_name: Writer
    rooms: [lobby]
    tools:
      - filesystem
```

Then ask `researcher` in `lobby`, for example: "Save your notes in a shared directory called report and invite writer."
It calls `shared_directories_write(action="create", name="report")` and `shared_directories_write(action="invite", name="report", agent_name="writer")`, and from then on both agents see the directory's path in their prompts.
For a directory both agents edit, ask for write access too: "Invite writer to report with write access" calls `shared_directories_write(action="invite", name="report", agent_name="writer", access="write")`.
`shared_directories_read()` shows each directory an agent owns or joined, with its path, access, members, and writers, the pending invitations of each directory it owns, and the invitations waiting for it.

### Sharing between personal agents

When each person has an agent only they may use, an invitation from one person waits until the other accepts it through their own agent.

```yaml
agents:
  ann_assistant:
    display_name: Ann's Assistant
    access:
      users: ["@ann:example.org"]
    tools: [shell, shared_directories]
  ben_assistant:
    display_name: Ben's Assistant
    access:
      users: ["@ben:example.org"]
    tools: [shell, shared_directories]
  team_helper:
    display_name: Team Helper
    access:
      users: ["@ann:example.org", "@ben:example.org"]
    tools: [shell, shared_directories]
```

Ann asks `ann_assistant`: "Share your notes with ben_assistant in a shared directory called notes."
Ann cannot use `ben_assistant`, so the invitation is pending, and `ben_assistant` sees only the directory's owner, name, and offered access, never its path or files; `shared_directories_read()` also shows who asked and when.
When Ben next talks to `ben_assistant`, its prompt mentions the invitation; Ben says "Accept the notes directory from ann_assistant", and it calls `shared_directories_write(action="accept", owner="ann_assistant", name="notes")` and reads the files from then on.
The same works from `ben_assistant` to `ann_assistant`, and between `team_helper` and either person's agent: `team_helper` invites at once when the person asking can use the invited agent, and otherwise that agent's person accepts.

### Rules

Only the agent that created a directory can invite, change access, remove, or delete, and deleting a directory removes every file in it.
An invited agent only reads unless the invitation says `access="write"`, which lets it create, edit, and delete any file in the directory.
Inviting a member again with `access="write"` or `access="read"` changes its access without another acceptance; without `access`, it keeps what it has.
Tool approvals and `auto_approve` rules that match `action="invite"` also cover `access="write"`; to be asked about write access outside an active auto-approval window, put a [`tool_approval` rule](https://docs.mindroom.chat/tool-approval/) with `match: shared_directories_write`, `arguments: {action: invite, access: write}`, and `action: require_approval` before them.
When two agents edit the same file at once, the last write wins, so have them work on different files or take turns.
Names use 1 to 64 lowercase letters, digits, `-`, or `_`, starting with a letter or digit.
Private agents can neither create nor join shared directories.
Creating or deleting a directory, and adding or removing a member or changing its access, restarts each affected agent's dedicated worker on its next tool call, which ends that worker's background shells, tmux sessions, and computer sessions.

An invitation applies at once when the user who asks for it may use the invited agent outside the current room.
Access through `access.users`, administrator rights, `access.members_of_rooms`, or the default grant to members of the agent's managed `rooms` counts, but `access.current_room_members` does not; see [Responder access](https://docs.mindroom.chat/authorization/#responder-access).
Otherwise the invitation is pending until a user who may use the invited agent, by the same rule, accepts it through that agent with `shared_directories_write(action="accept", owner=..., name=...)` or declines it with `shared_directories_write(action="decline", owner=..., name=...)`.
A pending agent sees no path or file of the directory and its worker mounts nothing until the accept; when a user who may not use the agent invites it again, only the offered access changes, and only if `access` names another one.
When a user who may use the agent invites it instead, it joins at once with the access that invitation names, or read-only without `access`, whatever the pending one offered.
An agent holds at most 10 pending invitations; a further invitation fails until it accepts or declines one, or an owner cancels one.
The owner's `shared_directories_write(action="remove", ...)` and `shared_directories_write(action="delete", ...)` also cancel a pending invitation.

Under `file_access: workspace`, `filesystem` accepts paths inside the agent's shared directories when it runs in a worker or when MindRoom runs without workers.
When MindRoom uses workers but an agent's `filesystem` runs in the primary process, `workspace` keeps it out of shared directories; add it to the agent's `worker_tools`.
Other path tools, such as `attachments` and `matrix_message`, stay inside the workspace, so copy a shared file into the workspace before sending it.

### Access by deployment

Where tools run decides who reaches a shared directory:

| Where tools run | Owner | Invited agents | Other agents |
|---|---|---|---|
| Dedicated Docker or Kubernetes workers | Read and write | Read only, or read and write with `access="write"` | No access |
| Kubernetes `static_runner` sidecar | Read and write | Read and write | Read and write |
| No workers, through `filesystem` under `file_access: workspace` | Read and write | Read only, or read and write with `access="write"` | No access |

`shell` and tools under `file_access: unrestricted` that run in the primary process read and write every shared directory, whoever owns it, even when other tools use workers.
The documented Compose and host-container `static_runner` setups mount only scratch storage, so tools running there cannot reach shared directories; use dedicated Docker workers instead.
A `worker_scope: user` worker serves several agents, so each of them reaches every directory any of them owns or joined, with the widest access among them.

## [`docker`]

`docker` splits read-only introspection from mutations across three functions: `docker_inspect(action, ...)` (`list_containers`, `inspect_container`, `get_container_logs`, `list_images`, `inspect_image`, `list_volumes`, `inspect_volume`, `list_networks`, `inspect_network`), `docker_container(action, ...)` (`run`, `exec`, `start`, `stop`, `remove`), and `docker_resource(action, ...)` (`pull_image`, `build_image`, `tag_image`, `remove_image`, `create_volume`, `remove_volume`, `create_network`, `remove_network`, `connect_network`, `disconnect_network`).
Docker daemon access is privileged host control, so `docker` runs in a worker by default, and the runtime that runs it needs a reachable Docker daemon or socket.
The client is isolated from host `~/.docker/config.json` / `DOCKER_CONFIG` registry credentials and proxies, and `include_tools` accepts the consolidated names `docker_inspect`, `docker_container`, and `docker_resource`.

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `include_tools` | `string[]` | `no` | `null` | Docker functions to expose; unset exposes all of them. |

### Example

```yaml
agents:
  platform:
    tools:
      - docker
```

```python
docker_inspect("list_containers")
docker_container("run", image="postgres:16", name="postgres", detach=True, environment={"POSTGRES_PASSWORD": "example"})
docker_inspect("get_container_logs", target="postgres", tail=50)
```

## [`calculator`]

`calculator` provides `calculate(action, a, b=None)` with actions `add`, `subtract`, `multiply`, `divide`, `exponentiate`, `factorial`, `is_prime`, and `square_root` for exact arithmetic without running arbitrary code.
Each action returns a small JSON result, and errors such as division by zero, negative factorials, and negative square roots come back as JSON errors.
`factorial` accepts integers up to 1558 and `is_prime` accepts integers up to 10**12; larger arguments return a JSON error.
`calculator` has no configuration fields.

```python
calculate("divide", 22, 7)
calculate("factorial", 6)
calculate("is_prime", 97)
```

## [`code_mode`]

Add `code_mode` to an agent's `tools` to call its other authorized tools by exact function name or toolkit-qualified name from one Python snippet.
No `shell` toolkit is needed.
See [Shell-Free Code Mode](https://docs.mindroom.chat/tools/code-mode/#shell-free-code-mode-code_mode) for callable tools, examples, limits, and state across calls.

## [`python_sandbox`]

Add `python_sandbox` to an agent's `tools` to run `python_sandbox(code, timeout=None)` for in-memory tasks such as parsing JSON, summing data, or computing dates.
Each call runs a fresh Monty sandbox supporting a subset of Python 3.14 and its standard library.
Unlike [tool-calling Python modes](https://docs.mindroom.chat/tools/code-mode/#choose-the-right-python-mode), `python_sandbox` cannot call MindRoom tools.
It cannot access the filesystem, network, or environment variables, start subprocesses, or import third-party packages such as NumPy or pandas.
The tool returns printed text and the last expression's value, if any.
The optional `timeout` is in seconds and can shorten, but not raise, the configured timeout.

| Option | Type | Default | Valid values |
| --- | --- | --- | --- |
| `max_memory_mb` | number | `64` | `8`–`512` MiB |
| `timeout_seconds` | number | `10` | `0.5`–`60` seconds |
| `max_output_bytes` | integer | `51200` (50 KiB) | `1024`–`1048576` bytes |

## [`reasoning`]

`reasoning` gives an agent a scratchpad for its own step-by-step reasoning rather than user-facing output.
`think()` records an intermediate thought and an optional next action.
`analyze()` records the result of a step and a `next_action` of `continue`, `validate`, or `final_answer`.
Steps are kept for the current run, so later steps see earlier ones.
The agent's prompt includes the default reasoning instructions, which tell the model to call `think()` before every tool call or reply, only while both `think()` and `analyze()` are enabled; instructions you set with `instructions` are always included.

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `enable_think` | `boolean` | `no` | `true` | Enable `think()`. |
| `enable_analyze` | `boolean` | `no` | `true` | Enable `analyze()`. |
| `add_few_shot` | `boolean` | `no` | `false` | Add few-shot examples to the default reasoning instructions. |
| `instructions` | `text` | `no` | `null` | Replace the default reasoning instructions entirely. |
| `few_shot_examples` | `text` | `no` | `null` | Replace the built-in few-shot examples; used only when few-shot examples are added. |
| `all` | `boolean` | `no` | `false` | Enable all reasoning functions. |

### Example

```yaml
agents:
  researcher:
    tools:
      - reasoning:
          add_few_shot: true
```

## [`file_generation`]

`file_generation` provides a unified `generate_file(format, content, filename=None, title=None, headers=None, language=None)` tool supporting `json`, `csv`, `pdf`, `docx`, `html`, `txt`, and `code`.
Each call returns the generated file in its tool result.
Filenames are generated when omitted, and a missing extension is added for the export type.
`format="json"` accepts dicts, lists, or strings, and wraps a string that is not valid JSON.
PDF and DOCX generation require `reportlab` or `python-docx`.

Files are also saved to disk when `output_directory` is set or `save_files` is `true`.
Saved files go into `output_directory` inside the agent workspace, or the workspace root when only `save_files` is set, and overwrite files of the same name.
`output_directory` must be a relative path that stays inside the workspace.

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `output_directory` | `text` | `no` | `null` | Directory inside the agent workspace where generated files are saved. |
| `save_files` | `boolean` | `no` | `false` | Save generated files; when `output_directory` is unset, they go to the workspace root. |
| `enable_json_generation` | `boolean` | `no` | `true` | Enable `format="json"` in `generate_file()`. |
| `enable_csv_generation` | `boolean` | `no` | `true` | Enable `format="csv"` in `generate_file()`. |
| `enable_pdf_generation` | `boolean` | `no` | `true` | Enable `format="pdf"` in `generate_file()`. |
| `enable_docx_generation` | `boolean` | `no` | `true` | Enable `format="docx"` in `generate_file()`. |
| `enable_txt_generation` | `boolean` | `no` | `true` | Enable `format="txt"` in `generate_file()`. |
| `enable_html_generation` | `boolean` | `no` | `true` | Enable `format="html"` in `generate_file()`. |
| `enable_code_generation` | `boolean` | `no` | `true` | Enable `format="code"` in `generate_file()`. |
| `all` | `boolean` | `no` | `false` | Enable all formats in `generate_file()`. |

### Example

```yaml
agents:
  reporter:
    tools:
      - file_generation:
          output_directory: exports
```

```python
generate_file("csv", [{"name": "alpha", "value": 1}, {"name": "beta", "value": 2}], filename="data.csv")
generate_file("pdf", "Quarterly summary", filename="report.pdf", title="Q1 Report")
generate_file("docx", "Quarterly summary", filename="report.docx", title="Q1 Report")
```

## [`visualization`]

`visualization` provides a unified `create_chart(chart_type, ...)` tool supporting `bar`, `line`, `pie`, `scatter`, and `histogram`.
Bar, line, and pie charts accept a dict, a list of dicts, or a JSON string; scatter plots take `x_data`/`y_data` (or `data`), and histograms take a list of numbers.
Each call saves a PNG in `output_dir` inside the agent workspace and returns the file path.
A chart's `filename` must be a plain file name; when omitted, the chart is named after its type and numbered, such as `bar_chart_3.png`.
Charts overwrite files of the same name, and `output_dir` is created when missing.
Because charts are in the workspace, `attachments` and `matrix_message` can send them under the default `file_access: workspace`.

### Configuration

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `output_dir` | `text` | `no` | `"charts"` | Directory inside the agent workspace where charts are saved; absolute paths and `..` are rejected. |
| `enable_create_bar_chart` | `boolean` | `no` | `true` | Enable `chart_type="bar"` in `create_chart()`. |
| `enable_create_line_chart` | `boolean` | `no` | `true` | Enable `chart_type="line"` in `create_chart()`. |
| `enable_create_pie_chart` | `boolean` | `no` | `true` | Enable `chart_type="pie"` in `create_chart()`. |
| `enable_create_scatter_plot` | `boolean` | `no` | `true` | Enable `chart_type="scatter"` in `create_chart()`. |
| `enable_create_histogram` | `boolean` | `no` | `true` | Enable `chart_type="histogram"` in `create_chart()`. |
| `all` | `boolean` | `no` | `false` | Enable all chart types in `create_chart()`. |

### Example

```python
create_chart("bar", data={"Mon": 12, "Tue": 18, "Wed": 9}, title="Requests per day")
create_chart("scatter", x_data=[1, 2, 3], y_data=[2, 5, 7], title="Experiment results")
create_chart("histogram", data=[1, 1, 2, 3, 5, 8, 13], title="Value distribution")
```

## [`sleep`]

`sleep()` waits for 0 to 300 seconds and returns a confirmation; other durations return an error without waiting.
The response stays open until the delay ends or the response is stopped.

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `enable_sleep` | `boolean` | `no` | `true` | Enable `sleep()`. |
| `all` | `boolean` | `no` | `false` | Enable all sleep functions. |

## Related Docs

- [Tools Overview](https://docs.mindroom.chat/tools/)
- [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration)
- [Sandbox Proxy Isolation](https://docs.mindroom.chat/deployment/sandbox-proxy/)
