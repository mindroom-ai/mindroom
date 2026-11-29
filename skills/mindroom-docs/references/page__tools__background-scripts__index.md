# Background Python Scripts

The `script` tool lets an agent start a Python program that keeps running after the chat turn ends.

## Choose The Right Tool

- Use [native event sources or webhooks](https://docs.mindroom.chat/external-triggers/) first when the system can notify MindRoom of a change.
- Use [`triggers_write(action="watch_script")`](https://docs.mindroom.chat/external-triggers/#scheduled-python-checks-actionwatch_script) for periodic checks that wake an agent only when something changes.
- Use [`workflow`](https://docs.mindroom.chat/tools/workflows/) for multi-step or multi-agent work that should resume after an interruption without repeating completed calls.
- Use [`mindroom-agent python`](https://docs.mindroom.chat/tools/agent-cli/#run-inline-python) for quick tool batches during the current turn.
- Use `script` for a process that must stay live, such as a stream, socket connection, or sub-minute loop, and should not be restarted from the beginning automatically.

A background script can call a chosen subset of the agent's tools under the same approval rules as an ordinary tool call.

Treat `script` as trusted arbitrary code with authority comparable to `shell`.
`allowed_tools` limits only MindRoom tool calls; it does not restrict Python imports, filesystem access, operating-system calls, subprocesses, or direct network clients in the script.

## Enable The Tool

Add `script` to the agent that will own the process, together with the toolkits the script may call.
This example lets a stream monitor read its configuration from a URL.

```yaml
models:
  default:
    provider: anthropic
    id: claude-sonnet-5-5

agents:
  stream_monitor:
    display_name: Stream Monitor
    role: Monitor a live event stream.
    model: default
    rooms: [operations]
    tools:
      - script:
          allowed_tools: [website]
          max_concurrent_runs: 3
          max_tool_calls_per_minute: 30
          max_runtime_hours: 24
      - website

defaults:
  tools: []
```

Scripts also need a worker backend or explicit local execution; see [Worker And Network Requirements](#worker-and-network-requirements).

| Option | Default | Meaning |
|--------|---------|---------|
| `allowed_tools` | `[]` | Toolkit names (not function names) the script may call |
| `max_concurrent_runs` | `3` | Maximum unfinished runs for one requester and agent, at least `1` |
| `max_tool_calls_per_minute` | `30` | Maximum new SDK calls per minute for one run, at least `1`; automatic SDK retries and status polling do not count |
| `max_runtime_hours` | `24` | Maximum lifetime of one run in hours, positive and finite; the deadline holds even while the primary runtime is offline |

Each run keeps the limits and `allowed_tools` value in effect when it started.
`file_access` is not accepted on a `script` entry, since the tool reads only its source file from the agent workspace; an entry that still sets `file_access: unconfined` fails config validation with an error that says to remove it.

### Which tools a script can call and when it needs approval

- A non-empty `allowed_tools` list restricts the script to those toolkits, and their functions run without approval, except a function whose [approval alias](https://docs.mindroom.chat/plugins/#approval-aliases) judges it as a function that would still need approval.
- An empty list lets the script call every eligible toolkit on the agent, but each call waits for approval unless a `tool_approval` rule auto-approves it.
- Unknown or ineligible toolkit names, including `*`, make `script_write(action="start")` fail with an error.
- The `browser`, `script`, `agent_manager`, `claude_agent`, `compact_context`, `contacts`, `delegate`, `dynamic_tools`, `memory`, `self_config`, `skill_manage`, `slack`, and `workflow` toolkits are never available to scripts, even when the agent has them.
- Functions that can stop the agent's current model step, such as `thread_model`, are never available to scripts either.
- Listing `config_manager` or `scheduler` in `allowed_tools` does not auto-approve their calls; only a `tool_approval` rule can.
- Operator [`tool_approval`](https://docs.mindroom.chat/tool-approval/) rules are checked first, so a matching `require_approval` rule still pauses the call, and functions that declare their own confirmation still ask for it.
- Only the original requester can approve or deny a script's call, and approval cards for a cancelled or finished run are settled without running the call.

Access is checked again on every call.
Removing a toolkit or function from the agent, or the requester losing access to the room or agent, takes effect immediately without restarting the script.
Adding toolkits later, including expanding `allowed_tools`, never gives a running script new unapproved access.

## Control Functions

The agent receives two control functions (`script_read` and `script_write`).

```text
script_read(
    action: Literal["list", "get", "resource_profiles"],
    run_id: str | None = None,
    include_finished: bool | None = None,
)
script_write(
    action: Literal["start", "cancel"],
    source: str | None = None,
    path: str | None = None,
    name: str | None = None,
    resource_profile: Literal["small", "standard", "large"] | None = None,
    run_id: str | None = None,
    force: bool | None = None,
)
```

- `script_write(action="start")` requires exactly one of `source` (inline Python) or `path` (relative to the agent workspace), limited to 128 KiB.
  A `path` file is copied at launch, so later edits do not change the running program.
  The script runs with no command-line arguments, so `sys.argv` holds only its own path.
  `name` is an optional label shown in status and list results.
- `resource_profile` selects a Kubernetes CPU and memory profile; omitting it uses the configured default.
  `script_read(action="resource_profiles")` shows the default and each profile's exact requests and limits, and start, status, and list results report the selected profile.
  An explicit profile fails on a backend that cannot enforce resource profiles.
  Operators define the profiles as described in [Kubernetes deployment](https://docs.mindroom.chat/deployment/kubernetes/) and the [environment variable reference](https://docs.mindroom.chat/configuration/#workers-and-background-scripts).
- `script_read(action="get", run_id=...)` returns the run state plus recent process output when available.
- `script_read(action="list")` returns only runs owned by the current requester and agent (`include_finished` defaults to `True`).
- `script_write(action="cancel", run_id=...)` immediately revokes the script's tool access, requests graceful termination, force-kills after a short grace period, and reports `cancelled` once the process has exited.
  `force=True` kills the process without the graceful step.

## Calling Agent Tools From A Script

Import `tool` and `ToolError` from `mindroom.workflow` and pass the toolkit and function names followed by JSON-compatible keyword arguments.

```python
from mindroom.workflow import ToolError, tool

try:
    config = tool("website", "website_read_url", url="https://example.org/stream-config.txt")
except ToolError as exc:
    raise SystemExit(f"Cannot load stream configuration: {exc}") from exc
```

`tool()` blocks until the call finishes and returns a JSON-compatible value.
`shell()` returns `ok`, `exit_code`, and `output` from the agent's shell tool.
Use `foreach()` or `parallel()` to run Python functions concurrently; the agent's tool calls from one script still execute one at a time.
Script calls are not replayed or reused as workflow steps.

A tool that produces media such as an image returns an object with its text under `content` and an `attachments` list of references, not the media bytes.
Results larger than about 64 KiB are unavailable.
If `ToolError.kind` is `indeterminate` or `result_unavailable`, check the tool's effects before repeating the call.

Existing scripts can still use `MindRoomTools.call()` and catch `MindRoomToolCallError` from `mindroom.script_sdk`.

A script, or a program it starts, can also call tools with the [agent CLI](https://docs.mindroom.chat/tools/agent-cli/) through the same access:

```bash
mindroom-agent tools call website website_read_url '{"url": "https://example.org/status.txt"}'
```

Inside a background script, `mindroom-agent` offers only `tools call`, which waits until the call finishes and does not accept `--call-id` or `--timeout`.
It prints the toolkit, function, status, and outcome: `completed` exits `0`, `failed` exits `1`, and `indeterminate` exits `4`, so a script must not repeat that call automatically.
A call is `failed` when MindRoom recorded it as failed or refused it before recording it, as for a tool outside the run's grants.
When the CLI cannot read the final receipt of a call MindRoom may have accepted, for example because the gateway refused the lookup, it reports `indeterminate`.
Inside a script the CLI cannot look a call up again, so check the tool's effect before repeating an `indeterminate` call.
A failed or indeterminate call also prints its `call_id`, and its outcome gives the error and its `kind`.
A refused command exits `2`, and a missing script capability exits `4` without a receipt.

## Worker And Network Requirements

Run scripts on a dedicated Docker or Kubernetes worker backend as described in [Sandbox Proxy](https://docs.mindroom.chat/deployment/sandbox-proxy/).
The shared `static_runner` sandbox is not supported.
Workers should run the same MindRoom release as the primary; see [Keeping worker versions matched](https://docs.mindroom.chat/deployment/sandbox-proxy/#keeping-worker-versions-matched).
Without a worker backend or explicit local execution, `script_write(action="start")` fails with `Background scripts require a worker or an explicitly disabled sandbox.`

Workers must reach the primary's script gateway over the network.
Set `MINDROOM_SCRIPT_GATEWAY_URL` to the complete worker-reachable gateway base, including `/api/script-gateway`.
With Docker, `MINDROOM_PUBLIC_URL` can name the reachable MindRoom origin instead, and MindRoom appends `/api/script-gateway`.
Missing, malformed, credential-bearing, unresolvable, unspecified, or loopback gateway addresses are rejected, as are URLs with a query string or fragment.

```bash
export MINDROOM_WORKER_BACKEND=docker
export MINDROOM_DOCKER_WORKER_IMAGE=mindroom:dev
export MINDROOM_SANDBOX_PROXY_TOKEN=replace-with-a-long-random-token
export MINDROOM_SCRIPT_GATEWAY_URL=https://mindroom.example.org/api/script-gateway
```

### Kubernetes

Kubernetes scripts stay disabled until the gateway runs on a listener that exposes no other primary API routes, because workers that can reach the general API listener get more authority than the script gateway grants.
Until then, `script_write(action="start")` fails with `Kubernetes background scripts require a gateway-only listener; use Docker or explicit unsafe-local mode until that boundary is configured.`

- `MINDROOM_SCRIPT_GATEWAY_PORT` makes the primary serve a second listener that answers only `/api/script-gateway` and the capability-authenticated [`/api/agent-cli`](https://docs.mindroom.chat/tools/agent-cli/#shell-in-a-worker) routes.
- `MINDROOM_SCRIPT_GATEWAY_URL` must name that listener explicitly; `MINDROOM_PUBLIC_URL` is not used on Kubernetes.
- `MINDROOM_SCRIPT_GATEWAY_ISOLATED=true` attests that workers cannot reach other primary API routes through that listener.
  The flag does not create network isolation, and the main API port is unchanged, so network policy must still keep workers off it.

The runtime Helm chart's `scriptGateway.enabled` value configures the listener, its `<fullname>-script-gateway` ClusterIP Service, the worker and control-plane NetworkPolicies, `NO_PROXY`, and all three variables, as described in the [runtime chart README](https://github.com/mindroom-ai/mindroom/blob/main/cluster/k8s/runtime/README.md#background-script-gateway).

```bash
export MINDROOM_WORKER_BACKEND=kubernetes
export MINDROOM_SCRIPT_GATEWAY_PORT=8767
export MINDROOM_SCRIPT_GATEWAY_URL=http://mindroom-runtime-script-gateway.mindroom.svc.cluster.local:8767/api/script-gateway
export MINDROOM_SCRIPT_GATEWAY_ISOLATED=true
```

### What a script's worker can access

- Each run gets its own dedicated worker and filesystem root, even when other runs belong to the same requester and agent.
- The worker sees the requester-and-agent scoped workspace (see [Filesystem isolation and agent data](https://docs.mindroom.chat/deployment/sandbox-proxy/#filesystem-isolation-and-agent-data)), and the script can read and modify files there; runs of the same requester and agent share that workspace, so they see each other's files in it.
- The script can read operator-provided worker environment values, including backend `extra_env` and workspace environment overlays.
- Global worker credentials are not copied into script workers.
  A tool call still runs where that tool normally runs.
- Worker mode isolates processes and files, not the network: direct network access follows the worker's Docker, host, and egress policy, and `allowed_tools` does not govern it.
- [Private agents](https://docs.mindroom.chat/configuration/agents/#private-instances) must use `private.per: user_agent`; other private scopes fail with `Background-script workers for private agents require private.per=user_agent.`

### Local execution

Setting `MINDROOM_SANDBOX_EXECUTION_MODE` to `off`, `local`, or `disabled` runs scripts in local execution mode instead of a worker.
Local execution is marked unsafe, runs under the primary host account, inherits the primary process environment, and provides no secret isolation.
It requires Linux and fails on other platforms with `Background scripts require Linux process-group containment.`
Use local execution only for trusted development scripts.

## Lifecycle And Failure Semantics

| Run state | Meaning |
|-----------|---------|
| `starting`, `running` | The run is launching or active |
| `exited` | The process returned exit code zero |
| `failed` | Launch failed or the process returned a nonzero exit code |
| `cancelled` | Cancellation was requested and the process has exited |
| `interrupted` | MindRoom stopped or lost the run for one of the reasons below |

Tool calls are `pending`, `completed`, `failed`, or `indeterminate`.
Cancelling a run cannot roll back a side effect a tool already started; such a call is reported `indeterminate` rather than cancelled or failed.

### Restarts, upgrades, and reloads

Kubernetes runs keep running through primary restarts, compatible upgrades, and config reloads that do not affect their owner.
An upgraded image applies only to new runs; existing runs stay on the image they started with.
While MindRoom starts up, or applies a config reload that changes a script agent's access, new launches return an error and must be retried once MindRoom is ready, while SDK calls from running scripts are retried automatically.
Keep the isolated gateway address stable across upgrades.

Docker and local runs are interrupted by every primary restart.

A run is also interrupted when:

- its worker or supervisor is lost, for example through node loss;
- its owning agent, its `script` tool, or the requester's authorization is removed;
- a reload changes the owning agent's execution isolation or assigned knowledge base paths, or changes `defaults.worker_grantable_credentials`;
- any plugin reload happens, even for plugins the script does not use;
- a restart changes what the run depends on, such as the gateway URL, worker ownership or storage, the selected resource profile's resources, or the `MINDROOM_SCRIPT_GATEWAY_ISOLATED` attestation.

Changing an unused resource profile does not interrupt runs.
MindRoom never relaunches an interrupted script automatically.

If the Docker daemon, worker storage root, or worker name prefix changed while MindRoom was offline, script launches stay blocked until the old runs are retired.
Restore the previous settings, restart once so MindRoom can retire those runs, then apply the new settings.

### Output and retention

`script_read(action="get", run_id=...)` keeps returning up to 64 KiB of process output after the run ends.
Finished runs, their tool-call receipts, and approval records are kept for 30 days by default.
Set `MINDROOM_SCRIPT_RETENTION_SECONDS` to change the window; see the [environment variable reference](https://docs.mindroom.chat/configuration/#workers-and-background-scripts).
