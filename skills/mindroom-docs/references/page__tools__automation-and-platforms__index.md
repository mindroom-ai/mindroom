# Automation & Platforms

Use these tools to invoke AWS Lambda functions, send email through Amazon SES, edit Airflow DAG files, run code in hosted E2B or Daytona sandboxes or on boxd cloud machines, call Composio-connected apps, or make HTTP requests to APIs that have no dedicated MindRoom tool.

## Tools On This Page

| Tool | Needs | Best for |
| --- | --- | --- |
| [`aws_lambda`] | AWS credentials | Listing and invoking Lambda functions. |
| [`aws_ses`] | AWS credentials and a verified SES sender | Sending plain-text email. |
| [`airflow`] | Nothing | Reading and writing Airflow DAG source files. |
| [`e2b`] | E2B API key | A hosted code interpreter with file transfer, commands, and temporary public URLs. |
| [`daytona`] | Daytona API key | A remote sandbox that can keep files and installed packages between replies. |
| [`boxd`] | boxd API key | A persistent cloud machine per worker scope that keeps files and installed packages between replies. |
| [`composio`] | Composio API key and connected accounts | Calling selected actions from many apps through one Composio account. |
| [`custom_api`] | Nothing, or the target API's credentials | HTTP requests to public APIs. |

## Setup

Add the tool to an agent's `tools` list; see [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration) for inline options and `include_tools`/`exclude_tools`.
`password` fields, including `custom_api` `headers` and Daytona `sandbox_env_vars`, cannot be set inline; see [Security Restrictions](https://docs.mindroom.chat/tools/#security-restrictions).
`aws_lambda` and `aws_ses` have no key field and authenticate through the standard AWS credential chain: AWS environment variables, shared config and credentials files, or an instance or pod role.
The sandbox and platform tools read their key from the environment when none is stored:

| Tool | Environment variable |
| --- | --- |
| `e2b` | `E2B_API_KEY` |
| `daytona` | `DAYTONA_API_KEY` (and `DAYTONA_API_URL` for `api_url`) |
| `boxd` | `BOXD_API_KEY` (and `BOXD_ORG` for `org`) |
| `composio` | `COMPOSIO_API_KEY` |

All these tools run in the primary runtime by default; `e2b`, `daytona`, `boxd`, and `composio` always do, even when listed in `worker_tools` (see [Worker Routing](https://docs.mindroom.chat/deployment/sandbox-proxy/#worker-routed-execution)).
Missing Python dependencies install on first use; see [Automatic Dependency Installation](https://docs.mindroom.chat/tools/#automatic-dependency-installation).
Toolkits with an `all` option enable every function when `all: true`, regardless of the individual `enable_*` flags.

## [`aws_lambda`]

`aws_lambda` provides `aws_lambda_list_functions()` and `aws_lambda_invoke_function(function_name, payload="{}")` in one AWS region.
`aws_lambda_invoke_function()` sends `payload` as a JSON string and returns the Lambda status code and the decoded response payload.
`aws_lambda_list_functions()` returns only the first page of results that AWS sends, so it is meant for simple invocation workflows rather than administering large accounts.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `region_name` | `text` | `us-east-1` | AWS region. |
| `enable_list_functions` | `boolean` | `true` | Enable `aws_lambda_list_functions()`. |
| `enable_invoke_function` | `boolean` | `true` | Enable `aws_lambda_invoke_function()`. |
| `all` | `boolean` | `false` | Enable both functions. |

```yaml
agents:
  automation:
    tools:
      - aws_lambda:
          region_name: us-west-2
```

## [`aws_ses`]

`aws_ses` provides `aws_ses_send_email(subject, body, receiver_email)`, which sends a plain-text email from `sender_name <sender_email>` to one recipient.
Empty subjects and bodies are refused.
It does not support HTML, templates, or attachments.
Verify the sender identity in SES before use, and set both `sender_email` and `sender_name`, because an unset name appears literally as `None` in the sender.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `sender_email` | `text` | `null` | Sender address; required in practice. |
| `sender_name` | `text` | `null` | Sender display name. |
| `region_name` | `text` | `us-east-1` | AWS region of the SES identity. |
| `enable_send_email` | `boolean` | `true` | Enable `aws_ses_send_email()`. |
| `all` | `boolean` | `false` | Enable `aws_ses_send_email()`. |

```yaml
agents:
  notifications:
    tools:
      - aws_ses:
          sender_email: alerts@example.com
          sender_name: MindRoom Alerts
          region_name: us-east-1
```

## [`airflow`]

`airflow` provides `airflow_read_dag_file(dag_file)` and `airflow_save_dag_file(contents, dag_file)` for editing DAG source files.
It does not talk to the Airflow scheduler or REST API, so it cannot trigger runs or inspect task state.
`dag_file` paths are relative to `dags_dir`, which defaults to the agent workspace and resolves relative to it.
`airflow_save_dag_file()` creates missing parent directories, and `airflow_read_dag_file()` refuses files larger than 64 MiB.
DAG paths follow the agent's [`file_access`](https://docs.mindroom.chat/architecture/security-posture/#file-access): with the default `workspace`, files outside the agent workspace are refused, so a DAG folder elsewhere needs `file_access: unrestricted`.
Point `dags_dir` at the folder your Airflow deployment actually watches.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `dags_dir` | `text` | `null` | DAG directory; relative values resolve from the agent workspace. |
| `enable_save_dag_file` | `boolean` | `true` | Enable `airflow_save_dag_file()`. |
| `enable_read_dag_file` | `boolean` | `true` | Enable `airflow_read_dag_file()`. |
| `all` | `boolean` | `false` | Enable both functions. |

```yaml
agents:
  airflow_editor:
    tools:
      - airflow:
          dags_dir: dags
```

## [`e2b`]

`e2b` runs code in a hosted E2B sandbox.
The tool creates one sandbox lazily on its first call and reuses it across calls in the reply.
It fails to load when no API key is available, reporting `E2B API key is required.`
Requests pin the `e2b.app` domain (ignoring ambient `E2B_DOMAIN`) and fail closed when ambient `E2B_DEBUG=true` is set.
It provides:

- `e2b_run(action, ...)`: `python`, `command`, `stream_command`, `background_command`, `kill_background`, and `server`.
- `e2b_inspect(action, ...)`: `list_files`, `read_file`, `watch_directory`, `status`, `list_sandboxes`, and `public_url`.
- `e2b_files(action, ...)`: `write`, `upload`, `download`, `download_png`, and `download_chart`.
- `e2b_lifecycle(action, ...)`: `set_timeout` and `shutdown`.

`e2b_files(action="upload", ...)` follows the agent's [`file_access`](https://docs.mindroom.chat/architecture/security-posture/#file-access) and refuses local files larger than 64 MiB, so fetch larger data from inside the sandbox instead.
`e2b_files(action="download", ...)` and `e2b_inspect(action="read_file", ...)` refuse sandbox files larger than 64 MiB, and a refused download leaves no partial file.
`e2b_run()` refuses Python and command output larger than 64 MiB with a tool error, so write larger output to a sandbox file instead.
Downloads and execution artifacts always land inside the agent workspace at workspace-relative paths; absolute paths, `..`, and links leaving the workspace are refused.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | E2B API key. |
| `timeout` | `number` | `300` | Sandbox timeout in seconds. |

```yaml
agents:
  remote_exec:
    tools:
      - e2b:
          timeout: 600
```

## [`daytona`]

`daytona` runs code and shell commands in a remote Daytona sandbox.
It provides `daytona_run(action, ...)` (`code`, `shell`), `daytona_inspect(action, ...)` (`read_file`, `list_files`), and `daytona_files(action, ...)` (`create_file`, `delete_file`).
Relative file paths resolve from `/home/daytona`, which is also the default directory for `list_files` and shell commands.
Set `cwd` on a shell call to use a different directory (absolute or relative to `/home/daytona`); the `code` action does not accept `cwd`.
A shell `cd` affects only that command, not later tool calls.

With `persistent: true` (the default) and a `sandbox_namespace`, Daytona looks up a sandbox for the same MindRoom worker across replies, so files and installed packages stay.
Like `boxd`, it follows the agent's `worker_scope`: an unscoped or `shared` agent has its own sandbox, `user` shares one across the requester's agents, and `user_agent` uses one per requester and agent.
Automatic reuse requires a resolved worker and a `sandbox_namespace`. Set it to a stable, non-secret value unique to this MindRoom installation, such as a generated UUID. Use different values for installations that share a Daytona account.
Lookup matches the namespace, worker, language, configured target (if any), and all configured `sandbox_labels`. A running match is preferred; ties are resolved by sandbox ID.
MindRoom reserves the `created_by`, `mindroom_namespace`, `mindroom_worker`, `language`, and `persistent` label keys. Daytona reserves `code-toolbox-language`.
If no sandbox matches or the selected sandbox fails to start, the tool creates one only when `auto_create_sandbox` is enabled.
MindRoom refuses to reuse an automatically managed sandbox if its environment variables, preview visibility, or explicitly configured OS user differ from `sandbox_env_vars`, `sandbox_public` (private by default), or `sandbox_os_user`.
To replace it, back up any needed files and remove the old sandbox, or change `sandbox_namespace` and retire the old sandbox separately. Changing MindRoom's settings does not make old public previews private; disable them in Daytona if needed.
Without a `sandbox_id`, `persistent: false` creates a fresh sandbox for each reply without looking up a worker. If `persistent: true` has no namespace, MindRoom logs a warning and creates a sandbox for each reply, provided `auto_create_sandbox` is enabled.
Direct Realtime voice tools have no reply ID: without a namespace, `persistent: true` keeps one sandbox for the voice call, while `persistent: false` creates one per tool call.
If an auto-managed sandbox disappears during a reply, the call fails instead of switching sandboxes. Retry to select a sandbox again.
Use an explicit `sandbox_id` to keep using a sandbox created before namespaced reuse or to manage the sandbox's settings in Daytona yourself. An explicit sandbox is never replaced, even if it cannot be found or started.
Set `instructions` to override the default sandbox instructions in the agent prompt.

`verify_ssl: false` disables TLS certificate checks for that Daytona toolkit instance, exposing its API key and sandbox traffic to anyone who can intercept the connection.
Set it only for a self-hosted Daytona API whose certificate you cannot otherwise trust.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Daytona API key. |
| `api_url` | `url` | `null` | Daytona API URL. |
| `sandbox_id` | `text` | `null` | Existing sandbox to use for every reply instead of creating one. |
| `sandbox_namespace` | `text` | `null` | Stable identifier unique to this MindRoom installation; required for automatic persistent reuse. |
| `sandbox_language` | `text` | `python` | `python`, `javascript`, or `typescript`. |
| `sandbox_target` | `text` | `null` | Daytona target. |
| `sandbox_os` | `text` | `null` | Accepted but not applied to created sandboxes. |
| `auto_stop_interval` | `number` | `60` | Minutes of inactivity before a created sandbox stops; `0` disables auto-stop. |
| `sandbox_os_user` | `text` | `null` | OS user in the sandbox. |
| `sandbox_env_vars` | `password` | `null` | JSON object of string environment-variable names and values. |
| `sandbox_labels` | `text` | `{}` | JSON object of string labels for new sandboxes, also matched by persistent lookup. |
| `organization_id` | `text` | `null` | Daytona organization ID. |
| `timeout` | `number` | `300` | Timeout in seconds for sandbox operations. |
| `auto_create_sandbox` | `boolean` | `true` | Create a persistent sandbox if none matches or the selected sandbox fails to start. |
| `verify_ssl` | `boolean` | `true` | Verify Daytona TLS certificates; see the warning above. |
| `persistent` | `boolean` | `true` | Reuse a sandbox for the same worker across replies when `sandbox_namespace` is set. |
| `sandbox_public` | `boolean` | `null` | Make created sandboxes public only when `true`. |
| `instructions` | `text` | `null` | Custom toolkit instructions replacing the bundled write, run, and show-results guidance. |

```yaml
agents:
  remote_dev:
    tools:
      - daytona:
          api_url: https://api.daytona.io
          sandbox_namespace: example-remote-dev-installation
          auto_stop_interval: 30
```

## [`boxd`]

`boxd` runs code and shell commands on a [boxd](https://boxd.sh) cloud machine, an Ubuntu VM with Python, Node.js, Docker, and git.
It provides `boxd_run(action, ...)` (`code`, `shell`), `boxd_inspect(action, ...)` (`read_file`, `list_files`), and `boxd_files(action, ...)` (`create_file`, `delete_file`).
Without `machine_id`, the tool finds or creates a machine on the first call of a reply and uses the same one in later replies, so files and installed packages stay.
Machines follow the agent's `worker_scope`: without one or with `shared`, each agent has its own machine; with `user`, each requester has one machine for all of their agents; with `user_agent`, each requester has one per agent.
Machine lookup is partitioned by `org`, `region`, `machine_name_prefix`, and `worker_scope`, and matches all configured `machine_labels`, so removing a label filter can still match an existing machine.
`created-by` and `mindroom-worker` are reserved by MindRoom and cannot be set in `machine_labels`.
If multiple MindRoom installations use one boxd account, give each a distinct `machine_name_prefix` or a different value for the same `machine_labels` key to keep their machines separate.
Machines created from scratch are isolated from other machines in the boxd organization: they do not join organization networks or receive boot-time credentials.
In exec and SSH sessions, boxd still injects [organization environment variables and secrets](https://docs.boxd.sh/guides/env-secrets) whose scope matches the machine (`all`, `private` on private machines, or `shared` on shared machines).
Machines created with `from_snapshot` receive the same matching variables and secrets and can also inherit named networks, files, and credentials from the snapshot itself.
An explicit `machine_id` uses that existing machine's networking and credentials.
The tool looks up that ID in the configured `region`, or in `BOXD_REGION` if set, otherwise in `fra`.
The API key stays in MindRoom and is never sent to the machine.
A machine in standby wakes on the next call; a stopped machine is started.
The tool never deletes machines, so delete the ones you no longer need in the boxd console.
Relative file paths resolve from `/home/boxd`, which is also the default for `list_files` and `boxd_run`.
Set `cwd` on either `boxd_run` action to use a different directory (absolute or relative to `/home/boxd`). A shell `cd` affects only that command, not later tool calls.
If an auto-managed machine is deleted, the next call returns an error instead of switching machines. Retry to select a machine again.
Use `action="shell"` to run TypeScript or other runtimes installed on the machine.
After `timeout` seconds, MindRoom cancels the exec stream so boxd terminates the command's remote process group; detached background processes outside that group may keep running.
A command or code run with more than 64 MiB of combined stdout and stderr returns an error instead of its output, and `boxd_inspect(action="read_file", ...)` refuses files larger than 64 MiB.
It fails to load when no API key is available, reporting `boxd API key is required.`

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | boxd API key. |
| `org` | `text` | `null` | boxd organization; `null` uses the API key's organization. |
| `region` | `text` | `null` | `fra` or `nyc`; `null` uses `BOXD_REGION` if set, otherwise boxd's home region (`fra`). |
| `machine_id` | `text` | `null` | Existing machine to use for every reply instead of finding or creating one. |
| `from_snapshot` | `text` | `null` | Snapshot to create new machines from, such as one with your tools preinstalled. |
| `size` | `select` | `null` | `1x4`, `2x8`, `4x16`, or `8x32` (vCPUs x GiB of memory) for new machines; `null` uses the organization's default. |
| `auto_suspend_timeout` | `number` | `null` | Seconds without network traffic before a new machine goes to standby; `0` disables standby. |
| `machine_env_vars` | `password` | `null` | JSON object of string environment-variable names and values for code and commands run in Bash. |
| `machine_labels` | `text` | `{}` | JSON object of string label names and values used to find machines and label new ones. |
| `machine_name_prefix` | `text` | `mindroom` | Prefix of new machine names that also separates machine lookups. |
| `language` | `text` | `python` | `python` or `javascript` for the `code` action. |
| `timeout` | `number` | `300` | Timeout in seconds for each tool call, including preparing the machine. |
| `instructions` | `text` | `null` | Custom toolkit instructions replacing the default ones. |

```yaml
agents:
  remote_dev:
    tools:
      - boxd:
          region: fra
          size: 4x16
```

## [`composio`]

`composio` exposes the Composio actions listed in `actions` as agent tools.
Callable names are the lowercase action IDs; for example, `GITHUB_GET_THE_AUTHENTICATED_USER` becomes `github_get_the_authenticated_user`.
Before loading the tool, configure the API key and connect the apps' accounts for the chosen `entity_id` in Composio, because the agent cannot create connections itself.
An empty `actions` list in a tool entry fails config validation, and when no setting provides `actions`, the tool fails to load with `Composio requires a nonempty actions list.`
`composio` does not accept `include_tools` or `exclude_tools`; choose its functions with `actions`.
It is not confined by `file_access` and cannot run in a worker, so enable it only for agents trusted with the primary runtime (see [File access](https://docs.mindroom.chat/architecture/security-posture/#file-access)).

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `actions` | `string[]` | required | Nonempty list of Composio action IDs, such as `GITHUB_GET_THE_AUTHENTICATED_USER`. |
| `api_key` | `password` | `null` | Composio API key. |
| `base_url` | `url` | `null` | Composio API base URL. |
| `entity_id` | `text` | `default` | Composio entity whose connected accounts run the actions. |
| `workspace_id` | `text` | `null` | Composio workspace ID. |
| `output_dir` | `text` | `null` | Directory for file-based results. |
| `output_in_file` | `boolean` | `false` | Write action output to files. |
| `lockfile` | `text` | `null` | Lockfile path for action-version locking. |
| `lock` | `boolean` | `true` | Enable lockfile-based coordination. |
| `max_retries` | `number` | `3` | Retries for failed Composio operations. |
| `verbosity_level` | `number` | `null` | Verbosity from `0` to `3`. |
| `allow_tracing` | `boolean` | `false` | Enable Composio tracing. |

```yaml
agents:
  integrations:
    tools:
      - composio:
          actions:
            - GITHUB_GET_THE_AUTHENTICATED_USER
```

## [`custom_api`]

`custom_api` provides `custom_api_request(endpoint, method="GET", params=None, data=None, headers=None, json_data=None)` for public HTTP(S) APIs that have no dedicated MindRoom tool.
`method` accepts `GET`, `POST`, `PUT`, `DELETE`, or `PATCH`.
With `base_url` set, `endpoint` is a path joined to it; without `base_url`, `endpoint` must be a full URL.
Localhost, loopback, private-network, cloud metadata, and non-HTTP(S) destinations are refused, including through redirects, and there is no setting to allow them.

Authentication:

- `api_key` sends `Authorization: Bearer <api_key>`.
- A nonempty `username` and `password` pair sends HTTP Basic Auth instead of the bearer token.
- `headers` adds default headers, and per-call headers are merged over them.

Configured credentials (`api_key`, `username`/`password`, or `headers`) are sent only to the `base_url` origin, also across redirects, except a same-host upgrade from `http` to `https`.
A tool with credentials but no `base_url` sends nothing and returns `custom_api sends its configured api_key, username and password, and headers only to base_url; set base_url to call this API with them, or remove them to call arbitrary URLs`.

The result is JSON with `status_code`, response `headers`, and `data`, which holds the parsed JSON body or `{"text": ...}` for other bodies.
Non-2xx responses add `"error": "Request failed"`.
At most 10 redirects are followed.
A body larger than 8 MiB, or one the server compressed despite being asked not to, returns `status_code`, `headers`, and an `error` instead of `data`.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `base_url` | `url` | `null` | Base URL for `endpoint`; required to use `api_key`, `username`/`password`, or `headers`. |
| `username` | `text` | `null` | HTTP Basic Auth username. |
| `password` | `password` | `null` | HTTP Basic Auth password. |
| `api_key` | `password` | `null` | Bearer token. |
| `headers` | `password` | `null` | Default headers as a JSON object of strings, such as `{"X-Api-Key": "value"}`. |
| `verify_ssl` | `boolean` | `true` | Verify TLS certificates. |
| `timeout` | `number` | `30` | Seconds the whole request may take, including redirects and the response body. |
| `enable_make_request` | `boolean` | `true` | Enable `custom_api_request()`. |
| `all` | `boolean` | `false` | Enable `custom_api_request()`. |

```yaml
agents:
  api_bridge:
    tools:
      - custom_api:
          base_url: https://api.example.com/v1
          timeout: 20
```

## Related Docs

- [Tools Overview](https://docs.mindroom.chat/tools/)
- [Execution & Coding](https://docs.mindroom.chat/tools/execution-and-coding/)
- [Project Management](https://docs.mindroom.chat/tools/project-management/)
- [MCP](https://docs.mindroom.chat/mcp/)
