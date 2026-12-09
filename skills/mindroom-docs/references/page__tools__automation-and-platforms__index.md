# Automation & Platforms

Use these tools to invoke AWS Lambda functions, send email through Amazon SES, edit Airflow DAG files, run code in hosted E2B or Daytona sandboxes, call Composio-connected apps, or make HTTP requests to APIs that have no dedicated MindRoom tool.

## Tools On This Page

| Tool | Needs | Best for |
| --- | --- | --- |
| [`aws_lambda`] | AWS credentials | Listing and invoking Lambda functions. |
| [`aws_ses`] | AWS credentials and a verified SES sender | Sending plain-text email. |
| [`airflow`] | Nothing | Reading and writing Airflow DAG source files. |
| [`e2b`] | E2B API key | A hosted code interpreter with file transfer, commands, and temporary public URLs. |
| [`daytona`] | Daytona API key | A remote sandbox that keeps state and a working directory across calls. |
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
| `composio` | `COMPOSIO_API_KEY` |

All these tools run in the primary runtime by default; `e2b`, `daytona`, and `composio` always do, even when listed in `worker_tools` (see [Worker Routing](https://docs.mindroom.chat/deployment/sandbox-proxy/#worker-routed-execution)).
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
It provides `daytona_run(action, ...)` (`code`, `shell`), `daytona_inspect(action, ...)` (`read_file`, `list_files`), and `daytona_files(action, ...)` (`create_file`, `delete_file`, `change_directory`).
With `persistent: true`, Daytona reuses the same sandbox across calls within one reply, including after an approval pause.
An explicit `sandbox_id` selects an existing sandbox even with `persistent: false`; without a `sandbox_id`, `persistent: false` creates a new sandbox for each call.
The working directory also survives approval pauses in the same reply, so relative paths still resolve from it.
Change it with `daytona_files(action="change_directory", ...)` or a standalone `daytona_run(action="shell", command="cd <directory>")` call.
A new reply starts in `/home/daytona`.
Native and `mindroom-agent` CLI approvals preserve the reply's sandbox and working directory.
After an approval pause, Daytona can reconnect only to an HTTP or HTTPS `api_url` without userinfo, a query, or a fragment.
Calls waiting for approval in a background tool job continue in that same job.
Without an explicit or previously selected sandbox ID, Daytona attempts to create a sandbox even when `auto_create_sandbox: false`.
`auto_create_sandbox` controls whether Daytona tries a fallback if that initial creation or start fails.
If an explicit or previously selected sandbox cannot be found or started, the tool returns an error instead of creating a replacement.
If a paused reply's saved state is missing, invalid, or incompatible with the current sandbox configuration, retry the Daytona call in a new reply.
Set `instructions` to override the default sandbox instructions in the agent prompt.

`verify_ssl: false` disables TLS certificate checks for that Daytona toolkit instance, exposing its API key and sandbox traffic to anyone who can intercept the connection.
Set it only for a self-hosted Daytona API whose certificate you cannot otherwise trust.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Daytona API key. |
| `api_url` | `url` | `null` | Daytona API URL. |
| `sandbox_id` | `text` | `null` | Existing sandbox to use for every reply instead of creating one. |
| `sandbox_language` | `text` | `python` | `python`, `javascript`, or `typescript`. |
| `sandbox_target` | `text` | `null` | Daytona target. |
| `sandbox_os` | `text` | `null` | Accepted but not applied to created sandboxes. |
| `auto_stop_interval` | `number` | `60` | Minutes of inactivity before a created sandbox stops; `0` disables auto-stop. |
| `sandbox_os_user` | `text` | `null` | OS user in the sandbox. |
| `sandbox_env_vars` | `password` | `null` | JSON object of string environment-variable names and values. |
| `sandbox_labels` | `text` | `{}` | JSON object of string label names and values. |
| `organization_id` | `text` | `null` | Daytona organization ID. |
| `timeout` | `number` | `300` | Timeout in seconds for sandbox operations. |
| `auto_create_sandbox` | `boolean` | `true` | Try a fallback sandbox if initial creation or startup fails. Without a sandbox ID, initial creation happens even when `false`. Never replace an explicit or established sandbox, including one restored on resume. |
| `verify_ssl` | `boolean` | `true` | Verify Daytona TLS certificates; see the warning above. |
| `persistent` | `boolean` | `true` | Reuse one sandbox across calls within one reply. |
| `sandbox_public` | `boolean` | `null` | Make created sandboxes public. |
| `instructions` | `text` | `null` | Custom toolkit instructions replacing the bundled write, run, and show-results guidance. |

```yaml
agents:
  remote_dev:
    tools:
      - daytona:
          api_url: https://api.daytona.io
          auto_stop_interval: 30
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
