> Plugins — Install, configure & update. Public page: https://docs.mindroom.chat/plugins/ · Task map: `page__plugins__index.md`

# Plugins

> [!WARNING]
> **Plugins execute arbitrary Python code in the same process as MindRoom.**
> A malicious plugin has full access to your credentials, Matrix sessions, file system, and network.
> Only install plugins you trust and have reviewed.

Plugins extend MindRoom with custom tools, [hooks](https://docs.mindroom.chat/hooks/), [automations](#automations), OAuth providers, [memory backends](#memory-backends), and skills without changing MindRoom itself.
Use one to add an integration MindRoom does not ship, react to or transform events, run agent maintenance on a schedule, or connect an additional Google or Atlassian account.
A plugin is a directory with a `mindroom.plugin.json` manifest, loaded from the paths listed under `plugins:` in `config.yaml`.

## Installing plugins

Vendor a plugin from GitHub into `<config dir>/plugins/<repo name>`:

```bash
mindroom plugins install ping-hook-plugin
mindroom plugins install mindroom-ai/ping-hook-plugin@v1.2.0
```

The spec is `NAME`, `OWNER/REPO`, or `OWNER/REPO@REF`.
Bare names install from the `mindroom-ai` organization, and `@REF` pins a branch, tag, or commit; without it the repository's default branch is used.
A plugin is installed only after it passes the [compatibility check](#compatibility-checks).
The installed directory records the repository, requested reference, and exact commit in `.mindroom-plugin.lock.json`.
Installing into an existing directory fails with `Plugin directory already exists: ... Use 'mindroom plugins update' instead.`
Plugin Python dependencies are not installed; the command prints a note when the plugin has a `pyproject.toml`.

Then add the plugin to `config.yaml`:

```yaml
plugins:
  - path: plugins/ping-hook-plugin
```

Update vendored plugins:

```bash
mindroom plugins update ping-hook-plugin
mindroom plugins update --all
mindroom plugins update ping-hook-plugin --ref v1.3.0
```

An update fetches the latest commit of the pinned reference, or repins with `--ref`, and skips plugins already at that commit.
Installing a new commit replaces the whole plugin directory and discards local edits to it, so copy any changes you want to keep first.
A failed update leaves the installed version untouched.
Both commands accept `--path` to select the config file whose directory is used and `--plugins-dir` to override the vendor directory.
Set `GITHUB_TOKEN` to authenticate GitHub requests, which raises API rate limits and allows private repositories.

### Community plugins

The [mindroom-ai](https://github.com/mindroom-ai) organization maintains these open-source plugins.

| Plugin | Provides | Description |
| --- | --- | --- |
| [ping-hook-plugin](https://github.com/mindroom-ai/ping-hook-plugin) | Hooks | Minimal example that answers `!ping-hook` with a pong; a good starting point for learning hooks. |
| [shell-guard-plugin](https://github.com/mindroom-ai/shell-guard-plugin) | Hooks | Blocks dangerous shell commands, such as `systemctl restart mindroom-chat`, through `tool:before_call` gating. |
| [voice-enrich-plugin](https://github.com/mindroom-ai/voice-enrich-plugin) | Hooks | Warns the model about possible transcription errors in voice-transcribed messages. |
| [location-enrich-plugin](https://github.com/mindroom-ai/location-enrich-plugin) | Hooks | Adds real-time GPS location from [Dawarich](https://dawarich.app/) to prompts, with place matching and movement classification. |
| [response-audit-plugin](https://github.com/mindroom-ai/response-audit-plugin) | Hooks | Audits delivered answers with a [judgment backend](https://docs.mindroom.chat/configuration/judgments/#judgment-backends) and asks the agent to verify facts that no lookup supported. |
| [restart-resume-plugin](https://github.com/mindroom-ai/restart-resume-plugin) | Hooks | Re-activates threads tagged `pending-restart` after a bot restart. |
| [thread-goal-plugin](https://github.com/mindroom-ai/thread-goal-plugin) | Hooks and tools | Per-thread goals stored in Matrix room state that survive context compaction and restarts. |
| [thread-worktree-plugin](https://github.com/mindroom-ai/thread-worktree-plugin) | Hooks and tools | Ties a thread to a git worktree in Matrix room state and tells the agent that tied it to work there on every turn. |
| [pull-request-plugin](https://github.com/mindroom-ai/pull-request-plugin) | Hooks and tools | Links GitHub pull requests to a thread in Matrix room state, by a tool and automatically when an agent creates one. |
| [openviking-plugin](https://github.com/mindroom-ai/openviking-plugin) | Hooks and tools | Long-term memory through [OpenViking](https://github.com/volcengine/OpenViking) with automatic extraction, recall, and compaction archiving. |
| [error-notifier-plugin](https://github.com/mindroom-ai/error-notifier-plugin) | Hooks | Posts a short, redacted alert to one Matrix room when MindRoom logs an error, with a suggested fix when it knows one. |
| [injection-guard-plugin](https://github.com/mindroom-ai/injection-guard-plugin) | Hooks | Checks tool results with outside text for prompt injection with a [judgment backend](https://docs.mindroom.chat/configuration/judgments/#judgment-backends) before the model reads them. |
| [deep-research-plugin](https://github.com/mindroom-ai/deep-research-plugin) | Tools | Bounded, multi-round web research on the agent's own model that returns cited reports. |
| [compaction-export-plugin](https://github.com/mindroom-ai/compaction-export-plugin) | Hooks | Automatically archives conversation compaction summaries to redacted per-compaction YAML snapshots in each agent's workspace (and plugin state for teams). |

The archived `workloop-plugin` is replaced by MindRoom's built-in [`todo`](https://docs.mindroom.chat/tools/project-management/#todo) toolkit for per-thread plans.
MindRoom now has a built-in [`thread_snooze`](https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_snooze) toolkit, so remove `thread-snooze-plugin` from `plugins` when you upgrade.
Its `thread_snooze` tool name collides with the built-in toolkit, so MindRoom does not load the plugin, and the built-in toolkit replaces it.

## Configure plugins

List plugins under `plugins:` in `config.yaml`.
An entry is either a path string or an object with options, and both forms can be mixed:

```yaml
plugins:
  - ./plugins/my-plugin
  - python:my_skill_pack
  - path: ./plugins/personal-context
    enabled: true
    settings:
      dawarich_url: http://dawarich.local
      api_key: secret
    hooks:
      enrich_with_location:
        priority: 20
      audit_messages:
        enabled: false
```

### Entry formats

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `path` | string | *required* | Plugin directory or Python package spec (see [Path resolution](#path-resolution)) |
| `enabled` | bool | `true` | Set to `false` to disable the plugin without removing the entry |
| `required` | bool | `false` | Set to `true` to make startup fail, and a reload be refused, when the plugin is skipped for any reason, instead of running without it; see [Broken plugins](#broken-plugins) |
| `settings` | dict | `{}` | Free-form values passed to the plugin's hooks, automations, OAuth module, and [memory factory](#memory-backends), and read by its routes and tools through its [plugin context](#plugin-context); masked as secret in the dashboard |
| `hooks` | dict | `{}` | Per-hook overrides keyed by hook function name |

Each hook override supports:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Set to `false` to disable that hook |
| `priority` | int | `null` | Override the hook's execution priority |
| `timeout_ms` | int | `null` | Override the hook's timeout in milliseconds |

Adding, removing, or changing a `plugins:` entry takes effect through config hot reload.

### Path resolution

- Absolute paths and paths starting with `~` are used as-is.
- Relative paths resolve against the directory containing `config.yaml`.
- A bare name without `/` that does not start with `.` uses a matching config-relative directory if one exists, otherwise an importable Python package.

## Python package plugins

Plugins can ship inside installed Python packages:

```yaml
plugins:
  - my_skill_pack
  - python:my_skill_pack
  - pkg:my_skill_pack:plugins/demo
  - module:my_skill_pack:plugins/demo
```

The `python:`, `pkg:`, and `module:` prefixes always resolve a package, and `:sub/path` after the package name points to a subdirectory inside it.
In a dotted name such as `python:my_skill_pack.plugins.demo`, each part after the first must be a package directory, or a namespace package directory, inside the one before.
MindRoom finds those parts on disk without running any `__init__.py`, so it does not find a part that only a `pkgutil.extend_path` call or a custom import hook would provide.
The resolved directory must contain `mindroom.plugin.json`.
MindRoom imports a package plugin's modules under their package names, such as `my_skill_pack.plugins.demo.tools`, so loading the plugin runs the `__init__.py` of each package in that name first, as any import of it would; a plugin inside another plugin's directory, such as `plugins/demo` when `my_skill_pack` has its own `mindroom.plugin.json`, keeps names of its own instead.

## Live development (hot reload)

Plugins hot-reload automatically.
Saving any file inside a configured plugin directory makes the new hooks and tools live for the next event, usually 1-2 seconds after the save.
No service restart or agent session reset is needed.
Edits to `__pycache__/`, `*.pyc`, `*.pyo`, editor swap and backup files (`*.swp`, `*.swo`, `*~`, `.#*`, `*.tmp`), `.git/`, and tool caches (`.ruff_cache/`, `.mypy_cache/`, `.pytest_cache/`) are ignored.

> [!IMPORTANT]
> Every plugin reload, automatic or manual, interrupts all unfinished [background scripts](https://docs.mindroom.chat/tools/background-scripts/), including scripts that do not use the changed plugin.

Watch reloads in the logs:

```bash
journalctl -u mindroom.service -f | grep -E 'Reloading plugins|Plugin reload complete'
```

Keep in mind:

- Only plugins already listed under `plugins:` are watched; a new plugin directory on disk is not loaded until you add it to `config.yaml`.
- Callbacks already running finish on the old code; the new code applies to new events.
- An editor that saves a file in two writes can briefly trigger an import error, followed by a successful reload on the second write.
- A full module reload requests cancellation of unfinished `asyncio` tasks that replaced modules hold in globals or in containers one level deep, before the old [lifespan](#plugin-lifecycle) stops.
  Keep tasks the stop code needs in the lifespan's own variables or `process_state`, which are exempt; MindRoom does not search all running coroutines by source file.

### Broken plugins

A broken plugin blocks `mindroom run` startup if selected for [memory](#memory-backends) or if its entry sets `required: true`; a required plugin reports `Required plugin <path> failed to load: <reason>`.
Otherwise MindRoom logs `Failed to load plugin, skipping` (or `Plugin path does not exist, skipping`) and disables that plugin's tools.
The primary process and headless runs enforce `required`; a worker that cannot load the plugin skips it like any other.
If a broken tools module hides which tools it would have registered, unknown tool names in agent configs are also disabled with a warning.
Agents keep a disabled tool in their config, including the tools a generated agent's owner chose, and offer it again once the plugin loads.
Two plugins whose manifests share a `name` stop the whole configured plugin set from loading.
`mindroom config validate` and `mindroom plugins check` report the same problems as errors instead.

When a save breaks an optional plugin that is not selected for memory during hot reload, MindRoom skips it and keeps the other plugins active.
When the configured plugins cannot load together, such as two plugins sharing a `name`, or a required plugin would be skipped, MindRoom logs `Plugin reload failed; the previous plugins stay active` and keeps the previous plugins with their tools and hooks.
A config change that would leave a required plugin skipped is refused, and the running config stays.
The next valid save reloads normally.
For hooks that raise while handling an event, see [Errors and timeouts](https://docs.mindroom.chat/hooks/#errors-and-timeouts).

MindRoom logs `Loading non-bundled plugin` once for each plugin outside the MindRoom source tree; this is informational.

### `!reload-plugins`

Force-reload every configured plugin from disk, for example when the watcher missed a change:

```
!reload-plugins
```

The reply lists the active plugins, the number of cancelled background tasks, and any plugin that failed to load:

```
✅ Reloaded N plugins; cancelled K tasks; active: <plugin names>; skipped: <plugin path> (<error>)
```

Only users listed in `administrators` in `config.yaml` may run it; others get `❌ Admin only.`
A reload whose plugins cannot load together, or that would skip a required plugin, keeps the previous plugins and replies `❌ Plugin reload failed: <error>`.
`!reload_plugins` is an alias.

## Compatibility checks

Validate a plugin against the installed MindRoom version before deployment:

```bash
mindroom plugins check ./my-plugin
mindroom plugins check pkg:my_skill_pack:plugins/demo
```

The argument takes every form a `plugins:` entry takes, as listed in [Path resolution](#path-resolution) and [Python package plugins](#python-package-plugins), and relative paths resolve against the current directory instead of the config directory.
The check strictly validates the manifest, imports declared modules, checks memory factories and tool, hook, automation, and OAuth registrations, rejects automation names that are built-in or registered twice, and verifies that declared skill directories exist.
It prints the discovered tools, hooks, automations, and skill directories, and exits nonzero on failure.
It also warns about each `import` statement of a `mindroom` module or name outside the [plugin API](#plugin-structure) in the plugin's Python files, with its file and line, even when the plugin fails to load.
It leaves out the plugin's top-level `tests/` directory, the `conftest.py` and `test_*.py` files beside its manifest unless the manifest names one as a module, and any directory inside the plugin with its own manifest, which is a separate plugin.
It also accepts `mindroom.script_sdk`, the client that [background scripts](https://docs.mindroom.chat/tools/background-scripts/#calling-agent-tools-from-a-script), such as a skill's scripts, call tools with.
Pass `--strict` to make these warnings errors that fail the check, for example in CI.
With `--json`, it prints only one JSON document on stdout and keeps the same exit codes: `status` is `compatible`, with `name` and the `tools`, `hooks`, `automations`, and `skills` lists, or `failed`, with the error in `detail`.
The document also lists the imports outside the plugin API in `internal_imports`, each with its `path`, `line`, and `name`, and with `--strict` any of them makes the `status` `failed`.
It does not parse `SKILL.md` contents or evaluate skill eligibility, and it does not touch your running configuration.
