# Dynamic Tools

Dynamic tools keep the definitions of an agent's rarely used tools out of the model's context until the agent searches for them, which saves context on every request.
Use them for agents with many optional tools.

## Configuration

| Field | Type | Default | Effect |
| --- | --- | --- | --- |
| `defer` | bool or `"code_mode"` | `false` | Use `true` for tool search, or `"code_mode"` to offer the toolkit only through [Code Mode or `mindroom-agent`](https://docs.mindroom.chat/tools/code-mode/#keep-toolkit-schemas-out-of-standard-requests). |
| `initial` | bool | `false` | Send a deferred tool as an ordinary tool on every request; requires `defer: true`. |

A tool with neither flag is eager and appears in every request.
The starter Mind agent from `mindroom config init` keeps `shell`, `coding`, `memory`, `scheduler`, `update_awareness`, and `matrix_message` eager and defers the rest of its tool list.

```yaml
agents:
  assistant:
    display_name: Assistant
    role: Help in chat
    tools:
      - shell
      - filesystem: {defer: true, initial: true}
      - searxng: {defer: true, host: https://search.example.test, fixed_max_results: 10}
      - name: serper
        defer: true
        overrides: {num_results: 10}
```

These configurations fail validation:

- `initial: true` without `defer: true` fails with `Tool entry initial=true requires defer=true`.
- The `code_mode` toolkit itself cannot use `defer: "code_mode"`.
- Deferral is per agent, so `defaults.tools` entries reject both flags with `defaults.tools does not support defer or initial flags: <tools>`.
- Presets such as [`openclaw_compat`](https://docs.mindroom.chat/openclaw/) cannot be deferred; set the flags on the individual member tools instead.
- The control-plane tools `agent_manager`, `contacts`, `delegate`, `dynamic_tools`, and `self_config` cannot be deferred and fail with `'<tool>' is a control-plane tool and cannot be deferred; defer/initial are only valid on runtime tools.`

## Native Server-Side Tool Search

Standard-mode agents on these models use the provider's own tool search instead of [MindRoom's](#mindroom-tool-search):

- Claude Opus 4.5, Sonnet 4.5, Haiku 4.5, and newer on the `anthropic` and `vertexai_claude` providers.
- GPT 5.4 and newer on `openai`, `codex`, and `openai_codex`.

For `openai`, an explicit `api: chat_completions` or a custom endpoint selects MindRoom's tool search instead.
The endpoint is a non-empty `extra_kwargs.base_url`, otherwise `OPENAI_BASE_URL`; native search applies only when it is unset or `https://api.openai.com/v1`.

On this path, deferred tools stay out of the model's context until the model searches for them, and discovering a tool does not invalidate the prompt cache.
The system prompt names the deferred toolkits and tells the model to search them before concluding that a tool is unavailable.
Discovered tools are called directly.
Deferred tools keep their toolkit and function instructions.

## MindRoom Tool Search

On every other model, an agent with a tool deferred to search (`defer: true`) gets the `dynamic_tools` toolkit, with `tool_search(query, max_results)` and `call_tool(name, arguments)`.
Voice calls and turns with an explicit tool list can load `defer: true` toolkits up front instead; `defer: "code_mode"` toolkits stay out of direct calls.
The system prompt lists the deferred toolkits with their descriptions.
`tool_search` ranks function names, toolkit names, descriptions, and parameter names with BM25, and returns the full definitions of up to `max_results` functions (default 5, at most 20) with the instructions they and their toolkit would otherwise add to the system prompt.
Within a single model run, repeat keyword searches return compact `already_returned: true` stubs for functions already shown earlier in that run and omit duplicate toolkit instructions.
A search by exact function name re-fetches its full definition and instructions, usually without other matches; use `toolkit.function` when the bare name is also the name or alias of a toolkit with other functions.
Without a query, `tool_search` lists each deferred function's name, toolkit, and description, without definitions; when they do not fit in one result it leaves out the descriptions, and if the names still do not fit it says how many functions it left out.
The agent then calls a function with `call_tool`, passing its arguments as a JSON object; approval rules, hooks, and the chat display treat the call as a call of that function.
Discovering and calling deferred tools never changes the tool list or the system prompt, so it does not invalidate the provider's prompt cache.
Found definitions stay in the conversation until compaction summarizes them, after which the agent searches again.
When two toolkits define a function with the same name, the one listed first in `tools:` provides it; if that one is deferred, the function stays hidden until the agent searches for it, so list the eager toolkit first to keep it visible.

## Minimal Mode

In CLI-enabled [minimal mode](https://docs.mindroom.chat/tools/agent-cli/), Bash is the entry point for configured tools; native controls such as goal tools can still appear directly.
The agent lists and calls its deferred tools through `mindroom-agent` like its other tools.
