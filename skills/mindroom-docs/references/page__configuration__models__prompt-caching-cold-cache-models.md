> Models — Prompt caching & cold-cache models. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Prompt Caching

A standard-mode agent's system prompt has a stable part (identity, role, instructions, workspace context files, tool instructions, skills, and knowledge bases) and a turn part (the current date, file memory, and system enrichment); the stable part stays the same across turns and conversations, so providers that cache prompts can reuse it.
Minimal-mode agents receive the date after the turn's message, so crossing midnight does not change their system prompt.
Cache reads and writes appear in usage metrics as cached and cache-write input tokens.

The `anthropic`, `bedrock_claude`, and `vertexai_claude` providers enable prompt caching with a one-hour lifetime by default.
On Chat Completions, the `openrouter` provider caches the same way for model IDs that route to Anthropic, such as `anthropic/claude-sonnet-5.6` and `~anthropic/claude-sonnet-latest`, using OpenRouter [`cache_control` breakpoints](https://openrouter.ai/docs/guides/best-practices/prompt-caching); other OpenRouter model families cache implicitly.
Set `extra_kwargs.cache_system_prompt: false` to turn off MindRoom's Claude cache breakpoints, or `extra_kwargs.extended_cache_time: false` to use the five-minute lifetime.

The `openai` and `openrouter` Responses routes and `codex` rely on provider-managed caching; on the public OpenAI API, GPT-5.6 and later also get an explicit cache breakpoint after the stable part of the system prompt.
See [OpenAI's prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) for eligibility and accounting.
Set `extra_kwargs.prompt_cache_retention: "24h"` on a supported OpenAI or Codex model to request up to 24 hours of retention.
On OpenAI models that support it, `extra_kwargs.prompt_cache_options` defaults to `ttl: "30m"` when set. Responses also accepts `ttl: "12h"`.
These TTLs are minimum lifetimes; `prompt_cache_retention: "24h"` does not extend that minimum to 24 hours.
Set `extra_kwargs.cache_system_prompt: false` to stop MindRoom from relying on that route's prompt cache; on Responses it also turns off the explicit breakpoint, but does not disable implicit provider caching.
Chat Completions providers other than OpenRouter Claude routes keep their usual request format.

Kimi Code caches repeated request prefixes automatically and reports them as `cached_tokens`.
For `codex` and `kimi`, conversations share a `prompt_cache_key` per agent and requester within one MindRoom storage path, account, and channel, while different agents and requesters stay separate.
Set `extra_kwargs.prompt_cache_key` to choose your own cache group, for example to separate deployments that share a storage path and provider account, or set it to `null` to send no key.
A shared key still needs identical prefixes and tools, and provider routing can produce cache misses.

## Cold-Cache Model

Claude providers read a cached prompt for a small fraction of the normal input price and charge more than the normal price to write a new cache; the exact rates vary by model and provider.
Switching models mid-thread therefore usually costs money, because the new model starts without a cache.
Once the agent model's cache for a thread has expired, the next turn pays for a full write either way, and a cheaper model can continue a simple conversation for a fraction of the cost.
Set `defaults.cold_cache` to let a judge switch eligible agents to their `cheap_model`, or set `agents.<name>.cold_cache` to configure it for one agent.
An omitted or `null` per-agent block inherits `defaults.cold_cache`, and per-agent fields override the corresponding default fields.
Use `cold_cache: {}` to enable the switch or `cold_cache: {enabled: false}` on an agent to opt out.

```yaml
judgments:
  default:
    provider: openai_decisions
defaults:
  cheap_model: fast  # An existing alias under models
  cold_cache: {}  # Uses judgments.default
agents:
  helper:
    display_name: Helper
    cold_cache:
      enabled: false
```

An agent's own `cheap_model` takes precedence over `defaults.cheap_model`.
Inherited cold-cache switching skips agents without a compatible cheap model; enabling it on an agent explicitly requires one.
The cheap model must differ from the agent's model, and `context_window` must be set on both models or neither; when set, the cheap model's window must be at least as large.
Unlike a temporary fallback to an explicitly configured API model, a cold-cache switch persists a new thread default and cannot enter or leave a named Codex connection or switch between named connections.

| `cold_cache` field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `true` | Whether to consider switching cold threads when the block is configured |
| `idle_seconds` | integer or null | `null` | Override the idle time in seconds (at least `1`) before a thread counts as cold |
| `judgment` | string or null | `null` | Alias in [`judgments`](https://docs.mindroom.chat/configuration/judgments/#judgment-backends); `null` uses `judgments.default` if configured. With no default or with `"disabled"`, the cheap model itself decides |
| `threshold` | number | `0.8` | Minimum probability from `0` to `1` to switch; ignored by LLM backends |

The idle time starts at the agent's last reply in the thread, including its final edit.
If `idle_seconds` is unset, MindRoom waits until the model route's cache is expected to have expired, or one hour on routes without a cache policy.
A thread the agent has not replied in yet keeps the agent model, so no thread is decided by its first request.

On a cold turn, the judge sees the thread and the new request, and decides whether the cheap model can continue the whole conversation as well as the agent model; the question names both by their configured model `id`.
Tool calls in the thread reach it as `<tool>` tags with the short input and output previews the chat shows.
A simple request in a thread about coding, planning, or other demanding work counts as a no.
Long threads reach the judge as their newest messages that fit its 16 KB request, with long messages shortened to their start and end.
Only an accepting decision switches; a decline, abstention, timeout, or missing credential keeps the agent model.
Warm turns make no judgment call.

An accepted switch is saved as the agent's thread override, like `!model`, so the thread stays on the cheap model without further judgments, even after the cheap model's own cache expires.
`!model` shows it, and `!model reset` or another `!model` choice ends it.
`!model reset` returns the thread to automatic selection, so a later idle turn can switch it again; choose the agent's model with `!model` to keep it.
Disabling cold-cache switching stops new switches, and changing `cheap_model` changes only future switches; threads that already switched stay on their saved model until their override is reset.

The switch never happens when a scheduled model, a `!model` or `!room_model` override (even one naming the agent's own model), or a `room_models` entry that selects a different model applies, or when the request carries images, audio, video, or files, or regenerates or resumes an earlier answer.
Earlier attachments reach the judge only as placeholders, so pick a cheap model that supports the same media as the agent model.
Agents in `thread_mode: room` keep their model, because a room has no thread to switch.
Teams and the router keep their models.
Each decision logs `Cold cache model selected` with a `reason`: `no_earlier_reply`, `warm`, `history_unavailable`, `request_incomplete`, `judgment_unavailable`, or `judged`.
