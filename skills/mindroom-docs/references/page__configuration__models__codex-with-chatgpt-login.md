> Models — Codex with ChatGPT login. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Codex Models with ChatGPT Login

Use `provider: codex` to call models through a ChatGPT sign-in instead of the billed OpenAI API.
`extra_kwargs.auth_scope` is `shared` by default: requests from users and agents using shared models consume the connected ChatGPT account's Codex plan limits.
Set it to `user` for [personal sign-ins in Connections](https://docs.mindroom.chat/connections-portal/#model-accounts), which never fall back to shared credentials.
For shared models, MindRoom uses an explicit `extra_kwargs.codex_home` first, then an administrator's shared dashboard connection, then the server's Codex CLI login (`CODEX_HOME` or `~/.codex`).
Set `CODEX_HOME` in the process environment or the `.env` beside `config.yaml` to change the host fallback; `~` prefixes are expanded.
In the Admin Dashboard, open **Credentials → Shared Model Connections** and choose **Connect Codex** or **Reconnect**, then enter the displayed code on OpenAI's sign-in page.
A saved dashboard login blocks host fallback even if it needs to be reconnected; **Disconnect** removes only that dashboard login and restores the host fallback if one exists.
Models pointing at a custom Codex endpoint never use the dashboard login.
Model access and usage limits depend on the logged-in ChatGPT account, so check the [current Codex model catalog](https://developers.openai.com/codex/models).

| Model | Model ID | Best fit |
|-------|----------|----------|
| GPT-6.2 Sol | `gpt-6.2-sol` | Near-Astra reasoning for long-running work; the starter default |
| GPT-6.3 Astra | `gpt-6.3-astra` | The hardest end-to-end reasoning and agentic work |
| GPT-6.1 Terra | `gpt-6.1-terra` | Fast everyday coding, writing, screenshots, and computer use |
| GPT-6 Luna | `gpt-6-luna` | Efficient, high-volume work such as summaries and routing |

Older or preview slugs work when the account exposes them, the form `openai-codex/gpt-6.2-sol` is accepted, and the legacy `gpt-5.6` alias maps to `gpt-5.6-sol`.
`mindroom config init --provider codex` generates this config (see [CLI](https://docs.mindroom.chat/cli/)):

```yaml
models:
  default:
    provider: codex
    id: gpt-6.2-sol
    display_name: Sol
    context_window: 258000
    extra_kwargs:
      reasoning_effort: medium
  astra:
    provider: codex
    id: gpt-6.3-astra
    display_name: Astra
    context_window: 258000
    extra_kwargs:
      reasoning_effort: medium
  luna:
    provider: codex
    id: gpt-6-luna
    display_name: Luna
    context_window: 258000
    extra_kwargs:
      reasoning_effort: low

router:
  model: luna

defaults:
  thread_summary_model: luna
```

Use `258000` as the context window: it fits the Codex window of every model above, which is smaller than the OpenAI API window.
Set reasoning effort with `extra_kwargs.reasoning_effort`; GPT-6.2 Sol, GPT-6.3 Astra, GPT-6.1 Terra, and GPT-6 Luna accept `low`, `medium`, `high`, `xhigh`, and `max`.
Codex models ask for a reasoning summary (`auto`, as the Codex CLI does) unless `extra_kwargs.reasoning_summary` or `extra_kwargs.reasoning.summary` sets another, so a reply shows the model's reasoning while it thinks.
Codex clients also offer Ultra for Sol, Astra, and Terra, but Ultra's Codex-managed subagents are not available through MindRoom.
The provider supports text and image input with text output; transcription, text-to-speech, and realtime speech are not supported.
The adapter depends on the Codex CLI login format and backend, so a Codex CLI update can require a MindRoom update; use `provider: openai` for the public API contract and API billing.

### Separate work and personal Codex sign-ins

With `auth_scope: user`, set `extra_kwargs.connection` to a stable name of 1–32 lowercase letters, digits, or hyphens, starting with a letter or digit; `default` and `shared` are reserved.
Omitting it uses your existing unnamed sign-in; named connections use only OpenAI's official Codex endpoint, without a custom home, host, or API key.
Models with the same connection name share a sign-in for each person, even when their upstream IDs differ.

```yaml
models:
  default:
    provider: codex
    id: gpt-6.2-sol
    display_name: Sol (Work)
    extra_kwargs: {auth_scope: user, connection: work}
    fallbacks: [approved_api]
  personal_sol:
    provider: codex
    id: gpt-6.2-sol
    display_name: Sol (Personal)
    extra_kwargs: {auth_scope: user, connection: personal}
  approved_api:
    provider: openai
    id: gpt-6.2-sol
```

Connect both accounts in [Connections](https://docs.mindroom.chat/connections-portal/#model-accounts), then select the work or personal model through your usual agent, room, or thread model setting.
The work model can use `approved_api` only when configured as shown and allowed by [AI policy](https://docs.mindroom.chat/ai-policy/) and [budgets](https://docs.mindroom.chat/budgets/); that sends the conversation to the API and can incur charges.
The personal model has no fallback in this example.
Automatic fallback can use aliases on the selected named Codex connection, but cannot switch Codex connections or enter a named connection from an API model, even through another fallback model.
A dedicated [compaction model](https://docs.mindroom.chat/configuration/history/#agent-compaction-settings) also will not reuse the active turn's Codex connection if it belongs to a different slot.
[Idle compaction](https://docs.mindroom.chat/configuration/history/#idle-compaction) skips a scope with an explicit summary model on a different Codex connection, even if the active provider could run a warm summary.
For a named Codex summary model, list any approved API fallback in its fallback chain rather than relying on the active turn's model.
`budgets.fallback_model` cannot target a named connection.
When a named connection has a priced model, including a price inherited from an alias with the same provider and upstream model ID, keep the budget fallback and its chain off Codex.
Unpriced connections do not trigger budget substitution or require any changes to your existing budget fallback.
Connection names select sign-ins, not data boundaries: configure only destinations authorized to receive that conversation.

In MindRoom Chat, **Usage & Limits → My Codex accounts** shows up to seven days of reported MindRoom use per personal connection, even if you are not an administrator.
API-equivalent cost estimates what that reported use would cost at the configured API rates; it is not a bill, and attempts without recorded usage or prices can leave totals incomplete.
Quota readings update with Codex use and can include other Codex clients; reconnecting starts a new quota history but does not erase MindRoom usage for the connection.

### Stop Codex before continuing on paid credits

Set `extra_kwargs.require_included_usage: true` on every model alias for the named Codex connection you want to protect (a boolean, `false` by default).
This requires a named user sign-in on the official endpoint and no model fallbacks; priced protected models cannot use budget substitution either.
Leave `extra_kwargs.codex_home` unset on protected models: the guard uses the named sign-in from Connections, not a local Codex CLI login.
Config reloads apply this setting to new replies; an in-flight reply keeps its original allowance setting.
As with other provider option edits, changing this setting, even by adding an explicit `false`, can cause an AI tag allowlist to block the reply’s next request.
MindRoom checks included usage for the selected login and can reuse a verified result for up to 15 minutes while reported usage stays below 90% in every window.
During that window, Codex CLI or web use on the same ChatGPT account can consume the remaining allowance before MindRoom checks again.
Response headers can update or invalidate that result, but cannot authorize a send on their own.
Window resets, changed credentials, failed attempts, retries, and contradictory limits trigger a new check.
MindRoom does not send to Codex when included usage is exhausted or cannot be verified, even when the login has paid credits.
The check supports personal plans and fixed-seat Business plans that report an included Codex allowance; unknown and usage-based plans are not treated as permission.
If OpenAI reports additional limits, all must permit the request because MindRoom cannot reliably tell which applies to the chosen model.
The check does not change billing or reserve usage: a single large request or simultaneous requests can cross the limit before usage is reported.

### Use a paid API after verified Codex exhaustion

Set `extra_kwargs.paid_overflow` to a nonempty ordered list of distinct configured model aliases on a model protected by `require_included_usage`; omit it to stop when the subscription is exhausted.
Aliases must not name the guarded model itself or include an `@level` suffix; each uses its configured credentials.
If you select `codex_alias@level`, MindRoom uses `paid_alias@level` for each paid alias that supports that level, and the paid alias's own default otherwise.
If you select the bare Codex alias, Codex and each paid alias use their own defaults.
For example, this tries OpenRouter first, then direct OpenAI, then a second OpenRouter alias with its own credentials:

```yaml
extra_kwargs:
  auth_scope: user
  connection: work
  require_included_usage: true
  paid_overflow: [router_sol, direct_sol, router_sol_secondary]
```

Direct OpenAI aliases must use the same model ID as Codex (such as `gpt-5.6-sol`); OpenRouter aliases must prefix that ID with `openai/`.
Both routes must use their official endpoints without overriding the model or configuring fallback chains.
OpenRouter aliases can still set [provider preferences](https://docs.mindroom.chat/configuration/models/#openrouter-provider-routing) in the request body to choose among upstreams for that same model.
Legacy `openai`/`openrouter` mappings still load in direct-OpenAI-then-OpenRouter order; either route may be omitted.
Loading a legacy mapping does not rewrite the file, but a structured save can convert it to a list that older versions cannot read.
Keep a backup and restore the previous mapping or a compatible copy of the configuration before downgrading to a version that does not support lists.
MindRoom checks included usage anew before dispatching to Codex on a step eligible for paid overflow.
MindRoom uses a paid destination only when it verifies exhaustion of the primary included allowance before any Codex send, not when a sign-in or usage check fails.
MindRoom tries the next alias only after the preceding alias returns a clear HTTP 402/429 quota or rate-limit rejection or an HTTP 503 service-unavailable rejection.
If a retried model step still needs paid overflow, MindRoom resumes at the last paid alias it sent to, rather than restarting the list.
An opened stream, timeout, or uncertain upstream outcome blocks further aliases for that model step, even across retries.
Each paid destination must pass [AI policy](https://docs.mindroom.chat/ai-policy/) and [USD budget](https://docs.mindroom.chat/budgets/) checks before every send, including retries; a blocked route or one without credentials is not skipped.
With monthly budgets enabled, paid overflow is unavailable without a budget monitor, and capped users must wait for spend to be calculated for the current month and settings.
When a monthly or per-run USD cap applies, MindRoom blocks a paid route unless the cap's effective price table covers that provider and model ID; a price configured on another alias for the same provider and ID counts.
For a monthly cap, the effective price must also match between the reply's original configuration and the current configuration. If the rate was added or changed mid-reply, that reply cannot use the paid route.
Under a cap, every paid request must retain `stream: true` after any `extra_body` overrides. Chat Completions requests must also retain `stream_options.include_usage: true`.
OpenRouter can share the conversation with its chosen upstream provider even for an `openai/` model ID, so include those upstreams in your trust decision.
Paid overflow applies only to chat replies, not composer edits, conversation history or skill compaction, memory, summaries, routing, judgments, or knowledge tasks.
