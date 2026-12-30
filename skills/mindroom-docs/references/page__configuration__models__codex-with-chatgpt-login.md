> Models — Codex with ChatGPT login. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Codex Models with ChatGPT Login

Use `provider: codex` to call models through a ChatGPT sign-in instead of the billed OpenAI API.
`extra_kwargs.auth_scope` is `shared` by default: requests from users and agents using shared models consume the connected ChatGPT account's Codex plan limits.
Set it to `user` for [personal sign-ins in Connections](https://docs.mindroom.chat/connections-portal/#model-accounts).
Credential resolution for a personal alias never falls back to shared credentials; an explicitly configured [fallback alias](#fallback-models) uses its own configured credentials.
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
    fallbacks: [personal_sol, approved_api]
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
When the work model cannot serve a request, [model fallbacks](#fallback-models) can try the personal login, then the API, subject to [AI policy](https://docs.mindroom.chat/ai-policy/) and [monthly budgets](https://docs.mindroom.chat/budgets/).
Each alias uses its own configured login or credentials; the API can incur charges.
A dedicated [compaction model](https://docs.mindroom.chat/configuration/history/#agent-compaction-settings) also will not reuse the active turn's Codex connection if it belongs to a different slot.
[Idle compaction](https://docs.mindroom.chat/configuration/history/#idle-compaction) skips a scope with an explicit summary model on a different Codex connection, even if the active provider could run a warm summary.
For a named Codex summary model, configure any approved fallback login or provider explicitly in its `fallbacks` instead of relying on the active turn's model.
`budgets.fallback_model` and its chain cannot target a named Codex connection.
When a named connection has a priced model, including a price inherited from an alias with the same provider and upstream model ID, keep the budget fallback and its chain off Codex.
Unpriced connections do not trigger budget substitution on their own, but you must update any existing budget fallback chain that reaches a named Codex connection.
Connection names select sign-ins, not data boundaries: configure only destinations authorized to receive that conversation.

In MindRoom Chat, **Usage & Limits → My Codex accounts** shows up to seven days of reported MindRoom use per personal connection, even if you are not an administrator.
API-equivalent cost estimates what that reported use would cost at the configured API rates; it is not a bill, and attempts without recorded usage or prices can leave totals incomplete.
Quota readings update with Codex use and can include other Codex clients; reconnecting starts a new quota history but does not erase MindRoom usage for the connection.
Shared usage reports group Codex tokens and estimated costs that cannot be assigned to one account under **OpenAI Codex**, without exposing personal connections.

### Stop Codex before continuing on paid credits

Set `extra_kwargs.require_included_usage: true` on every model alias for the named Codex connection you want to protect (a boolean, `false` by default).
This requires a named user sign-in on the official endpoint.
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

If MindRoom verifies that the primary included allowance is exhausted, it can try the next alias in `fallbacks` without sending to that Codex login.
MindRoom tries cooling routes after non-cooling routes, in configured order except for routes demoted by a safeguard refusal earlier in the turn.
An exhausted route stays in cooldown until the earliest relevant reported reset, or for two minutes if there is no reset hint.
If another guarded request or a manual refresh in Connections verifies new allowance on the same login, the route can return to its usual priority sooner.
A manual refresh deduplicated without a live check does not restore priority.
Refreshing in Connections does not authorize a send: the usual allowance guard still applies.
If the allowance check returns `401 Unauthorized`, MindRoom tries to refresh the managed Codex login once and checks the allowance again before sending.
If the login needs to be reconnected or the fresh check still returns `401`, MindRoom raises `AuthenticationFailed`, which can trigger a configured fallback.
A temporary refresh outage is handled as provider unavailability and can also trigger a configured fallback.
HTTP `403`, HTTP `429` rate limits, spend-control denials, exhaustion of only an additional limit, and other unverified allowance results stop the request with `codex_included_usage_blocked` instead of triggering failover.
Leave `fallbacks` empty to stop on exhaustion rather than sending the conversation to another login or provider.

If upgrading from `extra_kwargs.paid_overflow`, remove that key and list any still-approved aliases in `models.<name>.fallbacks:`.
These aliases follow standard failover, AI policy, and monthly budget rules, not a separate paid-only eligibility check.
Configure prices for any API use you want monthly budgets to track; an unpriced API model can still bill you.
