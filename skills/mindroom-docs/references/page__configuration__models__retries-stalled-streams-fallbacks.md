> Models — Retries, stalled streams & fallbacks. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Retries

MindRoom retries a model request that fails with a rate limit, an overload, a server error (any 5xx status, a CDN's origin timeout included), a request timeout, a conflict (409), or a dropped connection up to four times, as long as nothing was streamed yet and no provider-hosted tool had started.
Before each retry it waits as long as the provider's `Retry-After` or Azure's `retry-after-ms` header asks, when that is at most a minute, and otherwise a delay that doubles with each retry.
SDK retry settings in `client_params`, such as `max_retries` or Gemini's `http_options.retry_options`, have no effect; the Gemini SDK still resends on its own after a dropped connection and during a file upload's transfer.
A request that still fails ends the turn, if no eligible fallback answers, with "⏱️ Rate limit reached — <model> hit <provider>'s rate limit. Try again shortly." for a rate limit, "⏰ Network error or timeout — The model request failed with a network error or timeout. If this keeps happening, check the MindRoom host's internet connection." when a network error or timeout interrupts the request (a timeout, DNS failure, or refused or dropped connection), or "⚠️ <provider> unavailable — <model> could not complete the reply. Try again shortly." (with the HTTP 5xx status code when known) otherwise.
A request larger than the account's tokens-per-minute limit, which OpenAI rejects as "Request too large", is not retried, since only a smaller request can pass; if no eligible fallback answers, it ends the turn with "⚠️ Request too large for rate limit — This request exceeded the account's tokens-per-minute limit. Compact the thread or start a new one."
A request that OpenAI, Anthropic, Gemini, or Moonshot refuses because the account has no credit left or reached its monthly spend or usage limit, that Z.ai refuses because the account has no balance or its plan or package expired, or that OpenRouter refuses because the key reached its credit limit is not retried either.
Neither a proxy's HTTP `400` budget refusal nor an HTTP `402 Payment Required` response is retried.
If no eligible fallback answers, the turn ends with "💳 Account quota reached — <provider> rejected this request because the account's quota or credits are exhausted. Add credit, renew the plan, or raise the spending limit, then try again."
The reply may also include redacted provider details, such as which spending budget was exhausted.
The `agent_error` log line records the redacted error `repr` and carries `error_code` `quota_exhausted`.

## Stalled Streams

A provider sometimes accepts a streamed request and then sends nothing more, which would leave the agent busy and queue every follow-up message behind it.
MindRoom ends a streamed request when the provider sends no event for `stream_idle_timeout_seconds`.
If nothing was streamed yet, MindRoom sends the request once more, unless a provider-hosted tool such as web search or code execution had started, since resending would run that tool again.
A second silent attempt, or a stall after text appeared or such a tool started, ends the turn with "⚠️ <model> stopped responding — <provider> sent no data for <duration>."
The limit measures the gap between provider events, so long replies and slow tool calls are unaffected.
It applies to every model request, also when `defaults.enable_streaming` is off, except compaction summaries, which their own [`timeout_seconds`](https://docs.mindroom.chat/configuration/history/#agent-compaction-settings) bounds.

By default the limit is 300 seconds for hosted providers on their built-in endpoint.
Local servers can stay silent for minutes while a request waits in a queue or a model loads, so `ollama`, `llama_cpp`, and any model with a configured endpoint get no limit unless you set one.
A configured endpoint is a `base_url` anywhere in `extra_kwargs` (such as `extra_kwargs.base_url` or `extra_kwargs.client_params.base_url`) or one read from `OPENAI_BASE_URL`, `GROQ_BASE_URL`, `CEREBRAS_BASE_URL`, `ANTHROPIC_BASE_URL`, or `ANTHROPIC_VERTEX_BASE_URL`.
Set the limit explicitly for a hosted service behind a custom endpoint, such as OrcaRouter or the Z.ai coding endpoint.
Endpoint variables that only a provider SDK reads, such as `GOOGLE_GEMINI_BASE_URL`, are not detected; set `0` when one points at a local server.
For a local model, pick a value above its slowest queue wait plus model load; set `0` to turn the limit off for a hosted model:

```yaml
models:
  local:
    provider: openai
    id: unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
    extra_kwargs:
      base_url: http://localhost:8080/v1
    stream_idle_timeout_seconds: 1800  # longest wait for a queued request plus model load
  deep_thinker:
    provider: openrouter
    id: openai/gpt-6.3-astra
    stream_idle_timeout_seconds: 0  # never cut off long silent reasoning
```

## Fallback Models

`fallbacks` lets a reply continue on another model, with any provider, when its own model's provider cannot serve it right now:

```yaml
models:
  opus:
    provider: claude_code
    id: claude-opus-5-6
    fallbacks: [sol, bedrock-opus]  # tried in this order
  sol:
    provider: codex
    id: gpt-6.2-sol
  bedrock-opus:
    provider: bedrock_claude
    id: anthropic.claude-opus-5-5
```

A request moves to the next model when its provider reports a reached quota, credit, or usage limit (such as a Claude subscription or Codex plan limit), stays rate limited or unavailable after its automatic retries, has no working sign-in or key, or refuses under the model's safeguards.
It never moves on an invalid request, context-window overflow, an enterprise data loss prevention block, or a reply the user stopped.
A request never switches models after visible answer text or side-effecting provider tool work. A safeguard refusal can still switch after the model proposes a local tool call: local tools only run when the turn completes.
Thinking can stream live before a switch; the unfinished thinking is cleared, and earlier tool steps are kept.
A safeguard refusal does not trigger a retry on the same model within that request and never puts the model on global cooldown.
On later steps of the same turn, MindRoom tries models that haven't refused first and keeps the refusing models as a last resort, with models on cooldown still tried last.
A fallback that has `fallbacks` of its own tries them right after itself, and when every model fails the reply reports the last model's error.
The exception is a safeguard refusal followed only by Codex models that were not tried because their included usage is exhausted: the reply then reports the refusal.
When a provider says when its limit resets, as Codex and Claude subscriptions do, MindRoom tries that model last until then; an uncommitted unavailability failure without a reset time also moves that model last for 2 minutes.
Verified Codex exhaustion before a request is sent is an exception: MindRoom caps its cooldown at 15 minutes to check for an early reset, or uses two minutes if there is no reset hint.
If MindRoom stops a stream because the model is repeating itself, the current request can still switch models before any output has been committed, but the next request can try the same model immediately.
A reply at `name@level` runs each fallback at that level when the fallback lists it, and at the fallback's default level otherwise.
A fallback whose `context_window` is too small for the conversation is skipped, so give fallbacks at least the first model's window.
A finished reply answered by a fallback shows the answering model, names the model it stood in for as `fallback_from` in its run metadata, and counts usage and cost under the model that billed them.
For a user at their [budget cap](https://docs.mindroom.chat/budgets/#over-budget-replies), fallback chains skip priced models other than `budgets.fallback_model`.
