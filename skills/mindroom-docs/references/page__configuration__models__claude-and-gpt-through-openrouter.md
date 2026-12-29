> Models — Claude and GPT through OpenRouter. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


## Claude Through OpenRouter

Use `provider: anthropic` with OpenRouter's Messages endpoint and set `context_window` to enable planning for Claude [native compaction](https://docs.mindroom.chat/configuration/history/#native-compaction).
MindRoom detects the same Claude capabilities from Anthropic's ID (`claude-opus-5-6`) and OpenRouter's slug (`anthropic/claude-opus-5.6`).
Set `base_url` to `https://openrouter.ai/api` without `/v1` because the Anthropic SDK appends it.
Always set a model-specific OpenRouter `api_key`; without it, MindRoom can send your shared Anthropic key to OpenRouter.
Any `ANTHROPIC_CUSTOM_HEADERS` are also sent to OpenRouter, even with a model-specific key.
Put OpenRouter routing fields (`provider`, `models`, and `fallbacks`) under `extra_kwargs.request_params.extra_body`.
Do not change an existing thread's OpenRouter `provider.order` or `provider.only` pin to an upstream that cannot read earlier signed thinking: OpenRouter returns HTTP 400 in that case, while unpinned requests stay on a compatible upstream.
This route uses the partner limits of 5 MiB per base64 image and 16 MB of inline media per request.
The default Chat Completions route on `provider: openrouter` keeps text compaction.

```yaml
models:
  openrouter_claude:
    provider: anthropic
    id: claude-opus-5-6
    context_window: 1000000
    extra_kwargs:
      base_url: https://openrouter.ai/api
      api_key: ${OPENROUTER_API_KEY}
```

## GPT Through OpenRouter Responses

Use `provider: openrouter` with `api: responses` to send requests to OpenRouter's Responses endpoint (`https://openrouter.ai/api/v1`).
MindRoom uses the shared OpenRouter credential, including `OPENROUTER_API_KEY` or `OPENROUTER_API_KEY_FILE`, unless you set a model-specific `api_key`.
Use an `openai/` GPT model ID (GPT-5.3 Codex, GPT-5.4, or GPT-6 and later) and set `context_window` to enable planning for [native compaction](https://docs.mindroom.chat/configuration/history/#native-compaction).
Omit `api` or set `api: chat_completions` to keep using Chat Completions and text compaction.

Existing configs with `provider: openai`, `api: responses`, and `extra_kwargs.base_url: https://openrouter.ai/api/v1` still work.
With that form, always set a model-specific OpenRouter key (for example, `api_key: ${OPENROUTER_API_KEY}`); otherwise MindRoom can send your shared OpenAI key to OpenRouter.
The OpenRouter-specific replay and storage behavior below applies only at OpenRouter's endpoint, not at a custom proxy URL.

OpenRouter rejects `store: true` on this endpoint, so MindRoom sends `store: false` unless you set `store` yourself.
OpenRouter binds encrypted compaction checkpoints and encrypted reasoning to the upstream provider that created them (for example OpenAI, Azure, or Amazon Bedrock).
OpenRouter's routing answers HTTP 400 when the request's `provider` preferences exclude the upstream that created earlier encrypted items, and HTTP 429 while that upstream is rate-limited.
After such a 400, or a 429 that outlasts the transient retries, MindRoom drops the encrypted state once and resends the full history with the same `provider` preferences, and the upstream that answers may compact it again.
A transient failure of that resend is retried only as often as the request has transient retries left.
On a very long thread whose full stored history exceeds the context window, you may need `/compact` after an upstream switch.
To restrict routing to one provider at the cost of failover, set `provider: {only: [openai]}` under `extra_kwargs.request_params.extra_body` (`order` with `allow_fallbacks: false` can still admit other providers). One provider slug can still match several of that provider's endpoints.
Model-rerouting fields (`models`, `model`, `route`, `preset`, or `@preset/` model IDs) turn native compaction off.

```yaml
models:
  sol_native:
    provider: openrouter
    api: responses
    id: openai/gpt-6.2-sol
    context_window: 1050000
    extra_kwargs:
      reasoning_effort: low
      # Optional: restrict routing to one provider at the cost of failover
      # request_params:
      #   extra_body:
      #     provider:
      #       only: [openai]
```
