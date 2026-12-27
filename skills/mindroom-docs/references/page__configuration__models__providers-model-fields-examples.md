> Models — Providers, model fields & examples. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`

# Model Configuration

The `models` section names the AI providers and model IDs that agents, teams, and the router use.
This page covers model fields, provider credentials, provider-specific setup, request tuning, and switching models from chat.
The same model can have different IDs on different providers; check the [OpenAI](https://developers.openai.com/api/docs/models), [Claude](https://platform.claude.com/docs/en/models/overview), [Gemini](https://ai.google.dev/gemini-api/docs/models), [OpenRouter](https://openrouter.ai/api/v1/models), and [TrustedRouter](https://trustedrouter.com/models?utm_source=mindroom) catalogs.

## Supported Providers

- `anthropic` - Claude models (Anthropic)
- `bedrock_claude` - Anthropic Claude models on Amazon Bedrock
- `azure` - OpenAI models through Azure OpenAI deployments
- `openai` - GPT models and OpenAI-compatible endpoints
- `codex` or `openai_codex` - OpenAI models available through a ChatGPT sign-in for Codex
- `kimi` or `kimi_code` - Kimi models available through a local Kimi Code CLI login
- `claude_code` - Claude models on your own Claude subscription, through a local Claude Code sign-in
- `github_copilot` or `copilot` - models available to a GitHub Copilot account
- `google` or `gemini` - Google Gemini models
- `vertexai_claude` - Anthropic Claude models on Google Vertex AI
- `ollama` - Local models via Ollama
- `llama_cpp` - Local models through an OpenAI-compatible llama.cpp server
- `groq` - Groq-hosted models (fast inference)
- `openrouter` - OpenRouter-hosted models (access to many providers)
- `trustedrouter` - TrustedRouter-hosted models (access to many providers)
- `cerebras` - Cerebras-hosted models
- `deepseek` - DeepSeek models
- `zai` - Z.ai GLM models
- `synthetic` - Built-in Lorem Ipsum model for local conversations and load generation

Letter case, surrounding spaces, and `-` versus `_` do not matter, so `Llama-CPP` means `llama_cpp`.
A `provider` value that does not match one of these fails config load with an error that names the model and lists these values, even when no agent uses that model.
Config load and `mindroom config validate` also fail, naming each reference, when an agent, a team, or the router (including the implicit `default` an entity without a `model` uses), a `room_models` or `room_thread_summary_models` entry, `defaults.thread_summary_model`, `defaults.composer_edit_model`, or `voice.intelligence.model` while voice is enabled names a model that `models` does not define.

To generate a starter config for one provider, use `mindroom config init --provider <preset>` (see [Getting Started](https://docs.mindroom.chat/getting-started/)).
The [macOS app's local model setup](https://docs.mindroom.chat/installation/macos-app/#local-ai-models) downloads and runs models with one click, with hardware recommendations including Qwen3.8 27B when memory permits.

For MindRoom Chat's composer edits, set `defaults.composer_edit_model` to a model name or `name@level` to choose which model receives the draft text, surrounding draft context, and any rewrite instruction.
The setting is optional and defaults to `null`, which uses `default` if configured; composer edits follow the `chat` [AI policy](https://docs.mindroom.chat/ai-policy/).
Composer edits count toward the signed-in user's [budget](https://docs.mindroom.chat/budgets/); at the cap they use the configured budget fallback.

## Model Config Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `provider` | Yes | - | The AI provider (see supported providers above) |
| `id` | Yes | - | Model ID specific to the provider; for Azure OpenAI, the deployment name |
| `tags` | No | `[]` | List of [AI policy tags](https://docs.mindroom.chat/ai-policy/#tagging-destinations) for this destination |
| `display_name` | No | `null` | Friendly model name shown in clients |
| `icon` | No | `null` | Image path relative to the config file's directory, or a Matrix `mxc://` URI |
| `api` | No | `null` | `responses` or `chat_completions` for `openai` and `openrouter`; unset selects automatically for `openai` and uses Chat Completions for `openrouter` (see [OpenAI API Models](#openai-api-models)) |
| `host` | No | `null` | Host URL for self-hosted models (e.g., Ollama) |
| `api_key` | No | `null` | Model-specific API key used instead of the provider's shared key; equivalent to `extra_kwargs.api_key` |
| `extra_kwargs` | No | `null` | Additional provider-specific parameters (see [Extra Kwargs](#extra-kwargs)) |
| `context_window` | No | `null` | Provider context window in tokens, at least 1; budgets history replay and compaction (see [Context Window](https://docs.mindroom.chat/configuration/history/#context-window)); a `compaction.model` needs its own value |
| `pricing` | No | `null` | Finite nonnegative prices in USD per million tokens for [Budgets](https://docs.mindroom.chat/budgets/) and [reply costs](https://docs.mindroom.chat/usage/#reply-cost): `input` and `output` (both required), plus `cache_read` and `cache_write`, which default to the `input` price; set `cache_write` for Claude models, whose cache writes cost more than input; optional [`tiers`](#long-context-pricing) set long-context rates |
| `stream_idle_timeout_seconds` | No | `null` | Seconds a streamed request may go without a provider event before it counts as stalled, at least 0; `0` disables the limit (see [Stalled Streams](#stalled-streams)) |
| `reasoning` | No | `null` | Reasoning levels the model offers: `levels` (non-empty, no repeats) and `default` (one of `levels`), each one of `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (see [Reasoning Levels](#reasoning-levels)) |
| `fallbacks` | No | `[]` | Other model names under `models:`, in order, to answer with when this model's provider cannot serve a request; no repeats, no self-reference, no cycles (see [Fallback Models](#fallback-models)) |

The mapping key, such as `default` below, is the stable name agents, teams, the router, and commands use.
It may contain only letters, digits, `:`, `_`, and `-`, so a key such as `gpt-6.2` fails config load; name it `gpt-6-2` instead and set `display_name` to show the dotted name.
`display_name` and `icon` only change how clients show the model and are never sent to the provider:

```yaml
models:
  default:
    provider: openai
    id: gpt-6.3-astra
    display_name: Quick helper
    icon: icons/helper.png
```

A local `icon` must be a PNG, JPEG, WebP, or GIF image of at most 1 MiB inside the config file's directory; absolute paths fail validation.
A missing, unreadable, unsupported, or out-of-directory image falls back to the client's provider icon and does not prevent startup.
External image URLs are not fetched.
Blank `display_name` or `icon` values count as unset.

### Long-context pricing

Set `pricing.tiers` if the provider changes prices above a prompt length. For example:

```yaml
pricing:
  input: 2
  output: 8
  cache_read: 0.2
  cache_write: 2.5
  tiers:
    - above_input_tokens: 100000
      input: 4
      output: 12
      cache_read: 0.4
      cache_write: 5
```

Thresholds must be unique positive integers and may be listed in any order. Prompt tokens include cache reads and writes. At exactly `100000` tokens the request still uses base rates; at `100001` it uses the tier rates for the **whole request**, including output. With multiple tiers, the highest threshold exceeded wins.
Each tier sets `input` and `output` and must explicitly set any cache rate that the base prices specify. Other omitted cache rates default to that tier's input price.
The model choices shown by `run_subagent` and `workflow_write` include these thresholds and rates.

## Configuration Examples

```yaml
models:
  # Anthropic Claude
  sonnet:
    provider: anthropic
    id: claude-sonnet-5-6
    context_window: 1000000

  haiku:
    provider: anthropic
    id: claude-haiku-5-5
    context_window: 200000

  # OpenAI
  gpt:
    provider: openai
    id: gpt-6.3-astra
    context_window: 1050000

  # Google Gemini (both 'google' and 'gemini' work as provider names)
  gemini:
    provider: google
    id: gemini-helium
    context_window: 1048576

  # Anthropic Claude on Vertex AI
  vertex_claude:
    provider: vertexai_claude
    id: claude-sonnet-5-6
    extra_kwargs:
      project_id: your-gcp-project
      region: global

  # Local via Ollama (see Ollama Context Size)
  local:
    provider: ollama
    id: qwen3.8:27b
    context_window: 32768
    host: http://localhost:11434
    extra_kwargs:
      options:
        num_ctx: 32768

  # OpenRouter (access to many model providers)
  openrouter:
    provider: openrouter
    id: anthropic/claude-sonnet-5.6

  # TrustedRouter (access to many model providers)
  trustedrouter:
    provider: trustedrouter
    id: anthropic/claude-sonnet-5.6

  # Groq (fast inference; Qwen3.8 is a preview model)
  groq:
    provider: groq
    id: qwen/qwen3.8-27b
    context_window: 131042

  # Cerebras (65,536 tokens on the free tier; paid plans support 131,072)
  cerebras:
    provider: cerebras
    id: qwen-3.8-27b
    context_window: 65536

  # DeepSeek
  deepseek:
    provider: deepseek
    id: deepseek-v4-pro
    context_window: 1048576

  # Z.ai GLM Coding Plan (OpenAI Chat Completions endpoint)
  glm:
    provider: zai
    id: glm-5.4
    context_window: 1048576
    stream_idle_timeout_seconds: 300  # hosted service behind a custom endpoint; see Stalled Streams
    extra_kwargs:
      base_url: https://api.z.ai/api/coding/paas/v4

  # Custom OpenAI-compatible endpoint (e.g., vLLM, llama.cpp server)
  custom:
    provider: openai
    id: my-model
    extra_kwargs:
      base_url: http://localhost:8080/v1
```

MindRoom's own model clients, except `google`, `ollama`, and `synthetic`, verify an HTTPS endpoint's certificate against the operating system's trust store, as do downloads of media that tools return as URLs, OpenAI embeddings, avatar generation, and the OpenAI speech requests of voice calls and outgoing voice messages, so a private CA installed in that store is trusted.
Setting `SSL_CERT_FILE` or `SSL_CERT_DIR` in the process environment replaces that store, so the file or directory must hold the public CAs too, for example the system CA bundle with the private CA appended.
An `SSL_CERT_DIR` must be a hashed directory, as `c_rehash` or `openssl rehash` creates.

If the primary runtime uses an outbound proxy for media downloads, configure that proxy to refuse private and other non-public addresses.
MindRoom checks each destination before passing its hostname to the proxy, but the proxy resolves it again when connecting.

Azure, Bedrock, Codex, and Kimi examples are in their own sections below.
Claude Fable 5.2 uses `claude-fable-5-2` on Anthropic and Vertex AI and `anthropic/claude-fable-5.2` on `provider: openrouter`.
Claude Opus 5.6 and Sonnet 5.6 use `claude-opus-5-6` and `claude-sonnet-5-6` on Anthropic and Vertex AI and `anthropic/claude-opus-5.6` and `anthropic/claude-sonnet-5.6` on `provider: openrouter`; [Claude through OpenRouter's Messages endpoint](#claude-through-openrouter) uses the Anthropic IDs.
[Amazon Bedrock Claude](#amazon-bedrock-claude) uses `anthropic.claude-fable-5-1`, `anthropic.claude-opus-5-5`, and `anthropic.claude-sonnet-5-5`.
For the direct DeepSeek API, use `deepseek-flash` for V4.1 Flash or `deepseek-v4-pro` for Pro; the older `deepseek-v4-flash` name is a [temporary compatibility route to V4.1 Flash](https://api-docs.deepseek.com/updates/#date-2026-09-10).
OpenRouter serves the current V4.1 Flash release as `deepseek/deepseek-v4.1-flash-1017`.
[GLM 5.4](https://docs.z.ai/guides/llm/glm-5.4) is available through the GLM Coding Plan endpoint shown above.
The [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B) and each hosting provider document their own context limits.

### Claude 5.6, Fable, and Mythos Limits

Opus and Sonnet (5.5 and 5.6) and Fable and Mythos (5.1 and 5.2) follow the same [tool-choice rules](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide): `auto` and `none` are allowed, while forcing `any` or a named tool returns an error.
They reject `thinking: {type: disabled}` and manual `budget_tokens`; lower effort with `extra_kwargs.output_config: {effort: low}` instead.
Opus 5.6 and Sonnet 5.6 always use adaptive thinking, so remove `extra_kwargs.thinking: {type: between_tools}` when switching from Sonnet 5.5.
With adaptive thinking, the notes these models write between tool calls are hidden, so responses show tool traces without that narration; Sonnet 5.5's `between_tools` setting returns those notes as text.
These models and Haiku 5.5 reuse their reasoning from an earlier turn only while everything sent before it is unchanged, so after a change they answer without it instead of failing, most often because the date or other content of the system prompt has changed, or a compaction or replay limit rewrote earlier turns.
With Sonnet 5.5's `between_tools`, or on `bedrock_claude` with any of these models but Mythos 5.1, earlier turns' reasoning is never sent, while the current turn's reasoning between tool calls always is; Haiku 5.5 with `thinking: {type: disabled}` writes no reasoning to send.
A reply that resumes after a tool approval keeps its reasoning, unless its history was trimmed to fit the context window or another reply or a compaction ran in the conversation while it waited; then it answers without that reasoning, and with `between_tools` or on `bedrock_claude`, an account created on or after August 31, 2026 can get a 400 error ``Invalid `signature` in `thinking` block`` on that resume.
