---
icon: lucide/cpu
---

# Model Configuration

The `models` section names the AI providers and model IDs that agents, teams, and the router use.
This page covers model fields, provider credentials, provider-specific setup, request tuning, and switching models from chat.
The same model can have different IDs on different providers; check the [OpenAI](https://developers.openai.com/api/docs/models), [Claude](https://platform.claude.com/docs/en/models/overview), [Gemini](https://ai.google.dev/gemini-api/docs/models), and [OpenRouter](https://openrouter.ai/api/v1/models) catalogs.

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
- `cerebras` - Cerebras-hosted models
- `deepseek` - DeepSeek models
- `zai` - Z.ai GLM models
- `synthetic` - Built-in Lorem Ipsum model for local conversations and load generation

Letter case, surrounding spaces, and `-` versus `_` do not matter, so `Llama-CPP` means `llama_cpp`.
A `provider` value that does not match one of these fails config load with an error that names the model and lists these values, even when no agent uses that model.
Config load and `mindroom config validate` also fail, naming each reference, when an agent, a team, or the router (including the implicit `default` an entity without a `model` uses), a `room_models` or `room_thread_summary_models` entry, `defaults.thread_summary_model`, `defaults.composer_edit_model`, or `voice.intelligence.model` while voice is enabled names a model that `models` does not define.

To generate a starter config for one provider, use `mindroom config init --provider <preset>` (see [Getting Started](../getting-started.md)).
The [macOS app's local model setup](../installation/macos-app.md#local-ai-models) downloads and runs models with one click, with hardware recommendations including Qwen3.8 27B when memory permits.

For MindRoom Chat's composer edits, set `defaults.composer_edit_model` to a model name or `name@level` to choose which model receives the draft text, surrounding draft context, and any rewrite instruction.
The setting is optional and defaults to `null`, which uses `default` if configured; composer edits follow the `chat` [AI policy](../ai-policy.md).
Composer edits count toward the signed-in user's [budget](../budgets.md); at the cap they use the configured budget fallback.

## Model Config Fields

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `provider` | Yes | - | The AI provider (see supported providers above) |
| `id` | Yes | - | Model ID specific to the provider; for Azure OpenAI, the deployment name |
| `tags` | No | `[]` | List of [AI policy tags](../ai-policy.md#tagging-destinations) for this destination |
| `display_name` | No | `null` | Friendly model name shown in clients |
| `icon` | No | `null` | Image path relative to the config file's directory, or a Matrix `mxc://` URI |
| `api` | No | `null` | `responses` or `chat_completions` for `openai` and `openrouter`; unset selects automatically for `openai` and uses Chat Completions for `openrouter` (see [OpenAI API Models](#openai-api-models)) |
| `host` | No | `null` | Host URL for self-hosted models (e.g., Ollama) |
| `api_key` | No | `null` | Model-specific API key used instead of the provider's shared key; equivalent to `extra_kwargs.api_key` |
| `extra_kwargs` | No | `null` | Additional provider-specific parameters (see [Extra Kwargs](#extra-kwargs)) |
| `context_window` | No | `null` | Provider context window in tokens, at least 1; budgets history replay and compaction (see [Context Window](history.md#context-window)); a `compaction.model` needs its own value |
| `pricing` | No | `null` | Finite nonnegative prices in USD per million tokens for [Budgets](../budgets.md) and [reply costs](../usage.md#reply-cost): `input` and `output` (both required), plus `cache_read` and `cache_write`, which default to the `input` price; set `cache_write` for Claude models, whose cache writes cost more than input; optional [`tiers`](#long-context-pricing) set long-context rates |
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

## Environment Variables

Provider credentials come from environment variables, stored credentials, CLI logins, or a model-specific key.
A model uses the key saved for it in the dashboard's **Models** editor first, then `api_key` or `extra_kwargs.api_key` from its config, then the provider's shared key from the environment or credential store.
A key in `extra_kwargs.client_params.api_key` reaches the provider's API client over all of these, so that model never needs the shared key.
Setting both `api_key` and `extra_kwargs.api_key` is a validation error, and a blank key counts as unset.
A model key written as `${NAME}`, such as `api_key: ${OPENROUTER_TEAM_API_KEY}`, is read from that environment variable (or `NAME_FILE`), so two models of one provider can use different accounts while the keys stay out of `config.yaml`; the whole value must be the reference.
When the variable is unset and that key is the one the model uses, `mindroom config validate` and `mindroom doctor` name it and replies fail with an error naming it; a key saved in the dashboard that overrides it prevents both.
A model that authenticates another way (`auth_token` for `anthropic`, `azure_ad_token` or `azure_ad_token_provider` for `azure`, or Vertex AI for `google` and `gemini`) never receives the shared key.
Unnamed `codex` models and `kimi`, `claude_code`, `bedrock_claude`, `vertexai_claude`, and `synthetic` models authenticate without an API key and ignore a configured one.
[Named Codex connections](#separate-work-and-personal-codex-sign-ins) reject a configured API key.

Shared API keys are read from these variables:

```bash
ANTHROPIC_API_KEY=sk-ant-...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
# Optional, only when overriding the default Azure OpenAI API version:
# AZURE_OPENAI_API_VERSION=2024-10-21
# Optional Azure deployment for the client:
# AZURE_OPENAI_DEPLOYMENT=...
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
GROQ_API_KEY=...
OPENROUTER_API_KEY=...
CEREBRAS_API_KEY=...
DEEPSEEK_API_KEY=...
ZAI_API_KEY=...
```

For Amazon Bedrock Claude, use standard AWS credential resolution:

```bash
AWS_REGION=us-east-1          # or AWS_DEFAULT_REGION; either one exported in the process environment wins over the .env
# Optional static credentials:
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_SESSION_TOKEN=...
# Optional local profile instead:
AWS_PROFILE=...
```

Without static credentials or a profile, Bedrock uses the runtime IAM role.

For Ollama, you can also set:

```bash
OLLAMA_HOST=http://localhost:11434
# Optional key for a server that requires one, sent by models that configure no api_key:
# OLLAMA_API_KEY=...
```

For Vertex AI Claude, set these instead of an API key:

```bash
ANTHROPIC_VERTEX_PROJECT_ID=your-gcp-project
CLOUD_ML_REGION=global
# Optional custom Vertex AI endpoint:
# ANTHROPIC_VERTEX_BASE_URL=https://...
```

For `claude-sonnet-5-6`, use the [global endpoint or a supported multi-region endpoint](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed#global-multi-region-and-regional-endpoints), with `region` / `CLOUD_ML_REGION` set to `global`, `us`, or `eu`.
Authenticate with `gcloud auth application-default login` or set `GOOGLE_APPLICATION_CREDENTIALS` to a service account key file.

For Gemini on Vertex AI (`provider: google` with `extra_kwargs.vertexai: true`), authenticate the same way and set `GOOGLE_CLOUD_PROJECT` and `GOOGLE_CLOUD_LOCATION`, or pass `extra_kwargs.project_id` and `extra_kwargs.location`.
Setting `GOOGLE_GENAI_USE_VERTEXAI=true` moves every `google` and `gemini` model to Vertex AI unless the model chooses its route itself: `extra_kwargs.client_params.enterprise`, then `extra_kwargs.client_params.vertexai`, then `extra_kwargs.vertexai`, set to `true` or `false`, wins over the variable.
`GOOGLE_GENAI_USE_ENTERPRISE` selects nothing.

`OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` are described in [Configuration — Model Providers](index.md#model-providers).

### File-based Secrets

For container environments (Kubernetes, Docker Swarm), supported API-key and secret variables can also use a `_FILE` suffix:

```bash
# Instead of setting the key directly:
ANTHROPIC_API_KEY=sk-ant-...

# Point to a file containing the key:
ANTHROPIC_API_KEY_FILE=/run/secrets/anthropic-api-key
```

This works for every model provider key and every endpoint, project, region, Azure, and CLI login home variable MindRoom reads for model providers, every variable a tool's settings read, `TYPESAFE_API_KEY`, and the variables a skill's `requires.env` names (e.g., `OPENAI_API_KEY_FILE`, `GOOGLE_API_KEY_FILE`, `TAVILY_API_KEY_FILE`).
The plain variable wins when the process environment or the `.env` beside `config.yaml` [sets it](index.md#environment-variables).

## OpenAI API Models

Set `api: responses` or `api: chat_completions` on an `openai` or `openrouter` model to choose its API.
When `api` is unset, GPT 5.4 and newer on the first-party OpenAI endpoint use Responses. Other `openai` models and all `openrouter` models default to Chat Completions.
The endpoint must support the selected API.

```yaml
models:
  astra:
    provider: openai
    id: gpt-6.3-astra
    api: responses
    extra_kwargs:
      base_url: http://localhost:4000/v1
      reasoning_effort: high
```

[GPT-6.3 Astra, GPT-6.2 Sol, and GPT-6.1 Terra require Responses for function calling](https://developers.openai.com/api/docs/guides/deployment-checklist#choose-a-model-for-the-workload), and GPT-6 Luna supports function calling in Chat Completions only with `reasoning_effort: none`.
Through a proxy or custom alias, set `api: responses` for GPT-6 models, or tool calls on Astra, Sol, Terra, and Luna fail at their default reasoning effort.
Set `extra_kwargs.reasoning_effort` or `extra_kwargs.reasoning` only when you want to customize reasoning.
A reply shows the model's reasoning while it thinks only when the model requests a reasoning summary, with `extra_kwargs.reasoning_summary: auto` or `extra_kwargs.reasoning: {summary: auto}`.
An unverified OpenAI organization then gets `Your organization must be verified to generate reasoning summaries`; verify the organization or remove the setting.
Selecting Responses keeps any `extra_kwargs.store: false` setting.
How `api` affects tool search is described in [Native Server-Side Tool Search](../tools/dynamic-tools.md#native-server-side-tool-search).

## OrcaRouter via the OpenAI-Compatible Endpoint

[OrcaRouter](https://docs.orcarouter.ai/introduction) works through the `openai` provider with its endpoint and an OrcaRouter API key:

```yaml
models:
  orcarouter:
    provider: openai
    id: orcarouter/auto
    api: chat_completions
    stream_idle_timeout_seconds: 300  # hosted service behind a custom endpoint; see Stalled Streams
    extra_kwargs:
      base_url: https://api.orcarouter.ai/v1
      api_key: your-orcarouter-api-key
```

`orcarouter/auto` lets OrcaRouter choose a model per request; replace it with an ID from its [catalog](https://docs.orcarouter.ai/getting-started/models) to pin one.
Set an agent's `model: orcarouter`, or select it for a thread with `!model orcarouter`.
To keep the key out of YAML, omit `extra_kwargs.api_key` and save the key in this model's **API Key** field in the dashboard's **Models** editor, so OrcaRouter and direct OpenAI models use separate keys.
`ORCAROUTER_API_KEY` is not read automatically.

## Nodecode via the OpenAI-Compatible Endpoint

[Nodecode](https://nodecode.ai/docs/cyber) works through the `openai` provider with its endpoint and a Nodecode API key (`sk-nc-...` from [API Keys](https://nodecode.ai/account/keys)):

```yaml
models:
  nodecode:
    provider: openai
    id: nodecode-cyber-v1
    api: chat_completions
    stream_idle_timeout_seconds: 300  # hosted service behind a custom endpoint; see Stalled Streams
    extra_kwargs:
      base_url: https://api.nodecode.ai/v1
      api_key: ${NODECODE_API_KEY}
```

`nodecode-cyber-v1` also works with `api: responses`.
Set an agent's `model: nodecode`, or select it for a thread with `!model nodecode`.
Save `NODECODE_API_KEY` in the environment or `.env`, or omit `extra_kwargs.api_key` and save the key in this model's **API Key** field in the dashboard's **Models** editor, so Nodecode and direct OpenAI models use separate keys.

## AI API (aiapi.network) via the OpenAI-Compatible Endpoint

[AI API (aiapi.network)](https://docs.aiapi.network/quickstart) works through the `openai` provider with its endpoint and an AI API key (create one under [Keys](https://aiapi.network/keys)):

```yaml
models:
  aiapi:
    provider: openai
    id: deepseek-v4.1-flash
    api: chat_completions
    stream_idle_timeout_seconds: 300  # hosted service behind a custom endpoint; see Stalled Streams
    extra_kwargs:
      base_url: https://api.aiapi.network/v1
      api_key: ${AI_API_KEY}
```

Keep `api: chat_completions`, and replace `deepseek-v4.1-flash` with an ID from the [model list](https://aiapi.network/models/text) to use another model.
Set an agent's `model: aiapi`, or select it for a thread with `!model aiapi`.
Save `AI_API_KEY` in the environment or `.env`, or omit `extra_kwargs.api_key` and save the key in this model's **API Key** field in the dashboard's **Models** editor, so AI API and direct OpenAI models use separate keys.
Always set one of these two; without a key for this model, MindRoom sends your shared OpenAI key to AI API.

## Codex Models with ChatGPT Login

Use `provider: codex` to call models through a ChatGPT sign-in instead of the billed OpenAI API.
`extra_kwargs.auth_scope` is `shared` by default: requests from users and agents using shared models consume the connected ChatGPT account's Codex plan limits.
Set it to `user` for [personal sign-ins in Connections](../connections-portal.md#model-accounts).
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
`mindroom config init --provider codex` generates this config (see [CLI](../cli.md)):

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

Connect both accounts in [Connections](../connections-portal.md#model-accounts), then select the work or personal model through your usual agent, room, or thread model setting.
When the work model cannot serve a request, [model fallbacks](#fallback-models) can try the personal login, then the API, subject to [AI policy](../ai-policy.md) and [monthly budgets](../budgets.md).
Each alias uses its own configured login or credentials; the API can incur charges.
A dedicated [compaction model](history.md#agent-compaction-settings) also will not reuse the active turn's Codex connection if it belongs to a different slot.
[Idle compaction](history.md#idle-compaction) skips a scope with an explicit summary model on a different Codex connection, even if the active provider could run a warm summary.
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

## Kimi Models with Kimi Code Login

Use `provider: kimi` to call Kimi models through an authenticated local Kimi Code CLI session (Kimi Code subscription) instead of the billed Moonshot API.
Run `kimi` and `/login` first so `~/.kimi-code/credentials/kimi-code.json` contains OAuth tokens; MindRoom refreshes the access token as needed and calls `https://api.kimi.com/coding/v1`.

| Model | Model ID | Best fit |
|-------|----------|----------|
| Kimi K3.1 Pro | `k3.1-pro` | Flagship reasoning, long-horizon coding, and agent work with up to a 1M-token context; the starter default |
| Kimi K3.1 Pro Highspeed | `k3.1-pro-highspeed` | K3.1 Pro at about 2-3x the speed and twice the quota use, on Pro (legacy Allegretto) and higher |
| Kimi K3 | `k3` | The previous flagship generation with up to a 1M-token context |
| Kimi K3 256k | `k3-256k` | The same K3 generation with a 256k-token context |
| Kimi for Coding | `kimi-for-coding` | Coding-tuned tier exposed by the Kimi Code CLI |
| Kimi for Coding Highspeed | `kimi-for-coding-highspeed` | Faster coding tier exposed by the Kimi Code CLI |

[Kimi Code context limits depend on the subscription plan](https://www.kimi.com/code/docs/en/kimi-code/models.html): `k3.1-pro` and `k3` support 1,048,576 tokens on Pro (legacy Allegretto) and higher, while Plus (legacy Moderato) is limited to 262,144.
The starter config and this example require Pro/Allegretto or higher; on Plus/Moderato, and for `k3-256k` on any plan, set `context_window: 262144`.

```yaml
models:
  default:
    provider: kimi
    id: k3.1-pro
    context_window: 1048576
```

The form `kimi-code/k3.1-pro` is accepted.
If Kimi Code state lives outside `~/.kimi-code`, set `KIMI_CODE_HOME` in the `.env` beside `config.yaml` or the process environment, or `extra_kwargs.kimi_home`; `~` prefixes are expanded.
Kimi K3.1 Pro and K3 reason before replying by default, so responses include reasoning tokens even for short answers.
Setting `extra_kwargs.reasoning_effort` to `none` makes K3.1 Pro requests fail with HTTP 400, while K3 then answers with K2.8 Preview without reasoning.
The adapter depends on the Kimi Code CLI login format and backend, so a Kimi Code update can require a MindRoom update.

## Claude Models with a Claude Subscription

Use `provider: claude_code` to run Claude on your own Claude Pro, Max, Team, or Enterprise subscription instead of the billed Anthropic API.
MindRoom runs the Claude Code CLI you signed in to, and that CLI talks to Anthropic.
The agent keeps MindRoom's tools, memory, history, and approvals; Claude Code's own tools, skills, memory files, and your user and project settings and hooks are off.
Managed settings an administrator installed for Claude Code on the machine, such as `/etc/claude-code/managed-settings.json`, still apply, including any hooks they define.
Use it for a personal deployment that runs as the subscriber: every reply the agent gives, to anyone who may talk to it, counts toward the subscription selected by the model alias.
No reply is billed to an API key, but that does not mean no extra charge: Claude Code follows your Claude account's extra-usage setting.
With extra usage turned on, replies continue past the plan's included usage and Anthropic charges the account for them; turn it off in your Claude account's usage settings if you want a hard limit.

To allow billed Anthropic API use instead when the subscription is unavailable, list an explicitly approved `provider: anthropic` model in `fallbacks`; the Claude Code sign-in never uses that API key itself.

Set it up as the user that runs MindRoom:

1. Install [Claude Code](https://code.claude.com/docs/en/setup) 2.1.328 or later.
2. Run `claude auth login` and sign in with the subscription.
3. Install the Claude Agent SDK with `pip install 'mindroom[claude_agent]'`; MindRoom installs it on first use unless auto-install is off.

`mindroom config init --provider claude_code` generates this config (see [CLI](../cli.md)):

```yaml
models:
  default:
    provider: claude_code
    id: claude-sonnet-5-6
    display_name: Claude Sonnet 5.6
    context_window: 200000
  opus:
    provider: claude_code
    id: claude-opus-5-6
    display_name: Claude Opus 5.6
    context_window: 200000
  haiku:
    provider: claude_code
    id: claude-haiku-5-5
    display_name: Claude Haiku 5.5
    context_window: 200000

router:
  model: haiku

defaults:
  thread_summary_model: haiku
```

The `id` is any model ID or alias Claude Code takes for `--model`, such as `claude-opus-5-6` or `opus`, within what the plan includes.
`extra_kwargs` accepts `cli_path`, the `claude` executable to run, and `effort`, one of `low`, `medium`, `high`, `xhigh`, or `max`.
Without `cli_path`, MindRoom runs the `claude` on its `PATH`; interactive setup (`mindroom run` or `mindroom config init` in a terminal) pins `cli_path` when it detects `claude`, while non-interactive `--provider claude_code` keeps the config portable.
Set `cli_path` manually when a service's `PATH` does not include it.
MindRoom's storage directory must allow executing files for this provider.
MindRoom never reads Claude Code's credentials, ignores an authored `api_key`, and does not accept a token, endpoint, or headers for this provider.
MindRoom removes inherited `ANTHROPIC_*`, `CLAUDE_CODE_*`, `CLAUDE_BG_AUTH_SNAPSHOT_PATH`, and `CLAUDE_AUTO_BACKGROUND_TASKS` variables from Claude Code's environment (except settings MindRoom explicitly allows), so Claude Code never uses an `ANTHROPIC_API_KEY` exported for other models.
The provider supports text, images, and inline PDF and text documents.
The model is told when an audio, video, or unsupported file attachment was left out.
Use [reasoning levels](#reasoning-levels) to select effort with a model reference like `opus@high`.
These conversations do not appear in Claude Code's own session history.
MindRoom runs at most 8 Claude Code processes at a time; while all 8 are answering, another reply is retried and fails if none finishes meanwhile.
[`mindroom doctor`](../cli.md#doctor) checks the Claude Code installation and sign-in without sending a prompt, and installs the Claude Agent SDK if it's missing and auto-install is enabled.

A reply fails with a message that names the fix in these cases:

- Claude Code or the Claude Agent SDK is missing, or Claude Code is older than 2.1.328: install the required dependency or run `claude update`.
- Claude Code is not signed in to a Pro, Max, Team, or Enterprise plan: sign in again as the user that runs MindRoom, using the same profile as before.
- `CLAUDE_CODE_STREAM_CLOSE_TIMEOUT` or `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK` is set: unset it in MindRoom's environment because the SDK reads it directly.
- The plan's usage limit is reached: the message gives the time the limit resets when Claude Code reports it.

### Use more than one Claude subscription

For each additional account you own and are authorized to use, [sign in with the Claude Code CLI](https://code.claude.com/docs/en/authentication#log-in-with-multiple-accounts) as the user that runs MindRoom, using the same executable and exact directory spelling that you configure below.

```bash
CLAUDE_CONFIG_DIR=/srv/claude/first claude auth login
CLAUDE_CONFIG_DIR=/srv/claude/second claude auth login
```

Set `extra_kwargs.config_dir` to a nonblank absolute path for each model alias, or omit it to leave Claude Code's inherited sign-in behavior unchanged.
A missing directory or signed-out profile fails rather than using the default sign-in; MindRoom does not create the directory or sign in for you.
Select a model alias as usual, and list a backup in `fallbacks` only if you want that alias to be tried when the primary cannot answer.

```yaml
models:
  default:
    provider: claude_code
    id: claude-sonnet-5-6
    extra_kwargs:
      config_dir: /srv/claude/first
    fallbacks: [claude-backup]
  claude-backup:
    provider: claude_code
    id: claude-sonnet-5-6
    extra_kwargs:
      config_dir: /srv/claude/second
```

Each profile is an operator-owned sign-in, not a private connection for the person talking to the agent.
Each account's extra-usage setting still applies, so a request can incur extra charges on the selected account without trying a fallback.
Usage shows each profile's subscription windows separately.
With explicit profiles configured, seven-day tokens and estimated costs appear under **Anthropic (Claude Code)** rather than under a particular subscription because usage history does not identify the account.
Returning to the inherited login does not assign recorded explicit-profile usage to it.

## Models with GitHub Copilot

Use `provider: github_copilot` with the exact model ID available to your Copilot account.
For example, if your account offers `claude-sonnet-5.6`:

```yaml
models:
  default:
    provider: github_copilot
    id: claude-sonnet-5.6
```

Use `id: auto` for automatic model selection across Copilot plans, including GitHub Copilot Free, where individual named models may not be listed.

Run `copilot login` as the user that runs MindRoom. Install the official SDK with `pip install 'mindroom[github_copilot]'`, or let MindRoom install it on first use if auto-install is enabled.
MindRoom uses the SDK's cached or downloaded runtime unless `extra_kwargs.cli_path` or `COPILOT_CLI_PATH` points to a compatible executable (in that order).

A model key saved in the dashboard or set as `api_key` or `extra_kwargs.api_key` takes precedence over `COPILOT_GITHUB_TOKEN` (including `_FILE` support), then the host's Copilot login.
If `COPILOT_GITHUB_TOKEN` or `COPILOT_GITHUB_TOKEN_FILE` is configured but supplies no usable token, authentication fails instead of falling back to the host's login.
A blank model `api_key` is treated as unset, as it is for other MindRoom models.
A signed-in `gh` may work if its token has Copilot access. MindRoom does not read `GH_TOKEN` or `GITHUB_TOKEN` unless configured explicitly, for example with `api_key: ${GH_TOKEN}`.

The route sends text and images and tries [native documents](../attachments.md) when the runtime supports their formats.
Tools and approvals stay with MindRoom; Copilot's own tools are not available.
All requests count against the selected Copilot account's plan.
`extra_kwargs.reasoning_effort` defaults to the selected model's setting. You can set `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` when the model supports it.
Leave `extra_kwargs.reasoning_effort` unset with `id: auto`.
[`mindroom config init --provider github_copilot`](../cli.md#config-init) (alias `copilot`) generates a starter config with `id: auto` for Copilot Free and paid plans.
[`mindroom doctor`](../cli.md#doctor) checks authentication, model access, and the configured reasoning effort without sending a prompt, and installs the Copilot SDK if it's missing and auto-install is enabled.

## OpenRouter Provider Routing

OpenRouter routes each request to one of several upstream providers serving the model, and upstream quality varies.
Control routing with OpenRouter [provider preferences](https://openrouter.ai/docs/features/provider-routing) in `extra_kwargs.extra_body`:

```yaml
models:
  deepseek:
    provider: openrouter
    id: deepseek/deepseek-v4.1-flash-1017
    context_window: 1048576
    extra_kwargs:
      extra_body:
        provider:
          sort: price                     # cheapest available endpoint
          # order: [fireworks, together]  # or pin specific upstreams, in order
          # allow_fallbacks: false        # fail instead of using unlisted upstreams
```

Provider slugs are in the `tag` field of `https://openrouter.ai/api/v1/models/<model-id>/endpoints`.
Account-level OpenRouter settings (ignored providers, data-policy filters) still apply, so pinning an upstream your account excludes fails with `No endpoints found`.
Verify a new pin with a direct API request and check the `provider` field in the response.
For `provider: openrouter` (Chat Completions), MindRoom's `LLM usage` log line names the upstream in `served_provider`.

## Azure OpenAI

Use `provider: azure` for models deployed through Azure OpenAI, with `id` set to your deployment name rather than the upstream model name.
Set the Azure variables listed in [Environment Variables](#environment-variables) in the config-adjacent `.env` file or the exported environment.

```yaml
models:
  default:
    provider: azure
    id: your-azure-openai-deployment
```

Deployment limits vary, so the starter config leaves `context_window` unset; set it to your deployment's limit when you know it.

## Amazon Bedrock Claude

Use `provider: bedrock_claude` to call Anthropic Claude through Amazon Bedrock, with `id` set to a Bedrock model ID or inference profile ID enabled in your AWS account and region.
The `aws_bedrock` optional extra installs automatically on first use unless `MINDROOM_NO_AUTO_INSTALL_TOOLS=1` is set; otherwise install `mindroom[aws_bedrock]`.
AWS settings come from the config-adjacent `.env` file, the exported environment, a local AWS profile, or the runtime IAM role.

```yaml
models:
  default:
    provider: bedrock_claude
    id: anthropic.claude-opus-5-5
    context_window: 1000000
```

`bedrock_claude` calls the `bedrock-mantle` endpoint, but Bedrock serves Fable 5.2, Opus 5.6, and Sonnet 5.6 only on [`bedrock-runtime`](https://platform.claude.com/docs/en/models/overview).
Bedrock lists Fable 5.1 and Sonnet 5 as open access, while Opus 5.5 and Sonnet 5.5 access can depend on the AWS account and region.
The Bedrock starter config defaults to Opus 5.5 with commented alternatives, so confirm access, or switch to its `fable` alternative or `id: anthropic.claude-sonnet-5`.

## Ollama Context Size

Unless `extra_kwargs.options.num_ctx` is set, MindRoom sends Ollama no context size, so Ollama runs each model with its own default, which depends on the Ollama version and server and is often only a few thousand tokens.
When a conversation is longer, Ollama drops its oldest messages to fit, without an error, so the model answers without seeing them.
Set `extra_kwargs.options.num_ctx` to the context size Ollama should use, and `context_window` to the same value so MindRoom fits history into it (see [Context Window](history.md#context-window)), as the `local` model in [Configuration Examples](#configuration-examples) does.
A larger `num_ctx` needs more memory on the Ollama server.

## Built-In Synthetic Model

Use `provider: synthetic` to run normal MindRoom conversations without an API key or model server, for example for load testing.
The model streams a repeatable random amount of Lorem Ipsum at a fixed rate, and when the agent has the `shell` tool it occasionally calls `run_shell_command` with `echo hi` before continuing.
Use this standalone configuration for a separate test instance.
To add the test agent to an existing configuration, keep `models.default` unchanged so it still powers thread summaries and room topics.
Give the synthetic model a separate alias, such as `synthetic`, and set `agents.load_test.model` to that alias.
The `extra_kwargs` values below are the defaults:

```yaml
models:
  default:
    provider: synthetic
    id: lorem-ipsum
    extra_kwargs:
      seed: 1
      min_response_chars: 320
      max_response_chars: 960
      chunk_chars: 40
      chars_per_second: 80
      tool_call_probability: 0.2

agents:
  load_test:
    display_name: Load Test
    role: Generate synthetic traffic.
    model: default
    tools: [shell]
    rooms: [lobby]
```

Tag `@load_test` in Lobby to receive a streamed synthetic reply.
To exercise the shell tool, run the test agent in a [worker](../deployment/sandbox-proxy.md) and set `tool_call_probability` to `1` for a tool call every turn or `0` for none.
Set `chars_per_second` to `0` to stream without pacing delays for maximum throughput.
Changing `seed` changes the response length, split point, and tool-call choice, which stay the same for a given conversation history.

## Claude Through OpenRouter

Use `provider: anthropic` with OpenRouter's Messages endpoint and set `context_window` to enable planning for Claude [native compaction](history.md#native-compaction).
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
Use an `openai/` GPT model ID (GPT-5.3 Codex, GPT-5.4, or GPT-6 and later) and set `context_window` to enable planning for [native compaction](history.md#native-compaction).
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

## Extra Kwargs

`extra_kwargs` sets provider-specific options for the model's requests and API client.
Each provider accepts only the keys in the table below.
A model with any other key, including a misspelled key or a retired Agno model setting such as `retries`, fails config validation with an `Unsupported extra_kwargs` error that names the model and the unknown keys and lists the accepted ones; remove or correct those keys.
A null, empty, or whitespace-only `base_url`, `project_id`, `region`, `location`, or `aws_region` never fails this check on any provider, since it sets nothing.
`max_retries` is not accepted, since MindRoom retries failed requests itself (see [Retries](#retries)); a model that sets it fails config validation with an error that says to remove it.
`role_map` is not accepted either: Chat Completions requests send the system prompt as `developer` to OpenAI's own API and as `system` to every other endpoint, including an OpenAI-compatible server such as vLLM or llama.cpp set as `provider: openai` with its `base_url`, so remove it.

- `base_url`, a string, sends requests to a custom endpoint, such as an OpenAI-compatible server or, on `anthropic`, an Anthropic-compatible gateway's root URL without a `/v1` suffix, because the Claude client appends its own API path; `client_params.base_url` wins when both are set, and either left empty or null sets no endpoint.
- `api_key` is the same as the model's `api_key` field.
- `request_params` holds request body fields that MindRoom merges over its own.
- `extra_body` adds JSON body fields, for example for [OpenRouter provider routing](#openrouter-provider-routing).
- `client_params`, a mapping, passes options to the provider's API client; its `base_url`, when set, must be a string.

| Provider | Accepted keys |
|----------|---------------|
| `zai` (standard Chat Completions keys) | `api_key`, `base_url`, `cache_system_prompt`, `client_params`, `default_headers`, `default_query`, `extra_body`, `extra_headers`, `extra_query`, `frequency_penalty`, `logit_bias`, `logprobs`, `max_completion_tokens`, `max_tokens`, `metadata`, `organization`, `presence_penalty`, `reasoning_effort`, `request_params`, `seed`, `service_tier`, `stop`, `store`, `strict_output`, `temperature`, `timeout`, `top_logprobs`, `top_p`, `user`, `verbosity` |
| `llama_cpp` | The Chat Completions keys, plus `replay_reasoning_content` |
| `openai` with Chat Completions | The Chat Completions keys, plus `prompt_cache_options`, `prompt_cache_retention`, `replay_reasoning_content` |
| `azure` | The Chat Completions keys, plus `api_version`, `azure_endpoint`, `azure_deployment`, and `azure_ad_token` |
| `openrouter` with Chat Completions | The Chat Completions keys, plus `models` and `extended_cache_time` |
| `deepseek` | The Chat Completions keys, plus `use_thinking` |
| `kimi` | The Chat Completions keys, plus `kimi_home` and `prompt_cache_key` |
| `groq` | `api_key`, `base_url`, `cache_system_prompt`, `client_params`, `default_headers`, `default_query`, `extra_headers`, `extra_query`, `frequency_penalty`, `logit_bias`, `logprobs`, `max_tokens`, `presence_penalty`, `request_params`, `seed`, `stop`, `temperature`, `timeout`, `top_logprobs`, `top_p`, `user` |
| `cerebras` | `api_key`, `base_url`, `cache_system_prompt`, `client_params`, `default_headers`, `default_query`, `extra_body`, `extra_headers`, `extra_query`, `max_completion_tokens`, `parallel_tool_calls`, `repetition_penalty`, `request_params`, `strict_output`, `temperature`, `timeout`, `top_k`, `top_p` |
| `openai` or `openrouter` with Responses | `api_key`, `base_url`, `cache_system_prompt`, `client_params`, `default_headers`, `default_query`, `extra_body`, `extra_headers`, `extra_query`, `include`, `max_output_tokens`, `max_tool_calls`, `metadata`, `organization`, `parallel_tool_calls`, `prompt_cache_options`, `prompt_cache_retention`, `reasoning`, `reasoning_effort`, `reasoning_summary`, `request_params`, `service_tier`, `store`, `strict_output`, `temperature`, `timeout`, `top_p`, `truncation`, `user`, `verbosity` |
| `codex` | The Responses keys without `max_output_tokens` and `temperature`, which the Codex endpoint rejects, plus `auth_scope`, `codex_home`, `connection`, `default_instructions`, `prompt_cache_key`, `require_included_usage`, and `session_id` |
| `anthropic` | `api_key`, `auth_token`, `base_url`, `betas`, `cache_system_prompt`, `client_params`, `context_management`, `default_headers`, `extended_cache_time`, `max_tokens`, `output_config`, `request_params`, `stop_sequences`, `temperature`, `thinking`, `timeout`, `top_k`, `top_p` |
| `claude_code` | `api_key`, `cli_path`, `config_dir`, `effort` |
| `github_copilot` | `api_key`, `cli_path`, `reasoning_effort` |
| `vertexai_claude` | The `anthropic` keys without `auth_token`, plus `project_id` and `region` |
| `bedrock_claude` | The `anthropic` keys without `auth_token` and `base_url`, plus `aws_access_key`, `aws_profile`, `aws_region`, `aws_secret_key`, and `aws_session_token` |
| `google`, `gemini` | `api_key`, `cache_system_prompt`, `cached_content`, `client_params`, `frequency_penalty`, `generation_config`, `generative_model_kwargs`, `include_thoughts`, `location`, `logprobs`, `max_output_tokens`, `presence_penalty`, `project_id`, `safety_settings`, `search`, `seed`, `stop_sequences`, `temperature`, `thinking_budget`, `thinking_level`, `timeout`, `top_k`, `top_p`, `vertexai` |
| `ollama` | `api_key`, `client_params`, `format`, `keep_alive`, `options`, `request_params`, `think`, `timeout` |
| `synthetic` | `chars_per_second`, `chunk_chars`, `max_response_chars`, `min_response_chars`, `seed`, `tool_call_probability` (see [Built-In Synthetic Model](#built-in-synthetic-model)) |

The `replay_reasoning_content` boolean sends stored assistant `reasoning_content` in Chat Completions message history, including tool-call turns.
It defaults to `true` on `llama_cpp` and `false` on `openai` Chat Completions; omit it or set it to `null` to use the route's default.
On `deepseek`, `use_thinking`, a boolean that defaults to `true`, runs requests in DeepSeek's thinking mode, where the model reasons before it answers; set it to `false` to answer without thinking.
An `ollama` model's `think` turns a thinking model's reasoning on (`true`) or off (`false`), or sets its effort (`low`, `medium`, or `high`) on models that take a level; unset leaves the choice to Ollama.
A `google` or `gemini` model's `search: true` grounds its answers with Google Search, and search with tools needs a Gemini 3 or later model name on the Gemini API, such as `gemini-helium`: there the agent keeps its tools beside search, while other models, aliases such as `gemini-flash-latest`, and every Vertex AI model use search alone, in place of the agent's tools.
On the Gemini API, `google` and `gemini` models and the `gemini` tool send to API version `v1beta`, which serves the `-latest` aliases and preview models; set `extra_kwargs.client_params.http_options.api_version` to choose another version for a model.

When a response reaches the model's output limit (`max_tokens` or the route's equivalent), its text is kept, but none of its tool calls run: the agent is asked to split the work into smaller tool calls, and a third such response ends the reply with an error.
A Claude model whose `extra_kwargs` sets no `max_tokens` can write up to its maximum output on `anthropic`, 128,000 tokens for Claude 5 models, except Claude Sonnet 4.5 and models older than Claude 4.5, which write up to 8,192 tokens, as every model does on `bedrock_claude` and `vertexai_claude`, whose quotas count the requested output when a request starts; set `max_tokens` to choose another limit.

Some models reject sampling controls:

- Claude API version `2026-10-21`, which MindRoom sends on Anthropic, Bedrock, and Vertex requests, rejects `temperature`, `top_p`, and `top_k` on every model, so MindRoom omits them there, from `request_params` too, and logs a warning once per model that sets them; a Claude model's `extra_kwargs` still accepts them, and they have no effect.
  Bedrock serves `2026-10-21` only for Claude 4.7 and later, so a `bedrock_claude` model older than 4.7, such as `anthropic.claude-haiku-4-5`, keeps API version `2023-06-01` and its sampling controls.
- MindRoom also omits those controls for direct Gemini 3.6 and later, plus Gemini 3.5 Flash-Lite.
- [GPT-6.3 Astra and GPT-6.2 Sol do not support `temperature`, `top_p`, or `top_logprobs`](https://developers.openai.com/api/docs/guides/deployment-checklist#choose-a-model-for-the-workload), and GPT-6.1 Terra and GPT-6 Luna reject them unless reasoning effort is `none`; leave them out of these models' `extra_kwargs`.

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
| `judgment` | string or null | `null` | Alias in [`judgments`](judgments.md#judgment-backends); `null` uses `judgments.default` if configured. With no default or with `"disabled"`, the cheap model itself decides |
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
The `agent_error` log line carries `error_code` `quota_exhausted`.

## Stalled Streams

A provider sometimes accepts a streamed request and then sends nothing more, which would leave the agent busy and queue every follow-up message behind it.
MindRoom ends a streamed request when the provider sends no event for `stream_idle_timeout_seconds`.
If nothing was streamed yet, MindRoom sends the request once more, unless a provider-hosted tool such as web search or code execution had started, since resending would run that tool again.
A second silent attempt, or a stall after text appeared or such a tool started, ends the turn with "⚠️ <model> stopped responding — <provider> sent no data for <duration>."
The limit measures the gap between provider events, so long replies and slow tool calls are unaffected.
It applies to every model request, also when `defaults.enable_streaming` is off, except compaction summaries, which their own [`timeout_seconds`](history.md#agent-compaction-settings) bounds.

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
If MindRoom stops a stream because the model is repeating itself, the current request can still switch models before any output has been committed, but the next request can try the same model immediately.
A reply at `name@level` runs each fallback at that level when the fallback lists it, and at the fallback's default level otherwise.
A fallback whose `context_window` is too small for the conversation is skipped, so give fallbacks at least the first model's window.
A finished reply answered by a fallback shows the answering model, names the model it stood in for as `fallback_from` in its run metadata, and counts usage and cost under the model that billed them.
For a user at their [budget cap](../budgets.md#over-budget-replies), fallback chains skip priced models other than `budgets.fallback_model`.

## Reasoning Levels

A `reasoning` block lets one model entry run at several reasoning levels, so `sol` and `sol_high` need not be two entries:

```yaml
models:
  sol:
    provider: codex
    id: gpt-6.2-sol
    display_name: Sol
    reasoning:
      levels: [low, medium, high, xhigh]  # what clients offer, in this order
      default: high                       # what plain `sol` runs at
```

Write `name@level` wherever a model name is accepted to run that model at one of its levels: agent, team, and router `model`, `room_models`, `!model sol@xhigh`, `!room_model sol@low`, a client's model picker, `run_subagent`, scheduled tasks, and the `thread_model` tool.
`sol@high` here is the same as `sol`, and a level the model does not list is rejected with the levels that model supports.
A reply at a non-default level shows its model as `<display name> (<level>)`, such as `Sol (xhigh)`.
`!model list` and `thread_model(action="list")` show each model's levels and default.

MindRoom sends the level in the setting the provider reads, and the block wins over the same key in `extra_kwargs`:

| Provider | A level `L` | `off` |
|----------|-------------|-------|
| `openai`, `codex`, `azure`, `openrouter`, `llama_cpp`, `kimi`, `github_copilot` | `reasoning_effort: L` | `reasoning_effort: none` |
| `zai` | `reasoning_effort: L` | no `off` level |
| `deepseek` | `reasoning_effort: L`, `use_thinking: true` | `use_thinking: false` |
| `anthropic`, `vertexai_claude`, `bedrock_claude` | `output_config.effort: L`, and an authored `thinking: {type: disabled}` is dropped | `thinking: {type: disabled}`, and an authored `output_config.effort` is dropped |
| `claude_code` | `effort: L` (no `minimal` level) | no `off` level |
| `google` | `thinking_level: L` | `thinking_budget: 0` |
| `ollama` | `think: L` | `think: false` |

Write `off` in quotes, as in `levels: ["off", low, high]` or `default: "off"`, because YAML reads a bare `off` as false.
`groq`, `cerebras`, and `synthetic` take no level, so a `reasoning` block on them fails config load.
Z.ai has no setting MindRoom can switch thinking off with, so listing `off` for a `zai` model fails config load too; set `extra_kwargs.extra_body.thinking` yourself on a separate model entry.
MindRoom does not know which levels each model accepts, so list only levels the model supports; a level it rejects fails the reply with the provider's error, like a wrong `extra_kwargs` value.
Claude 5 models reject disabled thinking, so do not list `off` for them.
`request_params` and `extra_body` still win over the block.

To replace per-level entries such as `opus` and `opus_high`, add a `reasoning` block to `opus`, point references at `opus@high`, and delete `opus_high`.
Thread and room overrides that named the deleted entry, or a level later removed from `levels`, are ignored like any override naming a removed model, so room-level model selection applies again.

## Hot Reload

After a successful config reload, changes to a model definition, including its provider options, model ID, and `context_window`, apply from the next agent or team reply and the next routing decision without restarting the bot.
Having voice calls enabled does not by itself require a restart.
[An active voice call](../voice-calls.md#when-an-agent-joins-a-call) drops when a config change is applied unless the change is limited to `knowledge_graph`.
Changing an agent's call backend restarts that agent even when no call is active.

## Model Overrides in Chat

Each agent and team normally answers with its own configured `model`, and [routing](router.md) picks a responder with `router.model`.
Users can change that per thread or per room, and the most specific choice wins:

1. An explicit model for one run, such as a delegated child run.
2. The thread override set with `!model`, the `thread_model` tool, or a client's model picker.
3. The room's `model` [room setting](threads.md#room-settings), set with `!room_model` or in a client's room settings.
4. The authored room default in `room_models`.
5. The entity's configured model.

Thread and room overrides name models from the `models:` section and survive restarts.
A Matrix client's model picker changes the thread override like `!model`.
The picker and `!model` only offer and accept models that every joined agent or team you may address can use under the [AI policy for chat](../ai-policy.md).
Selection checks joined agents individually and configured teams as teams.
An ad hoc team formed for a reply, even from mentions in the opening message, can refuse a model that each member may use separately.
Choose a model with a tag all participating members allow.
The picker works in encrypted and unencrypted rooms when at least one agent you may address is joined; teams alone do not qualify.
It shows each model's key, display name, provider, model ID, icon, and [reasoning levels](#reasoning-levels), never API keys, hosts, local paths, or `extra_kwargs`.
Catalogs with more than 256 models or over 64 KiB are not offered to the picker; `!model` still works.
The client protocol is described in [Model Selection Protocol](../architecture/matrix.md#model-selection-protocol).

### `!model`

Show or switch the model that the agents and teams you may address, and routing, use in the current thread.

```
!model
!model list
!model opus
!model sol@high
!model reset
```

`!model` and `!model list` report overrides for agents, teams, and routing you may address, including eligible workers that are not joined to the room.
Available model names still depend on the joined responders you may address.
The override applies from the next message in the thread to the agents, teams, and routing that your access and the chat policy permit, including eligible workers that are not joined to the room.
During a configured team's turn, the team's thread override also applies to its member agents, because the team's `access` reaches them.
`!model reset` removes the override only for the entities you may address.
Other threads and rooms are unaffected.

### `!room_model`

Show or switch the default model for every agent and team, and for routing, in the current room.

```
!room_model
!room_model list
!room_model opus
!room_model reset
```

`!room_model` and `!room_model list` show the current override and available model names to authorized room members.
A room override must be allowed for chat by every joined responder and every responder configured for the room, including those the room admin cannot address.
A delegated child that is neither joined nor configured for the room can still inherit that override and may need an explicit model its own chat policy allows.
Setting and resetting require a Matrix room admin; other users get `❌ Room admin only.`
`!room_model opus` sets the room's `model` [room setting](threads.md#room-settings) without modifying `config.yaml`, so it survives restarts and room-alias changes.
When no MindRoom account in the room may send state events, the command changes nothing and answers `I need moderator rights in this room to change the room model.`
The new default applies to later turns; a turn in progress or waiting for approval keeps the model it started with.
`!room_model reset` removes the override so `room_models` or each entity's configured model applies again.

To set an authored room default in `config.yaml`, map room keys or Matrix room IDs to model names with `room_models` (default `{}`):

```yaml
room_models:
  lobby: haiku
  dev: opus
```

### [`thread_model`]

The `thread_model` tool lets an agent list models and show, switch, or reset the current thread's model override, like `!model`.
It has no tool-specific configuration.

```yaml
agents:
  assistant:
    tools:
      - thread_model
```

- `thread_model(action="list")` returns each selectable model name with its provider, model ID, and any `reasoning` block, and works outside a thread.
- `thread_model(action="get")` reports active overrides for the entities the requester may address, including unjoined workers, in `overrides`, and reports overrides for removed models in `stale_overrides`.
  Available model names still depend on the joined responders the requester may address.
- `thread_model(action="switch", model_name=..., when=...)` accepts a configured model name or `name@level` and rejects unknown or disallowed choices without changing the saved override.
  `when` is `next-turn` (default), which keeps the current response on its model, or `after-toolcall`, which continues the current response with the new model after the tool call.
  An immediate switch is refused if the model the reply would actually use, including a budget fallback, is not allowed for chat.
  In a team reply resumed after a tool approval, `after-toolcall` acts like `next-turn`.
- `thread_model(action="reset")` removes the thread override so room-level selection applies again.

All operations except `thread_model(action="list")` require an active thread and return an error outside one.
Overrides set by the tool follow the same entity scope and team rules as [`!model`](#model) and are stored per thread root and entity in `mindroom_data/tracking/thread_models.json`.
