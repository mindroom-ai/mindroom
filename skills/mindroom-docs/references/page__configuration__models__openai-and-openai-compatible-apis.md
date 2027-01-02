> Models — OpenAI and OpenAI-compatible APIs. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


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
How `api` affects tool search is described in [Native Server-Side Tool Search](https://docs.mindroom.chat/tools/dynamic-tools/#native-server-side-tool-search).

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

## MartLLM via the OpenAI-Compatible Endpoint

[MartLLM](https://martllm.com/?ref=agent:mindroom) works through the `openai` provider with its endpoint and a MartLLM API key (`mart_...` from [API Keys](https://martllm.com/signup?ref=agent:mindroom&next=/dashboard/keys)).
`GET https://api.martllm.com/v1/models` lists the chat model ids one key can use:

```yaml
models:
  martllm:
    provider: openai
    id: deepseek/deepseek-chat
    api: chat_completions
    stream_idle_timeout_seconds: 300  # hosted service behind a custom endpoint; see Stalled Streams
    extra_kwargs:
      base_url: https://api.martllm.com/v1
      api_key: ${MARTLLM_API_KEY}
```

Set an agent's `model: martllm`, or select it for a thread with `!model martllm`.
Save `MARTLLM_API_KEY` in the environment or `.env`, or omit `extra_kwargs.api_key` and save the key in this model's **API Key** field in the dashboard's **Models** editor, so MartLLM and direct OpenAI models use separate keys.
