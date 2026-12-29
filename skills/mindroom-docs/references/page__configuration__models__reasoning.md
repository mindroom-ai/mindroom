> Models — Reasoning. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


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
| `openai`, `codex`, `azure`, `openrouter`, `trustedrouter`, `llama_cpp`, `kimi`, `github_copilot` | `reasoning_effort: L` | `reasoning_effort: none` |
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
