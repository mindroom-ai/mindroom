> Models — GitHub Copilot. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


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

The route sends text and images and tries [native documents](https://docs.mindroom.chat/attachments/) when the runtime supports their formats.
Tools and approvals stay with MindRoom; Copilot's own tools are not available.
All requests count against the selected Copilot account's plan.
`extra_kwargs.reasoning_effort` defaults to the selected model's setting. You can set `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max` when the model supports it.
Leave `extra_kwargs.reasoning_effort` unset with `id: auto`.
[`mindroom config init --provider github_copilot`](https://docs.mindroom.chat/cli/#config-init) (alias `copilot`) generates a starter config with `id: auto` for Copilot Free and paid plans.
[`mindroom doctor`](https://docs.mindroom.chat/cli/#doctor) checks authentication, model access, and the configured reasoning effort without sending a prompt, and installs the Copilot SDK if it's missing and auto-install is enabled.
