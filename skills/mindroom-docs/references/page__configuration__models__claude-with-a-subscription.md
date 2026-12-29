> Models — Claude with a subscription. Public page: https://docs.mindroom.chat/configuration/models/ · Task map: `page__configuration__models__index.md`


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

`mindroom config init --provider claude_code` generates this config (see [CLI](https://docs.mindroom.chat/cli/)):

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
[`mindroom doctor`](https://docs.mindroom.chat/cli/#doctor) checks the Claude Code installation and sign-in without sending a prompt, and installs the Claude Agent SDK if it's missing and auto-install is enabled.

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
With explicit profiles configured, seven-day Claude Code tokens and costs appear as unattributed because history does not identify the account.
If you return to the inherited login only, totals that include recorded explicit-profile usage stay unattributed until that usage leaves the seven-day window.
