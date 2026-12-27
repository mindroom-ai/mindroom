# History & Compaction

This page covers how much earlier conversation an agent or team sees on each reply, how a model's `context_window` keeps that history within the provider limit, and how compaction summarizes old history so long conversations keep working.
Use it to tune replay depth, set up or disable compaction, or explain why an agent forgot earlier context or posted a `Compacting history...` notice.

## History Settings

Set these fields in `defaults`, on an agent, or on a team (see [Team History and Compaction](#team-history-and-compaction)).

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `num_history_runs` | int, >= 1 | `null` | Number of prior runs to replay as history (`null` = all). Mutually exclusive with `num_history_messages` |
| `num_history_messages` | int, >= 1 | `null` | Maximum messages replayed from history (`null` = no limit). Mutually exclusive with `num_history_runs` |
| `max_tool_calls_from_history` | int, >= 0 | `null` | Maximum tool-call messages replayed from history. `null` inherits `defaults.max_tool_calls_from_history`; no limit when that is also `null` |
| `compaction` | object | `defaults.compaction` | Compaction overrides; see [Agent Compaction Settings](#agent-compaction-settings) |

An agent or team that leaves both `num_history_runs` and `num_history_messages` at `null` inherits both from `defaults`; setting either one replaces both defaults.
History replay is unlimited only when the inherited values are also `null`.
Each turn's context, such as retrieved memories, `persist=False` enrichment, and the note telling the agent how a tool approval was decided, replays with that turn until compaction, except under `num_history_messages`, which limits replay to a window of conversation messages.
Continuation notices and context meters inside that window replay in place without taking a message slot.
Text compaction summaries leave that context out, while a [native compaction](#native-compaction) summary can include it, and so can a later text summary that starts from a Claude checkpoint.
Tool results replay unchanged unless [large earlier results are pruned](#compacted-history-and-redaction).

## Context Window

Set `context_window` on each model to the provider's actual limit (see [Models](https://docs.mindroom.chat/configuration/models/)).
When the active model has a known `context_window`, MindRoom fits replayed history to it before each reply, reducing raw replay, replaying only the saved summary, or skipping saved history for that run when needed.
Your configured `num_history_runs` stays unchanged; the reduction applies only to the run that needs it.
Without a known `context_window` (and without `compaction.replay_window_tokens`), history is not fitted and automatic text compaction is unavailable.

With compaction enabled, MindRoom also checks every model request of a reply against a known `context_window`, including the requests after tool results, and compacts when one would not fit; see [Compaction during a reply](#compaction-during-a-reply).

```yaml
models:
  default:
    provider: anthropic
    id: claude-sonnet-5-6
    context_window: 1000000  # 1M tokens

defaults:
  compaction:
    replay_window_tokens: 200000  # Keep replayed history around a smaller operational window
```

### How tokens are counted

Every token limit, including `context_window` and the compaction thresholds, is counted as the model that receives the text counts tokens.
OpenAI models with a known tokenizer, such as GPT-4o, count exactly on OpenAI's own endpoints, Codex, and OpenRouter, and on Azure when the deployment is named after the model.
Other models use an estimate that is deliberately high, by up to about three quarters for Claude and two thirds for Gemini, so limits act early rather than late.
Each request to the model, including the first one after an approval, is sized from the request size the provider reported for the latest answer it continues; without one, such as after a history limit dropped older messages, another model answered, or the agent's system prompt or tools changed, or right after native compaction condensed the history, it uses the estimate.
A new date can change the system prompt in standard mode, but minimal-mode agents receive the date after the turn message.
Either way, the size includes reasoning sent back to the model, such as earlier thinking.
Estimates need the `o200k_base` vocabulary, and older OpenAI models such as GPT-4 on OpenAI's own routes need `cl100k_base`; each downloads on first use, so without network access set `TIKTOKEN_CACHE_DIR` to a directory that already holds them, or the log shows `o200k_base did not load` and estimates fall back to a quarter token per character, while the `MEMORY.md` preload, compaction input, and a compaction summary before it is saved count UTF-8 bytes, which preloads about a third as much and can refuse a summary that would fit.
To fill that directory, run MindRoom once with network access and `TIKTOKEN_CACHE_DIR` set, then copy the directory; tiktoken names each cached file after its download URL, so a vocabulary file downloaded by hand is not found.
No reply waits for a token count.

## Agent Compaction Settings

Compaction is enabled by default through `defaults.compaction`.
It summarizes older history so later replies keep useful context instead of losing it to replay fitting.
Supported OpenAI and Claude routes use [native compaction](#native-compaction): some let the provider compact inside an ordinary request, while direct Anthropic uses a separate on-demand request. Other routes use portable text compaction.
Text compaction also runs when a request would exceed the usable replay window and native compaction cannot make it fit, or when [requested manually](#manual-compaction). It can run [during a reply](#compaction-during-a-reply) as well.
While it runs, the agent posts `Compacting history...` and edits that notice with the result.
If compaction fails, the notice reads `Compaction failed; continuing without compaction.` with the reason; before a reply, the reply continues with fitted history.

Set these fields under `defaults.compaction`, an agent's `compaction`, or a team's `compaction`:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | `true` | `false` disables automatic compaction for the scope before, during, and between replies |
| `threshold_tokens` | int, >= 1 | `null` | Compaction trigger in tokens, counted over the whole request including the system prompt and tools: the server trigger on provider-triggered routes, or the point where MindRoom tries direct Anthropic on-demand compaction or portable text compaction, if there is enough history to compact. Mutually exclusive with `threshold_percent` |
| `threshold_percent` | float, > 0 and < 1 | `null` | The same trigger as a fraction of the effective replay window. When neither threshold is set, the trigger is 80% of that window |
| `replay_window_tokens` | int, >= 1 | `null` | Cap replayed history and compaction planning below the model's real `context_window` without lowering the provider request limit. The smaller of the two applies; when the model window is unknown, this value alone sets the replay window |
| `reserve_tokens` | int, >= 0 | `16384` | Headroom kept free for the current prompt, tool definitions, and output; set it at least to the model's maximum output tokens, including any thinking budget |
| `model` | string | `null` | Model config name used to write summaries; `null` uses the active model. Must define its own `context_window` |
| `timeout_seconds` | float, > 0 | `600` | Maximum seconds for each summary request; shorter provider and idle timeouts still apply |

An agent or team `compaction` block overrides `defaults.compaction` field by field, and setting a field to `null` clears the inherited value.
Setting either threshold in an override replaces an inherited value of the other.
A `compaction` block can enable foreground compaction for a scope even when `defaults.compaction` disables it.
An explicit `enabled` takes precedence (`false` or `null` disables it); otherwise an override enables it unless it only changes `idle`, clears `model` with `null`, or does both.
Set `defaults.compaction: null` or `enabled: false` to turn compaction off everywhere that does not override it.

A dedicated `model` must name an entry under `models:` that defines `context_window`; otherwise config validation fails with `Compaction model references unknown models: ...` or `Explicit compaction model references require a model with context_window: ...`.
For compaction before or during a reply or requested manually, a failed or refused text summary can try the summary model's `models.<name>.fallbacks` in order, skipping routes without a usable `context_window` or routes excluded by AI policy or budgets.
With a dedicated summary model, MindRoom tries the active model as an implicit last resort only if it has enough context, is not already in the chain, and would not switch [named Codex connections](https://docs.mindroom.chat/configuration/models/#separate-work-and-personal-codex-sign-ins) or enter or leave one.
If either model explicitly selects a [Claude Code profile](https://docs.mindroom.chat/configuration/models/#use-more-than-one-claude-subscription), this implicit fallback also requires both models to resolve to the same Claude Code executable and profile.
To allow a foreground fallback across these boundaries, list the fallback model explicitly in the summary model's `fallbacks`.
Each fallback sizes the XML history for its own window.
A successful fallback handles the remaining chunks.
A warm-cache fork stays on its original route, so any eligible fallback uses a fresh XML summary request rather than the warm prompt.

Text compaction needs more than 2,000 tokens of summary input after `reserve_tokens` and prompt overhead are subtracted from the summary model's `context_window`.
With the default `reserve_tokens`, a summary model with a context window of roughly 10,000 tokens or less cannot compact; lower `reserve_tokens` to make it work.

### Compaction during a reply

A long reply, for example a tool loop that keeps reading files, can outgrow the context window before it finishes.
Before each model request, MindRoom checks whether the request would exceed the replay window minus `reserve_tokens`; if it would, it compacts first and the reply continues.
On direct Anthropic, once the current turn has an assistant exchange to fold, the configured native threshold can also trigger this mid-turn text fold. A large incoming message alone does not trigger a mid-turn fold before the first model request.
After that compaction the model sees its system prompt, the user's current message, the current turn's context, and a summary that records the progress made so far; earlier conversation and the reply's own earlier tool calls and results are replaced by that summary.
The tool calls still appear in the reply.
A reply that restarts after such a compaction, for example after a crash, continues from the summary, so it knows which tool calls already ran.
If the summary model fails, or its summary would not fit beside the system prompt, tools, current message, and current turn's context in the replay window minus `reserve_tokens`, nothing is saved and the reply continues without compacting; it may then fail with a provider error.
For team members, workflow participants, and scheduled tasks with a `history_limit` of `0`, a summary that does not fit beside the system prompt, tools, current message, and current turn's context in the model's `context_window` minus `reserve_tokens` fails the reply with `Saved conversation summary exceeds the available history budget` (see [Compacted history and redaction](#compacted-history-and-redaction)).
With compaction disabled, or with a summary model too small to compact, nothing bounds the requests of a reply, and one that outgrows the model's window fails with a provider error.

A compaction leaves the system prompt and tools unchanged, so provider prompt caching keeps working after it.
Agents, teams, subagents, workflow participants, and minimal-mode agents all compact the same way.
Team members, workflow participants, and scheduled tasks with a `history_limit` of `0` compact only their own work, using their own compaction settings, and post no notice.
Subagents and replies resuming after a tool approval compact the conversation like any other reply but post no notice.

With automatic compaction, a factual single-line meter appears at 50% and 80% of the compaction trigger, and a fold resets both thresholds.
When automatic text compaction is available, the agent's system prompt explains when it can happen, including mid-turn, and tells the agent to continue the same work without ending its turn to let compaction happen.
If the agent can use `compact_context` for its own context, the prompt also tells it that it can compact sooner.
During multi-step turns, the meter can appear after three completed model answers or two minutes since the start of the turn or the last notice.
It reports context usage, cache warmth, step and tool counts, active time, and known spend.
With automatic compaction off, the meter appears only when a prior usage report can size the next request.
On models with [long-context pricing](https://docs.mindroom.chat/configuration/models/#long-context-pricing), it can also show `near >100k (5x)` from 80% of a pricing threshold, or `tier >100k (5x)` after exceeding it.
These are advisory estimates based on the primary model's sized request, not compaction triggers; as with compaction limits, the meter is skipped if its estimated tokens would cross the primary model's next pricing threshold.

### Compacted history and redaction

Text compaction keeps every run in the conversation database and replays a merged summary in place of the older ones.
On a cold turn or to avoid compaction, MindRoom may replay large earlier tool results as short notices instead of their full text.
The original results remain in stored history, and a notice for saved output still names the file.
Agents can find inline tool outputs with a literal `read_tool_output(query=...)` and page the original text using the returned tool-call and message IDs.
Recall covers successful direct inline results already shown to the model in the current attempt, pruned outputs, and text-compacted folds, but not outputs hidden only by a provider-native checkpoint.
Run-local compaction keeps recall available for the current run only; replies resuming after approval cannot recall compacted outputs from stored history.

Compaction deletes no stored history; only Matrix redaction, regenerating an edited message, and conversation deletion remove runs.
Redacting a message, including one the agent never answered, removes the first stored run that read, answered, or wrote it, and every later run, from an agent's or team's history before that agent or team next replies in the conversation (for a private agent, its next reply to that requester).
A reply that paused for a tool approval sees `[message deleted]` in place of the text of messages deleted while it waited.
If it answers several messages together and one of them was deleted, it no longer sees the files sent with any of them.
What the agent or team wrote, did, or summarized stays until its next ordinary reply, `/compact`, or an idle compaction cuts the history, even when the deleted message was one of its own replies, and so does the text of an edit when only the edit was deleted.
A reply that keeps running while an approval waits, such as a minimal-mode agent's, keeps the text it has read, and voice-call replies do not remove redacted history first.
Redacting a Matrix event that a compacted run consumed rolls compaction back to just before that run, removing that run and everything after it, instead of clearing the whole conversation.
Editing a message whose reply compacted history during the reply rolls that compaction back too, so the regenerated reply never sees a summary of the reply it replaces.

If a reply fails with `Saved conversation summary exceeds the available history budget`, the saved summary no longer fits beside the current prompt.
This can happen after switching to a model with a smaller context window or when system instructions and the current message leave too little room.
Choose a model with a larger context window or shorten the prompt; MindRoom never silently drops or truncates the saved summary.

### Native compaction

MindRoom supports automatic [OpenAI Responses compaction](https://developers.openai.com/api/docs/guides/compaction) and [Claude compaction](https://platform.claude.com/docs/en/build-with-claude/compaction).

- **OpenAI**: GPT-5.3 Codex, GPT-5.4, and GPT-6 and later on the official Responses endpoint, the Codex login backend, or [OpenRouter's Responses endpoint](https://docs.mindroom.chat/configuration/models/#gpt-through-openrouter-responses) (with `openai/` model IDs).
  Eligible idle compaction on the official API or OpenRouter sends `compaction_trigger` after the cached Responses prefix. Codex does not use that trigger for idle compaction, nor do Responses requests whose raw overrides replace `input`.
  An explicit `store: true`, background mode, another OpenAI-compatible endpoint, OpenRouter model-rerouting fields (`models`, `model`, `route`, `preset`, or `@preset/` IDs), or a custom context-management request keeps the model on text compaction.
- **Claude**: direct Anthropic, [OpenRouter's Messages endpoint](https://docs.mindroom.chat/configuration/models/#claude-through-openrouter), and Vertex AI Claude on Sonnet 4.6 and later, Opus 4.6 and later, Haiku 5.5 and later, Fable, and Mythos models.
  On the direct Anthropic API, MindRoom requests on-demand compaction (`compact-2026-09-04`) before a reply whose request would exceed the configured trigger, or during eligible idle compaction, without a 50,000-token minimum.
  If that on-demand prefix cannot be compacted or the resulting reply still exceeds the trigger or replay limit, MindRoom falls back to its normal pre-reply pruning and text compaction.
  Direct Claude skips its signed protocol if a raw override replaces `messages` or explicitly sets the older `compact-2026-01-12` beta.
  OpenRouter and Vertex AI Claude use provider-triggered compaction (`compact_20260112`), which requires a trigger of at least 50,000 tokens.
  Other Anthropic gateways, and OpenRouter models with a `models` or `fallbacks` list, use text compaction; an authored `compact_20260112` policy is sent as written.
  `pause_after_compaction: true` is rejected because MindRoom needs the provider to continue its response.
- Gemini, Chat Completions, and all other providers use text compaction.

Native compaction also requires compaction to be enabled, replay of all history (no `num_history_runs` or `num_history_messages`), no `max_tool_calls_from_history`, and a trigger below the replay window minus `reserve_tokens`.
The trigger must leave room for history beyond the system prompt and tools, and beyond the incoming turn on provider-triggered routes.
An explicit `compaction.model` or a [scheduled task](https://docs.mindroom.chat/scheduling/) with a `history_limit` uses text compaction instead.
If a request already exceeds the replay window minus `reserve_tokens`, MindRoom uses text compaction unless direct Anthropic can first compact the stored prefix enough for the reply to fit.
Native checkpoints survive restarts and are tied to their provider, configured model `id`, and endpoint; after a switch to another `id` or endpoint, the conversation is rebuilt from its full stored history.
Changing only a `request_params` model override keeps the checkpoint stored; on OpenRouter Responses the override turns native compaction off, so the checkpoint is not replayed while the override is present.
When that history then needs text compaction, it starts from the latest Claude checkpoint's summary instead of summarizing everything that checkpoint covers again, as long as the summary and turns before it are still the ones its request replayed and any remaining turns fit; OpenAI checkpoints are encrypted, so they are skipped.
If a reply's request still would not fit, for example after a very large tool result, native compaction stays off for the rest of that reply and it [compacts as text](#compaction-during-a-reply).
A completed response that carries a provider checkpoint logs a `Native compaction checkpoint` event with the trigger (`threshold_tokens`, `null` for an authored policy) and the checkpoint's serialized size in characters (`checkpoint_chars`).
The `Compaction summary chunk` events and the `compaction_*` fields of `Dispatch pipeline timing` cover text compaction only.

### Idle compaction

After a reply, MindRoom can summarize a large Matrix conversation in the background by reusing the reply's warm prompt cache on the same model.
With `idle_seconds: null`, it schedules warm compaction just before expiry on routes with a fixed cache TTL, such as Anthropic or Ollama with its default or a positive `keep_alive`.
That is about 3 minutes 24 seconds for a standard Anthropic cache or 50 minutes for an extended cache.
Routes with elastic caches, such as Gemini, OpenAI, and Codex, need an explicit `idle_seconds` to try warm compaction, even with `prompt_cache_retention: "24h"`.
On eligible direct Anthropic and OpenAI or OpenRouter Responses routes, warm compaction saves a native checkpoint instead of writing a text summary.
Warm compaction skips a scope if its explicit summary model does not match the active model under the [same connection rules](#agent-compaction-settings) for named Codex connections and explicitly selected Claude Code profiles.

Set `defaults.compaction.idle.allow_cold: true` to pay for a fresh text summary when no usable warm prefix is available (boolean, default `false`).
Cold compaction uses the scope's authorized summary model, including an explicitly configured route on a different connection, only when its accumulated stored replay passes the ordinary compaction trigger, and keeps the newest raw messages.
Idle compaction does not try alternate summary routes after a failed request or run a cold summary after a failed warm request.
Cold and long-running warm compaction are best-effort and yield to new replies, authorized manual compaction, and runtime replacement.
A schedule with a positive `history_limit` can trigger this maintenance, but its runs still get only their capped recent raw history plus any saved summary.
A tight observed budget can prevent cold compaction if the new summary and capped tail cannot be shown to fit.
Missing measurements and older, smaller measured windows can still constrain the fold, even after a larger window is seen or the earlier runs are summarized.
An older schedule that recorded a first-use prompt size but no cap can bound the summary using its current configured replay window, without assuming how much raw history it needs.
One task's spare budget does not make room for another task's replay.
A prompt-only schedule (`history_limit: 0`), a resolved thread, or an authored scope replay limit does not qualify.
A fresh summary does not warm the conversation's cache, but it can spare the next ordinary reply from having to summarize the backlog.

Set `idle_seconds` to a positive integer to choose the quiet interval; `null` uses the warm deadline when available, or 60 seconds when cold compaction is allowed.
With `idle_seconds: null` and cold compaction enabled, a schedule with a positive `history_limit` tries eligible warm compaction by the earlier of the usual warm deadline and 60 seconds of quiet.
The warm threshold defaults to half the ordinary trigger; set either `threshold_tokens` or `threshold_percent` (of the replay window), not both.
`idle.timeout_seconds` is a positive float (default `60`) that limits each idle request, while shorter `compaction.timeout_seconds` and provider timeouts still apply.
For example, to give a slow Ollama or OpenAI-compatible summary route up to 1,800 seconds, set both compaction timeouts to `1800` and set `extra_kwargs.timeout: 1800` on that model if its transport would time out sooner.
Direct Anthropic native compaction uses a 600-second transport timeout by default, which you can also override with `extra_kwargs.timeout` on that model.

Set `defaults.compaction.idle.enabled: false` or `defaults.compaction.idle: null` to turn it off without changing foreground compaction.
Agents and teams inherit these settings and can override individual fields or set `compaction.idle: null` to opt out.
With foreground compaction already enabled, setting `allow_cold: true` or a non-null idle interval, threshold, or timeout also opts in when inherited idle compaction is disabled or null.
An explicit `compaction.idle.enabled` takes precedence; `allow_cold: false` or null clears alone do not opt in.
An agent or team can clear an inherited `allow_cold` or `timeout_seconds` with `null`, restoring `false` or `60` respectively.
Idle compaction sends no standalone Matrix notice; a completed summary or checkpoint appears in the next visible reply's compaction seam.
It also appears in logs, the usage ledger, and `compaction:before` and `compaction:after` hooks with `kind="idle"`.

### Manual compaction

Add the `compact_context` tool to an agent's `tools` to let it request compaction itself.
Its optional `focus` tells the summary what to emphasize or omit, for example `compact_context(focus="Keep the benchmark results; drop the setup attempts")`.
When called inside a running turn, it triggers immediate mid-turn compaction before the next model request of that turn (for a team member, before the team leader's next request in the team scope) and always uses text compaction, even when automatic compaction is disabled.
When called outside a running turn, it falls back to scheduling compaction before the next reply in the same conversation.
It requires a summary model with a `context_window` and the same 2,000-token summary input budget; otherwise the tool returns `Error: Compaction is unavailable for this scope because ...` with the reason.

From chat, use `/compact` (or `!compact`) to compact now without another message.
`/compact <agent_or_team>` requests it for one agent or configured team; `/compact` alone requests it for all of them.
Both forms only reach agents and configured teams you may address that already have a conversation here.
The conversation is the thread, or the whole room for an agent or team in room mode; for a thread-mode agent, send it inside the thread.
The command acknowledges each target. Targets report estimated history tokens before and after compaction in separate notices.
If a reply is in progress or waiting for approval, compaction waits behind it. Replies queued behind compaction wait for it to finish.
In a target's contact room, compaction still runs before its next reply instead of sending a separate notice.
If the target's recent room history has not synced or needs repair, the immediate fold is skipped and the request stays pending for its next reply.

## Team History and Compaction

Named teams accept `num_history_runs`, `num_history_messages`, `max_tool_calls_from_history`, and `compaction`, with the same meaning, limits, and mutual exclusion as for agents.
The team's shared history uses the team's own settings, never a member agent's, and the team model's `context_window` sets its replay budget.

[Ad hoc teams](https://docs.mindroom.chat/configuration/teams/#ad-hoc-teams) have no `teams:` entry, so their history and compaction settings come from `defaults`, not from any participating agent.
Team members keep no history of their own.
