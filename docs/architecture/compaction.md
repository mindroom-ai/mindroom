# History compaction

This page records the reasons and guarantees behind portable history compaction, before and during a reply, its summary rows, and seen-message tracking.
User-facing behavior is in [Context Window](../configuration/history.md#context-window), and request sizing is in [token counting](token-counting.md).

## Terms

- **Scope**: the agent or team whose stored history a conversation's session holds, also called the session's owner scope.
- **Seen ids**: the Matrix event ids that the replayed history already represents.
- **Fold**: a compaction during a reply.
  A scoped fold adds a summary row to the scope, and a run-local fold changes only its own run (see [Where the summary replays](#where-the-summary-replays)).
- **Cut**: the removal of stored history that an edit or redaction causes.
- **Barrier**: a summary row without text, which only retires the summaries before it.
- **Replay window**: the model's context window, or `replay_window_tokens` when that is smaller.
- **Limit**: the replay window minus `reserve_tokens`, which no request should exceed.
- **Trigger**: the configured compaction threshold, never above the limit.
- **Client-triggered native route**: a provider route that writes a native checkpoint only when MindRoom asks for one, such as the direct Anthropic API with on-demand compaction.

## Guarantees

- Compaction never deletes a run, so when an edit or redaction removes a summary, the runs it covered from before the cut replay again.
- The summary rows are authoritative: `session.summary` is derived from the owner scope's latest row on every read.
- A summary cut off by the output limit, a content filter, or a tool call is never stored.
  A route that reports no stop reason cannot show a cut-off, so its summaries count as complete.
- Replay never drops a saved summary, so a summary that would not fit beside the rest of the request is not stored.
- A scoped fold survives a crash of its turn: the restarted attempt replays its summary and knows which tool calls already ran and what they returned.
- Regenerating the reply to an edited message removes every summary in that reply's scope that covers a run which answered the message; the summary of a run that only read it stays, with the old text.
- After a redaction, the scope's next ordinary reply, `/compact`, or idle compaction removes every summary that covers a run which answered, read, or wrote the message.
  An approval resume only blanks the deleted message's text, because a cut would also remove the waiting run (see [Redaction](bot-runtime.md#redaction)).
- Summaries written when compaction deleted runs are an exception to the guarantees about edits and redactions (see [Cuts](#cuts)).

## Stored history

- Runs are saved whole from in-memory snapshots, so a stale save can arrive after a compaction or a redaction has moved on.
  A full save is therefore refused once the run, or a member's team run, has completed, or once a cut has removed it.
  Three writes still replace a completed run: an interrupted record, which holds what the user saw or heard, the blanking of deleted messages before an approval resumes, and the removal of a recovered run from history once its turn was interrupted too often.
  Facts added after a run ends, such as its reply event or delegation state, are patched onto its stored row.
- A compaction, a redaction, and an approval's completion can overlap on one scope, so each append checks, under the write lock, that the history it summarized is still the stored history.
- Compaction appends a summary row positioned after the newest run it covers instead of moving runs into a second store.
  Keeping two stores consistent produced repeated bugs once summaries had to cover part of a running turn (see `docs/dev/2026-10-12-compaction-log-store-design.md`).
- A completed approval moves to the end of the log, after the turns that happened while it waited, because its continuation saw them.
- Seen ids are derived from the loaded runs and the summary rows after the latest barrier rather than stored, so they follow the remaining history after a compaction, an edit, or a redaction.
  A second copy in session metadata would outlive the runs an edit removes and hide their messages from the regenerated turn.
  So a team turn records the events it consumed only in its stored run.

### Cuts

- An edit or redaction deletes the earliest run or summary row that matches it (see [Guarantees](#guarantees)) and everything after it, because later output may build on it.
- Barriers survive cuts, so retired summaries never replay again.
- A cut removes a run whole: when a removed run folded into an earlier summary row, the cut starts at that row.
  The running run of every removed fold row is fenced: a turn still running after the cut stores nothing more.
- Summaries written when compaction deleted runs cannot be split by run.
  While such a summary is in force, redacting an event it may contain cuts at it, removing every run and summary row of the scope.
  Redacting any other stored event cuts there and also retires every summary of the scope with a barrier, because the event ids recorded for such a summary may be incomplete.
  An edit leaves such a summary in force, even when it may contain the edited message.
- Retiring summaries also removes every run that folded mid-turn, because its stored part starts mid-turn and would replay without what it built on.

## Manual requests

- `/compact`, or `compact_context` called outside a running turn, stores a request that the `/compact` run or the compaction before the scope's next reply reads.
  A compaction clears only the request it read, so a newer one queued meanwhile stays.
  A failed request is cleared too, because it would otherwise retry on every reply.
  If the conversation changed before any summary was stored, the request stays, so the next reply compacts the new state; once a part is stored, the request counts as done.
- Inside a running turn, `compact_context` compacts before the scope's next model request, whatever the request's size and even when automatic compaction is off.
  It never runs as a background job, because it acts on the enclosing model loop.

## The summary request

- On a warm prompt cache, compaction first sends a fork: the reply's own prefix with the compaction prompt appended, so the provider reads the history from its cache.
  During a reply, that prefix is the live request.
  Before a reply, for `/compact`, and when idle, it is the system messages and the stored history, without any incoming message.
  The system messages and tools then come from the last request that MindRoom remembers, because that is what the provider cached.
  The fork keeps the tools, system prompt, and thinking setting unchanged, and sends the prompt as transient context so that Claude and OpenRouter cache breakpoints stay on the reply's prefix.
  It keeps replaying provider checkpoints, but OpenAI Responses routes leave out the automatic compaction trigger, which does not change the cached prefix.
- A fork needs the model and connection that wrote the newest answer, which can be a configured fallback, a prefix that still matches the request of the newest assistant answer within the route's cache lifetime, and room in the model's real context window.
  `src/mindroom/history/summary_fork.py` lists what else rules it out, such as structured output, a provider compaction policy in the model config, or provider checkpoints that it cannot prove cover the history the summary replaces.
- The fork's prompt asks for only the conversation and tool activity, because the resumed agent already receives the system prompt, tools, and standing context again.
- A fork that is ineligible, refused, calls a tool, or fails falls back to a tool-less XML summary request.
  After a failed fork on the original model, backup summary models go before it, because its route just failed.
  A failure ends the compaction instead when policy forbids another request, when no route is left that could succeed, or when a retry would repeat work a hosted tool already started.
  Idle compaction never falls back, because it exists to use the cache while it is warm.
- With the built-in prompt, both the fork and the XML request require at least two Markdown headings with nonblank bodies before the summary can replace any replayed history.
  This catches unstructured or single-section refusals without judging what a summary says.
  After a format rejection, an already-permitted fallback can get a fixed reminder if it fits, without carrying the rejected draft forward.
  An authored prompt can use a different format.
- The destination history budget guides the generated summary body after reserving space for the replay wrapper.
  This is prompt guidance, not a wire output limit: lowering `max_tokens` can truncate the handoff or leave no room for reasoning.
  Guidance is omitted if it would prevent the same XML input or warm fork from fitting.
  A cold tokenizer's byte bound still protects replay validation, but it can overstate the wrapper enough to make a positive replay budget look unusable.
  A prompt target, including for a tighter retry, requires a measured wrapper.
  When replay guidance applies, XML summaries carried into another chunk or produced by a smaller route are asked to leave extra room for new history.
  Replay and rewrite checks still decide whether the whole summary may be used, and nothing saves a truncated response.
  Run-local XML omits replay-budget guidance because the rewritten request has its own fit check.
  A measured replay overrun gives a body budget after the wrapper, so the same XML input can use its one retry if tighter guidance fits and no provider work has committed.
  A final rewrite must also fit beside the kept live content, which may already fill the window, so a rewrite rejection does not trigger a tighter retry even though an eligible fallback can still produce a fitting rewrite.
  A provider output-limit stop calls for smaller input rather than tighter guidance because the draft was truncated, not measured as an oversized replay summary.
- The XML request turns off the provider's own retries, because the summary retry policy owns them, and the prompt cache, because a one-off summary never reuses its prefix.
- On the Claude routes, the XML request leaves out the authored `thinking` setting, and on GitHub Copilot the `reasoning_effort`, because thinking spends the output budget the summary needs.
  A Claude effort level is still sent.
  A Claude model that thinks by default, such as every Claude 5 model, still thinks, because only some models accept a setting that turns thinking off.
  A model whose default reasoning level is `off` keeps that setting.
- The XML request keeps the route's transport timeout, because a shorter authored provider timeout must still apply; the summary call's own `timeout_seconds` deadline cancels a slower request.
- A summary input that shrank after a failure keeps that size for the compaction's later chunks, because they would otherwise repeat the failure, and a slow model spends its whole timeout on each one.
  A chunk still grows to hold its first run whole.

## Where the summary replays

- The summary is the first history message instead of part of the system prompt, so adding it changes neither the system prompt nor the tools, and minimal agents with a string system message see it too.
  While the prompt cache is warm, a conversation can keep sending an older system prompt or `MEMORY.md` copy; a compaction can end that, and then instruction or memory edits made since enter the system prompt.
- After a fold, the summary follows that turn's durable prompt and standing turn context instead, in the rewritten request, its resume, and later turns while that run replays first.
  A fast model that reads the prompt last restarts the request even when the summary records it finished (evidence in `docs/dev/2026-10-10-compaction-unification-design.md`).
  Approval resumes and later turns reproduce that prefix byte for byte.
- The scope's summary is marked as history, so it is never stored in a run, and an approval resume rebuilds it with the rest of its history.
- A fold is run-local when its run may not replay stored history (team members, workflow participants, scheduled tasks with `history_limit: 0`), or when its run stores in no scope (listening turns).
  A run-local summary is an ordinary message of its own run, covers any history the request did replay, and is saved only when that run is.
  A conversation's first turn has no stored history yet, but its fold is still scoped.
- A scoped mid-turn fold can save an intermediate XML summary only when it covers whole runs from the start of the stored history and fits the reply's history budget on its own.
  The summary and the uncovered suffix together must not exceed the estimated size of the original replay projection; this does not guarantee a fit under a later replay policy.
  The saved summary must leave room for at least an excerpt of the next run in the smallest planned summary route's XML input budget, with headroom for both the serving route's estimate and the largest tokenizer-family margin because a restart can change routes or warm a previously cold tokenizer.
  Focused compaction and requests that did not replay the full stored basis do not save intermediate rows.
  Any configured or effective replay limit, including a scheduled message cap that the current history fits within, disables intermediate rows because a later replay can drop older messages but keep their summary.
  A turn paused in the same session blocks further intermediate rows without invalidating an otherwise valid final fold.
  A config reload observed by the last admission check inside the write transaction blocks that checkpoint and stops further checkpoints during the fold, because approval can resume with different replay limits or provider settings.
  Reload is not synchronized with commit, so a checkpoint admitted before reload can still commit.
  Committed checkpoints remain ordinary saved summaries; later run or message caps limit raw history, not the saved summary.
  Intermediate rows are also disabled when the request has a native checkpoint or enables native replay, the primary can bind pending tool calls or signed thinking to the replayed prefix, the turn has used a fallback, or the primary has configured fallbacks.
  A route that manages its own history also blocks intermediate rows unless the request uses explicit portable replay without a native checkpoint.
  When a model stage hides an explicitly stored Responses route, even the outer request's portable replay flag does not permit intermediate rows, because the stage can rebuild the request without that flag.
  An approval resume rebuilds history from storage, so replacing the prefix could invalidate a native checkpoint or signed thinking, or prevent continuation of provider-stored history or a parked session.
  Saving stops at the first chunk that cannot be saved independently, including a chunk with a budget-truncated run or a replayed pruned inline result that an approval resume might no longer be able to look up.
  That chunk and all later chunks stay in memory until the final fold.
  A restart can reuse a saved prefix, but later runs appended to storage during the fold are not absorbed into its proof or summary.
  The live request stays unchanged until the final row atomically stores all current-turn fold effects, so a later failed or cancelled chunk can leave historical progress without folding any of the running turn.
  A historical checkpoint runs the before hook for its own runs, but only the final fold reports success and runs the after hook.
  Pre-reply compaction refreshes stored snapshots after each append, but rebasing a mid-turn proof must keep its original uncovered runs so its final fold still matches the live request.

## Sizing

- History is fitted once before a reply, and the mid-turn hook checks every model request of the reply, the first included.
  Both use the same sizer, but neither passes its size to the other, because they size different requests: the provisional first request, and the one that is sent, with its receipt and notices.
- Before a reply, an eligible client-triggered native route is tried before text compaction, even above the limit, because a text summary would replace the original prefix.
- Up to the limit, text compaction skips a trigger that the request would still reach with the summary as its only history, because it would rewrite the summary on every reply.
- A provider-reported size wins even when the estimate is larger.
  The estimate carries a family margin that counts most text high (see [token counting](token-counting.md#evidence)), so taking the larger count would compact conversations early on every reply.
- A reported size counts only for a request that extends the one it was reported for, with the same prompt, tools, history, model, and endpoint; otherwise the route estimates the whole request.
  After tool outputs are pruned, the size is never below the last reported size minus the estimated savings, so losing the report does not look like savings.
- Trimming still uses estimates, since only they can size a candidate subset of runs.
- The history estimate keeps its margin because no fixed tokenizer fits every provider.
  On one Qwen thread, tool results counted 1.49 times their characters / 4, tool call arguments 1.44 times, and assistant text 1.20 times.
  There `o200k_base` still undercounted by about 10%, and a history estimated under the trigger went out as a 126,847-token request in a 128K window.
- Incoming `File` attachments are filtered before history preparation, so that sizing and wire requests agree, and are selected again from the raw media when the turn falls back to thread replay.
  Text files share 50 KiB per turn, and all files share half the remaining headroom below the limit, so an oversized attachment cannot fill the replay window and disable mid-turn compaction.
- A stored summary is sized as the reply's route sends the summary message, never below its text's count, because the next request is checked with that route's estimate.
- During a reply, what the fold keeps stands in for the static prompt of the scope's next reply, which is unknown when the fold commits.
  A next prompt much larger than the current one can still fail on the summary, and a current prompt that fills the replay window refuses every summary.

## Folds during a reply

- An assistant exchange of the current turn consumes the wake prompt, job handoffs, room activity, approval receipts, and parent steering before it, so the next fold removes them from verbatim replay; unread ones stay after the summary.
  Summaries read folded wakes, handoffs, and steering to carry unresolved work forward, but leave out standing context and one-time notices.
  Queue notices follow the live queue and are never consumed by compaction.
- The request keeps each tool batch whole, but the XML summarizer reads every folded message as its own unit.
  A model can read several large files in one parallel batch, and a batch larger than one summary input would be cut short and lose the later results.
  Each tool result therefore names its own tool and arguments.
- A scoped fold stores its summary row and the messages it took in one transaction, because the rewritten request no longer holds those messages, so the run's next checkpoint or final save would drop them.
  A folded message never replays again, whichever copy of the run is saved later.
- The row keeps the event ids the running run had answered and read at the fold, so a cut finds what the fold summarized even after that run's row is gone.
- A scoped fold's in-memory effects and its success notice happen together with its commit, even when the turn is cancelled meanwhile, so a stopped reply never reports a stored fold as failed.
- An interrupted record leaves out exactly the calls the stored summary holds.
- An automatic fold that is refused or fails pauses automatic folds during the reply, unless it only lost to a concurrent change of the conversation.
  Any fold, automatic or manual, that leaves the request over the limit pauses them too, because folding again would only summarize each new tool result before the model saw it.
- Keeping a refused summary only in the current request was rejected, because the turn's folded tool calls and results would be stored nowhere.
  Storing it with the run was rejected too, because it would replay beside the raw runs it covers.
- A run-local summary has no later reply to protect, so it only has to fit the model's own window; an automatic one that does not fit fails the reply.

## Native checkpoints

- In native replay, a checkpoint stands in for the transcript before it only on its own route.
- Text compaction starts from the latest readable native checkpoint, because the provider already summarized everything its request replayed.
  Re-summarizing that history after a model switch took a local model over an hour.
- The summary input holds the checkpoint's own run from the checkpoint on, as native replay sends it.
  Reading that run whole summarized again what the checkpoint already held: in one thread it made a 408,592-token summary input, almost all of it tool output from before the checkpoint.
  A checkpoint made after an answer covers its whole run, so the input starts with the next run.
- The checkpoint's text also covers its run's prompt, so the summary built on it always covers the whole run, and an edit or redaction of the prompt removes both.
- Each checkpoint records a digest of the summary and run ids its request replayed, and text compaction uses it only while those still precede its run.
  They can stop doing so because a completed approval sorts after the turns it waited for, and retiring a legacy summary keeps its runs.
  Text compaction does not use a checkpoint without that record, although native replay on its route still accepts one.
- Native replay is turned off when a checkpoint on the route is known not to cover the runs before it, because the request would silently skip them.
- A checkpoint too large to leave room for the rest of its run in the summary input is not used, so compaction still progresses.

## Limitations

- Stored history grows until the conversation is deleted.
- On a route whose model window exceeds its replay window, a refused fold can leave a request over the model's window when one tool batch outgrows that gap, and the reply then fails with a provider error.
  Tools with output files save outputs above 50 KiB to the workspace by default, so it takes several large parallel outputs or a tool without that support.
  Storing the summary in that case was rejected, because it would answer that reply but fail every later reply that replays it.
- Folded requests' usage lives in the run's metadata, so it is lost when the run saves neither a checkpoint nor its final record after the fold.
- An edit or redaction of a recent turn while an approval of an older turn is resuming can leave the resuming run unfenced, because that run sorts before the recent turn, so its completion can store content derived from the cut turn.
  This happens when the run was paused before that turn (`tests/test_summary_rows.py::test_a_pending_approval_before_the_cut_survives`), or when the resume's fresh session replays turns stored after the run's mid-turn fold.
- A voice-call reply runs outside the conversation's lifecycle lock.
  An edit or redaction of an earlier turn that lands after the reply folded mid-turn removes the reply's run row and fences it, and its answer is not stored.
