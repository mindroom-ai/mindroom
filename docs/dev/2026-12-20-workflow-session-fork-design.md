# Workflow session forks

A fork branches the conversation, not the execution environment.
A transcript of answers would lose evidence the assistant never repeated, including tool results and their provider call IDs.
Continuing the source child would instead share its mutable history, approvals, peer address, and session state.

Use the ordinary session node so registration, replay, admission, and later `ask()` calls keep the same lifecycle and budget owner.
A fork's replay identity includes its source session and the exact keys, digests, and generations of its settled turn prefix; its wire proof still describes only what the script sent.
Keep the ordered child replay row identities and message fingerprints at settlement, including completed model-switch attempts and correction runs, rather than recording another copy of conversation content at registration or looking up the source's latest child on launch.
Seed a fresh, currently authorized child with completed message-only runs so normal replay honors run boundaries and history limits without migrating usage, permissions, working files, or executable tool state.
Preparing the seed in memory until the workflow node owns dispatch avoids orphaning copies if the dispatch fence is lost, and an atomic seed write keeps the prefix whole if a write fails.

Forks need a consecutive prefix of successful turns with verifiable completed replay rows.
A removed row, a compacted source session, a pruned tool result in the cut, unpaired tool messages, or media that depends on an external file or URL prevents faithful seeding.
Ordinary sessions whose earlier exchanges were rebuilt as a transcript also cannot be forked across that boundary, since the original typed exchange is no longer in their active conversation.
The source rows must still be available until the first successful branch ask.
A successful reseed publishes the copied prefix on the matching registration generation in the same transaction as turn settlement.
The seed pins where inheritance ends and which rows belong to each copied turn, so rerunning or nesting can select the requested prefix without rereading a superseded child or replaying the answer being replaced.
Ordinary asks on the same child verify the branch's own rows and respect its local pruning or compaction without rereading the parent.
Nesting or rebuilding uses the branch's own replay rows once it has them; neither operation recreates history from an ancestor that the branch no longer replays in full.
A verified empty restart checkpoint can count toward usage without contributing messages to a cut, but missing evidence or incomplete replay history still prevents a cut.
A file-backed tool result can replay its stored receipt, not the referenced bytes, which may be inaccessible from the new sandbox.
Pin the models the delegating agent permits, the budget fallback, and the effective compaction model with their fallback chains because an unchanged alias does not imply an unchanged destination.
The model pin covers authored configuration such as an Ollama `host`, not the primary operator's routing, credentials, network, or environment settings such as `OPENAI_BASE_URL`.
The execution policy also binds inherited tool availability and MCP server function filters, not MCP endpoints or credentials.
The retained child owns this pin so a restarted job or a new envelope after an approved model switch cannot borrow authority from an earlier check.
Ordinary source attempts record the policy used for execution in their replay rows, and an approval resume under another policy invalidates that row's evidence without blocking ordinary work.
An ordinary immediate switch can use a new live grant for an already configured model, but a run that uses a grant outside its config snapshot cannot certify the original fork policy.
Apply that pin to freshly authorized config and any approval overlay before executing new or resumed branch work, and when compaction selects a route from reloaded config, not when reading a retained outcome.
Only the owning workflow may continue a fork because an ordinary delegation would bypass the branch's lineage and budget.
This check is conservative: a changed execution policy or missing evidence fails closed rather than granting a branch broader access or recovering older content from an audit archive.
No provider cache reuse is implied.
