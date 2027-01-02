# Native vector memory

## Boundary

Replace the embedded Mem0 implementation of `MemoryProvider`, not the separate optional Mem0 toolkit, the memory facade, file memory or plugins.
The ordinary `memory` tool, prompt recall and completed-turn handoff must select one provider and one set of records.
Accept previously valid `mem0` selectors as the same built-in as `vector`, including agent overrides and mixed built-in teams.
Keep the existing embedding and extraction destinations, private execution identities and policy checks, including after reload.

## What counts as equivalent

The async add path used in `mem0ai` 2.2.1 is additive, not an LLM-driven update or delete pass.
It uses up to ten recent messages and the ten nearest existing facts in the write scope, then asks the extraction model once for new facts.
Use the licensed Mem0 2.2.1 extraction instructions and examples verbatim: a short rewrite would cost fewer input tokens but change what the model is asked to remember.
The configured provider still controls output limits and reasoning.
Keep speaker labels in the rendered evidence, but treat model-supplied IDs and links as non-authoritative and retain attribution only as descriptive metadata.
Retain the useful recent context even when a turn produced no fact, not a second permanent transcript or a log of deleted facts.
Separate established context from evidence in the new messages, preserve speaker attribution and dates, and skip repeats without suppressing new events about a familiar subject.
Manual additions and redacted call transcripts also use extraction, while explicit edits replace one record by ID without consulting the extraction model.
Unlike the upstream salvage path, do not accept partial or repaired JSON, or report a successful write on malformed output or failed persistence.

A search embeds its query once and ranks only visible records across the agent and its configured teams.
Retain the old semantic score `1 / (1 + squared_l2_distance)` and accept squared distances up to 1.8, not a cosine cutoff on unnormalized vectors.
Standard prompt recall still takes at most three facts; listing still covers only the agent's own scope.
Equal text in different scopes represents different editable records.
No graph, optional entity boosts, hybrid search, reranker, automatic contradiction rewriting or new model aliases are required.

## Why a mutable SQLite store

A knowledge collection represents a published snapshot of source files, and normalizes vectors and collapses duplicate chunks.
A fact is primary data, individually editable and scoped before ranking, so reuse vector encoding and bounded numerical work without pretending facts are files.
Start with exact search in batches rather than a second index, global cache or service that needs to track every mutation.
Keep the existing agent and shared team storage boundaries and separate incompatible embedding configurations.
Never hold a database transaction across model calls; validate and embed the facts first, then serialize duplicate checks, writes and recent-context updates in one transaction.
Each off-loop database operation owns and closes its connection before storage handoff, including on cancellation.
Provider clients must have explicit owners too, rather than relying on finalizers or patching third-party factories.

## Upgrade and proof

An automatic startup bridge follows the existing per-member team merge and must not race it or promote an unrelated member record into a team.
Import original IDs, fact text from Chroma metadata, timestamps, scope, metadata and compatible vectors without extraction or paid re-embedding.
Respect the historical unprompted local embeddings; matching dimensions alone do not prove compatibility.
Protect verified private roots and inactive collections, do not import auxiliary entity rows or ambiguous shared history, and retain the source for recovery.
An interrupted import must be restartable, never serve a partial replacement, and never replay old facts over subsequent edits or deletions.
Converged startup must not scan the data again.

Compare the two implementations on the same conversations, models and questions, separately checking extraction and retrieval.
Exercise real client failures, denied destinations, usage attribution, cancellation, restart, private isolation and cross-member edits as well as the happy path.
The change is not a reason to run a migration on a live deployment.
