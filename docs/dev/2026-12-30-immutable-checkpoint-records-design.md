# Immutable checkpoint records

A tool dispatch needs a durable checkpoint before it can have effects, not just when the turn finishes.
For a long turn, the same completed executions cross that boundary many times.
Writing only changed SQL rows does not prevent repeated conversion of the earlier executions.

## Decision

Make a settled execution an immutable value in the running turn, rather than infer that an ordinal or a call ID identifies an unchanged execution.
Keep dispatch, partial results and pending approvals mutable until they settle.
A change to a settled result, including the outcome of an initially queued compaction, replaces the value in the owning run.
A sealed value must not share mutable arguments or worker options with the dispatcher, messages, callers or a previously published session.

The store can use the same encoded value repeatedly, but only its existing transaction rules decide whether to write a row.
An unchanged value is not evidence that a previous write committed, that a row still exists, or that the current session owns it.
Keep reconstruction inside the transaction and publish independent, editable history only after commit.

## Limits

Start with tool executions, whose ownership passes from the batch to the run at settlement.
Messages remain live inputs to provider adapters, image pruning and compaction, and provider attempts share the run envelope rather than owning individual rows.
Neither a second ledger of changes nor a second copy of the mutable transcript for comparison would remove that ownership problem.
Do not trade away checkpoints, validation, or rollback for a lower conversion count.
Count actual conversions through the checkpoint hooks and compare recovered contents with fresh reads separately from any claim about elapsed time.
