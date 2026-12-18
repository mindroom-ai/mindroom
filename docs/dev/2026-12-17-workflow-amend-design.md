# Changing the future of a running workflow

An agent that discovers a regression during testing should be able to insert a benchmark before review, even when the original script had no such branch.
Cancelling first can interrupt a write whose outcome nobody knows, and an edited resume can deliberately run changed calls again.
Neither is a safe way to express “keep everything up to here”.

## Two different promises

`steer` sends the owner’s instruction to the script’s ordinary inbox.
Delivery does not imply that the script reads or follows it, and replay must not add it to an earlier read.
`amend` proposes a complete replacement script and a reason, not a patch to a Python frame or an edit to the saved workflow on disk.
It needs no planned checkpoint, but acceptance is asynchronous and there can be only one outstanding proposal per run.
A receipt must distinguish queued from applied, rejected and overtaken by termination.
The owner needs the decision, author, reason and source identities after restart, while the room needs a short progress entry without source or private mail.

## What counts as past

The cut is immediately before a new top-level durable call or a successful return from `main`, never in the middle of a call, a fan-out or a nested workflow.
A group receipt alone proves nothing about completion of its branches, including branches still waiting for a concurrency slot.
The original script may therefore continue to do work while a proposal is pending, and a human or peer wait may delay it indefinitely.
The cut and a competing submission, report or stop must have one order, including when a gateway reply is lost.

The candidate must reproduce the entire recorded prefix, not just the keys it happens to visit.
Every lane must agree in order, call identity and multiplicity, including group membership, nested source pins and recorded reads, but concurrent lanes need not arrive in the same wall-clock order.
Ordinary resume matching is too permissive here: it can attach by key alone in one attempt, run changed calls, or repeat uncached work and failures.
During validation only the original outcomes are available, including spills and caught errors, with no dispatch, new snapshot, progress publication or peer consumption.
Missing evidence, a changed or omitted call, an extra branch call or a validation error must not authorize a new effect, even if the script catches an exception.
A rejected proposal leaves the original continuation in charge.
Recovery of the same source can use an opaque group's positional identity and each descendant's recorded call without treating the opaque arguments as evidence for different code.
An ordinary cache hit can carry forward exact proof, but it cannot create proof that the original call did not record.
Acceptance durably transfers authority to the new source before its first new effect and fences the old continuation, including cleanup code.
Automatic recovery must respect the protected prefix, whereas an explicit resume of a stopped run retains its separate rerun contract.

## Authority and limits

A change to live code or input can spend the original run’s authority, so knowing the run ID or sharing its agent name is insufficient.
Only the initiating owner in the same conversation with sufficient current authority may intervene, subject to ordinary tool policy and approvals.
Neither a child nor a narrower caller may use these controls to borrow the run’s grants.
Changing the future cannot refresh working time, spending limits, approvals or cancellation rights, or create another managed job.

This is a guarantee about recorded workflow operations, not arbitrary Python.
As on resume, Python can execute again and must be deterministic between recorded calls, with external effects performed through the workflow SDK.
Validation belongs in the script execution environment, never in the engine process.
It cannot prove termination, undo direct Python writes or tell whether an identical new call in the future was intentional.
