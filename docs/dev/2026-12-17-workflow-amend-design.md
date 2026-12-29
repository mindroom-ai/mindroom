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
The owner needs the decision, author, reason and source identities after restart, while public progress and tool trace previews need only a short entry without source or mail.
The existing interactive approval card is a separate room event that can expose arguments to room members, so do not infer privacy from those previews.
Whether to change that audience is independent of replay and has no bearing on whether the candidate can take over.

## What counts as past

The cut is immediately before a new top-level durable call or a successful return from `main`, never in the middle of a call, a fan-out or a nested workflow.
A group receipt alone proves nothing about completion of its branches, including branches still waiting for a concurrency slot.
A subsequent call on the same lane proves its earlier group returned, so recovery cannot treat that group as open for new branch work.
Source lookup is a read, not a boundary that can give the replacement authority.
The original script may therefore continue to do work while a proposal is pending, and a human or peer wait may delay it indefinitely.
The cut and a competing submission, report, shutdown or stop must have one order, including when a gateway reply is lost.
Seal exactly the offered SDK rows in the same transaction that changes the proposal from queued to validating, so a restart never has to guess where the worker parked.
Restore those rows' prior protection on rejection, but retain the seal if validation was interrupted and its transient view was lost.
A merely queued proposal has no joined cut, so recovery can reattach earlier waits and continue partial groups without downgrading prior seals.

The candidate must reproduce the entire recorded prefix, not just the keys it happens to visit.
Every lane must agree in order, call identity and multiplicity, including group membership, nested source pins and recorded reads, but concurrent lanes need not arrive in the same wall-clock order.
The same history and matching rules serve ordinary resume, recovery and validation, but ordinary resume can attach, reconcile or rerun where validation must only read a settled exact match.
A recorded error, including evidence that a call might have written, can be replayed as that same error without attempting the operation again.
A script peer effect and its recorded workflow outcome share one transaction because recovery cannot infer which reads and writes really happened from a second receipt ledger.
Session mail is consumed with the turn's claim, not with an unrelated later job or the subsequent model response.
During validation only the original outcomes are available, including spills and caught errors, with no dispatch, new snapshot, progress publication or peer consumption.
Missing evidence, a changed or omitted call, an extra branch call or a validation error must not authorize a new effect, even if the script catches an exception.
Admitting a result reference does not prove delivery: validation needs the complete recorded body for that generation and must discard the candidate if the SDK cannot decode it.
A recorded call failure is itself an outcome, not a failed retrieval.
A rejected proposal leaves the original continuation in charge.
Saved workflows and fan-out branches can observe Python container types, key types, order and object identity, so sorted JSON cannot prove that two inputs are the same.
Only ordered plain values without aliases can establish this proof.
Recovery of the same source can use an opaque group's positional identity and each descendant's recorded call without treating the opaque arguments as evidence for different code.
An ordinary cache hit can carry forward exact proof, but it cannot create proof that the original call did not record.
Acceptance durably transfers authority to the new source before its first new effect and fences the old continuation, including cleanup code.
During shutdown an earlier transaction admission may commit the transfer but cannot start the next call, and a transfer still waiting for admission must retry.
The current continuation can report its result or error until it is revoked, without reoffering a proposal during that drain.
Automatic recovery must respect the protected prefix, whereas an explicit resume of a stopped run retains its separate rerun contract.

An abandoned call is outside mandatory history only when fenced recovery proves that generation ran no observable operation.
Its position still shows whether an earlier group joined, and it cannot relax an earlier seal or replace an unknown or previously observable outcome.
The private generation bit is stored with settlement because acknowledgement loss or a second crash must not turn a proved-unstarted call back into an obligation.

## Authority and limits

A change to live code or input can spend the original run’s authority, so knowing the run ID or sharing its agent name is insufficient.
Only the initiating owner in the same conversation with sufficient current authority may intervene, subject to ordinary tool policy and approvals.
Neither a child nor a narrower caller may use these controls to borrow the run’s grants.
Reload to Code Mode-only availability can reject a candidate even after an offer without depriving the original workflow of its existing authority.
A Stop decision fences new activity before worker revocation completes, without undoing an already committed receipt.
Changing the future cannot refresh working time, spending limits, approvals or cancellation rights, or create another managed job.

This is a guarantee about recorded workflow operations, not arbitrary Python.
As on resume, Python can execute again and must be deterministic between recorded calls, with external effects performed through the workflow SDK.
Validation belongs in the script execution environment, never in the engine process.
It cannot prove termination, undo direct Python writes or tell whether an identical new call in the future was intentional.
