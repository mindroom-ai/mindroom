# Read delivered inline results in the same attempt

A second call to a source can return a different value, and a deliberate save only helps if the caller plans it before reading.
Previously, even an exact ID could not retrieve a direct inline result before it was pruned or folded into a summary.

Allow the owning attempt's authorized callers to look up a successful direct inline result during tool dispatch if the result was present in the request that produced the current model step.
Successful means the loop did not report the invocation as failed, regardless of status fields in the returned data.
This does not extend recall to a sibling result from the same batch, an earlier attempt's input, failed or withheld results, media, or saved-output and background-job receipts.
Recall uses the final, policy-approved text, including plain text that replaced a file receipt.
It never falls back to the original receipt or reads the file.
Mixed reports that quote receipts are recallable as text; they do not grant access to a nested result or file.
A verbatim appended notice does not change the recalled text; a notice that reserializes a structured result is not unwrapped.
A job handoff remains a handoff even when its text is rewritten.
The live view ends when dispatch ends, including on cancellation, and cannot be read from a retired attempt.

Discover a result with a literal from its output and use the returned tool-call and message IDs to page it.
The canonical call ID can differ from the provider's pairing ID, and a “last result” would be ambiguous when tools run in parallel.
Discovery costs an extra lookup when the IDs are unknown; it does not promise faster execution than reading again.
A missing, ineligible, or no-longer-visible result is not found; if a call ID names multiple visible messages, use the message ID to disambiguate.
A message present in more than one recall source is still one result.

Reference existing messages rather than adding a cache or storing a second copy of the output.
Keep replay, prompts, provider transcripts, and disk recall eligibility unchanged.
