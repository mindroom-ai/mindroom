# Admit plugin-authored turns without giving plugins another reply owner

Offer an agent-scoped `turn:authored` hook after the conversation lock, authorization, source and participation gates, and existing fixed-response dispositions.
Require a single original Matrix text event whose exact sender, server timestamp, and unedited revision are independently readable, including a human source named by an authenticated steward handoff.
Do not interpret the assembled prompt or a steward's announcement as authorship, and do not let a replay, continuation, or unresolved participation check promote a turn.
The first plugin to return a public-safe fixed reply uses the existing reply settlement, while returning `None` leaves normal generation in charge.
Only the ordinary response path releases a provisional prompt title, and a fixed reply does not claim an ordinary model run.
Bind the same turn to `message:after_response` only when live settlement proves that the final answer reached Matrix, whether it was fixed or generated.
The finished reply's cost is accounted for before this hook runs, so a newly exhausted budget can refuse the isolated capability without switching to an unapproved route.

An isolated completion sends only explicit text to the budgeted agent route that the plugin approved, and it checks the current source, requester, policy, exact destination, and plugin authorization again before the transport sends.
Reuse the provider adapter, one-shot helper, and usage ledger without enabling the normal retry, fallback, history, tool, or request-body logging stages.
Allow only audited direct OpenAI or loopback OpenAI-compatible routes, and do not claim any guarantee about retention on a separately operated endpoint.
The capability is usable only inside its live callbacks and does not make a trusted, in-process plugin a security boundary.

`mindroom.plugin_api.AuthoredTurnContext` is a hook context with `turn: AuthoredTurn`.
An authored hook has signature `async def handle(ctx: AuthoredTurnContext) -> AuthoredReply | None`, with `AuthoredReply(text: str)` selecting the public answer.
`AuthoredTurn` exposes `turn_id: str`, `author_id: str`, `source_event_id: str`, `server_timestamp_ms: int`, `revision: tuple[int, str]`, `text: str`, `agent_name: str`, `agent_user_id: str`, `model_name: str`, `room_id: str`, and `thread_id: str | None`.
The revision of an original event is `(0, source_event_id)` and the IDs on the turn describe the exact author and responder, not the steward.
`await turn.source_is_current() -> bool` rechecks the source, including its direct replacement relations, and returns false outside the callback or when currentness cannot be verified.
`mindroom.plugin_api.isolated_route(config: Config, runtime_paths: RuntimePaths, model_name: str) -> IsolatedModelRoute | None` lets an operator resolve the same effective endpoint and operation before any turn, without opening a connection or loading credentials.
`turn.model_route() -> IsolatedModelRoute | None` describes the live audited operation for the selected model, not an estimate from the agent's default model or a guarantee that a subsequent call is still authorized.
`IsolatedModelRoute` exposes `model_name: str`, `provider: str`, `model_id: str`, `api: Literal["chat_completions", "responses"]`, and `endpoint: str`, with `endpoint` giving the complete credential-free HTTP operation URL.
After checking the route, call `await turn.complete(prompt: str, *, route: IsolatedModelRoute, authorize: Callable[[], Awaitable[Callable[[], bool] | None]], instructions: Sequence[str] = ()) -> str`.
The required idempotent `authorize` callback runs before headers and again after headers, and returns `None` if the plugin cannot verify current consent and the live room audience.
Otherwise it returns a synchronous predicate that reads the plugin's local revocation state without I/O or side effects and returns literal `True` only while that proof is still valid.
Core verifies the current source revision, replacement relations, and requester after awaiting the plugin's proof, so an edit during the plugin lookup still refuses dispatch.
Core rechecks the predicate and live host policy after recording the attempt.
After headers, Core repeats the plugin audience and host source and requester checks, then requires both synchronous predicates to return literal `True` with no intervening await before releasing the private body.
A missing, invalid, or failing proof refuses the body without logging its error details.
This is not an atomic snapshot of Matrix and plugin state: a change that has not been observed locally or occurs after the transport has taken the body cannot recall it.
`IsolatedCompletionError` is the payload-free refusal or failure, and cancellation still propagates as `asyncio.CancelledError`.
`AfterResponseContext.authored_turn: AuthoredTurn | None` identifies the same turn after verified delivery.
Use the [reply revision ID](../hooks.md#message-objects) to bind a result to the completed answer without treating a later edit of the same Matrix reply as that answer.
The same capability can be used in the after-response callback without changing the delivered answer or creating a conversation session.
An ordinary response does not carry the authored turn if its selected model changed before generation.
Each call makes at most one provider request and uses the normal chat policy and budgeted model selection, retaining only usage metadata attributed to the requester.
Callbacks use the normal hook timeout and can be cancelled by the host, so plugins must not rely on a completion callback after a failure, Stop, reload, approval pause, or recovery.
The offer does not cover batched sources, nonstandard text content, activity predating the responder's runtime, or input more than fifteen minutes old.
A forward represented only as pasted text is indistinguishable from other text authored by the sending account.
Adaptive turns that still need to decide whether to participate proceed normally without an authored offer, as do teams, contacts, workflows, and turns eligible for model-assisted cold-cache routing.
Supported operations are direct OpenAI Responses or Chat Completions and loopback OpenAI-compatible endpoints on `/v1`, with a narrow set of model options and no redirects or ambient proxies.
The route names the requested model and actual HTTP destination, not the provider's internal routing or retention policy.
In `mindroom.plugin_testing`, `await loaded.fire("turn:authored", agent=..., sender=..., room=..., body=...)` returns the public reply or `None` and accepts `model_route` and an async `complete(route, prompt, instructions)` fake to exercise a plugin without a real provider.
The harness awaits `authorize` and requires its predicate to return literal `True` before invoking that fake.
