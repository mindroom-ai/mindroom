# Google AI Ultra as a local Gemini route (proposal)

[Google’s pilot](https://aistudio.google.com/docs/google-ai-plan-in-other-apps) ties inference to an eligible subscriber and device, with periodic reconnection, a separate allowance and unpaid-service data terms.
[Google supplies integration guidance to selected partners](https://aistudio.google.com/docs/google-ai-ultra-coding-agent-interest).
This proposal is **not an approved integration**.
There is no MindRoom client registration in the build and no configuration or environment switch to supply one.
Until approval, login and inference must stop before opening a browser, reading credentials or contacting Google.

## Why a separate route inside Gemini?

A model name alone cannot distinguish subscription allowance from paid usage.
An explicit `extra_kwargs.auth_mode: google_ai_ultra` on `provider: google` distinguishes the two without adding another model catalog or agent loop.
The normal Gemini SDK can select an API key from the environment and its `generateContent` path does not establish that a request will use subscription quota.
The proposed route therefore owns its destination and request authentication, excludes paid pricing and rejects fallback or budget substitution across the boundary, including after an error.
Neither a third-party application’s client registration nor a coding harness is a substitute for partner approval.

## Trust and protocol assumptions

The intended installation is local, with a single human administrator who is also the requester.
An installation-wide key or a worker-visible credential would let another requester consume the subscription.
The local login belongs in encrypted primary-runtime storage, with serialized refresh and replacement so that an old turn cannot switch accounts or restore a logged-out grant.
Device binding must ultimately be verified against Google’s requirements, not inferred from a machine name.

The offline prototype assumes a browser authorization code with PKCE, a device proof key and stateless streamed Interactions requests to `interactions:createPerUserQuota`.
These are hypotheses based on [public partner code](https://github.com/badlogic/pi-mono/tree/main/packages/ai/src/providers), not a Google contract.
Stateless replay keeps MindRoom responsible for history and tool execution, and avoids a second server-side conversation identifier.
The initial scope is text and function tools, not file uploads, grounding or a hosted login.

## Before enabling

Confirm registration, redirect rules, scope, proof format, refresh lifetime, eligibility, endpoint, event schema, quota errors and data disclosures against the partner guide.
Verify an authorized local login, a streamed tool round trip, reconnect and logout on a real device, including exhausted allowance and a non-owner request, with no paid usage or credential disclosure.
Offline fixtures can test internal routing and error handling but cannot establish any of those Google-side guarantees.

## Offline draft boundary

The draft recognizes the selector but cannot sign in or send inference because it contains no partner registration.
The hidden CLI only manages a local login and does not offer a client registration override.
The draft requires a loopback Matrix homeserver, one canonical human administrator, personal rooms off, and the primary runtime's existing credential encryption.
It keeps the device key and grant in the owner's primary-only OAuth store, never in a worker, a shared provider key, or the dashboard.
A replaced login invalidates retained providers, and later turns replay only portable text from an older login.
The draft rejects media, cache settings, and endpoint overrides.
Model fallbacks and budget substitution cannot enter or leave the route.
Subscription usage has its own identity and cannot inherit the price of a paid Gemini alias.

The offline fixture uses the installed public Interactions step schema and assumes a DPoP-bound token, a code-derived proof identifier on exchange, and a stateless per-user-quota endpoint.
The fixture's quota reason strings, exact proof and expiry semantics, and applicability of the public step schema to the partner endpoint remain unverified.
It does not use automatic server-side continuation or infer a Google identity from a token claim.
