# Google AI Ultra as a local Gemini route (disabled proposal)

[Google’s pilot](https://aistudio.google.com/docs/google-ai-plan-in-other-apps) ties inference to an eligible subscriber and device, with periodic reconnection, a separate allowance and unpaid-service data terms.
[Google supplies integration guidance to selected partners](https://aistudio.google.com/docs/google-ai-ultra-coding-agent-interest).
MindRoom is not an approved integration and ships no partner registration or client ID override.
The explicit `extra_kwargs.auth_mode: google_ai_ultra` selector is rejected during model configuration, before a usable route can reach inference or tool dispatch.
The hidden login commands stop at the same registration gate before starting local runtime setup, touching credentials, opening a browser or contacting Google.
Only synthetic test fixtures supply a registration.

## Why an isolated Gemini route?

A model name alone cannot distinguish subscription allowance from paid usage.
The normal Gemini SDK can choose an API key from the environment, and its `generateContent` path does not establish that a request uses subscription quota.
The prototype uses a fixed authenticated destination and its own usage identity, never a paid key or Gemini SDK fallback.
Neither a third-party application’s registration nor a coding harness substitutes for partner approval.

The intended installation is a local primary runtime with a loopback Matrix homeserver, one canonical human administrator as requester, personal rooms off and encrypted credential storage.
An installation-wide key or worker-visible credential would let another requester consume the subscription.
Replacing or removing a login must stop retained providers from sending new inference on it, and a rejected in-flight request must not remove a newer login or refreshed grant.
An older login's portable text can be replayed, but its opaque thought signatures and function exchanges cannot.

## Offline scope and limits

The prototype assumes browser authorization code with PKCE, a DPoP-bound grant with a code-derived exchange proof identifier, and stateless streamed Interactions requests to `interactions:createPerUserQuota`.
These are hypotheses based on [public partner code](https://github.com/badlogic/pi-mono/tree/main/packages/ai/src/providers) and the installed public Interactions step schema, not a Google contract.
The offline journey covers sign-in, refresh, logout, streamed text and function request/result replay through the normal provider pipeline, without dispatching a local tool.
The draft is text and function only, without media uploads, grounding, prompt caching, structured output, hosted logins or server-side continuation.
Auxiliary callers such as composer, compaction, room titles, judgments and background or scheduled work are outside this draft; do not treat an Ultra alias as a general-purpose default.
Configured provider fallbacks cannot enter or leave Ultra, and Ultra cannot be a budget fallback or inherit a paid alias's price.
The quota reason strings are synthetic, with no allowance discovery or live quota verification.
Automatic switches outside the provider fallback chain, such as cold-cache model selection, have not been qualified for this route.

## Before any activation

Confirm registration, redirect rules, scope, device proof format, refresh lifetime, eligibility, endpoint, supported model IDs, event schema, quota errors and data disclosures against the partner guide.
Verify an authorized local login, streamed function round trip, reconnect and logout on a real device, including exhausted allowance and a non-owner request with no paid usage or credential disclosure.
Google OAuth authorizes inference, not MindRoom tools.
Agree on MindRoom tool authorization, approval and resume semantics before enabling any route, then verify them end to end for agents, teams, CLI waits and saved resumes, background and scheduled jobs, logout and reconnect, and a config reload that replaces the same alias with a paid model.
Verify auxiliary caller and automatic model-switch behavior before making the route available to those callers.
Offline fixtures establish none of those Google-side or tool-authorization guarantees.
