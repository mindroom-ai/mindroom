# Find anything embedding contract, direct HTTPS v1

Chat owns history visibility, consent, local indexing and keyword fallback.
The service accepts supplied text only, so it does not need a shared index, source event access, or a generative model.
Bulk embedding stays on direct HTTPS to avoid competing with interactive Matrix HTTP traffic and its inline budgets.

## Requests

Send `Authorization: Bearer <client-session>` to the same MindRoom origin used for sign-in.
An optional `room_id` query parameter establishes room-scoped composer eligibility, not the source of the supplied text.
Responses are `Cache-Control: no-store`, and allowlisted browser origins can read `Retry-After`.

`GET /api/recall/v1/status` makes no inference call.
An authorized caller receives `{"enabled":false}` if disabled or blocked by the embedding policy.
Otherwise the response contains `enabled`, `provider`, `model`, `tags`, `dimensions`, `signature`, `maxTextsPerRequest`, `maxCharsPerText`, `maxRequestBytes` and `maxResponseBytes`.
`dimensions` is null when the width is unknown before a probe.

`POST /api/recall/v1/embed` accepts JSON with exactly `purpose`, `texts` and `expectedSignature`.
`purpose` is `query` with exactly one nonblank string, or `document` with one to sixteen nonblank strings; `texts` is always an array.
Each text can contain up to 2,000 Unicode code points, and the UTF-8 JSON request and response are capped at 131,072 and 262,144 bytes respectively.
The response is `{"signature":"…","dimensions":2,"vectors":["AACAPwAAAL8="]}` for an example vector `[1.0, -0.5]`.
`vectors` contains one standard Base64 string per input in order, encoding only little-endian float32 values.
Nonfinite, zero-norm, partial and mixed-width results are invalid.

The opaque signature pins the effective provider, destination, model, width setting, exact prefixes, destination tags and applicable embedding policy without using the credential.
Probe with synthetic input before sending history and pin the probe width as well as the signature.
A destination, signature or width change requires review before sending more text; never switch destinations as a fallback.

## Refusals

| Status | Meaning |
| --- | --- |
| `400` | Invalid request |
| `401` | Missing or expired session |
| `403` | Forbidden or embedding policy denied |
| `404` | Embedding endpoint disabled or route absent |
| `409` | Stale embedding signature |
| `413` | Request or response cannot fit |
| `429` | Throttled, with `Retry-After` |
| `503` | Meaning search unavailable |

Provider diagnostics and input text are not exposed in errors.
Only back off and retry while the same destination is still authorized.
See [operator setup](../memory.md#find-anything-embeddings).
