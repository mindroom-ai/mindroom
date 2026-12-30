# Comparing Gemini prompt caching with and without early audio

[#4330](https://github.com/mindroom-ai/mindroom/issues/4330) tracks whether the provider-side behavior that motivated omitting answered audio still holds.
The wire tests cover audio on request 1 and a stable transcript note on later requests, not whether Gemini reuses the prefix.
This harness is offline only: it does not send requests, read credentials or configuration, or open request logs.

## Build and score a synthetic trial

```sh
python scripts/testing/gemini_audio_cache_probe.py prepare \
  --series trial-a --model google/gemini-synthetic --upstream vertex-synthetic --requests 4 > requests.jsonl
python scripts/testing/gemini_audio_cache_probe.py score < observations.jsonl
```

The command uses invented routing values in this example and writes 3–5 growing tool-loop requests for each of four cases: `text`, `voice-retained`, `voice-omitted`, and a separate text `cache-control` check.
The system prompt, tools, and deterministic tool exchanges are fixed; each case has a distinct namespace before the common padding so it does not intentionally warm another case's prefix.
The padding targets roughly 60,000 tokens, but actual provider token counts and request acceptance are unverified.
The voice input is a generated WAV tone, and the omission case replaces it with an unchanged synthetic note after request 1.

To make `observations.jsonl`, add `sent_at` (ISO 8601 with a UTC offset) and `response` to each generated JSONL row without changing its request body.
For example, a canned annotation is `{"sent_at":"2000-01-01T00:00:00Z","response":{"provider":"Synthetic Vertex","usage":{"prompt_tokens":60001,"prompt_tokens_details":{"cached_tokens":0}}}}`.
The response's `provider` is the observed upstream label, not the requested routing slug; missing upstream metadata remains unverified.
Use only invented data for offline verification; do not feed this tool production logs or private payloads.
For several synthetic trials, concatenate rows with distinct `series` values; within each series and case, `sequence` increments per request and `position` resets to 1 on each new turn.

## Interpret the evidence

- Compare provider-reported `cached_tokens` and `prompt_tokens` per call, within the same model and verified upstream.
- A zero read is a miss and a positive read is a hit even when it covers only part of the prefix.
- The miss-rate denominator is hits plus misses among consecutive, strictly growing requests sent at most five minutes apart with unchanged request options, tools and prior messages and the same observed upstream.
- Start rows, gaps, changed prefixes, expired windows and missing or switched upstreams are excluded; missing usage is counted separately and is never a zero.
- Miss rates are grouped by case and request 1 versus 2+; the generated trial has one turn per case, so its request 1 rows are initial observations, not eligible extensions.
- The change from audio to a note on the omission arm's second request is a prefix change, not an implicit miss; later extensions in that arm are comparable again.
- Only the separate marked case checks `prompt_tokens_details.cache_write_tokens`; a positive count is a reported write, zero is a reported zero, and an absent counter does not establish either.

Synthetic observations validate the comparison, not caching, route selection, the historical miss rates, or whether production voice turns are at parity.
Any future provider trial requires separate approval and should verify cold starts and consistent upstreams, repeat fresh trials, and confirm the token counts before interpreting misses.
Reconsider omission only with sustained voice/text parity across repeated, comparable measurements, including request-position evidence, rather than a single probe or a cache-control write.
EOF'
