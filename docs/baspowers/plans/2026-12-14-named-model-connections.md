# Named model connections — implementation plan

Base: `014455b9934550af802708c804260ff850054c78`; see [settled design](../specs/2026-12-14-named-model-connections-design.md).

1. Add failing configuration, credential and fallback tests (same upstream and shared aliases, two humans, invalid slots and options, absent identity, direct/transitive isolation, API and budget fallback).
   Implement the model setting and shared fallback eligibility in the existing config/provider/budget paths; use the existing auth home, refresh and invalidation logic with a slot-aware login owner.
   Keep Composer availability and foreground notice ownership aligned with the provider; assert default/shared do not change.
2. Extend `connections_model_accounts.py` and `test_connections_model_accounts.py` for grouped rows, same-origin actions, isolated login failure/cancel/reconnect/disconnect, and stale-slot cleanup.
   Use the existing attempt telemetry and snapshot readers for private seven-day counts and passive limits for the active login; test historical, duplicate, cross-user, wrong-slot and API attempts without contacting providers.
3. Extend `ModelAccounts.tsx`, its types and Vitest suite using the existing card, status, confirmation and device-code components.
   Give each row independent actions/polling, preserve the dashboard's shared row, and keep measured tokens separate from reported allowance.
   Document a working two-subscription and approved API fallback example, existing Claude Code sign-in, and cleanup/limits; check the config schema snapshot.
4. Review all changed paths for default wire/credential compatibility, config reload, correct budget/usage settlement and private-scoped reads.
