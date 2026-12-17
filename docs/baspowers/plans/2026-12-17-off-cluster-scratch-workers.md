# Off-cluster scratch workers implementation plan

**Execution:** `baspowers:subagent-driven-development` with one owner for the placement and launch invariant.

**Goal:** Let one trusted local agent opt into named and dedicated Kubernetes compute without sharing its filesystem.

**Spec:** [Trust and lifetime boundaries](../../dev/2026-12-17-off-cluster-scratch-workers-design.md)

**Architecture:** Extend the Python Kubernetes backend and existing sandbox proxy rather than adding another worker manager, protocol or tool.

## Global Constraints

- Keep ordinary placements, explicit local trust, approvals, quotas and the existing storage-backed backend intact.
- Use explicit opt-in, verified private HTTPS and existing per-worker authentication.
- Do not transport primary credentials, workspaces, tool environments or callback authority.
- Keep runtime growth near 250–300 net lines and test the observable flows rather than permutations of mocks.

### Task 1: Route, launch and expire scratch-only workers

**Files:** `src/mindroom/{workers,tool_system,tools/shell.py,delegation,agents.py,runtime_env_policy.py}`, their existing tests, `cluster/k8s`, deployment and tool references, and the security posture.

- [ ] Run the named, dedicated and Kubernetes fixture tests and add failing cases for local versus explicit placement, isolation and refusal before provisioning.
- [ ] Resolve scratch requests at admission for named shells and dedicated children, including follow-ups, while preserving the ordinary shell's primary guard.
- [ ] Make Kubernetes validate scratch-only launches before side effects and use bounded ephemeral storage with a read-only public startup manifest instead of a claim.
- [ ] Resolve health checks and runner calls through the same private endpoint and keep the existing protocol and cancellation behavior.
- [ ] Provide independent namespace-scoped expiry for all scratch objects and document the machine identity, network and admission requirements.
- [ ] Run focused pytest suites, static and import checks, compare schemas, review the full diff and verify the two journeys against a disposable cluster from outside it.

## Review Focus

Check that malformed, unavailable and interrupted remote placements cannot execute locally or widen grants on resume.
Check cleanup after a partial launch or disconnected primary, reuse in the same reply, separation of dedicated children and unchanged behavior without opt-in.
