# Off-cluster scratch workers

A trusted agent needs occasional remote compute without moving its primary, model calls or normal shell into Kubernetes.
The unit of reuse is a named worker within a reply, not a replica of a checkout.
A dedicated subagent gets its own scratch space and runs permitted tools there, not the primary's tools on its behalf.

## Placement is a trust decision

Keep the [primary's existing shell trust and local sandbox rules](../architecture/security-posture.md#trust-model) for calls without remote placement.
Selecting a Kubernetes backend must never convert a worker-only agent into a locally trusted one.
Use explicit local placement plus the existing named-worker and delegation permissions, not a fallback when provisioning fails.
Resolve an explicit request to an empty sandbox before admission so later calls, background jobs and resumed children inherit the same restrictions.
Reject conflicting placement, mounts and unsandboxed execution rather than silently changing the requested execution boundary.
A lost response is not permission to execute the command again.
Workflows cannot resume across a change of scratch mode, so replay never has to guess which placement a saved call intended.

## No shared filesystem

A cluster credential does not make a primary's local storage visible to a pod.
Even a filtered snapshot would add a data export policy, synchronization latency and ambiguous write ownership.
Instead the agent supplies inputs explicitly and receives normal tool results.
A pod replacement can lose every scratch file, including a checkout or an installed toolchain.
Only the filtered runner startup document and the individual runner's authentication material need to cross the launch boundary.
Keep the startup document read-only and separate from scratch writes.
Neither a shared credential store nor a callback to the primary is required.

## Two network paths

Kubernetes API access authorizes provisioning but does not make cluster Service DNS reachable.
Require an operator-controlled private HTTPS route to each worker Service with certificate verification, unbuffered streaming and cancellation support.
Use the same root for readiness and execution, with runner authentication independent of the primary's renewable, namespace-scoped machine identity.
This keeps Kubernetes credentials out of runner requests and avoids a new remote shell service or a dependency on the API server's streaming proxy behavior.
The route, identity, admission policy, network isolation and quotas are deployment prerequisites, not grants made by an agent.

## Lifetime and proof

Normal reply and idle cleanup cannot bound resource use when the primary disappears.
A pod deadline alone only makes a Deployment replace that pod.
Require a cluster-side expiry policy for the dedicated namespace that also removes partial launches and cannot delete a newer object with a reused name.
Verify that policy without a running primary.
Exercise a local command, a named write and read, a separate dedicated child and a failed remote request from the same agent outside a disposable cluster.
Check the result through the real runner and verify no automatic workspace transfer, primary execution of a remote command or leftover worker resources.
