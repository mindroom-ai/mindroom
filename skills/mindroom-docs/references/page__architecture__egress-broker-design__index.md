# Egress Broker Design Decisions

Worker code can use a credential through the egress broker but can never read it.
[What the broker cannot protect against](https://docs.mindroom.chat/deployment/egress-broker/#what-the-broker-cannot-protect-against) lists where it ends, such as a host that echoes requests or code that runs in the primary process.

This page records why the broker behind [Agent Keys](https://docs.mindroom.chat/deployment/egress-broker/) is built the way it is.
The deployment guide says how to configure and run it, and the [Security Model](https://docs.mindroom.chat/architecture/security-posture/) holds the trust model.

## Architecture

**The broker runs in the primary process, instead of Agent Vault, mitmproxy, or Envoy.**
The credential store, the encryption key, the config, worker identity, and the Connections and dashboard UIs it needs all live there.
Agent Vault meant a second service, a second credential store, and its own accounts and roles.
mitmproxy brings a heavy, strictly pinned dependency tree and a separate process that would fetch secrets over an API.
The cost is that MindRoom owns a TLS-intercepting proxy, although `ssl`, `h11`, and `cryptography` do the TLS, HTTP parsing, and certificates.
The Security Model says [how the rest is tested and which review is missing](https://docs.mindroom.chat/architecture/security-posture/#testing-and-review-of-the-egress-broker).

**It has its own thread and event loop.**
Large brokered transfers, such as a git clone through a matched host, must not stall the bot's event loop.

**It intercepts TLS only for hosts that have rules.**
Every other host is tunneled blind, or refused under `unmatched_hosts: deny`.
Intercepting everything would break clients that pin certificates and decrypt traffic the broker has no reason to see.
Blind tunnels keep the upstream's real certificate, so commands get a combined trust bundle (system roots plus the broker CA) instead of the broker CA alone.
The broker CA is trusted only in the environment of brokered commands, never system-wide on the host.

## Where a secret may go

**The CONNECT target alone decides which host a credential is for.**
A TLS server name or `Host` header that names another host is refused, and redirects are returned to the client instead of followed.
Otherwise a request could carry one host's secret to another host.
A plain `http://` request that matches a rule is refused too, because its secret would travel unencrypted.

**A request only gets the credential of the service definition that routed it.**
A user-service save or a config change can alter the service while the request waits for its secret, and the new key or account may be meant for other hosts.
Such a request gets a retryable 502, so worker code cannot catch a key or account in the moment a service changes.

**Ambiguous paths are refused, not normalized.**
Path limits only hold if the broker and the upstream agree on what a path means, and servers normalize dot segments, `//`, `\`, and odd encodings differently.

**Requests are rebuilt from what `h11` parsed, never copied byte for byte.**
This stops bytes that another parser would read as a second request from reaching an upstream.
Bodies are streamed, because buffering every body would cost memory and latency.

**`TRACE` and `TRACK` are refused on hosts with rules.**
They ask the server to echo the request, which would return the injected credential.

**A user service's connected account only goes to its provider's hosts.**
An OAuth token only works at its provider, so sending it anywhere else could only help someone who tricked the user into it.
The built-in presets bound to a provider define its hosts.

**Every party's path limit must pass.**
An operator's limit and a user's limit both apply to a request, so a user can narrow the operator's services for their own scope but never widen them.
A user's `restrict_only` limit never selects a credential, so it restricts what an agent may do with an operator's key without gaining anything the operator did not grant.

## Secrets and identity

**Secrets are write-only.**
No API, page, log, audit record, refusal, or agent tool ever returns a stored key or token.
Anyone who could read a value back, including an agent with access to some API, would break the guarantee.

**Worker tokens are stateless HMAC tokens, minted per call and valid for 7 days by default.**
There is no session table to store or clean up, long-running background commands keep working, and a leaked token stops working on its own.
The trade-off is that a single token cannot be revoked, only all of them at once; see [Resetting broker state](https://docs.mindroom.chat/deployment/egress-broker/#resetting-broker-state).

**The proxy password is the fixed text `mindroom`, which is not a secret.**
Python `urllib` and Node `fetch` only send `Proxy-Authorization` when both the user name (the token) and the password are non-empty.

**Agents opt in with the `egress_credentials` tool, not by having a shell.**
If every agent with a `shell` used the broker, its commands would get its scope's stored keys and allowed accounts, even where its native tools are read-only or ask for approval.
The tool already tells the agent about the broker, so listing it is the opt-in instead of a separate config field.
One rule decides which agents use the broker, for their commands, the pages, and the request log alike, so these cannot disagree.
A call without a configured agent gets no broker environment, because nothing shows that it opted in.

**A shell that runs in the primary process gets the broker environment too.**
Operators who trust an agent with the primary, such as one with `worker_tools: []`, wanted its commands to use a stored key without copying it into the agent's environment.
The guarantee does not hold there: such a shell can already read the credential store and the primary's environment, so the broker adds convenience and no new exposure.
Its commands dial the listener's own address, or loopback for a wildcard bind, because the worker-facing URL, such as `host.docker.internal`, does not resolve on every host.
They trust the broker CA through files in the primary's storage, never through the primary's own process environment or system trust.
Those files replace the ones the primary's own CA variables name, so they keep the certificates of those files.

**A connected account is used only after an explicit opt-in per service.**
Listing the tool says an agent may use Agent Keys, not that a user wants a connected account to work without the approvals of its native tools.
Without the second opt-in, connecting a tool whose writes ask for approval would silently give the agent's commands the same account with its full scopes.
Allowing an account therefore requires acknowledging that commands skip those approvals.
Until then the broker never reads the connection; the egress pages still show whether an account is connected, so a user can see what allowing it would use.

- The opt-in lives in the store of the connection it unlocks, and the broker and both APIs resolve that store through one function, so it cannot unlock another requester's or scope's account.
- For a requester-scoped provider it covers the service of that name on all of the requester's agents, because the account itself is the requester's.
- It names the provider, not the account, so until someone stops it, it covers whatever account of that provider the scope connects, a later one included.
  It does not apply while the service's `oauth_provider` names another provider.
- It names the connection, the tools' or the service's own, so switching a service between the two never carries it across, even for a request routed while the switch is saved.
- Rejected: keeping connections already in use working after the upgrade, because that would silently keep the bypass this removes.

**An account can be allowed to read only, if the service declares how its API reads.**
A routine that only reads would otherwise have to be granted writes or nothing.
HTTP methods map onto reads and writes only for APIs that follow REST conventions, so a service offers this only through a `read_only` declaration, whose `post_paths` list the path prefixes of endpoints that read with `POST`.
`github` declares none, because git clone and fetch read with `POST` to `git-upload-pack`, which a path prefix cannot name.
WebSocket upgrades and method-override headers are refused under read, since either can write whatever the method says.
A read opt-in gets no token once its service drops `read_only`, so it never fails open.
An existing opt-in without an access level stays read and write.
A stored API key is never limited this way, since a key is scoped where it is issued.
The record is [Read-Only Access for Agent Keys Account Opt-Ins](https://docs.mindroom.chat/dev/2026-10-27-agent-keys-read-only-access-design/).

**A user's own service can have its own account, and a request picks such a service by naming it.**
Commands otherwise use the scope's one connection per provider, the one the tools use, which leaves no place for a second account such as a shared mailbox.
The service's connection is the provider with only its stored name changed, so connecting, refreshing, allowing, and removing it reuse the per-service paths, and the tools never see it.
The broker offers no connect link for it, since the provider's link connects the tools' account.
Such a service usually ties with an operator's service on host and path, and the operator's wins a tie.
A request therefore picks it with the `X-Agent-Keys-Service` header; changing the tie-break would move other requests onto a user's service unasked.
Rejected: labelled accounts beside each provider connection, which made each account a second kind of thing to list, connect, allow, and remove.
The record is [Separate Accounts for Agent Keys Services](https://docs.mindroom.chat/dev/2026-10-27-agent-keys-separate-accounts-design/).

**An administrator key is one key for every agent the service serves, personal agents included.**
Users can see that it is set but never change it, so only the dashboard writes it and the Connections page refuses it.
Rejected: a fallback key that a scope's own key overrides, because users could then change which key their agent uses.

**A service's `agents` list keeps the service in every agent's routing and refuses the agents it leaves out.**
The Connections page, the agent tool, and placeholders do leave the service out for those agents.
Leaving it out of routing too would need a per-agent operator config in every check that reads that config, and would send unlisted agents' requests out without a key under `passthrough`.
Routing prefers a service that serves the requesting agent before rule specificity, so per-team services on the same hosts, such as one GitHub App service per team, each serve their own agents.
Only an agent that no matching service serves is refused, with `agent_not_allowed`.
The record for administrator keys and agent lists is [Administrator Keys and Agent Lists for Agent Keys Services](https://docs.mindroom.chat/dev/2026-10-29-agent-keys-admin-keys-design/).

**Requester-scoped accounts, such as GitHub and built-in Atlassian, are used only in a requester's own sandbox.**
In a [shared sandbox](https://docs.mindroom.chat/deployment/egress-broker/#personal-accounts-and-shared-sandboxes), every requester's commands run together, so one user's code could act with another's account.
Only administrators can lift this for a service, with `oauth_on_shared_workers`.
Even a personal worker shares the workspace folder on a non-private agent, so personal accounts and keys are only isolated on `private` agents.

**Everyone who uses a shared agent sees which account it acts as.**
Connections of providers that are not requester-scoped, such as Google, belong to the agent, so everyone acts as the connected account.
The Connections page and the dashboard therefore ask for confirmation before connecting one; the API does not enforce that.

**Configuration is trusted.**
Whoever can write the `egress_broker` config, including agents with `config_manager`, can point a service at another host and so send its key there.
Users cannot do the same: their services can never take a config service's name, and a new one never inherits a key stored under its name.
A user service whose name a config service later takes is ignored, and becomes active again, with the key stored under that name, when the config service is removed.
That is accepted because the entry and the key both come from people who may change each other's keys (see "Credential managers of the same key scope trust each other" below).

**Credential managers of the same key scope trust each other.**
A shared agent's credential managers and the administrators act for one team, and the managers of every unscoped agent form one group, because those agents share one key store.
They can set, replace, and redirect each other's keys and services, for example by pointing a user service with a key at another host.
Protecting them from each other cost recurring complexity, such as deleting a key when its service's rules changed, for a threat the deployment does not have.
That they cannot read each other's keys either is for simplicity, not a boundary between them.
The boundary is elsewhere: agents and worker code never read a stored key, and other users of a shared or unscoped agent cannot change its keys or services.

## Visibility

**Refusals carry a message the agent can relay, in several forms.**
Different clients surface different parts of a response: JSON clients read the body, Python `urllib` shows the reason phrase, and git prints only a pkt-line `ERR`.
A message about a missing key or account, or a path outside a limit, names who can fix it and, where a page can, which one.
No message includes a secret, token, query string, or connect link; a connect link travels only in the JSON body's `connect_url`.

**The request log stores metadata only.**
Header values, bodies, and query strings can hold secrets, so none is logged, except the service name a request picks with `X-Agent-Keys-Service`.
Users see their own requests, and administrators see everyone's.
The credential managers of a shared or unscoped agent see every user's requests in its current scope, because they are responsible for its keys.
