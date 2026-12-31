# MindRoom MatrixRTC Chart

This optional chart deploys the backend that Matrix group calls need: a single-node [LiveKit SFU](https://github.com/livekit/livekit) and the upstream [Element MatrixRTC authorization service](https://github.com/element-hq/lk-jwt-service) (`lk-jwt-service`).
Use it with the `mindroom-client` chart, which publishes MatrixRTC discovery and proxies the public `/livekit/jwt` and `/livekit/sfu` routes to these Services.
MindRoom voice agents and Element Call-compatible clients then use the same backend; see [Voice Calls](../../../docs/voice-calls.md) for the agent configuration.
The chart leaves public HTTPS ingress, TLS, TURN, and the static media IP reservation to your cluster and provider.

## Minimal Install

Create a Secret with a LiveKit API key and secret shared by both components:

```bash
kubectl -n mindroom create secret generic matrixrtc-keys \
  --from-literal=LIVEKIT_KEY="$(openssl rand -hex 8)" \
  --from-literal=LIVEKIT_SECRET="$(openssl rand -hex 32)"
```

Reserve a static public IPv4 address with your provider and [register the issuer with your homeserver](#application-service-registration) before installing:

```yaml
keys:
  existingSecret: matrixrtc-keys

livekit:
  media:
    loadBalancerIP: 203.0.113.10

auth:
  livekitUrl: wss://matrix.example.com/livekit/sfu
  hsServerName: example.com
  appserviceRegistration:
    existingSecret: matrixrtc-appservice
```

```bash
helm upgrade --install matrixrtc ./cluster/k8s/matrixrtc \
  --namespace mindroom \
  -f matrixrtc-values.yaml
```

`auth.livekitUrl` is the public WebSocket URL of the LiveKit signaling route; the authorization service returns it to clients with every token.
`auth.hsServerName` is the exact local Matrix server name (the part after the first `:` in a local Matrix user ID), not a homeserver URL.

## Application-Service Registration

The local homeserver must support MSC4502's room-membership check for application services.
On Synapse, set `experimental_features.msc4502_enabled: true`.
Register a dedicated application service on that homeserver with a unique ID and sender localpart and two distinct randomly generated tokens.
Use the same registration YAML for the homeserver and the issuer:

```yaml
id: matrixrtc
url: null
as_token: REPLACE_WITH_RANDOM_AS_TOKEN
hs_token: REPLACE_WITH_DIFFERENT_RANDOM_HS_TOKEN
sender_localpart: matrixrtc
namespaces:
  users: []
  aliases: []
  rooms: []
io.element.msc4502.scopes:
  - urn:matrix:client:io.element.msc4502:rooms:is_joined
```

Keep the namespaces empty and grant only this scope; the issuer does not need event delivery, delegation, or MSC4512.
Store the file in a Secret in the MatrixRTC release namespace and set `auth.appserviceRegistration.existingSecret` to its name.
`auth.appserviceRegistration.key` is the Secret data key and defaults to `registration.yaml`.
Only the issuer mounts this file, read-only; the chart does not create the Secret or register the application service on the homeserver.
For a homeserver using the [Tuwunel chart](../tuwunel/README.md#passwordless-mindroom-accounts), mount this dedicated registration through `tuwunel.appserviceRegistration` if that slot is available, without replacing other application services; use a Secret in the Tuwunel release namespace.
Before exposing direct token exchange, probe the local homeserver with `GET /_matrix/client/unstable/io.element.msc4502/rooms/<encoded-room-id>/is_joined?mxid=<encoded-user-id>` using the registration's `as_token` as a bearer token.
Confirm that the response reports `joined: true` for a joined user and `joined: false` for a non-member, then verify a direct OpenID token exchange for a joined user.
When rotating registration credentials, update the mounted registration and reload or restart the homeserver so it reads the new file.
Repeat the authenticated MSC4502 probe with the new application-service token before restarting the issuer with its matching Secret.
After restarting the issuer, verify a fresh token exchange for a joined local user.

## Federated or Local-Only Authorization

For direct token exchange, both local and remote users must be joined to the Matrix room according to the local homeserver.
A joined user from `auth.hsServerName` can create a call and publish media.
Joined users from other homeservers are listeners only: they can subscribe to an already-created LiveKit room but cannot create it or publish media.
The upstream `LIVEKIT_REMOTE_CAN_PUBLISH_HOMESERVERS` allowlist deliberately enables publishing for selected homeservers via server-to-server requests only; it cannot override direct membership or listener rules.
LiveKit keeps `room.auto_create: false`, so a listener token cannot start a room by connecting first.

Set `auth.localOnly.enabled: true` to reject users from other homeservers at this backend, even as listeners.
It defaults to `false` and does not change Matrix federation or access to other call backends.
Local-only mode requires Kubernetes 1.29 or newer with `SidecarContainers` enabled (stable in 1.33); federated mode does not require native sidecars.
Helm can check the Kubernetes version but cannot tell whether the feature gate is enabled.
When rendering offline with `helm template`, pass the target cluster's version with `--kube-version`.
Kubernetes stops the gate before the issuer within a shared 15-second pod termination grace period, giving in-flight exchanges a chance to finish but not guaranteeing graceful shutdown.
Even when idle, the upstream Element issuer may wait until Kubernetes force-kills it at the end of the grace period.
Federated mode retains a 30-second grace period because direct homeserver discovery can take up to 30 seconds.
Build the `livekit-local-issuer` CLI image from the root `Dockerfile` in the [livekit-sfu-router repository](https://github.com/mindroom-ai/livekit-sfu-router), or supply a compatible trusted image.
Set `auth.localOnly.image` to its complete image reference with a tag or digest; the chart does not provide a default gate image.
The gate entrypoint accepts `--server-name`, `--port`, and `--issuer-port` and listens on `0.0.0.0`.
The gate checks the local server on direct OpenID token exchanges, such as `/sfu/get` after the public `/livekit/jwt/` prefix is stripped, and does not accept delegated requests or expose other issuer routes.
It answers CORS preflight (`OPTIONS`) itself and forwards only permitted token requests and `/healthz` to the issuer on `127.0.0.1:8081`.
Its 10-second timeout applies only to the forwarded request to the issuer, not to the entire request.
Readiness through `/healthz` checks both the gate and the issuer.
Liveness checks the gate's listener separately from the issuer so an issuer failure does not restart the gate.
The `auth.port` Service port defaults to `8080` and targets the gate in this mode; it must not be `8081` because the issuer uses that loopback port.
Keep all public authorization traffic routed through that Service and do not add any routes directly to the issuer.
The gate receives neither the registration nor LiveKit credentials; set `auth.localOnly.resources` to adjust its Kubernetes resource requests and limits.

## Upgrading From the Previous Issuer

1. Save the current release revision, its values and the exact old image for rollback, and get the new registration accepted by the homeserver.
2. Prepare a complete values file: remove `auth.fullAccessHomeservers` and obsolete `auth.extraEnv` entries, replace any old `auth.image` overrides with upstream Element settings, and set `auth.hsServerName` and `auth.appserviceRegistration.existingSecret`.
   The chart rejects the retired `LIVEKIT_FULL_ACCESS_HOMESERVERS` and `LIVEKIT_REQUIRE_ROOM_MEMBERSHIP` variables.
   Review the rendered output with `helm template` before the maintenance window.
3. Close token admissions and have participants leave.
   Wait until LiveKit rooms are empty and at least one hour has elapsed since the last grant was issued, because stopping issuance does not revoke outstanding grants or end connected sessions.
   If the previous Go issuer uses Redis, keep it running until its pending delegated leave jobs finish; those jobs have no owner, so v0.11.0 deletes them at startup instead of running them.
   If rollback requires the old Redis state, preserve the drained database and configure the new issuer to use a separate database.
   Scale the authorization Deployment to zero and wait for all its pods to terminate before switching issuers.
4. Run `helm upgrade matrixrtc ./cluster/k8s/matrixrtc --namespace mindroom --reset-values -f matrixrtc-values.yaml --wait` with your updated values.
   Do not use `--reuse-values`, which can carry over the obsolete issuer image and access settings.
   With one authorization replica and `Recreate`, token issuance pauses through both old-pod termination and replacement startup, so drain before switching.
   If the API rejects `Recreate` because an older Deployment retains `rollingUpdate`, patch the drained Deployment with `kubectl -n mindroom patch deploy matrixrtc-mindroom-matrixrtc-auth --type=merge -p '{"spec":{"strategy":{"type":"Recreate","rollingUpdate":null}}}'` and rerun the upgrade.
5. Before restoring normal traffic, verify that a joined local user can publish, a non-member is denied, and a joined remote user gets listener-only access or is rejected as intended.

If you need to roll back, repeat the drain with the running issuer: close admissions, wait for outstanding one-hour grants to expire, verify rooms are empty and any pending jobs have finished, then scale down and wait for the authorization pods to terminate.
Restore the old issuer's preserved Redis database, if applicable, before starting it with `helm rollback matrixrtc PREVIOUS_REVISION --namespace mindroom --wait`.
If the old revision used a mutable image tag, instead use the previous chart and saved values with `helm upgrade --reset-values --wait`, pinning the preserved old image digest.
Verify the previous access behavior before reopening traffic; rollback does not invalidate already issued tokens or roll back the homeserver registration.

## API Keys

Both components read the key and secret from `keys.existingSecret` through `keys.apiKeyKey` and `keys.apiSecretKey`.
The authorization service receives them as `LIVEKIT_KEY` and `LIVEKIT_SECRET`.
LiveKit receives `LIVEKIT_KEYS` built from the same two values through Kubernetes dependent environment variable expansion, so the Secret needs no separate keys file and the key material never lands in the ConfigMap.
Use letters and digits only, because LiveKit parses the combined value as a quoted YAML `"key": "secret"` pair, and use a secret of at least 32 characters.
Secret changes do not roll the pods; restart both Deployments after rotating keys.

## Media Networking

WebRTC media does not travel through the HTTP proxy.
Clients connect directly to TCP `livekit.media.ports.tcp` and UDP `livekit.media.ports.udp` on the address LiveKit advertises.
The chart uses one value, `livekit.media.loadBalancerIP`, both as the `loadBalancerIP` of the `LoadBalancer` media Service and as LiveKit's `rtc.node_ip`, so the advertised address and the load balancer cannot drift apart.

- Reserve the address as a static public IP in the same region as the cluster before installing, so recreating the Service keeps it.
- The media Service publishes the ports unchanged, because clients connect to exactly the ports LiveKit advertises.
- The Service mixes TCP and UDP ports, which requires a load balancer implementation with mixed-protocol support.
  Select it with `livekit.media.loadBalancerClass` or `livekit.media.annotations`, for example `loadBalancerClass: networking.gke.io/l4-regional-external` on GKE, or use an implementation such as MetalLB on bare metal.
- Allow inbound TCP and UDP on both ports to the address in any firewall your provider does not configure automatically for `LoadBalancer` Services.
- The chart configures no TURN server, so clients on networks that block both media ports cannot join until you add one, for example an external server through `rtc.turn_servers` in `livekit.extraConfig`.

## Pairing With mindroom-client

Enable MatrixRTC discovery and the same-origin proxy in the client chart, pointing at this chart's Services:

```yaml
matrix:
  homeserverUrl: https://matrix.example.com

matrixRTC:
  enabled: true
  livekitServiceUrl: https://matrix.example.com/livekit/jwt
  proxy:
    enabled: true
    jwtServiceUpstream: http://matrixrtc-mindroom-matrixrtc-auth.mindroom.svc.cluster.local:8080
    sfuUpstream: http://matrixrtc-mindroom-matrixrtc-livekit.mindroom.svc.cluster.local:7880
```

The Service names follow `<release>-mindroom-matrixrtc-auth` and `<release>-mindroom-matrixrtc-livekit`; set `fullnameOverride` for shorter names.
The client chart must serve `/.well-known/matrix/client` for the Matrix server name so clients and MindRoom discover `livekitServiceUrl`.

## Routing

With the values above and the client chart installed as `mindroom-client`, route public traffic to these Services:

| Public route | Kubernetes Service | Backend |
| --- | --- | --- |
| `https://example.com/.well-known/matrix/client` (Matrix server name) | `mindroom-client` (client chart) | Served by nginx from `matrix.homeserverUrl` and `matrixRTC.livekitServiceUrl` |
| `https://matrix.example.com/livekit/jwt/` | `mindroom-client` | Proxied to `matrixrtc-mindroom-matrixrtc-auth:8080` |
| `wss://matrix.example.com/livekit/sfu/` | `mindroom-client` | Proxied to `matrixrtc-mindroom-matrixrtc-livekit:7880` as WebSocket signaling, with 120-second read and send timeouts |
| `203.0.113.10`, TCP `7881` and UDP `7882` | `matrixrtc-mindroom-matrixrtc-livekit-media` (`LoadBalancer`) | LiveKit media, connected directly without HTTP proxies |

Proxies in front of `mindroom-client` must pass the WebSocket upgrade on `/livekit/sfu/` and keep those connections open for the length of a call, because some load balancers close WebSockets after a fixed timeout.

## Network Policy

Set `networkPolicy.enabled: true` to restrict ingress to both components:

```yaml
networkPolicy:
  enabled: true
  clientPodSelector:
    matchLabels:
      app.kubernetes.io/name: mindroom-client
```

Pods matching `clientPodSelector` in the release namespace may reach the signaling and authorization ports.
`networkPolicy.extraFrom` adds raw `NetworkPolicyPeer` entries, for example an ingress controller namespace that routes the public paths directly to these Services.
The authorization service calls LiveKit's server API through the public `auth.livekitUrl`, so those requests also arrive through the proxy.
The media ports stay open to every source because clients connect to them directly.
The policies select only ingress; egress stays unrestricted because the authorization service must reach the users' homeservers and the public LiveKit URL.

## Customization

- `livekit.extraConfig` is merged over the rendered LiveKit `config.yaml` for options such as `webhook`, `limit`, `prometheus`, or `rtc.turn_servers`.
  It cannot set the chart-owned `port`, `keys`, `key_file`, `rtc.node_ip`, `rtc.use_external_ip`, `rtc.tcp_port`, `rtc.udp_port`, `rtc.port_range_start`, `rtc.port_range_end`, or `room.auto_create`, because the Services, probes, NetworkPolicies, and room access rules depend on them.
- `livekit.extraEnv` and `auth.extraEnv` append raw environment variables, for example `LIVEKIT_CS_API_URL_OVERRIDES` or `LIVEKIT_REDIS_URL` for the authorization service.
  Use the chart values rather than `auth.extraEnv` for chart-managed issuer settings.
- `auth.logLevel` sets the authorization service's `LIVEKIT_LOG_LEVEL` to `debug`, `info`, `warn`, or `error`.
  The default `warn` leaves out its info lines, such as one for every health probe, because it writes all logs to stderr, which log collectors usually read as errors.
- Both pods run as an unprivileged user with a read-only root filesystem and no service account token; adjust `podSecurityContext` and `securityContext` to match your policy.

## Notes

- LiveKit runs as one replica with a `Recreate` strategy because single-node LiveKit keeps rooms in memory and the media address targets one pod.
- Both pods disable Service links, because LiveKit parses `LIVEKIT_*` environment variables as config flags and a Service named `livekit` would inject an unparseable `LIVEKIT_PORT`.
- The issuer defaults to `ghcr.io/element-hq/lk-jwt-service:0.11.0`; set `auth.image.digest` to pin the image for production.
- A `checksum/config` pod annotation rolls LiveKit whenever the rendered config changes.
