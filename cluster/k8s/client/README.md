# MindRoom Client Chart

This chart deploys only MindRoom Chat (`ghcr.io/mindroom-ai/mindroom-chat`) behind unprivileged nginx.
It is for clusters that already provide a Matrix homeserver, ingress, and TLS.

Use the instance chart in `cluster/k8s/instance` when you want a complete MindRoom instance with its own Matrix homeserver.
Use the runtime chart in `cluster/k8s/runtime` for the MindRoom agent runtime itself.
Use this chart when you only need the web client in front of an existing homeserver.

## Minimal Install

```bash
helm upgrade --install mindroom-client ./cluster/k8s/client \
  --namespace mindroom \
  --create-namespace \
  --set matrix.homeserverUrl=https://matrix.example.com
```

The default values render a Deployment, Service, a client `config.json` ConfigMap, and an nginx ConfigMap.
The Deployment carries checksum annotations for both chart-managed ConfigMaps, so config changes roll pods on upgrade.
The default `image.tag` is a [MindRoom Chat release](https://github.com/mindroom-ai/mindroom-chat/releases) (`vYYYY.M.N`); set `image.tag` or `image.digest` to run another one.
The pinned tag moves only when someone bumps it in `values.yaml`; new client releases do not update it.
With a tag that moves, such as `latest`, also set `image.pullPolicy: Always`, because the default `IfNotPresent` keeps the image a node already has.

## Homeserver Configuration

The chart renders a minimal `config.json` from the `matrix` values:

```yaml
matrix:
  homeserverUrl: https://matrix.example.com
  defaultServerName: ""
  allowCustomHomeservers: false
```

When `defaultServerName` is set, the login form shows that server name instead of the URL, and the name must publish `/.well-known/matrix/client` pointing at `homeserverUrl`.
Set `config.values` when you need client options beyond the homeserver entry, set `config.data` to a full JSON document, or point `config.existingConfigMap` at a ConfigMap you manage yourself.

The chart deep-merges `config.values` over the default document above, so the homeserver entry still follows the `matrix` values unless `config.values` overrides it.
Helm merges maps key by key across values files, so an environment overlay can override one nested option without restating the rest; lists replace the earlier list.
String values are rendered with `tpl`, so shared values can derive environment-specific names from other values.
A nested `null` renders as JSON `null`; set `config.values: null` in a later values file to drop all structured settings.

```yaml
matrix:
  homeserverUrl: https://matrix.example.com
config:
  values:
    auth:
      allowRegistration: false
    featuredCommunities:
      rooms:
        - '#lobby:{{ .Values.matrix.homeserverUrl | trimPrefix "https://" }}'
```

An overlay that sets only `matrix.homeserverUrl: https://staging.example.com` then renders `#lobby:staging.example.com` and the matching homeserver entry; the alias assumes the Matrix server name equals the homeserver host.

## MatrixRTC Calls

The chart can publish MatrixRTC discovery and optionally proxy the standard authorization and LiveKit signaling paths through its chart-managed nginx server.
LiveKit and the MatrixRTC authorization service remain separate services; the optional [MatrixRTC chart](../matrixrtc/README.md) deploys both.

```yaml
matrix:
  homeserverUrl: https://matrix.example.com

matrixRTC:
  enabled: true
  livekitServiceUrl: https://matrix.example.com/livekit/jwt
  proxy:
    enabled: true
    jwtServiceUpstream: http://matrixrtc-mindroom-matrixrtc-auth:8080
    sfuUpstream: http://matrixrtc-mindroom-matrixrtc-livekit:7880
```

The upstreams name the Services of a MatrixRTC chart release called `matrixrtc` in the same namespace; see its [Routing](../matrixrtc/README.md#routing) table.

When enabled, nginx serves `/.well-known/matrix/client` with the configured homeserver and `org.matrix.msc4143.rtc_foci` announcement.
Route that well-known path from the Matrix server-name origin to this Service when the client uses a different hostname.
The optional proxy strips `/livekit/jwt/` and `/livekit/sfu/` before forwarding to the configured internal services, and the SFU route supports WebSocket signaling.
This chart does not deploy either backend, expose LiveKit media ports, configure TURN, issue TLS certificates, or manage backend credentials.
See [Voice Calls](../../../docs/voice-calls.md) for the MindRoom agent configuration and complete backend requirements.

## Bug Reports

The client's **Report a bug** message-menu item sends a JSON report to the deployment's administrators in a private room shared with them.
List the administrators to publish them in `/.well-known/matrix/client` as `io.mindroom.bug_reports`:

```yaml
matrix:
  homeserverUrl: https://matrix.example.com

bugReports:
  admins:
    - "@admin:example.com"
```

nginx then serves that well-known path even without MatrixRTC; route it from the Matrix server-name origin to this Service as described above.
Without administrators the item is called **Download bug report** and saves the report as a file.
See [Bug Reports](../../../docs/bug-reports.md) for what a report contains and where it goes.

## Server Custom Emoji

The client can offer the custom emoji of one shared room to everyone on the homeserver.
When the MindRoom runtime runs against the homeserver, set `server_emoji.enabled: true` in its config, and it creates the room `#emoji:<server name>`; see [Custom Emoji](../../../docs/custom-emoji.md#let-mindroom-create-the-room).
Otherwise, create that room once with an operator's access token, from the root of this repository:

```bash
MATRIX_ACCESS_TOKEN=... uv run python -m scripts.utilities.create_server_emoji_room \
  --homeserver https://matrix.example.com --name "Example"
```

The script prints the room ID and the `io.mindroom.emoji` key that names the room's alias.
Give that alias, or the room ID, to the chart to publish it in `/.well-known/matrix/client`:

```yaml
matrix:
  homeserverUrl: https://matrix.example.com

serverEmoji:
  room: "#emoji:example.com"
```

Quote the value.
Unquoted, `#` starts a YAML comment and `!` a YAML tag, so the chart would publish nothing and raise no error.

nginx then serves that well-known path even without MatrixRTC; route it from the Matrix server-name origin to this Service as described above.
Without a room, custom emoji stay personal to each user.
The chart rejects a room that is not an alias or a room ID, an alias whose server is not a host name or IP literal with an optional port, or a value that contains whitespace, quotes, backslashes, `$`, `<`, `>` or `&`.
See [Custom Emoji](../../../docs/custom-emoji.md) for who may add emoji and how the client uses the room.

## Operator Notices

The web client shows banners from `basePath/notices.json`, which nginx serves without caching; the [MindRoom Chat README](https://github.com/mindroom-ai/mindroom-chat#notices) documents the file format.
Store the list under the `notices.json` key of a ConfigMap and name it in `notices.existingConfigMap`:

```bash
kubectl -n mindroom create configmap mindroom-client-notices --from-file=notices.json
```

```yaml
notices:
  existingConfigMap: mindroom-client-notices
```

Edits to the ConfigMap reach running pods within one to two minutes without a restart, and open tabs pick them up within another minute.
Without `notices.existingConfigMap` the client serves the image's empty list, and while the named ConfigMap does not exist it shows no notices.

## Base Path

Set `basePath` to serve the client under a URL prefix instead of the origin root:

```yaml
basePath: /mindroom
```

MindRoom Chat releases do not work under a sub-path yet: their asset URLs and `config.json` request start at `/`, so keep `basePath` at `/` with them.
The chart-managed nginx config serves the app shell, `config.json`, and the service worker under the base path, redirects `/` and the bare base path to `basePath/`, and resolves hashed build assets referenced from any route depth.
It also serves `version.json` under the base path without caching so the client can detect and load a newly published build.
Files under `assets/` are cached as immutable because their names change with their content.
Files under `public/`, such as `public/locales/<lang>.json`, keep their names across releases, so they revalidate on every use; the hashed `public/element-call/assets/` that older images bundle stays immutable.
Missing files there get no immutable caching header.
The client always loads `/runtime-config.js` from the origin root, so route the full origin host to this Service even when `basePath` is not `/`.
The chart serves `/runtime-config.js` directly from nginx because the image entrypoint would otherwise write it into the app directory, which the unprivileged read-only container forbids.

## Service Worker Hygiene

The client registers its service worker at `basePath/sw.js`, scoped to `basePath/`.
Set `serviceWorker.enabled: false` to keep the client from registering it at all.

When the client shares an origin with sibling applications, list their root-relative path prefixes so the PWA app-shell fallback leaves those navigations to the network:

```yaml
serviceWorker:
  navigationFallbackExcludePaths:
    - /other-app
```

The client honors only the first eight distinct valid navigation-exclusion prefixes; later entries are ignored.
Each retained prefix excludes its exact path and descendants without excluding similarly named client routes.
Use a shared parent prefix only when excluding that entire subtree is appropriate.
Use a MindRoom Chat release that supports runtime navigation exclusions.

A Matrix client that previously controlled the origin root is a known footgun: its root-scoped service worker keeps serving the old app for every path on the origin, including the new base path.
Browsers replace a service worker by re-fetching its script URL, so the deterministic fix is to serve a worker at the old root `/sw.js` whose only job is to purge caches, release its clients into `basePath/`, and unregister itself.
Enable that cleanup worker when migrating such an origin:

```yaml
basePath: /mindroom

rootServiceWorkerCleanup:
  enabled: true
```

The cleanup worker requires a `basePath` other than `/`, because at the origin root `/sw.js` is the client's own service worker.
Once stale clients have cycled through the cleanup worker, the flag can be disabled again.

## Reverse-Proxy Authentication Recovery

Enable the native client recovery bootstrap when a reverse proxy protects the client and its application routes:

```yaml
authenticationRecovery:
  enabled: true
  probeUrl: /authentication-recovery-probe
  navigationUrl: ""
  timeoutMs: 5000
```

An empty `navigationUrl` returns to the current pathname, query, and fragment, including routes under `basePath`.
Set a nonempty root-relative `navigationUrl` to use a fixed destination.
The probe and any nonempty navigation URL must be safe same-origin root-relative references, and the timeout must be an integer from 1000 through 30000 milliseconds.
This default requires a client image whose native authentication recovery bootstrap accepts an empty navigation URL; older images that require a nonempty URL disable automatic recovery when given this default.
The chart serves the image's native `authentication-recovery.js` asset and a fixed `/authentication-recovery-probe` endpoint with no-store caching, then loads the asset from `/runtime-config.js` so cached application HTML also receives the recovery behavior.
Changing `probeUrl` changes only the client bootstrap target; it does not create another nginx location.
The selected client image must contain `/usr/share/nginx/html/authentication-recovery.js`.

If an external gateway applies authentication, exempt the exact `/runtime-config.js` and `/authentication-recovery.js` asset routes from it so cached application shells can load the configuration and recovery code.
You may also exempt the service worker scripts at `basePath/sw.js` and, with `rootServiceWorkerCleanup`, `/sw.js`, so installed service workers can still update after the gateway session expires.
Gateway rules that exempt a path usually exempt every path below it too, so the chart answers 404 below each of these files.
Keep `/authentication-recovery-probe`, the configured navigation target, client routes, and API routes protected.
Enabling this option does not change gateway authentication policies.

Authentication recovery requires the chart-managed nginx configuration.
The chart rejects `authenticationRecovery.enabled: true` with `nginx.existingConfigMap` or `nginx.create: false` because an external configuration cannot silently omit the required runtime script and fixed routes.

## Extending nginx

Set `nginx.serverSnippet` to add directives to the chart-managed nginx server block without replacing the complete config.
This is useful for extra same-origin discovery responses, health endpoints, or reverse-proxy locations.
The snippet is evaluated as a Helm template before it is indented into the server block.

```yaml
nginx:
  serverSnippet: |
    location = /healthz {
      default_type text/plain;
      return 200 "{{ .Chart.Name }}";
    }
```

Set `nginx.httpSnippet` for directives that nginx accepts only outside a server block, such as `log_format`.
The chart renders it above the server block, at nginx's http level, and evaluates it as a Helm template too.
Use `$mindroom_client_log_path` to log the original request path without its query string.
This example writes one JSON access log line per request:

```yaml
nginx:
  httpSnippet: |
    log_format json_access escape=json '{"time":"$time_iso8601","method":"$request_method","uri":"$mindroom_client_log_path","status":$status,"user_agent":"$http_user_agent"}';
  serverSnippet: |
    access_log /dev/stdout json_access;
```

The chart rejects `nginx.serverSnippet` and `nginx.httpSnippet` when the nginx config is not chart-managed, because an external ConfigMap cannot receive the snippet.

Every response of the chart-managed nginx sends `Content-Security-Policy: frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN`, so only the client's own origin can frame the client and its files, as the client does for its PDF viewer and client plugin pages.
The device pairing page at `basePath/connect`, in any letter case, sends `frame-ancestors 'none'` and `X-Frame-Options: DENY` instead, so no origin can frame it.
nginx ignores server-level `add_header` directives in any location that sets its own headers, as the app shell, configuration, and asset locations do, so response headers added through `nginx.serverSnippet` do not reach those responses.
For the same reason, a location added through `nginx.serverSnippet` that sets its own `add_header` must repeat both framing headers.
Response headers added through `nginx.httpSnippet` reach no response, because the server block sets its own framing headers.

## Custom nginx Config

Point `nginx.existingConfigMap` at your own ConfigMap to take full control of the server config:

```yaml
nginx:
  existingConfigMap: my-client-nginx
  key: default.conf
```

The ConfigMap must provide the server config under `nginx.key`, listening on `nginx.port`.
The server config must keep serving `config.json` under the base path, which the default readiness and liveness probes request, or you must override `probes.readiness.custom` and `probes.liveness.custom`.
When `rootServiceWorkerCleanup.enabled` is true, the same ConfigMap must also provide the cleanup worker script under `nginx.cleanupWorkerKey`.

## Notes

- The chart does not create ingress, TLS, or a Matrix homeserver.
- The chart runs nginx without the image's start scripts and replaces its nginx config, so an image must be based on the official nginx image and serve its build from `/usr/share/nginx/html`, where the chart mounts `config.json`.
- The container runs as the unprivileged nginx user with a read-only root filesystem, so `nginx.port` must stay at 1024 or higher unless you grant extra privileges through `securityContext` or lower `net.ipv4.ip_unprivileged_port_start`.
- The chart-managed nginx ConfigMap also replaces the image's main `nginx.conf`: nginx logs only warnings and errors, and the config sets the `user` directive, which only a root master can apply, only when `podSecurityContext` and `securityContext` may run nginx as root.
  With `nginx.existingConfigMap`, nginx keeps the image's main config.
- Set `nginx.ipv6: false` on nodes without an IPv6 stack, where binding `[::]` makes nginx fail at startup.
- Use `nodeSelector`, `affinity`, `tolerations`, and `topologySpreadConstraints` for cluster-specific scheduling policy.
- Set `selectorLabels` when adopting an existing Deployment with an immutable selector.
- Override `probes.*.custom` when a deployment needs custom Kubernetes readiness or liveness probes.

## Render Locally

```bash
helm template mindroom-client ./cluster/k8s/client \
  --namespace mindroom \
  --set matrix.homeserverUrl=https://matrix.example.com \
  --set basePath=/mindroom \
  --set rootServiceWorkerCleanup.enabled=true
```
