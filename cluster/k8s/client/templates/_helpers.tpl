{{/*
Expand the chart name.
*/}}
{{- define "mindroom-client.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "mindroom-client.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "mindroom-client.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | quote }}
app.kubernetes.io/name: {{ include "mindroom-client.name" . | quote }}
app.kubernetes.io/instance: {{ .Release.Name | quote }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service | quote }}
{{- end -}}

{{- define "mindroom-client.selectorLabels" -}}
{{- if .Values.selectorLabels -}}
{{- toYaml .Values.selectorLabels -}}
{{- else -}}
app.kubernetes.io/name: {{ include "mindroom-client.name" . | quote }}
app.kubernetes.io/instance: {{ .Release.Name | quote }}
app.kubernetes.io/component: client
{{- end -}}
{{- end -}}

{{- define "mindroom-client.image" -}}
{{- $tag := required "image.tag is required, for example a MindRoom Chat release such as v2026.11.0" .Values.image.tag -}}
{{- if .Values.image.digest -}}
{{- printf "%s:%s@%s" .Values.image.repository $tag .Values.image.digest -}}
{{- else -}}
{{- printf "%s:%s" .Values.image.repository $tag -}}
{{- end -}}
{{- end -}}

{{- define "mindroom-client.configMapName" -}}
{{- if .Values.config.existingConfigMap -}}
{{- .Values.config.existingConfigMap -}}
{{- else -}}
{{- printf "%s-config" (include "mindroom-client.fullname" .) -}}
{{- end -}}
{{- end -}}

{{- define "mindroom-client.nginxConfigMapName" -}}
{{- if .Values.nginx.existingConfigMap -}}
{{- .Values.nginx.existingConfigMap -}}
{{- else -}}
{{- printf "%s-nginx" (include "mindroom-client.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
Normalized base path: leading slash, no trailing slash, "/" for the origin root.
*/}}
{{- define "mindroom-client.basePath" -}}
{{- $path := default "/" .Values.basePath | clean | trimSuffix "/" -}}
{{- default "/" $path -}}
{{- end -}}

{{/*
Path prefix prepended to client file locations; empty at the origin root.
*/}}
{{- define "mindroom-client.pathPrefix" -}}
{{- $base := include "mindroom-client.basePath" . -}}
{{- if ne $base "/" -}}{{- $base -}}{{- end -}}
{{- end -}}

{{- define "mindroom-client.probePath" -}}
{{- printf "%s/config.json" (include "mindroom-client.pathPrefix" .) -}}
{{- end -}}

{{- define "mindroom-client.defaultClientConfig" -}}
{{- $homeserver := default .Values.matrix.homeserverUrl .Values.matrix.defaultServerName -}}
{
  "defaultHomeserver": 0,
  "homeserverList": [{{ $homeserver | quote }}],
  "allowCustomHomeservers": {{ .Values.matrix.allowCustomHomeservers }},
  "hashRouter": {
    "enabled": false,
    "basename": "/"
  }
}
{{- end -}}

{{/*
Render every string inside a config.values entry with tpl, recursing into maps and lists.
Arguments: list <root context> <value>.
Returns JSON {"value": <rendered>} so scalars survive fromJson.
*/}}
{{- define "mindroom-client.tplConfigValue" -}}
{{- $root := index . 0 -}}
{{- $value := index . 1 -}}
{{- if kindIs "string" $value -}}
{{- $value = tpl $value $root -}}
{{- else if kindIs "map" $value -}}
{{- $rendered := dict -}}
{{- range $key, $item := $value -}}
{{- $_ := set $rendered $key (include "mindroom-client.tplConfigValue" (list $root $item) | fromJson).value -}}
{{- end -}}
{{- $value = $rendered -}}
{{- else if kindIs "slice" $value -}}
{{- $rendered := list -}}
{{- range $item := $value -}}
{{- $rendered = append $rendered (include "mindroom-client.tplConfigValue" (list $root $item) | fromJson).value -}}
{{- end -}}
{{- $value = $rendered -}}
{{- end -}}
{{- dict "value" $value | toJson -}}
{{- end -}}

{{- define "mindroom-client.matrixClientWellKnown" -}}
{{- $wellKnown := dict "m.homeserver" (dict "base_url" .Values.matrix.homeserverUrl) -}}
{{- if .Values.matrixRTC.enabled -}}
{{- $focus := dict "type" "livekit" "livekit_service_url" .Values.matrixRTC.livekitServiceUrl -}}
{{- $_ := set $wellKnown "org.matrix.msc4143.rtc_foci" (list $focus) -}}
{{- end -}}
{{- with .Values.bugReports.admins -}}
{{- $_ := set $wellKnown "io.mindroom.bug_reports" (dict "admins" .) -}}
{{- end -}}
{{- with .Values.serverEmoji.room -}}
{{- $_ := set $wellKnown "io.mindroom.emoji" (dict "room" .) -}}
{{- end -}}
{{- $wellKnown | toJson -}}
{{- end -}}

{{/*
The image's main nginx config, without what makes an unprivileged nginx log routine lines at every start and stop.
Only a root master can switch workers to another user, and nginx warns about the user directive otherwise, so the
directive stays only when neither security context makes the container run as a non-root user.
The warn level keeps notices such as worker starts and graceful shutdowns out of the error log on stderr.
*/}}
{{- define "mindroom-client.mainNginxConf" -}}
{{- $pod := default dict .Values.podSecurityContext -}}
{{- $container := default dict .Values.securityContext -}}
{{- $runAsUser := ternary $container.runAsUser $pod.runAsUser (hasKey $container "runAsUser") -}}
{{- $runAsNonRoot := ternary $container.runAsNonRoot $pod.runAsNonRoot (hasKey $container "runAsNonRoot") -}}
{{- if not (or $runAsUser $runAsNonRoot) -}}
user nginx;
{{ end -}}
worker_processes auto;

error_log /var/log/nginx/error.log warn;
pid /run/nginx.pid;

events {
  worker_connections 1024;
}

http {
  include /etc/nginx/mime.types;
  default_type application/octet-stream;

  log_format main '$remote_addr - $remote_user [$time_local] "$request" '
                  '$status $body_bytes_sent "$http_referer" '
                  '"$http_user_agent" "$http_x_forwarded_for"';

  access_log /var/log/nginx/access.log main;

  sendfile on;
  keepalive_timeout 65;

  include /etc/nginx/conf.d/*.conf;
}
{{- end -}}

{{/*
Who may frame a response: "none" for no origin, anything else for the client's own origin, which
frames its own pages such as the PDF viewer's frame page and client plugin pages under public/plugins/.
nginx drops every inherited add_header in a location that sets its own, so each such location
includes these headers again.
*/}}
{{- define "mindroom-client.frameHeaders" -}}
{{- if eq . "none" -}}
add_header Content-Security-Policy "frame-ancestors 'none'" always;
add_header X-Frame-Options "DENY" always;
{{- else -}}
add_header Content-Security-Policy "frame-ancestors 'self'" always;
add_header X-Frame-Options "SAMEORIGIN" always;
{{- end -}}
{{- end -}}

{{/* Nested so a server-level exact or longer prefix proxy can take precedence. */}}
{{- define "mindroom-client.desktopOwnershipFallback" -}}
location = {{ . }} {
  add_header Access-Control-Allow-Origin "*" always;
  add_header Access-Control-Allow-Methods "GET, OPTIONS" always;
  add_header Access-Control-Allow-Headers "X-Matrix-OpenID-Token" always;
  add_header Vary "Origin" always;
  add_header Cache-Control "no-store" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 2 }}
  if ($request_method = OPTIONS) {
    return 204;
  }
  return 404;
}
{{- end -}}

{{/*
The nginx server config serving the client under basePath.
The image entrypoint normally writes runtime-config.js into the app directory,
which an unprivileged read-only container forbids, so the chart serves
runtime-config.js straight from nginx and the Deployment bypasses the entrypoint.
*/}}
{{- define "mindroom-client.defaultNginxConf" -}}
{{- $base := include "mindroom-client.basePath" . -}}
{{- $prefix := include "mindroom-client.pathPrefix" . -}}
{{- $desktopOwnershipPath := "/v1/desktop/owned-agents" -}}
{{- $desktopOwnershipInSpa := hasPrefix (printf "%s/" $prefix) $desktopOwnershipPath -}}
{{- $navigationFallbackExcludePaths := default (list) .Values.serviceWorker.navigationFallbackExcludePaths | toJson -}}
{{- $runtimeConfig := printf "window.__APP_BASE_PATH__ = \"%s\"; window.__ENABLE_SERVICE_WORKER__ = %t; window.__SERVICE_WORKER_NAVIGATION_FALLBACK_EXCLUDE_PATHS__ = %s;" $base .Values.serviceWorker.enabled $navigationFallbackExcludePaths -}}
{{- if .Values.authenticationRecovery.enabled -}}
{{- $authenticationRecoveryConfig := dict "probeUrl" .Values.authenticationRecovery.probeUrl "navigationUrl" .Values.authenticationRecovery.navigationUrl "timeoutMs" (int .Values.authenticationRecovery.timeoutMs) | toJson -}}
{{- $authenticationRecoveryLoader := "if (!window.__AUTHENTICATION_RECOVERY_READY__) { const script = document.createElement(\"script\"); script.src = new URL(\"authentication-recovery.js\", document.currentScript.src).href; script.async = false; window.__AUTHENTICATION_RECOVERY_READY__ = new Promise((resolve) => { script.onload = resolve; script.onerror = resolve; }); document.head.appendChild(script); }" -}}
{{- $runtimeConfig = printf "%s window.__AUTHENTICATION_RECOVERY_CONFIG__ = %s; %s" $runtimeConfig $authenticationRecoveryConfig $authenticationRecoveryLoader -}}
{{- end -}}
{{- $publicFiles := list (regexQuoteMeta "/runtime-config.js") (regexQuoteMeta (printf "%s/sw.js" $prefix)) -}}
{{- if .Values.authenticationRecovery.enabled -}}
{{- $publicFiles = append $publicFiles (regexQuoteMeta "/authentication-recovery.js") -}}
{{- end -}}
{{- if .Values.rootServiceWorkerCleanup.enabled -}}
{{- $publicFiles = append $publicFiles (regexQuoteMeta "/sw.js") -}}
{{- end -}}
{{- with .Values.nginx.httpSnippet -}}
# Additional http directives supplied through nginx.httpSnippet.
{{ tpl . $ }}
{{ end -}}
# Only names under assets/ change with their content. Files under public/,
# such as locales/<lang>.json, keep their names across releases.
map $client_build_dir $client_build_cache_control {
  assets "public, max-age=31536000, immutable";
  default "no-cache";
}

server {
  listen {{ .Values.nginx.port }};
{{- if .Values.nginx.ipv6 }}
  listen [::]:{{ .Values.nginx.port }};
{{- end }}
  absolute_redirect off;
{{ include "mindroom-client.frameHeaders" "self" | indent 2 }}
{{- if ne $base "/" }}

  location = / {
    return 308 {{ $base }}/;
  }

{{- if ne $base $desktopOwnershipPath }}
  location = {{ $base }} {
    return 308 {{ $base }}/;
  }
{{- end }}
{{- end }}

  # index.html loads /runtime-config.js from the origin root regardless of basePath.
  location = /runtime-config.js {
    default_type application/javascript;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
    return 200 {{ $runtimeConfig | quote }};
  }

  # Browsers fetch runtime-config.js, the recovery script, and the service
  # workers without a gateway session, so a gateway may make them public, and
  # its path rules usually cover every path below them too. Answer 404 there
  # instead of the app shell or build files. The request line check catches
  # paths such as /sw.js/../x before nginx resolves them elsewhere, for
  # gateways that match a path before resolving its dot segments; the locations
  # catch forms nginx normalizes, such as //sw.js/x. Some gateways treat a
  # backslash as a slash.
  if ($request_uri ~ "^(?:{{ join "|" $publicFiles }})(?:[/\x5c]|%2[fF]|%5[cC])") {
    return 404;
  }
{{- range $publicFiles }}

  location ~ ^{{ . }}[/\x5c] {
    return 404;
  }
{{- end }}
{{- if .Values.authenticationRecovery.enabled }}

  # The client image owns the recovery implementation. This chart only loads
  # its native bootstrap and provides a same-origin reachability probe.
  location = /authentication-recovery.js {
    alias /usr/share/nginx/html/authentication-recovery.js;
    default_type application/javascript;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  location = /authentication-recovery-probe {
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
    return 204;
  }
{{- end }}

  # iOS reads app links from the origin root regardless of basePath.
  location = /.well-known/apple-app-site-association {
    alias /usr/share/nginx/html/.well-known/apple-app-site-association;
    default_type application/json;
  }
{{- if or .Values.matrixRTC.enabled .Values.bugReports.admins .Values.serverEmoji.room }}
{{- if .Values.matrixRTC.enabled }}

  # MatrixRTC backend discovery for Matrix voice and video calls.
{{- end }}
{{- if .Values.bugReports.admins }}

  # Bug-report administrators for the client's Report a bug menu item.
{{- end }}
{{- if .Values.serverEmoji.room }}

  # Server custom emoji room for the client's emoji picker.
{{- end }}
  location = /.well-known/matrix/client {
    default_type application/json;
    add_header Cache-Control "no-store, max-age=0" always;
    add_header Access-Control-Allow-Origin "*" always;
    add_header Access-Control-Allow-Methods "GET, OPTIONS" always;
    add_header Access-Control-Allow-Headers "X-Requested-With, Content-Type, Authorization" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
    return 200 '{{ include "mindroom-client.matrixClientWellKnown" . }}';
  }
{{- end }}
{{- if .Values.matrixRTC.proxy.enabled }}

  # MatrixRTC authorization service. The trailing proxy_pass slash strips the
  # public /livekit/jwt/ prefix before forwarding the request.
  location ^~ /livekit/jwt/ {
    proxy_pass {{ .Values.matrixRTC.proxy.jwtServiceUpstream | trimSuffix "/" }}/;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
  }

  # LiveKit WebSocket signaling. WebRTC media uses the networking configured
  # for the separately managed LiveKit service.
  location ^~ /livekit/sfu/ {
    proxy_pass {{ .Values.matrixRTC.proxy.sfuUpstream | trimSuffix "/" }}/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_send_timeout 120s;
    proxy_read_timeout 120s;
    proxy_buffering off;
  }
{{- end }}
{{- with .Values.nginx.serverSnippet }}

  # Additional server directives supplied through nginx.serverSnippet.
{{ tpl . $ | indent 2 }}
{{- end }}

  location = {{ $prefix }}/config.json {
    alias /usr/share/nginx/html/config.json;
    default_type application/json;
    add_header Cache-Control "no-store, no-cache, must-revalidate, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # The client polls this manifest and reloads after a new build is published.
  location = {{ $prefix }}/version.json {
    alias /usr/share/nginx/html/version.json;
    default_type application/json;
    add_header Cache-Control "no-store, no-cache, must-revalidate, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # Operator notices come from the image's notices directory, which an operator
  # can replace with a mount; nginx reads the file on every request.
  location = {{ $prefix }}/notices.json {
    alias /opt/mindroom/notices/notices.json;
    default_type application/json;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # The client service worker, scoped to basePath.
  location = {{ $prefix }}/sw.js {
    alias /usr/share/nginx/html/sw.js;
    default_type application/javascript;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }
{{- if .Values.rootServiceWorkerCleanup.enabled }}

  # A Matrix client that previously controlled the origin root can leave a
  # root-scoped service worker that keeps serving the old app for every path on
  # this origin. Serving this cleanup worker at the old /sw.js URL makes the
  # stale worker replace itself with one that purges caches and unregisters.
  location = /sw.js {
    alias /usr/share/nginx/html/root-cleanup-sw.js;
    default_type application/javascript;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }
{{- end }}
{{- if ne $base "/" }}

  location = {{ $prefix }}/manifest.json {
    alias /usr/share/nginx/html/manifest.json;
    add_header Cache-Control "no-store, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # Older images selected through image.tag, such as latest, load the PDF.js
  # worker from basePath.
  location = {{ $prefix }}/pdf.worker.min.js {
    alias /usr/share/nginx/html/pdf.worker.min.js;
  }
{{- end }}

  # The device pairing page approves a sign-in, so no origin may frame it. The
  # client router matches its name in any letter case.
  location ~ ^{{ regexQuoteMeta $prefix }}/(?i:connect)/?$ {
    root /usr/share/nginx/html;
    add_header Cache-Control "no-store, no-cache, must-revalidate, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "none" | indent 4 }}
    try_files /index.html =404;
  }

  # All three build-file regexes leave the provisioning namespace to serverSnippet or the fallback.
  #
  # The bundled Element Call ships its own assets/ directory, so strip only the
  # route prefix before public/element-call/. Its hashed assets never change.
  # Without "always", add_header skips 404s, so a missing build file never gets
  # the immutable header.
  location ~ ^/(?!v1/local-mindroom/)(?:.+/)?(public/element-call/assets/.+)$ {
    root /usr/share/nginx/html;
    try_files /$1 =404;
    add_header Cache-Control "public, max-age=31536000, immutable";
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # Stable Element Call names such as index.html must revalidate so a client
  # upgrade cannot leave them pointing at removed hashed assets.
  location ~ ^/(?!v1/local-mindroom/)(?:.+/)?(public/element-call/.+)$ {
    root /usr/share/nginx/html;
    try_files /$1 =404;
    add_header Cache-Control "no-cache";
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # Build files are referenced relative to the current route, so strip any
  # route prefix before the assets/ or public/ segment.
  location ~ ^/(?!v1/local-mindroom/)(?:.+/)?(?<client_build_dir>assets|public)/(.+)$ {
    root /usr/share/nginx/html;
    try_files /$1/$2 =404;
    add_header Cache-Control $client_build_cache_control;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
  }

  # Serve the SPA under basePath, except for backend API requests.
  location {{ $prefix }}/ {
    root /usr/share/nginx/html;
    add_header Cache-Control "no-store, no-cache, must-revalidate, max-age=0" always;
{{ include "mindroom-client.frameHeaders" "self" | indent 4 }}
{{- if eq $base "/" }}
    try_files $uri $uri/ /index.html;

    # Do not serve the SPA shell for provisioning routes when no serverSnippet proxy handles them.
    location ^~ /v1/local-mindroom/ {
      return 404;
    }
{{- else }}
    try_files /index.html =404;
{{- end }}
{{- if $desktopOwnershipInSpa }}

{{ include "mindroom-client.desktopOwnershipFallback" $desktopOwnershipPath | indent 4 }}
{{- end }}
  }
{{- if not $desktopOwnershipInSpa }}

  location / {
{{ include "mindroom-client.desktopOwnershipFallback" $desktopOwnershipPath | indent 4 }}
  }
{{- end }}
}
{{- end -}}

{{/*
Service worker served at the origin-root /sw.js to replace a stale root-scoped
worker: it purges client caches, releases controlled pages into basePath, and
unregisters itself.
*/}}
{{- define "mindroom-client.rootCleanupServiceWorker" -}}
{{- $target := printf "%s/" (include "mindroom-client.pathPrefix" .) -}}
self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      if ("caches" in self) {
        const names = await self.caches.keys();
        await Promise.all(
          names
            .filter((name) => name.includes("mindroom") || name.includes("workbox"))
            .map((name) => self.caches.delete(name))
        );
      }
      await self.clients.claim();
      const clients = await self.clients.matchAll({
        includeUncontrolled: true,
        type: "window",
      });
      await Promise.all(clients.map((client) => client.navigate("{{ $target }}")));
      await self.registration.unregister();
    })()
  );
});
{{- end -}}
