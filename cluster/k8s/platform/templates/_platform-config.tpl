{{- define "mindroom.platform.configData" -}}
{{- $googleOAuth := .Values.googleOAuth | default (dict) -}}
{{- $trustedUpstreamAuth := .Values.provisioner.trustedUpstreamAuth | default (dict) -}}
{{- $matrixOidc := .Values.matrixOidc | default (dict) -}}
{{- $matrixOidcIssuer := $matrixOidc.issuer | default (printf "https://api.%s/matrix-oidc" .Values.domain) -}}
PLATFORM_DOMAIN: {{ .Values.domain }}
ENVIRONMENT: {{ .Values.environment }}
ENABLE_CLEANUP_SCHEDULER: {{ .Values.cleanupScheduler.enabled | default "false" | quote }}
INSTANCE_TEARDOWN_GRACE_DAYS: {{ .Values.cleanupScheduler.teardownGraceDays | default 30 | quote }}
TRUSTED_PROXY_CIDRS: {{ (.Values.trustedProxyCidrs | default (list) | join ",") | quote }}
INSTANCE_BASE_DOMAIN: {{ .Values.provisioner.instanceBaseDomain | default .Values.domain | quote }}
INSTANCE_STORAGE_CLASS_NAME: {{ .Values.provisioner.instanceStorageClassName | default "" | quote }}
INSTANCE_INGRESS_CONTROLLER_NAMESPACE: {{ .Values.provisioner.instanceIngressControllerNamespace | default "" | quote }}
INSTANCE_MINDROOM_IMAGE: {{ .Values.provisioner.instanceMindroomImage | default "" | quote }}
INSTANCE_MINDROOM_IMAGE_PULL_POLICY: {{ .Values.provisioner.instanceMindroomImagePullPolicy | default "" | quote }}
INSTANCE_IMAGE_PULL_SECRET_NAMES: {{ (.Values.provisioner.instanceImagePullSecretNames | default (list) | join ",") | quote }}
INSTANCE_TUWUNEL_IMAGE: {{ .Values.provisioner.instanceTuwunelImage | default "" | quote }}
INSTANCE_TUWUNEL_IMAGE_PULL_POLICY: {{ .Values.provisioner.instanceTuwunelImagePullPolicy | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_AUTH_ENABLED: {{ $trustedUpstreamAuth.enabled | default "false" | quote }}
INSTANCE_TRUSTED_UPSTREAM_EMAIL_DOMAIN: {{ $trustedUpstreamAuth.emailDomain | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_EMAIL_TO_MATRIX_USER_ID_TEMPLATE: {{ $trustedUpstreamAuth.emailToMatrixUserIdTemplate | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_HEADER: {{ $trustedUpstreamAuth.jwtHeader | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWKS_URL: {{ $trustedUpstreamAuth.jwksUrl | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_AUDIENCE: {{ $trustedUpstreamAuth.jwtAudience | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_ISSUER: {{ $trustedUpstreamAuth.jwtIssuer | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_EMAIL_CLAIM: {{ $trustedUpstreamAuth.jwtEmailClaim | default "email" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_USER_ID_CLAIM: {{ $trustedUpstreamAuth.jwtUserIdClaim | default "" | quote }}
INSTANCE_TRUSTED_UPSTREAM_JWT_MATRIX_USER_ID_CLAIM: {{ $trustedUpstreamAuth.jwtMatrixUserIdClaim | default "" | quote }}
GOOGLE_OAUTH_CLIENT_ID: {{ $googleOAuth.clientId | default "" | quote }}
{{ if hasKey $googleOAuth "allowedProviders" }}
GOOGLE_OAUTH_ALLOWED_PROVIDERS: {{ $googleOAuth.allowedProviders | join "," | quote }}
{{ end }}
MATRIX_OIDC_ENABLED: {{ $matrixOidc.enabled | default "false" | quote }}
MATRIX_OIDC_ISSUER: {{ $matrixOidcIssuer | quote }}
MATRIX_OIDC_CLIENT_ID: {{ $matrixOidc.clientId | default "mindroom-matrix" | quote }}
MATRIX_OIDC_KEY_ID: {{ $matrixOidc.keyId | default "mindroom-platform" | quote }}
INSTANCE_MATRIX_OIDC_ENABLED: {{ $matrixOidc.enabled | default "false" | quote }}
INSTANCE_MATRIX_OIDC_ISSUER: {{ $matrixOidcIssuer | quote }}
INSTANCE_MATRIX_OIDC_CLIENT_ID: {{ $matrixOidc.clientId | default "mindroom-matrix" | quote }}
DO_NOT_TRACK: "1"
NEXT_TELEMETRY_DISABLED: "1"
TURBO_TELEMETRY_DISABLED: "1"
SUPABASE_URL: {{ .Values.supabase.url | default "" | quote }}
SUPABASE_ANON_KEY: {{ .Values.supabase.anonKey | default "" | quote }}
TURNSTILE_SITE_KEY: {{ .Values.supabase.turnstileSiteKey | default "" | quote }}
STRIPE_PUBLISHABLE_KEY: {{ .Values.stripe.publishableKey | default "" | quote }}
PLATFORM_BACKEND_URL: "http://platform-backend:8000"
{{- end -}}
