import { useEffect, useRef, useState } from "react";
import { FaGoogle, FaMicrosoft } from "react-icons/fa";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  accountAudience,
  accountSignInAudience,
  formatList,
} from "./accountCopy";
import {
  accountScopeChanged,
  hasExistingConnection,
} from "./ConnectionServiceRows";
import { useConnectionsHost } from "./connectionsHost";
import type { OAuthAuthorization } from "./oauthPopup";
import { PreconditionFailedError } from "./request";
import { SharedAccountDialog } from "./SharedAccountDialog";
import type {
  AgentConnections,
  ConnectionConsentGroup,
  ConnectionService,
  ConnectionStatus,
} from "./types";

interface ConnectableGroup {
  group: ConnectionConsentGroup;
  /** What this page displays; the server still selects the authorized members and lead. */
  candidates: ConnectionService[];
}

/** The Google logo for `google` and every `google_` group (each additional Google workspace), the Microsoft logo for `microsoft`, else none. */
function GroupLogo({ groupKey }: { groupKey: string }) {
  const props = {
    "aria-hidden": true,
    "data-testid": "group-logo",
    className: "mr-2 h-4 w-4",
  };
  if (groupKey === "google" || groupKey.startsWith("google_"))
    return <FaGoogle {...props} />;
  if (groupKey === "microsoft") return <FaMicrosoft {...props} />;
  return null;
}

/** Wait for the whole offer; individual status can hide it, never shrink it. */
function connectableGroups(
  agent: AgentConnections,
  statuses: Readonly<Partial<Record<string, ConnectionStatus>>>,
): ConnectableGroup[] {
  return Object.entries(agent.consent_groups ?? {}).flatMap(
    ([key, providers]) => {
      const candidates = agent.services.filter(({ provider }) =>
        providers.includes(provider),
      );
      const group = candidates[0]?.consent_group;
      return group &&
        candidates.length > 1 &&
        candidates.length === providers.length &&
        candidates.every((service) => {
          const status = statuses[service.provider];
          return (
            service.consent_group?.key === key &&
            service.can_manage &&
            status?.can_connect &&
            !status.reset_required &&
            !hasExistingConnection(status) &&
            !accountScopeChanged(service, status)
          );
        })
        ? [{ group, candidates }]
        : [];
    },
  );
}

function ConsentGroupRow({
  agent,
  agentLabel,
  group,
  candidates,
  onConnectionChange,
}: ConnectableGroup & {
  agent: AgentConnections;
  agentLabel: string;
  onConnectionChange: () => void;
}) {
  const {
    request: requestConnection,
    connect: authorizeConnect,
    authFlow,
  } = useConnectionsHost();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [sharedOpen, setSharedOpen] = useState(false);
  const operation = useRef<AbortController | null>(null);
  useEffect(() => () => operation.current?.abort(), []);
  const agentPath = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}`;

  const serviceName = formatList(
    candidates.map((service) => service.display_name),
  );
  const total = agent.services.filter(
    ({ consent_group }) => consent_group?.key === group.key,
  ).length;
  const label = `Connect ${candidates.length === total ? "all" : candidates.length} ${group.display_name} services`;
  const shared = candidates.some((service) => service.is_shared);
  const firstScope = candidates[0].account_scope;
  const audience = candidates.every(
    (service) => service.account_scope === firstScope,
  )
    ? accountAudience(firstScope, agentLabel)
    : candidates
        .flatMap((service) => {
          const reach = accountAudience(service.account_scope, agentLabel);
          return reach ? [`${service.display_name}: ${reach}`] : [];
        })
        .join(" ") || undefined;
  const consentAudience = accountSignInAudience(
    audience,
    candidates.some((service) => service.account_scope === "user"),
  );
  const stale = error instanceof PreconditionFailedError;

  /** Reload results, except when the advertised audience itself must be reviewed. */
  const connect = async () => {
    if (stale) return;
    operation.current?.abort();
    const controller = new AbortController();
    const { signal } = controller;
    operation.current = controller;
    setBusy(true);
    setError(null);
    const candidateProviders = candidates.map((service) => service.provider);
    const expectedScopes = Object.fromEntries(
      candidates.flatMap(({ provider, account_scope }) =>
        account_scope ? [[provider, account_scope]] : [],
      ),
    );
    try {
      // The server picks the leading service, which the page may not know yet.
      await authorizeConnect(
        null,
        () =>
          requestConnection<OAuthAuthorization>(
            `${agentPath}/consent-groups/${encodeURIComponent(group.key)}/connect`,
            signal,
            "POST",
            {
              expected_providers: candidateProviders,
              ...(Object.keys(expectedScopes).length
                ? { expected_account_scopes: expectedScopes }
                : {}),
            },
            { preconditionOnConflict: true },
          ),
        signal,
        // The lead may have been skipped while another member was granted.
        async (lead) => {
          const providers = [
            lead,
            ...candidateProviders.filter((provider) => provider !== lead),
          ];
          for (const provider of providers) {
            if (signal.aborted) return false;
            const status = await requestConnection<ConnectionStatus>(
              `${agentPath}/${encodeURIComponent(provider)}/status`,
              signal,
            ).catch(() => null);
            const candidate = candidates.find(
              (service) => service.provider === provider,
            );
            if (
              status?.connected &&
              (!candidate || !accountScopeChanged(candidate, status))
            )
              return true;
          }
          return false;
        },
        {
          agentName: agentLabel,
          serviceName,
          ...(consentAudience ? { audience: consentAudience } : {}),
        },
      );
      if (!signal.aborted) onConnectionChange();
    } catch (cause) {
      if (!signal.aborted) {
        setError(
          cause instanceof Error
            ? cause
            : new Error("Could not connect. Try again."),
        );
        if (!(cause instanceof PreconditionFailedError)) onConnectionChange();
      }
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  };

  return (
    <div className="border-t border-border/60 bg-primary/5 px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          <span className="block font-medium text-foreground">
            One sign-in for {agentLabel}
          </span>
          {serviceName}
          {audience && <span className="block">{audience}</span>}
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            className="h-auto min-h-11 max-w-full whitespace-normal @2xl:min-h-9"
            aria-label={`${label} for ${agentLabel}`}
            disabled={busy || stale}
            onClick={() =>
              shared ||
              candidates.some((service) => service.account_scope === "user")
                ? setSharedOpen(true)
                : void connect()
            }
          >
            <GroupLogo groupKey={group.key} />
            {busy ? "Connecting…" : label}
          </Button>
          {authFlow === "popup" && busy && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                operation.current?.abort();
                setBusy(false);
              }}
            >
              Cancel
            </Button>
          )}
        </div>
      </div>
      {error && (
        <Alert variant="destructive" className="mt-2 p-2">
          <AlertDescription>{error.message}</AlertDescription>
        </Alert>
      )}
      <SharedAccountDialog
        open={sharedOpen}
        agent={agentLabel}
        provider={audience ? serviceName : group.display_name}
        audience={consentAudience}
        shared={shared}
        onCancel={() => setSharedOpen(false)}
        onContinue={() => {
          setSharedOpen(false);
          void connect();
        }}
      />
    </div>
  );
}

/**
 * One offer per consent group, for the services of an agent that one
 * sign-in can connect together; it stays out until two of them are waiting.
 */
export function ConsentGroupConnect({
  agent,
  agentLabel = agent.agent_display_name,
  relevantProviders,
  statuses,
  onConnectionChange,
}: {
  agent: AgentConnections;
  agentLabel?: string;
  relevantProviders?: ReadonlySet<string>;
  /** A detailed status can veto the whole offer if one member is no longer eligible. */
  statuses: Readonly<Partial<Record<string, ConnectionStatus>>>;
  onConnectionChange: () => void;
}) {
  return (
    <>
      {connectableGroups(agent, statuses)
        .filter(
          ({ candidates }) =>
            !relevantProviders ||
            candidates.some((service) =>
              relevantProviders.has(service.provider),
            ),
        )
        .map((entry) => (
          <ConsentGroupRow
            key={JSON.stringify([
              entry.group.key,
              entry.candidates.map(({ provider }) => provider),
            ])}
            agent={agent}
            agentLabel={agentLabel}
            onConnectionChange={onConnectionChange}
            {...entry}
          />
        ))}
    </>
  );
}
