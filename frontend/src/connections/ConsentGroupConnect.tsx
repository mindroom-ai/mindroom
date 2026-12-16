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

/** The groups with two or more services this user can connect with one sign-in, in the order they first appear. */
function connectableGroups(
  agent: AgentConnections,
  statuses: Readonly<Partial<Record<string, ConnectionStatus>>>,
): ConnectableGroup[] {
  const groups = new Map<string, ConnectableGroup>();
  const stale = new Set<string>();
  for (const service of agent.services) {
    const status = statuses[service.provider];
    if (
      service.consent_group &&
      service.can_manage &&
      accountScopeChanged(service, status)
    )
      stale.add(service.consent_group.key);
    if (
      !service.consent_group ||
      !service.can_manage ||
      !status ||
      !status.can_connect ||
      status.reset_required ||
      hasExistingConnection(status)
    )
      continue;
    const entry = groups.get(service.consent_group.key) ?? {
      group: service.consent_group,
      candidates: [],
    };
    entry.candidates.push(service);
    groups.set(service.consent_group.key, entry);
  }
  return [...groups.values()].filter(
    ({ group, candidates }) => candidates.length > 1 && !stale.has(group.key),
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
    embedded,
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
  const label = `Connect all ${group.display_name} services`;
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
              ...(embedded ? { expected_providers: candidateProviders } : {}),
              ...(Object.keys(expectedScopes).length
                ? { expected_account_scopes: expectedScopes }
                : {}),
            },
            embedded ? { preconditionOnConflict: true } : undefined,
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
    <div
      className={
        embedded
          ? "border-t border-border/60 bg-primary/5 px-4 py-3"
          : "border-b border-border/60 px-5 py-3 max-sm:px-4"
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          {embedded ? (
            <>
              <span className="block font-medium text-foreground">
                One sign-in for {agentLabel}
              </span>
              {serviceName}
            </>
          ) : (
            `${candidates.length} ${group.display_name} services are not connected.`
          )}
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            className={
              embedded
                ? "h-auto min-h-11 max-w-full whitespace-normal @2xl:min-h-9"
                : undefined
            }
            aria-label={embedded ? `${label} for ${agentLabel}` : undefined}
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
          {!embedded && busy && (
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
 * One Connect all per consent group, for the services of an agent that one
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
  /** Each service's loaded status, by provider; a service whose status has not loaded is left out. */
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
            key={entry.group.key}
            agent={agent}
            agentLabel={agentLabel}
            onConnectionChange={onConnectionChange}
            {...entry}
          />
        ))}
    </>
  );
}
