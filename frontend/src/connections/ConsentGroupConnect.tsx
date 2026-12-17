import { useEffect, useRef, useState } from "react";
import { FaGoogle, FaMicrosoft } from "react-icons/fa";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  accountAudience,
  accountSignInAudience,
  formatList,
} from "./accountCopy";
import { accountScopeChanged } from "./ConnectionServiceRows";
import { useConnectionsHost } from "./connectionsHost";
import type { OAuthAuthorization } from "./oauthPopup";
import { PreconditionFailedError } from "./request";
import { SharedAccountDialog } from "./SharedAccountDialog";
import type {
  AgentConnections,
  ConnectionConsentGroup,
  ConnectionService,
  ConnectionStatus,
  EgressScope,
} from "./types";

/** The Google logo for `google` and every `google_` group (each additional Google workspace), the Microsoft logo for `microsoft`, else none. */
function GroupLogo({ groupKey }: { groupKey: string }) {
  const props = {
    "aria-hidden": true,
    "data-testid": "group-logo",
    className: "size-4 shrink-0 text-primary",
  };
  if (groupKey === "google" || groupKey.startsWith("google_"))
    return <FaGoogle {...props} />;
  if (groupKey === "microsoft") return <FaMicrosoft {...props} />;
  return null;
}

type ReviewedService = ConnectionService & { account_scope: EgressScope };

function findReviewedService(
  agent: AgentConnections,
  group: string,
  provider: string,
  scope: EgressScope,
) {
  return agent.services.find(
    (service): service is ReviewedService =>
      service.provider === provider &&
      service.consent_group?.key === group &&
      service.can_manage &&
      service.account_scope !== undefined &&
      service.account_scope === scope,
  );
}

function ConsentGroupRow({
  agent,
  agentLabel,
  group,
  showAgentLabel,
  onConnectionChange,
}: {
  agent: AgentConnections;
  agentLabel: string;
  group: ConnectionConsentGroup;
  showAgentLabel: boolean;
  onConnectionChange: () => void;
}) {
  const { request, connect: authorizeConnect, authFlow } = useConnectionsHost();
  const popup = authFlow === "popup";
  const [pending, setPending] = useState<"checking" | "connecting" | null>(
    null,
  );
  const [error, setError] = useState<Error | null>(null);
  const [review, setReview] = useState<ReviewedService[] | null>(null);
  const operation = useRef<AbortController | null>(null);
  const focusOwner = useRef<HTMLButtonElement>(null);
  useEffect(() => () => operation.current?.abort(), []);
  const agentPath = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}`;
  const groupPath = `${agentPath}/consent-groups/${encodeURIComponent(group.key)}`;
  const stale = error instanceof PreconditionFailedError;
  const staleReview = () =>
    new PreconditionFailedError(
      "Account access changed. Reopen Connections and review the services.",
    );

  async function run(
    action: "checking" | "connecting",
    task: (signal: AbortSignal) => Promise<void>,
  ) {
    if (operation.current || stale) return;
    const controller = new AbortController();
    const { signal } = controller;
    operation.current = controller;
    setError(null);
    setPending(action);
    try {
      await task(signal);
      if (!signal.aborted && popup && action === "connecting")
        onConnectionChange();
    } catch (cause) {
      if (signal.aborted) return;
      setError(
        cause instanceof Error
          ? cause
          : new Error(
              action === "checking"
                ? "Could not check sign-in options."
                : "Could not connect.",
            ),
      );
      if (
        popup &&
        action === "connecting" &&
        !(cause instanceof PreconditionFailedError)
      )
        onConnectionChange();
    } finally {
      if (!signal.aborted) {
        operation.current = null;
        setPending(null);
      }
    }
  }

  const prepare = () =>
    void run("checking", async (signal) => {
      const result = await request<{ providers: Record<string, EgressScope> }>(
        `${groupPath}/prepare`,
        signal,
        "POST",
      );
      if (signal.aborted) return;
      const members: ReviewedService[] = [];
      for (const [provider, scope] of Object.entries(result?.providers ?? {})) {
        const service = findReviewedService(agent, group.key, provider, scope);
        if (!service) throw staleReview();
        members.push(service);
      }
      if (members.length < 2) throw staleReview();
      setReview(members);
    });

  const services = review ?? [];
  const serviceName = formatList(
    services.map(({ display_name }) => display_name),
  );
  const shared = services.some((service) => service.is_shared);
  const firstScope = services[0]?.account_scope;
  const audience = accountSignInAudience(
    services.every((service) => service.account_scope === firstScope)
      ? accountAudience(firstScope, agentLabel)
      : services
          .map(
            (service) =>
              `${service.display_name}: ${accountAudience(service.account_scope, agentLabel)}`,
          )
          .join(" "),
    services.some((service) => service.account_scope === "user"),
  );

  const connect = () => {
    if (!review) return;
    setReview(null);
    // Invoke the host in the Continue click, before awaiting anything, for popup activation.
    void run("connecting", async (signal) => {
      if (
        review.some(
          ({ provider, account_scope }) =>
            !findReviewedService(agent, group.key, provider, account_scope),
        )
      )
        throw staleReview();
      await authorizeConnect(
        null,
        () =>
          request<OAuthAuthorization>(
            `${groupPath}/connect`,
            signal,
            "POST",
            {
              expected_providers: review.map(({ provider }) => provider),
              expected_account_scopes: Object.fromEntries(
                review.map(({ provider, account_scope }) => [
                  provider,
                  account_scope,
                ]),
              ),
            },
            { preconditionOnConflict: true },
          ),
        popup ? signal : undefined,
        async () => {
          for (const service of review) {
            if (signal.aborted) return false;
            const status = await request<ConnectionStatus>(
              `${agentPath}/${encodeURIComponent(service.provider)}/status`,
              signal,
            ).catch(() => null);
            if (status?.connected && !accountScopeChanged(service, status))
              return true;
          }
          return false;
        },
        {
          agentName: agentLabel,
          serviceName,
          focusOwner: focusOwner.current,
          ...(audience ? { audience } : {}),
        },
        popup ? undefined : signal,
      );
    });
  };

  const label = `Check ${group.display_name} sign-in options`;
  const popupPending = pending === "connecting" && popup;
  const held = pending !== null || review !== null;
  const action =
    pending === "checking"
      ? "Checking…"
      : pending === "connecting"
        ? "Connecting…"
        : label;
  return (
    <div className="border-t border-border/75 bg-primary/5 px-4 py-2.5 @md:px-5">
      <div className="flex flex-wrap items-center gap-2">
        {/* Guard activation without blurring the opener the review dialog captures. */}
        <Button
          ref={focusOwner}
          size="sm"
          variant="secondary"
          className="h-auto min-h-11 max-w-full gap-2 rounded-lg border border-primary/15 bg-primary/12 text-start wrap-anywhere whitespace-normal text-foreground hover:bg-primary/20 aria-disabled:opacity-50 @md:pointer-fine:min-h-9"
          aria-label={`${label} for ${agentLabel}`}
          disabled={popupPending || stale}
          aria-disabled={held && !popupPending}
          onClick={() => !held && prepare()}
        >
          <GroupLogo groupKey={group.key} />
          {showAgentLabel ? (
            <span>
              {action} for <bdi>{agentLabel}</bdi>
            </span>
          ) : (
            action
          )}
        </Button>
        {(pending === "checking" || popupPending) && (
          <Button
            size="sm"
            variant="ghost"
            className="h-auto min-h-11 @md:pointer-fine:min-h-9"
            onClick={() => {
              operation.current?.abort();
              operation.current = null;
              setPending(null);
            }}
          >
            Cancel
          </Button>
        )}
      </div>
      {error && (
        <Alert variant="destructive" className="mt-2 p-2">
          <AlertDescription>{error.message}</AlertDescription>
        </Alert>
      )}
      <SharedAccountDialog
        open={review !== null}
        agent={agentLabel}
        provider={serviceName}
        audience={audience}
        shared={shared}
        onCancel={() => setReview(null)}
        onContinue={connect}
      />
    </div>
  );
}

/** Catalog families suggest a check, not an offer. No clients are resolved until the user asks. */
export function ConsentGroupConnect({
  agent,
  agentLabel = agent.agent_display_name,
  showAgentLabel = false,
  relevantProviders,
  onConnectionChange,
}: {
  agent: AgentConnections;
  agentLabel?: string;
  showAgentLabel?: boolean;
  relevantProviders?: ReadonlySet<string>;
  onConnectionChange: () => void;
}) {
  const plausible = agent.services.filter(
    (service) => service.can_manage && service.connected !== true,
  );
  const groups = new Map(
    plausible.flatMap(({ consent_group }) =>
      consent_group ? [[consent_group.key, consent_group] as const] : [],
    ),
  );
  return [...groups.values()].map((group) => {
    const members = plausible.filter(
      (service) => service.consent_group?.key === group.key,
    );
    return (
      members.length > 1 &&
      (!relevantProviders ||
        members.some(({ provider }) => relevantProviders.has(provider))) && (
        <ConsentGroupRow
          key={group.key}
          agent={agent}
          agentLabel={agentLabel}
          group={group}
          showAgentLabel={showAgentLabel}
          onConnectionChange={onConnectionChange}
        />
      )
    );
  });
}
