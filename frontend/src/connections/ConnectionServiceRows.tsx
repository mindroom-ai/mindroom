import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  accountAudience,
  accountSignInAudience,
  disconnectDescription,
  formatList,
  REOPEN_CONNECTIONS,
} from "./accountCopy";
import { ConnectionGrantRow } from "./ConnectionGrantRow";
import { ConfirmDialog } from "./ConfirmDialog";
import { servicesUsingAccount } from "./egressRowText";
import { useConnectionsHost } from "./connectionsHost";
import type { OAuthAuthorization } from "./oauthPopup";
import { PreconditionFailedError } from "./request";
import { SharedAccountDialog } from "./SharedAccountDialog";
import type {
  AgentConnections,
  ConnectionIssue,
  ConnectionService,
  ConnectionStatus,
} from "./types";
import type { McpSelectionState } from "./useMcpSelection";

const ISSUE_LABEL: Record<ConnectionIssue, string> = {
  temporarily_unavailable: "Check unavailable",
  reauth_required: "Reconnect required",
  destination_mismatch: "Destination unavailable",
};

function hasExistingConnection(status: ConnectionStatus): boolean {
  return (
    status.connected ||
    status.issue === "temporarily_unavailable" ||
    status.issue === "destination_mismatch" ||
    (status.issue === "reauth_required" && status.has_saved_grant === true)
  );
}

/** Older responses may omit the audience; only an advertised disagreement is stale. */
export function accountScopeChanged(
  service: ConnectionService,
  status?: ConnectionStatus | null,
) {
  return (
    service.account_scope !== undefined &&
    status?.account_scope !== undefined &&
    service.account_scope !== status.account_scope
  );
}

function connectionStatusLabel(
  status: ConnectionStatus,
  canManage: boolean,
): string {
  if (!canManage)
    return status.connected
      ? "Shared connection configured"
      : "Shared connection unavailable";
  if (status.reset_required) return "Reset required";
  if (status.issue) return ISSUE_LABEL[status.issue];
  return status.connected ? "Connected" : "Not connected";
}

/** One account status and operation lifecycle, even when several tools share it. */
export function ConnectionServiceRows({
  agent,
  agentLabel,
  service,
  byService,
  mcp,
  refreshVersion,
  onConnectionChange,
  onStatus,
}: {
  agent: AgentConnections;
  agentLabel: string;
  service: ConnectionService;
  byService: boolean;
  mcp: McpSelectionState;
  refreshVersion: number;
  onConnectionChange: () => void;
  /** Told whether the account is connected each time its status loads. */
  onStatus?: (
    agentName: string,
    provider: string,
    status: ConnectionStatus | null,
  ) => void;
}) {
  const {
    request: requestConnection,
    connect: authorizeConnect,
    authFlow,
  } = useConnectionsHost();
  const [status, setStatus] = useState<ConnectionStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState<"connect" | "disconnect" | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [sharedOpen, setSharedOpen] = useState(false);
  const statusRequest = useRef<AbortController | null>(null);
  const operation = useRef<AbortController | null>(null);
  const focusOwner = useRef<HTMLButtonElement>(null);
  const basePath = `/api/connections/agents/${encodeURIComponent(agent.agent_name)}/${encodeURIComponent(service.provider)}`;

  const scope = service.account_scope;
  const body = scope ? { expected_account_scope: scope } : {};
  const audience = accountAudience(scope, agentLabel);
  const consentAudience = accountSignInAudience(audience, scope === "user");
  const staleStatus = accountScopeChanged(service, status);
  const needsReview = scope ? scope !== "user_agent" : service.is_shared;
  const returning = authFlow === "return-code" && busy === "connect";
  const blocked = staleStatus || error instanceof PreconditionFailedError;

  const loadStatus = useCallback(async () => {
    statusRequest.current?.abort();
    const controller = new AbortController();
    statusRequest.current = controller;
    setLoading(true);
    setError(null);
    try {
      const next = await requestConnection<ConnectionStatus>(
        `${basePath}/status`,
        controller.signal,
      );
      if (!controller.signal.aborted) {
        setStatus(next);
        onStatus?.(agent.agent_name, service.provider, next);
      }
    } catch {
      if (!controller.signal.aborted) {
        setStatus(null);
        onStatus?.(agent.agent_name, service.provider, null);
        setError(new Error("Could not load connection status. Try again."));
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [
    basePath,
    agent.agent_name,
    service.provider,
    onStatus,
    requestConnection,
  ]);

  useEffect(() => {
    void loadStatus();
    return () => statusRequest.current?.abort();
  }, [loadStatus, refreshVersion]);

  useEffect(() => () => operation.current?.abort(), []);

  /** The row owns disconnect and popup refreshes; Chat sign-in settles in the workspace. */
  const run = async (
    kind: "connect" | "disconnect",
    failure: string,
    action: (signal: AbortSignal) => Promise<unknown>,
  ) => {
    operation.current?.abort();
    const controller = new AbortController();
    operation.current = controller;
    setBusy(kind);
    setError(null);
    try {
      await action(controller.signal);
      if (
        !controller.signal.aborted &&
        (kind === "disconnect" || authFlow === "popup")
      )
        onConnectionChange();
    } catch (cause) {
      if (!controller.signal.aborted)
        setError(cause instanceof Error ? cause : new Error(failure));
    } finally {
      if (!controller.signal.aborted) setBusy(null);
    }
  };

  const connect = () => {
    // A second click on Continue, while the first connect is under way, starts nothing.
    if (blocked || busy !== null) return;
    void run("connect", "Could not connect. Try again.", (signal) =>
      authorizeConnect(
        service.provider,
        () =>
          requestConnection<OAuthAuthorization>(
            `${basePath}/connect`,
            signal,
            "POST",
            body,
            { unavailableDetail: true },
          ),
        authFlow === "popup" ? signal : undefined,
        // The saved grant cannot confirm a replacement; wait for the popup to report its own result.
        status !== null && hasExistingConnection(status)
          ? undefined
          : async () => {
              const latest = await requestConnection<ConnectionStatus>(
                `${basePath}/status`,
                signal,
              );
              return latest.connected && !accountScopeChanged(service, latest);
            },
        {
          agentName: agentLabel,
          serviceName: service.display_name,
          focusOwner: focusOwner.current,
          ...(consentAudience ? { audience: consentAudience } : {}),
        },
        authFlow === "return-code" ? signal : undefined,
      ),
    );
  };

  const disconnect = () => {
    setConfirmOpen(false);
    if (blocked) return;
    void run("disconnect", "Could not disconnect. Try again.", (signal) =>
      requestConnection(`${basePath}/disconnect`, signal, "POST", body),
    );
  };

  const tools = agent.tools.filter(
    (tool) => tool.provider === service.provider,
  );
  // Everything on this agent that stops working when the account goes: its
  // services that sign in with the provider, then the tools, once each.
  const users = [
    ...servicesUsingAccount(agent.egress_services ?? [], service.provider),
    ...tools.map((tool) => tool.display_name),
  ];
  // Everyone who uses a shared agent acts as its connected account, so everyone is told.
  const sharedConnected =
    !scope &&
    service.is_shared &&
    status?.connected === true &&
    !status.reset_required;
  const label =
    status &&
    (sharedConnected
      ? "Connected"
      : connectionStatusLabel(status, service.can_manage));
  const connectLabel = status?.issue ? "Reconnect" : "Connect";
  const removeLabel = status?.reset_required
    ? "Reset connection"
    : "Disconnect";
  const attention =
    service.can_manage && (status?.reset_required || status?.issue);
  const actionStyle =
    "h-auto min-h-8 max-w-full rounded-lg px-2.5 text-xs whitespace-normal pointer-coarse:min-h-11";
  const actionName = (action: string) =>
    `${action} ${service.display_name} for ${agentLabel}`;
  const removeButton = (
    <Button
      size="sm"
      variant="ghost"
      aria-label={actionName(removeLabel)}
      className={`${actionStyle} border border-border bg-card`}
      disabled={busy !== null}
      onClick={() => setConfirmOpen(true)}
    >
      {removeLabel}
    </Button>
  );
  const dependents = users.filter(
    (name, index) =>
      users.findIndex((other) => other.toLowerCase() === name.toLowerCase()) ===
      index,
  );
  const details = (
    <div className="space-y-1 text-xs text-muted-foreground">
      {loading ? (
        <span role="status" className="flex items-center gap-2">
          <Loader2
            className="size-3.5 shrink-0 animate-spin"
            aria-hidden="true"
          />
          Checking connection…
        </span>
      ) : (
        !staleStatus &&
        status && (
          <>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              {attention ? (
                <Badge
                  variant="outline"
                  className="border-transparent whitespace-normal bg-amber-500/12 text-amber-800 dark:text-amber-300"
                >
                  {label}
                </Badge>
              ) : (
                <span
                  className={
                    status.connected ? "font-medium text-foreground" : undefined
                  }
                >
                  {label}
                </span>
              )}
              {status.service_account !== undefined && (
                <span>
                  {status.service_account
                    ? "Server service account"
                    : service.is_shared
                      ? "Shared account"
                      : "Personal account"}
                </span>
              )}
            </div>
            {service.can_manage &&
              !status.reset_required &&
              status.issue &&
              status.issue_detail && <p>{status.issue_detail}</p>}
            {status.account_label &&
              (service.can_manage || status.connected) && (
                <p>
                  <bdi>{status.account_label}</bdi>
                </p>
              )}
            {!status.service_account && (audience || sharedConnected) && (
              <p>{audience ?? `Shared with everyone using ${agentLabel}.`}</p>
            )}
            {!blocked && !service.can_manage && (
              <>
                {!status.connected && (
                  <p>Ask a credential manager to check this connection.</p>
                )}
                <p>
                  {scope === "unscoped"
                    ? "Only authorized credential managers can change this installation-wide account."
                    : `Only ${formatList(agent.managers) || "administrators"} can change this shared account.`}
                </p>
              </>
            )}
            {!blocked &&
              service.can_manage &&
              !status.connected &&
              !status.can_connect &&
              !status.reset_required && (
                <p>
                  {status.service_account
                    ? "This service uses a shared service account, so there is no account to connect here."
                    : "This service needs its OAuth client saved in the MindRoom dashboard before it can connect."}
                </p>
              )}
          </>
        )
      )}
      {(staleStatus || error) && (
        <Alert variant="destructive" className="mt-2 p-2">
          <AlertDescription>
            {staleStatus ? REOPEN_CONNECTIONS : error?.message}
          </AlertDescription>
        </Alert>
      )}
    </div>
  );
  const actions =
    !loading &&
    !blocked &&
    (!status ? (
      <Button
        variant="outline"
        className={actionStyle}
        aria-label={actionName("Retry status for")}
        onClick={() => void loadStatus()}
      >
        Retry status
      </Button>
    ) : (
      service.can_manage && (
        <div className="directory-actions flex flex-wrap items-center gap-1.5">
          {status.reset_required ? (
            removeButton
          ) : (
            <>
              {status.issue === "temporarily_unavailable" && (
                <Button
                  size="sm"
                  variant="outline"
                  className={actionStyle}
                  disabled={busy !== null}
                  aria-label={actionName("Retry check for")}
                  onClick={() => void loadStatus()}
                >
                  Retry check
                </Button>
              )}
              {!status.connected &&
                status.issue !== "temporarily_unavailable" && (
                  <Button
                    ref={focusOwner}
                    size="sm"
                    variant="secondary"
                    className={`${actionStyle} bg-primary/12 text-foreground hover:bg-primary/20 aria-disabled:opacity-50`}
                    disabled={
                      (busy !== null && !returning) || !status.can_connect
                    }
                    aria-disabled={returning}
                    aria-label={actionName(connectLabel)}
                    onClick={() =>
                      busy === null &&
                      (needsReview ? setSharedOpen(true) : connect())
                    }
                  >
                    {busy === "connect" ? "Connecting…" : connectLabel}
                  </Button>
                )}
              {hasExistingConnection(status) && removeButton}
            </>
          )}
          {authFlow === "popup" && busy === "connect" && (
            <Button
              size="sm"
              variant="ghost"
              className={actionStyle}
              onClick={() => {
                operation.current?.abort();
                setBusy(null);
              }}
            >
              Cancel
            </Button>
          )}
        </div>
      )
    ));
  const dialogs = (
    <>
      <SharedAccountDialog
        open={sharedOpen && !blocked}
        agent={agentLabel}
        audience={consentAudience}
        shared={service.is_shared}
        provider={service.display_name}
        onCancel={() => setSharedOpen(false)}
        onContinue={() => {
          setSharedOpen(false);
          connect();
        }}
      />
      <ConfirmDialog
        open={confirmOpen && !blocked}
        title={`${status?.reset_required ? "Reset" : "Disconnect"} ${service.display_name}?`}
        description={disconnectDescription(
          service.display_name,
          agentLabel,
          dependents,
          scope,
        )}
        confirmLabel={removeLabel}
        onCancel={() => setConfirmOpen(false)}
        onConfirm={disconnect}
      />
    </>
  );
  return (
    <ConnectionGrantRow
      agent={agent}
      agentLabel={agentLabel}
      byService={byService}
      service={service}
      tools={tools}
      mcp={mcp}
      details={details}
      actions={actions}
    >
      {dialogs}
    </ConnectionGrantRow>
  );
}
